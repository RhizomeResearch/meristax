"""Weight rounding learned block by block, from the outputs of the float model."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
import numpy as np
from jax.custom_batching import custom_vmap
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray
from lignax.ptq import GridBrackets
from loguru import logger

from meristax._safetensors import _host_array
from meristax.core._quantize import (
    has_quantized_weights,
    is_qarray,
    require_no_compute_layers,
)

from ._act_plan import (
    ActivationPlan,
    ActivationSite,
    install_activation_quantizers,
    sites_in_block,
)
from ._act_plan import (
    activation_plan as build_activation_plan,
)
from ._adaround_math import (
    AdamState,
    FisherSketch,
    OutputFisher,
    adam_init,
    adam_step,
    channels_last,
    output_error,
    rectified_sigmoid,
    regularizer_schedule,
    rounding_regularizer,
)
from ._block_stream import (
    BlockInputs,
    BlockStream,
    HostCacheExceeded,
    KeepExamples,
    _HostCache,
    _open_memmap_dir,
    _with_dtype_of,
    open_block_streams,
    replay_block,
    replay_jitted,
    single_device,
)
from ._collector_rt import (
    Batches,
    emit,
    require_replayable,
    run_batches,
    split_examples,
)
from ._configs import NonSequentialPolicy, ReconstructionConfig, ReconstructionLoss
from ._dataflow import ModuleProxy, is_array
from ._input_stats import trace_first_batch
from ._paths import (
    detach_act_quant,
    is_inside,
    logical_path,
    node_at,
    planned_specs,
    reattach_act_quant,
    relative_path,
    to_raw,
    with_leaves,
    with_placed_leaves,
)
from ._placement import Placement, place_like, place_tree
from ._plan import (
    CONV_TYPES,
    PROJECTION_TYPES,
    dequantize,
    require_finite_rounding,
    round_to_nearest,
)
from ._report import Report, audit_health
from ._topology import BlockCall, TracedTopology, Trunk, static_topology

type ReconstructionStatus = Literal["reconstructed", "rolled_back"]

# Start this far inside of the range of h, outside of which its gradient vanishes.
_START_MARGIN = 1e-3
# Distance from 0 or 1 below which a rounding variable counts as decided.
_BINARY_TOLERANCE = 0.05


# --- Report ------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockReconstructionEntry:
    """Outcome of one block.

    Losses average the valid output elements across all examples. The Fisher loss
    uses the first output only. ``observed_elements`` counts the elements in the
    denominator, and ``excluded_elements`` counts masked positions across channels.
    Losses are those of the block with its initial quantized weights,
    with the relaxed weights at the end, and with these rounded to the grid. If the last
    one is not better than the first, the block is ``"rolled_back"`` to its initial
    weights. Losses that are not finite are ``None``. ``hard_rounding_gap`` is the hard
    loss minus the soft one, and ``fraction_near_binary`` the share of weights whose
    rounding was nearly decided before that.
    """

    block_path: str
    loss_kind: ReconstructionLoss
    iters: int
    initial_loss: float
    final_soft_loss: float | None
    final_hard_loss: float | None
    hard_rounding_gap: float | None
    fraction_near_binary: float
    wall_time_s: float
    status: ReconstructionStatus
    valid_mask_active: bool = False
    observed_elements: int = 0
    excluded_elements: int = 0


@dataclass(frozen=True)
class ReconstructionReport(Report):
    """Outcome of :func:`reconstruct_blocks`.

    ``non_sequential_paths`` lists the planned weights outside of the reconstructed blocks,
    which were handled as ``non_sequential_mode`` says.
    """

    blocks: tuple[BlockReconstructionEntry, ...]
    non_sequential_mode: NonSequentialPolicy
    non_sequential_paths: tuple[str, ...]

    def summary(self) -> str:
        """Describe the outcome of each block as plain text."""
        rolled_back = sum(entry.status == "rolled_back" for entry in self.blocks)
        reconstructed = len(self.blocks) - rolled_back
        outside = ", ".join(self.non_sequential_paths) or "none"
        lines = [
            f"{reconstructed} blocks reconstructed, {rolled_back} rolled back",
            *(f"  {_describe(entry)}" for entry in self.blocks),
            f"weights outside of these blocks ({self.non_sequential_mode}): {outside}",
        ]
        return "\n".join(lines)


def _describe(entry: BlockReconstructionEntry) -> str:
    final = entry.final_hard_loss
    return (
        f"{entry.block_path}: {entry.status}, {entry.loss_kind} {entry.initial_loss:.4g}"
        f" -> {'not finite' if final is None else f'{final:.4g}'}"
        f" in {entry.wall_time_s:.1f} s"
    )


# --- Random dropping of activation quantization ----------------------------------------


@custom_vmap
def _qdrop_mask(x: jax.Array, key: PRNGKeyArray) -> jax.Array:
    """Independent Bernoulli draws for each activation element (QDrop, Eq. 9)."""
    return jax.random.bernoulli(key, shape=x.shape)


@_qdrop_mask.def_vmap
def _batch_masks(
    axis_size: int, batched: list[bool], x: jax.Array, key: PRNGKeyArray
) -> tuple[jax.Array, bool]:
    # A projection may be vmapped over tokens inside a vmapped block.
    # Include such axes in the mask shape to avoid repeating one token's mask.
    mapped_x, mapped_key = batched
    if not mapped_key:
        return _qdrop_mask(x, key), True
    shape = x.shape[1:] if mapped_x else x.shape
    return jax.vmap(lambda k: jax.random.bernoulli(k, shape=shape))(key), True


class _QDropQuantizer(eqx.Module):
    """Apply the full grid at evaluation and randomly drop elements in training."""

    quantizer: lignax.DynamicQuantizer
    key: PRNGKeyArray | None

    def __call__(self, x: jax.Array) -> jax.Array:
        rounded = self.quantizer(x)
        if self.key is None:
            return rounded
        mask = _qdrop_mask(jax.lax.stop_gradient(x), self.key)
        return jnp.where(mask, rounded, x)


def _qdrop_quantizer(site: ActivationSite, key: PRNGKeyArray | None) -> _QDropQuantizer:
    """Quantize as *site* says, but with a range computed from each input."""
    spec = site.spec
    if isinstance(spec.range, (lignax.Fixed, lignax.Learned)):
        symmetric = spec.encoding.scales[0].symmetric
        spec = dataclasses.replace(
            spec, range=lignax.AbsMax() if symmetric else lignax.MinMax()
        )
    return _QDropQuantizer(lignax.DynamicQuantizer(spec), key)


# --- Training examples --------------------------------------------------------------------


class _Examples(eqx.Module):
    """Inputs of a block and outputs of the float one, for examples of equal shapes.

    ``inputs`` describes the call for one example, except that arrays whose entry in
    ``axes`` is ``0`` hold all the examples along their first axis. If the model runs the
    block on a whole batch without ``jax.vmap``, each batch is one example.
    """

    inputs: BlockInputs
    targets: list[jax.Array]
    axes: tuple[int | None, ...] = eqx.field(static=True)
    whole_batches: bool = eqx.field(static=True)

    @property
    def count(self) -> int:
        return self.targets[0].shape[0]

    def micro_batch_size(self, config: ReconstructionConfig) -> int:
        return 1 if self.whole_batches else min(config.micro_batch_size, self.count)


def _inexact_leaves(output: Any) -> list[jax.Array]:
    return jax.tree.leaves(eqx.filter(output, eqx.is_inexact_array))


def _batch_examples(inputs: BlockInputs, output: Any) -> _Examples:
    """Return the examples of one batch."""
    whole = all(axis is None for axis in inputs.in_axes)
    arrays, config = eqx.partition(inputs, eqx.is_array)
    if whole:
        arrays = jax.tree.map(lambda x: x[None], arrays)
        targets = [leaf[None] for leaf in _inexact_leaves(output)]
    else:
        leaves = jax.tree.leaves(eqx.filter(output, eqx.is_array))
        [size] = {
            leaf.shape[0]
            for leaf, axis in zip(jax.tree.leaves(arrays), inputs.in_axes, strict=True)
            if axis is not None
        }
        targets = [
            jnp.broadcast_to(leaf, (size, *leaf.shape)) if axis is None else leaf
            for leaf, axis in zip(leaves, inputs.out_axes, strict=True)
            if eqx.is_inexact_array(leaf)
        ]
    return _Examples(
        inputs=dataclasses.replace(
            eqx.combine(arrays, config),
            in_axes=(None,) * len(inputs.in_axes),
            out_axes=(None,) * len(inputs.out_axes),
        ),
        targets=targets,
        axes=(0,) * len(inputs.in_axes) if whole else inputs.in_axes,
        whole_batches=whole,
    )


def _signature(examples: _Examples) -> Any:
    """Return a hashable value that is equal for batches that can be joined."""
    arrays, config = eqx.partition(examples, eqx.is_array)
    config_leaves, config_treedef = jax.tree.flatten(config)
    input_leaves = jax.tree.leaves(arrays.inputs)
    return (
        config_treedef,
        tuple(config_leaves),
        # Values that all examples of a batch share must be the same in the other ones.
        tuple(
            (
                leaf.shape,
                str(leaf.dtype),
                hashlib.sha256(_host_array(to_raw(leaf)).tobytes()).digest(),
            )
            if axis is None
            else (leaf.shape[1:], str(leaf.dtype))
            for leaf, axis in zip(input_leaves, examples.axes, strict=True)
        ),
        tuple((target.shape[1:], str(target.dtype)) for target in examples.targets),
    )


def _output_mask(
    block: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> jax.Array | None:
    """Use only the validity that a block declares, never a causal attention mask."""
    resolve = getattr(block, "_quant_output_mask", None)
    if resolve is not None:
        return resolve(*args, **kwargs)
    return kwargs.get("valid_mask")


def _matching_mask(
    block: Any, inputs: BlockInputs, teacher: BlockInputs, path: str, batch: int
) -> np.ndarray | None:
    valid = _output_mask(block, inputs.args, inputs.kwargs)
    expected = _output_mask(block, teacher.args, teacher.kwargs)
    if valid is None and expected is None:
        return None
    if valid is not None and expected is not None:
        mask = np.asarray(valid)
        if np.array_equal(mask, expected):
            return mask
    raise ValueError(
        f"Float and quantized output masks differ at {path!r} in batch {batch}."
    )


@dataclass
class _Support:
    """Counts for one group of interchangeable examples."""

    observed: int = 0
    total: int = 0

    def add(self, targets: list[jax.Array], mask: np.ndarray | None, path: str) -> None:
        if mask is None:
            count = sum(x.size for x in targets)
            self.total += count
            self.observed += count
            return
        if mask.dtype != np.bool_ or not mask.size:
            raise ValueError(f"{path!r} needs a nonempty boolean output validity mask.")
        valid = int(np.count_nonzero(mask))
        for target in targets:
            try:
                np.broadcast_to(mask, target.shape)
            except ValueError as exc:
                raise ValueError(
                    f"Output mask {mask.shape} at {path!r} does not fit {target.shape}."
                ) from exc
            self.total += target.size
            self.observed += valid * (target.size // mask.size)


def _join_group(group: list[_Examples]) -> _Examples:
    if len(group) == 1:
        return group[0]
    arrays, config = eqx.partition(group[0], eqx.is_array)
    treedef = jax.tree.structure(arrays)
    axes = group[0].axes + (0,) * len(group[0].targets)
    remaining = [jax.tree.leaves(eqx.filter(g, eqx.is_array)) for g in group]
    # Each part is freed once it was copied, so that the examples never exist twice.
    del arrays
    group.clear()
    joined = []
    for axis in axes:
        parts = [leaves.pop(0) for leaves in remaining]
        joined.append(parts[0] if axis is None else jnp.concatenate(parts))
        del parts
    return eqx.combine(treedef.unflatten(joined), config)


class _StoredGroup:
    """Borrow cached inputs and teacher outputs. Store only missing targets."""

    def __init__(self, examples: _Examples):
        arrays, self.config = eqx.partition(examples, eqx.is_array)
        leaves, self.treedef = jax.tree.flatten(arrays)
        self.structs = [jax.ShapeDtypeStruct.like(x) for x in leaves]
        self.axes = examples.axes + (0,) * len(examples.targets)
        self.ends: list[int] = []
        self.batches: list[list[np.ndarray]] = []

    @property
    def count(self) -> int:
        return self.ends[-1] if self.ends else 0

    def micro_batch_size(self, config: ReconstructionConfig) -> int:
        return (
            1 if self.config.whole_batches else min(config.micro_batch_size, self.count)
        )

    def append(
        self,
        batch: int,
        inputs: list[np.ndarray],
        carried: list[np.ndarray | None],
        examples: _Examples,
        cache: _HostCache,
    ) -> None:
        if examples.whole_batches:
            inputs = [x[None] for x in inputs]
        for i, (target, raw) in enumerate(zip(examples.targets, carried, strict=True)):
            if raw is None:
                cache.reserve(target.nbytes)
                cache.store((batch, i), _host_array(target))
                raw = cache.load((batch, i))
            inputs.append(np.broadcast_to(raw, target.shape))
        self.batches.append(inputs)
        self.ends.append(self.count + examples.count)

    def take(self, rows: np.ndarray) -> _Examples:
        """Gather on the host, retaining duplicates and the global shuffle order."""
        ends = np.asarray(self.ends)
        source = np.searchsorted(ends, rows, side="right")
        order = np.argsort(source)
        batches, starts = np.unique(source[order], return_index=True)
        parts = [
            (i, dst, rows[dst] - (ends[i - 1] if i else 0))
            for i, dst in zip(batches, np.split(order, starts[1:]), strict=True)
        ]
        leaves = []
        for j, (axis, struct) in enumerate(zip(self.axes, self.structs, strict=True)):
            raw = self.batches[0][j]
            if axis is not None:
                raw = np.empty((rows.size, *raw.shape[1:]), dtype=raw.dtype)
                for i, dst, src in parts:
                    raw[dst] = self.batches[i][j][src]
            leaves.append(_with_dtype_of(jax.device_put(raw, struct.sharding), struct))
        return eqx.combine(self.treedef.unflatten(leaves), self.config)


type _Group = _Examples | _StoredGroup
type _Groups = list[tuple[_Group, _Support]]


def _evaluation_chunks(group: _Group, limit: int, size: int) -> Iterator[_Examples]:
    if isinstance(group, _Examples):
        yield group
        return
    # Keep the microbatch reduction order, including for the final partial batch.
    stride = limit // size * size
    for start in range(0, group.count, stride):
        yield group.take(np.arange(start, min(start + stride, group.count)))


# --- Training step ----------------------------------------------------------------------

# Weights of a block by their path in it.
type _Weights = dict[str, jax.Array]


@jax.jit
def _soft_weights(
    variables: _Weights, brackets: Mapping[str, GridBrackets]
) -> _Weights:
    return {
        path: lignax.ptq.soft_round(variable, brackets[path])
        for path, variable in variables.items()
    }


def _with_soft_weights(
    block: Any, variables: _Weights, brackets: Mapping[str, GridBrackets]
) -> Any:
    """Return *block* with relaxed weights, in the dtypes of those they replace."""
    weights = _soft_weights(variables, brackets)
    return with_leaves(
        block,
        {
            path: weight.astype(node_at(block, path).dtype)
            for path, weight in weights.items()
        },
    )


def _example_errors(
    block: Any,
    examples: _Examples,
    indices: jax.Array,
    fisher: OutputFisher | None,
    sites: tuple[ActivationSite, ...],
    drop_keys: jax.Array | None,
) -> jax.Array:
    """Return one error per index. Training uses a key per example and site."""
    arrays, config = eqx.partition(examples.inputs, eqx.is_array)
    leaves, treedef = jax.tree.flatten(arrays)
    picked = [
        leaf if axis is None else leaf[indices]
        for leaf, axis in zip(leaves, examples.axes, strict=True)
    ]

    def _error(
        leaves: list[jax.Array], targets: list[jax.Array], keys: jax.Array | None
    ) -> jax.Array:
        quantizers = tuple(
            (site, _qdrop_quantizer(site, None if keys is None else keys[j]))
            for j, site in enumerate(sites)
        )
        inputs = eqx.combine(treedef.unflatten(leaves), config)
        output = replay_block(install_activation_quantizers(block, quantizers), inputs)
        valid = _output_mask(block, inputs.args, inputs.kwargs)
        return output_error(_inexact_leaves(output), targets, fisher, valid)

    return jax.vmap(_error, in_axes=(list(examples.axes), 0, 0))(
        picked, [target[indices] for target in examples.targets], drop_keys
    )


@eqx.filter_jit
def _total_error(
    block: Any,
    examples: _Examples,
    fisher: OutputFisher | None,
    sites: tuple[ActivationSite, ...],
    subtotal: jax.Array,
    *,
    size: int,
) -> jax.Array:
    """Return the sum of the errors of all *examples*, computed *size* at a time."""
    count = examples.count
    slices = jnp.arange(math.ceil(count / size) * size).reshape(-1, size)

    def _add(total: jax.Array, indices: jax.Array) -> tuple[jax.Array, None]:
        errors = _example_errors(
            block, examples, jnp.minimum(indices, count - 1), fisher, sites, None
        )
        return total + jnp.sum(jnp.where(indices < count, errors, 0.0)), None

    return jax.lax.scan(_add, subtotal, slices)[0]


@functools.partial(
    jax.jit, static_argnames=("count", "num_slices", "size", "num_sites")
)
def _draw(
    key: PRNGKeyArray, count: int, *, num_slices: int, size: int, num_sites: int
) -> tuple[jax.Array, jax.Array]:
    """Draw a scan's permutations and QDrop keys before splitting it for transfer."""
    order_key, drop_key = jax.random.split(key)
    num_orders = math.ceil(num_slices * size / count)
    orders = jax.vmap(lambda k: jax.random.permutation(k, count))(
        jax.random.split(order_key, num_orders)
    )
    slices = orders.reshape(-1)[: num_slices * size].reshape(num_slices, size)
    return slices, jax.random.split(drop_key, (num_slices, size, num_sites))


def _training_chunks(
    group: _Group, limit: int, slices: jax.Array, drops: jax.Array
) -> Iterator[tuple[_Examples, jax.Array, jax.Array]]:
    if isinstance(group, _Examples):
        yield group, slices, drops
        return
    count, size = slices.shape
    stride = limit // size
    order = np.asarray(slices)
    for start in range(0, count, stride):
        rows = order[start : start + stride]
        indices = jnp.arange(rows.size).reshape(rows.shape)
        yield group.take(rows.ravel()), indices, drops[start : start + stride]


class _TrainingSettings(NamedTuple):
    """Settings of all steps. As arrays, other values need no other compilation."""

    num_steps: jax.Array
    lr: jax.Array
    reg_weight: jax.Array


class _TrainingBatch(NamedTuple):
    """Fixed inputs of one scan. Only the rounding variables and Adam state are donated."""

    block: Any
    brackets: Mapping[str, GridBrackets]
    examples: _Examples
    fisher: OutputFisher | None
    sites: tuple[ActivationSite, ...]
    settings: _TrainingSettings
    first_step: jax.Array
    slices: jax.Array
    drop_keys: jax.Array
    error_scale: jax.Array | None = None

    @eqx.filter_jit(donate="all-except-first")
    def run(self, variables: _Weights, state: AdamState) -> tuple[_Weights, AdamState]:
        """Run one optimizer step per row of the sampled slices."""
        settings = self.settings

        def _step(
            carry: tuple[_Weights, AdamState], xs: tuple[jax.Array, ...]
        ) -> tuple[tuple[_Weights, AdamState], None]:
            variables, state = carry
            step, indices, keys = xs
            weight, beta = regularizer_schedule(
                step, settings.num_steps, settings.reg_weight
            )

            def _loss(variables: _Weights) -> jax.Array:
                errors = _example_errors(
                    _with_soft_weights(self.block, variables, self.brackets),
                    self.examples,
                    indices,
                    self.fisher,
                    self.sites,
                    keys,
                )
                error = jnp.mean(errors)
                if self.error_scale is not None:
                    error *= self.error_scale
                return error + weight * rounding_regularizer(variables, beta)

            return adam_step(
                variables, jax.grad(_loss)(variables), state, step=step, lr=settings.lr
            ), None

        steps = self.first_step + jnp.arange(self.slices.shape[0], dtype=jnp.float32)
        draws = steps, self.slices, self.drop_keys
        return jax.lax.scan(_step, (variables, state), draws)[0]


# --- Start and end of the rounding of a weight -----------------------------------------


@jax.jit
def _start_rounding(
    weight: jax.Array, initial: lignax.QArray, start: jax.Array
) -> tuple[jax.Array, GridBrackets]:
    """Return the grid neighbors of *weight*, and the variable that interpolates to *start*.

    The grid is that of *initial*. Values of *start* outside of the neighbors are clipped.
    """
    brackets = lignax.ptq.grid_brackets(
        weight,
        initial.encoding,
        scale=initial.scale,
        zero_point=initial.zero_point,
        global_scale=initial.global_scale,
    )
    variable = lignax.ptq.soft_round_init(start, brackets, eps=_START_MARGIN)
    return variable, brackets


@jax.jit
def _finish_rounding(
    variables: _Weights,
    brackets: Mapping[str, GridBrackets],
    initial: Mapping[str, lignax.QArray],
) -> dict[str, lignax.QArray]:
    """Round to the closer neighbors.

    On CUDA, a program that also reduces over the rounding can return wrong 2-bit codes.
    """
    rounded: dict[str, lignax.QArray] = {}
    for name, variable in variables.items():
        grid, q = brackets[name], initial[name]
        # The rectified sigmoid can round a tiny negative logit to exactly 0.5.
        codes = q.encoding.format.encode(jnp.where(variable >= 0, grid.q_hi, grid.q_lo))
        rounded[name] = dataclasses.replace(q, values=codes)
    return rounded


@jax.jit
def _rounding_health(
    variables: _Weights, brackets: Mapping[str, GridBrackets]
) -> tuple[jax.Array, jax.Array]:
    """Count undecided weights and detect divergence even if the output masks it."""
    all_finite = jnp.array(True)
    undecided = jnp.zeros((), jnp.float32)
    for name, variable in variables.items():
        h, grid = rectified_sigmoid(variable), brackets[name]
        is_undecided = jnp.minimum(h, 1 - h) >= _BINARY_TOLERANCE
        # Weights outside of the grid have only one neighbor.
        is_undecided &= grid.x_lo != grid.x_hi
        finite = jnp.isfinite(variable)
        all_finite &= jnp.all(finite)
        is_undecided |= ~finite
        # Approximate beyond 2**24, unlike an integer sum that could overflow.
        undecided += jnp.sum(is_undecided, dtype=jnp.float32)
    return undecided, all_finite


# --- Fisher information of block outputs --------------------------------------------------


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def _tap(
    sketch: FisherSketch,
    channels_first: bool,
    y: jax.Array,
    anchor: jax.Array,
    valid: jax.Array | None,
) -> jax.Array:
    """Return *y*, and add its gradient to *sketch* in the backward pass.

    The gradient with respect to *anchor* is 0. Asking for it runs the backward pass down
    to *y*, without gradients of any parameter.
    """
    return y


def _tap_forward(
    sketch: FisherSketch,
    channels_first: bool,
    y: jax.Array,
    anchor: jax.Array,
    valid: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None]:
    return y, valid


def _tap_backward(
    sketch: FisherSketch,
    channels_first: bool,
    valid: jax.Array | None,
    gradient: jax.Array,
) -> tuple[jax.Array, jax.Array, None]:
    # Preserve the caller's task derivative for earlier blocks.
    observed = gradient if valid is None else jnp.where(valid, gradient, 0)
    emit(
        channels_last(observed.astype(jnp.float32), channels_first=channels_first),
        reducer=KeepExamples(),
        tag="output_gradient",
        sink=sketch.update,
        # Frequent Directions shrinks rows in arrival order.
        ordered=True,
    )
    return gradient, jnp.zeros(()), None


_tap.defvjp(_tap_forward, _tap_backward)


class _TappedBlock(ModuleProxy):
    """Add the gradient of the first output of a block to *sketch*."""

    anchor: jax.Array
    sketch: FisherSketch = eqx.field(static=True)
    channels_first: bool = eqx.field(static=True)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        output = eqx.filter_checkpoint(self._proxied)(*args, **kwargs)
        leaves, treedef = jax.tree.flatten(output)
        first = next(i for i, leaf in enumerate(leaves) if eqx.is_inexact_array(leaf))
        leaves[first] = _tap(
            self.sketch,
            self.channels_first,
            leaves[first],
            self.anchor,
            _output_mask(self._proxied, args, kwargs),
        )
        return treedef.unflatten(leaves)


def _vector_layout(call: BlockCall, block: Any) -> tuple[int, bool]:
    """Return the number of channels of the first output of *block* for one example, and
    whether they come first.

    They do in images and not in windows of tokens, which have as many axes, so the
    widths of the layers in the block decide. Outputs for whole batches have their
    channels last.
    """
    shape = next(
        leaf.shape
        for leaf in jax.tree.leaves(call.outputs)
        if is_array(leaf) and jnp.issubdtype(leaf.dtype, jnp.inexact)
    )
    channels_first = False
    if len(shape) >= 3 and any(axis is not None for axis in call.in_axes):
        layers = jax.tree.leaves(
            block, is_leaf=lambda m: isinstance(m, PROJECTION_TYPES)
        )
        image_widths = {
            layer.out_channels
            for layer in layers
            if isinstance(layer, CONV_TYPES)
            and layer.num_spatial_dims == len(shape) - 1
        }
        token_widths = {
            layer.out_features for layer in layers if isinstance(layer, eqx.nn.Linear)
        }
        # Attention blocks may also take an image and flatten it on their own.
        channels_first = shape[0] in image_widths or (
            shape[0] in token_widths and shape[-1] not in token_widths
        )
    return shape[0 if channels_first else -1], channels_first


def _output_fishers(
    model: Any,
    loss_fn: Callable[..., jax.Array],
    batches: Batches,
    calls: Sequence[BlockCall],
    rank: int,
) -> dict[str, OutputFisher]:
    """Summarize the gradients of *loss_fn* at the output of each block, by block path.

    Each example has a loss of its own: the gradients of the mean loss of a batch would
    give the examples of small batches more weight.
    """
    layouts = {
        call.path: _vector_layout(call, node_at(model, call.path)) for call in calls
    }
    sketches = {path: FisherSketch(dim, rank) for path, (dim, _) in layouts.items()}

    def _loss(anchor: jax.Array, model: Any, *args: Any) -> jax.Array:
        def _blocks(tree: Any) -> list[Any]:
            return [node_at(tree, path) for path in layouts]

        tapped = [
            _TappedBlock(block, anchor, sketches[path], channels_first)
            for block, (path, (_, channels_first)) in zip(
                _blocks(model), layouts.items(), strict=True
            )
        ]
        return loss_fn(eqx.tree_at(_blocks, model, tapped), *args)

    @eqx.filter_jit
    def _backward(model: Any, per_example: Any, shared: Any) -> jax.Array:
        def _run_example(_: None, example: Any) -> tuple[None, jax.Array]:
            args = eqx.combine(example, shared)
            return None, eqx.filter_grad(_loss)(jnp.zeros(()), model, *args)

        return jax.lax.scan(_run_example, None, per_example)[1]

    def _run(model: Any, *batch: Any) -> jax.Array:
        per_example, shared, _ = split_examples(batch)
        return _backward(model, per_example, shared)

    run_batches(_run, model, batches)

    fishers = {}
    for path, (_, channels_first) in layouts.items():
        try:
            fishers[path] = sketches[path].fisher(channels_first=channels_first)
        except ValueError as exc:
            raise ValueError(f"{exc} at the output of {path!r}.") from None
    return fishers


# --- Reconstruction -------------------------------------------------------------------------


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


@dataclass
class _Reconstruction:
    """State of one :func:`learn_rounding`."""

    original: Any
    model: Any
    fn: Callable[..., Any]
    batches: Batches
    specs: Mapping[str, lignax.QSpec]
    warm_start: Mapping[str, lignax.QArray]
    sites: Sequence[ActivationSite]
    fishers: Mapping[str, OutputFisher]
    config: ReconstructionConfig
    key: PRNGKeyArray
    device: Placement | None
    compute_dtype: DTypeLike | None
    entries: list[BlockReconstructionEntry] = dataclasses.field(default_factory=list)
    trunk_changes: dict[str, lignax.QArray] = dataclasses.field(default_factory=dict)

    def initial_weight(self, path: str, weight: jax.Array) -> lignax.QArray:
        """Quantize *weight* as in the warm start, or to nearest without one."""
        spec = self.specs[path]
        dtype = lignax.spec.normalize_float_dtype_name(
            self.compute_dtype or weight.dtype
        )
        given = self.warm_start.get(path)
        if given is None:
            return round_to_nearest(weight, spec, compute_dtype=dtype)
        if given.encoding != spec.encoding or given.logical_shape != weight.shape:
            raise ValueError(
                f"warm_start holds {path!r} as {given}, which does not fit its shape "
                f"{weight.shape} and the encoding in plan, {spec.encoding}."
            )
        # Copied, so that no buffer is shared with the model of the caller.
        given = jax.tree.map(jnp.copy, place_like(given.unpack(), weight))
        return dataclasses.replace(given, compute_dtype=dtype)

    def round_outside_blocks(self, paths: Iterable[str]) -> None:
        """Give the weights at *paths* their initial quantized values."""
        weights = {}
        for path in paths:
            weight = node_at(self.model, path)
            weights[path] = self.initial_weight(path, weight)
            require_finite_rounding(path, weight, weights[path])
        self.model = with_placed_leaves(self.model, weights)

    def reconstruct_trunk(self, trunk: Trunk) -> None:
        paths = [
            [path for path in self.specs if is_inside(path, (block_path,))]
            for block_path in trunk.block_paths
        ]
        last = max(k for k, block_paths in enumerate(paths) if block_paths)

        with open_block_streams(
            (self.model, self.original),
            self.fn,
            self.batches,
            trunk,
            device=self.device,
            max_host_cache_bytes=self.config.max_host_cache_bytes,
            memmap_dir=self.config.memmap_dir,
        ) as (stream, reference):
            for k in range(last + 1):
                block = stream.load(k)
                # JAX compiles again if arrays that were free to move become bound to a
                # device, as the cached inputs already are.
                block = place_tree(block, self.device or single_device(block))
                if paths[k]:
                    available = (
                        self.config.max_host_cache_bytes
                        - stream.reserved_bytes
                        - reference.reserved_bytes
                    )
                    with _open_memmap_dir(self.config.memmap_dir) as directory:
                        block = self._reconstruct_block(
                            block,
                            trunk.block_paths[k],
                            paths[k],
                            k,
                            stream,
                            reference,
                            _HostCache(directory, available),
                        )
                else:
                    reference.advance_batches(k, block)
                if k < last:
                    stream.advance_batches(k, block)
        # Once for the trunk, because each replacement rebuilds the whole model.
        self.model = with_leaves(self.model, self.trunk_changes)
        self.trunk_changes = {}

    def _examples(
        self,
        block: Any,
        path: str,
        k: int,
        stream: BlockStream,
        reference: BlockStream,
        cache: _HostCache,
    ) -> tuple[_Groups, bool]:
        """Pair the inputs from quantized blocks with the outputs of the float model."""
        pending: dict[Any, list[tuple[int, _Examples]]] = defaultdict(list)
        stored: dict[Any, _StoredGroup] = {}
        support: dict[Any, _Support] = defaultdict(_Support)
        count = 0
        masked = None

        def _store(signature: Any, i: int, examples: _Examples) -> None:
            if signature not in stored:
                stored[signature] = _StoredGroup(examples)
            stored[signature].append(
                i,
                stream.input_arrays(k, i),
                reference.cached_targets(k, i),
                examples,
                cache,
            )

        def _spill_pending() -> None:
            for signature, items in pending.items():
                for j, batch in items:
                    _store(signature, j, batch)
            pending.clear()

        for i in range(stream.num_batches):
            teacher = reference.inputs(k, i)
            inputs = stream.inputs(k, i)
            mask = _matching_mask(block, inputs, teacher, path, i)
            if masked is None:
                masked = mask is not None
            elif (mask is not None) != masked:
                raise ValueError(f"Inconsistent output mask at {path!r} in batch {i}.")

            output = replay_jitted(block, teacher)
            reference.advance(k, i, output)
            examples = _batch_examples(inputs, output)
            signature = _signature(examples)
            targets = examples.targets
            support[signature].add(
                targets[:1] if path in self.fishers else targets, mask, path
            )
            count += examples.count
            if count <= self.config.replay_chunk_size:
                pending[signature].append((i, examples))
                continue
            if pending:
                _spill_pending()
            _store(signature, i, examples)
        groups: _Groups = []
        for key, stats in support.items():
            group = (
                stored[key]
                if stored
                else _join_group([batch for _, batch in pending.pop(key)])
            )
            groups.append((group, stats))
        return groups, bool(masked)

    def _reconstruct_block(
        self,
        block: Any,
        block_path: str,
        paths: Sequence[str],
        k: int,
        stream: BlockStream,
        reference: BlockStream,
        cache: _HostCache,
    ) -> Any:
        """Learn the rounding of the weights at *paths*, and return the quantized block."""
        started = time.perf_counter()
        fisher = self.fishers.get(block_path)
        groups, masked = self._examples(block, block_path, k, stream, reference, cache)
        num_values = sum(stats.observed for _, stats in groups)
        excluded = sum(stats.total for _, stats in groups) - num_values
        if not num_values:
            raise ValueError(f"No valid output elements at {block_path!r}.")
        groups = [(group, stats) for group, stats in groups if stats.observed]

        names = {path: relative_path(path, block_path) for path in paths}
        initial: dict[str, lignax.QArray] = {}
        variables: _Weights = {}
        brackets: dict[str, GridBrackets] = {}
        for path, name in names.items():
            weight = node_at(block, name)
            initial[name] = q = self.initial_weight(path, weight)
            start = dequantize(q) if path in self.warm_start else weight
            variables[name], brackets[name] = _start_rounding(weight, q, start)
        block_to_train = with_leaves(block, dequantize(initial))
        sites = tuple(sites_in_block(self.sites, block_path).values())

        def _mean_error(candidate: Any) -> jax.Array:
            error = jnp.zeros(())
            for group, stats in groups:
                size = group.micro_batch_size(self.config)
                total = jnp.zeros(())
                for examples in _evaluation_chunks(
                    group, self.config.replay_chunk_size, size
                ):
                    total = _total_error(
                        candidate, examples, fisher, sites, total, size=size
                    )
                    if isinstance(group, _StoredGroup):
                        total.block_until_ready()
                    del examples
                error += total / group.count * (stats.total / num_values)
            return error

        initial_loss = float(_mean_error(block_to_train))
        if not math.isfinite(initial_loss):
            raise ValueError(
                f"The outputs of {block_path!r} are not finite, before or after its "
                "weights are quantized."
            )
        variables = self._train(
            block_to_train, variables, brackets, groups, fisher, sites
        )
        rounded = _finish_rounding(variables, brackets, initial)
        undecided, finite = jax.device_get(_rounding_health(variables, brackets))
        soft_loss, hard_loss = (
            float(_mean_error(candidate))
            for candidate in (
                _with_soft_weights(block_to_train, variables, brackets),
                with_leaves(block_to_train, dequantize(rounded)),
            )
        )
        improved = finite and math.isfinite(soft_loss) and hard_loss < initial_loss
        num_weights = sum(variable.size for variable in variables.values())
        entry = BlockReconstructionEntry(
            block_path=block_path,
            loss_kind=self.config.loss,
            iters=self.config.num_steps,
            initial_loss=initial_loss,
            final_soft_loss=_finite_or_none(soft_loss),
            final_hard_loss=_finite_or_none(hard_loss),
            hard_rounding_gap=_finite_or_none(hard_loss - soft_loss),
            fraction_near_binary=1 - float(undecided) / num_weights,
            wall_time_s=time.perf_counter() - started,
            status="reconstructed" if improved else "rolled_back",
            valid_mask_active=masked,
            observed_elements=num_values,
            excluded_elements=excluded,
        )
        self.entries.append(entry)
        logger.info(_describe(entry))

        chosen = rounded if improved else initial
        for path, name in names.items():
            original = node_at(self.model, path)
            self.trunk_changes[path] = place_like(chosen[name], original)
        return with_leaves(block, chosen)

    def _train(
        self,
        block: Any,
        variables: _Weights,
        brackets: Mapping[str, GridBrackets],
        groups: _Groups,
        fisher: OutputFisher | None,
        sites: tuple[ActivationSite, ...],
    ) -> _Weights:
        """Run all optimizer steps, waiting only when reusing device replay memory."""
        config = self.config
        settings = _TrainingSettings(
            *(
                jnp.asarray(value, jnp.float32)
                for value in (config.num_steps, config.lr, config.reg_weight)
            )
        )
        state = adam_init(variables)
        key = jax.random.fold_in(self.key, len(self.entries))
        visits = [0] * len(groups)
        for first_step in range(0, config.num_steps, config.scan_chunk):
            # Each chunk uses one group, in proportion to their weights in the loss.
            turn = min(
                range(len(groups)),
                key=lambda g: (visits[g] + 0.5) / groups[g][1].observed,
            )
            visits[turn] += 1
            group, stats = groups[turn]
            slices, drops = _draw(
                jax.random.fold_in(key, first_step),
                group.count,
                num_slices=min(config.scan_chunk, config.num_steps - first_step),
                size=group.micro_batch_size(config),
                num_sites=len(sites),
            )
            step = first_step
            for examples, indices, keys in _training_chunks(
                group, config.replay_chunk_size, slices, drops
            ):
                batch = _TrainingBatch(
                    block,
                    brackets,
                    examples,
                    fisher,
                    sites,
                    settings,
                    first_step=jnp.asarray(step, jnp.float32),
                    slices=indices,
                    drop_keys=keys,
                    error_scale=jnp.asarray(stats.total / stats.observed, jnp.float32)
                    if stats.total != stats.observed
                    else None,
                )
                variables, state = batch.run(variables, state)
                step += indices.shape[0]
                if isinstance(group, _StoredGroup):
                    jax.block_until_ready((variables, state))
                del batch, examples
        return variables


def _quantized_weights(model: Any) -> dict[str, lignax.QArray]:
    """Return the quantized weights of *model* by logical path."""
    return {
        logical_path(model, key_path): leaf
        for key_path, leaf in jtu.tree_leaves_with_path(model, is_leaf=is_qarray)
        if is_qarray(leaf)
    }


def check_reconstruction_arguments(
    model: Any,
    batches: Any,
    config: ReconstructionConfig,
    *,
    activation_plan: ActivationPlan | lignax.QSpec | None,
    loss_fn: Callable[..., jax.Array] | None,
    key: PRNGKeyArray | None,
) -> None:
    """Reject arguments of :func:`reconstruct_blocks` that *config* lacks or would ignore."""
    for name, needed_by, needed, given in (
        ("loss_fn", "loss='fim'", config.loss == "fim", loss_fn is not None),
        (
            "activation_plan",
            "activation_aware=True",
            config.activation_aware,
            activation_plan is not None,
        ),
    ):
        if needed and not given:
            raise ValueError(f"{needed_by} needs {name}.")
        if given and not needed:
            raise ValueError(f"{name} would be ignored without {needed_by}.")
    if config.activation_aware and key is None:
        raise ValueError("activation_aware=True draws random numbers, so it needs key.")
    if key is not None and not eqx.is_array(key):
        raise TypeError(f"key must be a JAX PRNG key, got {type(key).__name__}.")
    if has_quantized_weights(model):
        raise ValueError(
            "reconstruct_blocks needs the float model, whose outputs are the targets. "
            "Pass a model with quantized weights as warm_start."
        )
    require_replayable(batches)
    if jax.process_count() > 1:
        raise ValueError(
            "reconstruct_blocks runs in a single JAX process: several ones would learn "
            "different roundings."
        )


def outside_blocks(paths: Collection[str], trunks: Iterable[Trunk]) -> tuple[str, ...]:
    """Return the weights at *paths* that no block of *trunks* holds."""
    block_paths = [path for trunk in trunks for path in trunk.block_paths]
    return tuple(path for path in paths if not is_inside(path, block_paths))


def check_reconstructable(
    topology: TracedTopology, config: ReconstructionConfig
) -> None:
    """Reject a model without planned weights in blocks that can run one by one.

    Without a trace, only stateful layers are known to prevent it.
    """
    if topology.state_index_paths:
        raise ValueError(
            "Blocks cannot be reconstructed one by one in a model with stateful layers: "
            f"{', '.join(topology.state_index_paths)}. Quantize its weights without "
            "reconstruction."
        )
    if topology.traced and not topology.trunks and not config.allow_empty:
        raise ValueError(
            "No planned weight is in a stack of blocks that run one after the other. "
            "Quantize the weights without reconstruction, or set allow_empty=True in "
            "ReconstructionConfig."
        )


def plan_reconstruction(
    topology: TracedTopology,
    paths: Collection[str],
    config: ReconstructionConfig,
    activation_plan: ActivationPlan | None,
) -> tuple[list[BlockCall], tuple[str, ...], tuple[ActivationSite, ...]]:
    """Return what :func:`reconstruct_blocks` works on, if it can quantize as asked.

    This is the blocks that hold weights at *paths*, the weights outside of all blocks, and
    the sites of *activation_plan* in these blocks. *topology* must be traced with *paths*.
    """
    check_reconstructable(topology, config)
    outside = outside_blocks(paths, topology.trunks)
    if outside and config.non_sequential == "error":
        raise ValueError(
            "These planned weights are outside of the blocks that run one after the "
            f"other: {', '.join(outside)}."
        )
    calls = [
        call
        for trunk in topology.trunks
        for call in trunk.calls
        if any(is_inside(path, (call.path,)) for path in paths)
    ]
    sites: tuple[ActivationSite, ...] = ()
    if activation_plan is not None:
        block_paths = [call.path for call in calls]
        sites = tuple(
            site for site in activation_plan.sites if is_inside(site.path, block_paths)
        )
        if calls and not sites:
            raise ValueError("activation_plan has no site in the reconstructed blocks.")
    return calls, outside, sites


def reconstruct_blocks[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    fn: Callable[..., Any],
    batches: Iterable[Any] | Callable[[], Iterable[Any]],
    *,
    config: ReconstructionConfig | None = None,
    warm_start: M | None = None,
    activation_plan: ActivationPlan | lignax.QSpec | None = None,
    loss_fn: Callable[..., jax.Array] | None = None,
    key: PRNGKeyArray | None = None,
    device: Placement | None = None,
    compute_dtype: DTypeLike | None = None,
) -> tuple[M, ReconstructionReport]:
    """Quantize the weights in *plan*, with a rounding that preserves block outputs.

    Runs each block of a sequential stack on the outputs of the quantized blocks before it,
    and learns whether to round each weight up or down so that its outputs stay close to
    those of the float model (AdaRound, BRECQ). Only the rounding is learned: scales, biases
    and all other parameters keep their values. A block that does not improve keeps its
    initial rounding. Each element of *batches* that is a plain ``tuple`` is unpacked as
    ``fn(model, *batch)``, and any other batch is one argument. *batches* is read several
    times.

    *model* is the float model. The scales and the initial rounding come from *warm_start*,
    the same model after another weight quantization, for each weight that is quantized
    there, and from rounding to nearest otherwise. ``config.non_sequential`` tells what to
    do with planned weights outside of sequential stacks: leave them in float (``"skip"``),
    give them their initial quantized values (``"rtn"``), or raise an error.

    ``config.loss="fim"`` (experimental) weights output errors by the Fisher information of
    ``loss_fn(model, *batch)``, a scalar, for which its gradients at all block outputs are
    computed through the whole model. It is called on batches of one example, cut from the
    first axis of every array in a batch; scalars are shared. ``config.activation_aware``
    learns the rounding with activations quantized as in *activation_plan*, independently
    for each element with probability 0.5 during training (QDrop). The returned model does not contain these
    activation quantizers, and activation quantizers in *model* are ignored but kept.

    A block's boolean ``valid_mask`` keyword excludes padding in the error and the
    Fisher sketch. Give it a singleton channel axis, for example ``(tokens, 1)``
    for a token block. The mask must broadcast to each scored output and agree
    between the reference and the quantized prefix. Without a validity mask
    all positions contribute. Mask the task in *loss_fn* separately.

    Blocks run on *device*, which must hold one source batch plus up to
    ``config.replay_chunk_size`` joined examples. Without a mapped axis a batch is
    one example. Larger sets replay from the host or ``config.memmap_dir``.
    The returned weights are where the old ones were, with *compute_dtype* or else the dtype
    of the old ones. *key* orders the examples, and is required by ``activation_aware``.

    Raises:
        ValueError: If no planned weight is in a sequential stack (unless
            ``config.allow_empty`` is set), the model holds stateful layers or active
            dropout, validity masks disagree, a block has no valid outputs, a valid
            output is nonfinite, or arguments contradict *config*.
        BlockStreamUnavailable: If the cached inputs and replay targets exceed
            ``config.max_host_cache_bytes``, or the blocks cannot run one by one on some batch.
    """
    require_no_compute_layers(model, "reconstruct_blocks")
    if warm_start is not None:
        require_no_compute_layers(warm_start, "reconstruct_blocks")
    config = config or ReconstructionConfig()
    check_reconstruction_arguments(
        model,
        batches,
        config,
        activation_plan=activation_plan,
        loss_fn=loss_fn,
        key=key,
    )
    float_model, _ = detach_act_quant(model)
    specs = planned_specs(model, float_model, plan)
    check_reconstructable(static_topology(float_model, weight_paths=specs), config)
    if isinstance(activation_plan, lignax.QSpec):
        activation_plan = build_activation_plan(float_model, activation_plan)
    quantized_model, report = learn_rounding(
        model,
        specs,
        fn,
        batches,
        config,
        warm_start=warm_start,
        activation_plan=activation_plan,
        loss_fn=loss_fn,
        key=key,
        device=device,
        compute_dtype=compute_dtype,
    )
    audit_health(quantized_model)
    return quantized_model, report


def learn_rounding[M: eqx.Module](
    model: M,
    specs: Mapping[str, lignax.QSpec],
    fn: Callable[..., Any],
    batches: Batches,
    config: ReconstructionConfig,
    *,
    topology: TracedTopology | None = None,
    warm_start: M | None,
    activation_plan: ActivationPlan | None,
    loss_fn: Callable[..., jax.Array] | None,
    key: PRNGKeyArray | None,
    device: Placement | None,
    compute_dtype: DTypeLike | None,
) -> tuple[M, ReconstructionReport]:
    """Quantize the weights of *specs*, with arguments that :func:`reconstruct_blocks` accepts.

    *topology* saves a trace. It is that of *model*, or of one with other parameter values,
    for the weights of *specs*, and *batches* then come from :func:`trace_first_batch` too.
    The caller audits the returned model.
    """
    float_model, stashed = detach_act_quant(model)
    warm_weights = {} if warm_start is None else _quantized_weights(warm_start)
    if warm_start is not None and not warm_weights.keys() & specs.keys():
        raise ValueError("warm_start holds no quantized value of a planned weight.")

    if topology is None:
        topology, batches = trace_first_batch(
            float_model, fn, batches, weight_paths=specs, require_deterministic=True
        )
    calls, outside, sites = plan_reconstruction(
        topology, specs, config, activation_plan
    )
    fishers: dict[str, OutputFisher] = {}
    if loss_fn is not None:
        fishers = _output_fishers(float_model, loss_fn, batches, calls, config.fim_rank)

    run = _Reconstruction(
        original=float_model,
        model=float_model,
        fn=fn,
        batches=batches,
        specs=specs,
        warm_start=warm_weights,
        sites=sites,
        fishers=fishers,
        config=config,
        key=jax.random.key(0) if key is None else key,
        device=device,
        compute_dtype=compute_dtype,
    )
    if config.non_sequential == "rtn":
        run.round_outside_blocks(outside)
    try:
        for trunk in topology.trunks:
            run.reconstruct_trunk(trunk)
    except HostCacheExceeded as exc:
        exc.add_note(
            "The float and the quantized model each get up to half of max_host_cache_bytes in "
            "ReconstructionConfig. Replay targets use the remainder. Raise it, or set memmap_dir."
        )
        raise

    report = ReconstructionReport(
        blocks=tuple(run.entries),
        non_sequential_mode=config.non_sequential,
        non_sequential_paths=outside,
    )
    return reattach_act_quant(run.model, stashed), report


__all__ = [
    "BlockReconstructionEntry",
    "ReconstructionReport",
    "check_reconstructable",
    "check_reconstruction_arguments",
    "learn_rounding",
    "outside_blocks",
    "plan_reconstruction",
    "reconstruct_blocks",
]
