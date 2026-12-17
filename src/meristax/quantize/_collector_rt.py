"""Streaming of activation statistics out of transformed forward passes.

Probes hand raw tensors to :func:`emit`. ``jax.vmap`` only folds its axis into the
batch axis, so the :class:`Reducer` sees every example of a forward pass at once and
runs on the device. A debug callback reports summaries to the host. An ordered I/O
callback preserves row order for streaming sketches. Under :func:`harvest`, summaries
leave the forward pass as ordinary outputs.
"""

from __future__ import annotations

import functools
import math
import pickle
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import equinox as eqx
import jax
import jax.extend.core as jex_core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.experimental import io_callback
from jax.interpreters import batching, mlir
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import PRNGKeyArray
from loguru import logger

from meristax.core._prng import split_for_mode
from meristax.core._quantize import require_unpacked_qarray
from meristax.core.implicit import DEQBlock, DEQCell
from meristax.core.layers.dropout import DropPath, DropPathAdd
from meristax.core.paths import get_at_path, tensor_name
from meristax.core.tags import key_path_to_path

from ._resolve import call_resolved

# Above this share of all-zero vectors, unmasked inputs probably contain padding.
MAX_ZERO_ROW_FRACTION = 0.25

# A function starts over on each call. Other iterables may serve only once.
type Batches = Iterable[Any] | Callable[[], Iterable[Any]]

# --- Exact 64-bit counters without x64 --------------------------------------

# A uint32 sum over this many flags cannot overflow.
_MAX_FLAGS_PER_SUM = 1 << 31


def add_u64(a: Any, b: Any) -> Any:
    """Add ``uint32[..., 2]`` counters holding ``(low, high)`` words, on host or device."""
    xp = jnp if isinstance(a, jax.Array) or isinstance(b, jax.Array) else np
    low = a[..., 0] + b[..., 0]
    carry = low < a[..., 0]
    return xp.stack([low, a[..., 1] + b[..., 1] + carry], axis=-1)


def to_u64(low: jax.Array) -> jax.Array:
    """Widen ``uint32`` counts to ``(low, high)`` counters."""
    low = low.astype(jnp.uint32)
    return jnp.stack([low, jnp.zeros_like(low)], axis=-1)


def count_true(
    flags: jax.Array, axis: tuple[int, ...] | None = None, *, keepdims: bool = False
) -> jax.Array:
    """Count flags in split words even when one example exceeds a uint32 sum."""
    axes = tuple(range(flags.ndim)) if axis is None else axis
    if math.prod(flags.shape[i] for i in axes) <= _MAX_FLAGS_PER_SUM:
        return to_u64(jnp.sum(flags, axis=axes, keepdims=keepdims, dtype=jnp.uint32))

    # Bisect a reduced axis so both partial sums have the final shape.
    dim = max(axes, key=lambda i: flags.shape[i])
    left, right = jnp.split(flags, (flags.shape[dim] // 2,), axis=dim)
    return add_u64(
        count_true(left, axes, keepdims=keepdims),
        count_true(right, axes, keepdims=keepdims),
    )


def u64_to_int(counter: Any) -> np.ndarray:
    """Return ``(low, high)`` counters as host ``int64`` values."""
    words = np.asarray(counter, dtype=np.int64)
    return (words[..., 1] << 32) | words[..., 0]


# --- Emission ---------------------------------------------------------------


class Reducer(Protocol):
    """Associative on-device summary of probed tensors.

    Implementations are frozen dataclasses, because the reducer is a static
    parameter of the traced program.
    """

    def observe(self, *arrays: Any, **kwargs: Any) -> Any:
        """Summarize arrays of shape ``(examples, *event_shape)`` as a PyTree."""
        ...

    def merge(self, a: Any, b: Any) -> Any:
        """Combine two summaries whose leaves are both JAX or both NumPy arrays."""
        ...


# The effect type has no public constructor; a traced callback carries it.
DEBUG_EFFECTS = jax.make_jaxpr(
    lambda: jax.debug.callback(lambda: None, ordered=False)
)().effects
_ORDERED_EFFECTS = jax.make_jaxpr(
    lambda: io_callback(lambda: None, None, ordered=True)
)().effects

_emit_p = jex_core.Primitive("meristax_emit")
_emit_p.multiple_results = True


def emit(
    *arrays: jax.Array,
    reducer: Reducer,
    tag: str,
    sink: Callable[[Any], None] | None = None,
    ordered: bool = False,
) -> None:
    """Report the event tensors *arrays* of one example to *reducer*.

    The summary of the whole batch goes to the host function *sink*. Without a
    sink it is only available to :func:`harvest`, under *tag*. For a
    noncommutative sink, use ordered I/O after folding the mapped axes.
    """
    _emit_p.bind(
        *(array[None] for array in arrays),
        reducer=reducer,
        tag=tag,
        sink=sink,
        ordered=ordered and sink is not None,
    )


@functools.partial(jax.jit, static_argnames="reducer")
def _observe(*arrays: jax.Array, reducer: Reducer) -> Any:
    # Compiled as a whole, so forward passes outside jit do not pay for each step.
    return reducer.observe(*arrays)


def _emit_impl(
    *arrays: jax.Array,
    reducer: Reducer,
    tag: str,
    sink: Callable[[Any], None] | None,
    ordered: bool,
) -> tuple[()]:
    del tag
    if sink is not None:
        summary = _observe(*arrays, reducer=reducer)
        if ordered:
            io_callback(sink, None, summary, ordered=True)
        else:
            jax.debug.callback(sink, summary, ordered=False)
    return ()


def _emit_abstract_eval(*arrays: Any, **params: Any) -> tuple[list[Any], Any]:
    del arrays
    return [], _ORDERED_EFFECTS if params["ordered"] else DEBUG_EFFECTS


def _emit_batcher(
    arrays: Sequence[jax.Array], dims: Sequence[int | None], **params: Any
) -> tuple[tuple[()], tuple[()]]:
    size = next(
        array.shape[dim]
        for array, dim in zip(arrays, dims, strict=True)
        if dim is not None
    )

    def _fold(array: jax.Array, dim: int | None) -> jax.Array:
        if dim is None:
            array = jnp.broadcast_to(array, (size, *array.shape))
        else:
            array = jnp.moveaxis(array, dim, 0)
        return array.reshape(size * array.shape[1], *array.shape[2:])

    _emit_p.bind(*map(_fold, arrays, dims), **params)
    return (), ()


_emit_p.def_impl(_emit_impl)
_emit_p.def_effectful_abstract_eval(_emit_abstract_eval)
mlir.register_lowering(_emit_p, mlir.lower_fun(_emit_impl, multiple_results=True))
batching.primitive_batchers[_emit_p] = _emit_batcher


# --- Harvesting statistics as outputs ----------------------------------------

# Primitives that run their inner jaxpr exactly once on their own operands.
CALL_PRIMITIVES = {
    "jit": "jaxpr",
    "remat2": "jaxpr",
    "custom_jvp_call": "call_jaxpr",
    "custom_vjp_call": "call_jaxpr",
}


class HarvestError(RuntimeError):
    """A probe sits where its statistics cannot become outputs."""


def _emits(jaxpr: jex_core.Jaxpr) -> bool:
    return any(
        eqn.primitive is _emit_p
        or any(map(_emits, jex_core.jaxprs_in_params(eqn.params)))
        for eqn in jaxpr.eqns
    )


def _run_and_collect(
    jaxpr: jex_core.Jaxpr, args: Sequence[Any], collected: dict[str, Any]
) -> list[Any]:
    """Evaluate *jaxpr*, merging the summary of each emission into *collected*."""
    env = dict(zip(jaxpr.constvars, jaxpr.consts, strict=True))
    env.update(zip(jaxpr.invars, args, strict=True))

    def _read(atom: Any) -> Any:
        return atom.val if isinstance(atom, jex_core.Literal) else env[atom]

    for eqn in jaxpr.eqns:
        operands = [_read(atom) for atom in eqn.invars]
        name = eqn.primitive.name
        if eqn.primitive is _emit_p:
            tag, reducer = eqn.params["tag"], eqn.params["reducer"]
            stats = reducer.observe(*operands)
            collected[tag] = (
                reducer.merge(collected[tag], stats) if tag in collected else stats
            )
            continue
        if not any(map(_emits, jex_core.jaxprs_in_params(eqn.params))):
            inputs = [v for v in eqn.invars if not isinstance(v, jex_core.Literal)]
            single = jaxpr.replace(
                constvars=[], invars=inputs, outvars=eqn.outvars, eqns=[eqn]
            )
            program = jex_core.jaxpr_as_fun(jex_core.ClosedJaxpr(single, ()))
            results = program(*map(_read, inputs))
        elif name in CALL_PRIMITIVES:
            inner = eqn.params[CALL_PRIMITIVES[name]]
            results = _run_and_collect(inner, operands, collected)
        else:
            raise HarvestError(
                f"Cannot return the statistics of a probe inside {name!r}; run the "
                "probed model with callbacks instead."
            )
        env.update(zip(eqn.outvars, results, strict=True))
    return [_read(atom) for atom in jaxpr.outvars]


def harvest[R](fn: Callable[..., R]) -> Callable[..., tuple[R, dict[str, Any]]]:
    """Transform *fn* to also return the summaries its probes emit, by tag.

    Emissions that share a tag are merged. The result is free of host callbacks,
    so wrap it in ``eqx.filter_jit``.

    Raises:
        HarvestError: If a probe runs inside control flow such as ``lax.scan``.
    """

    def _harvested(*args: Any, **kwargs: Any) -> tuple[R, dict[str, Any]]:
        jaxpr, dynamic_out, static_out = eqx.filter_make_jaxpr(fn)(*args, **kwargs)
        collected: dict[str, Any] = {}
        operands = jax.tree.leaves(eqx.filter((args, kwargs), eqx.is_array))
        results = _run_and_collect(jaxpr, operands, collected)
        dynamic = jax.tree.unflatten(jax.tree.structure(dynamic_out), results)
        return eqx.combine(dynamic, static_out), collected

    return _harvested


# --- Host accumulation --------------------------------------------------------


def _shapes(value: Any) -> list[tuple[int, ...]]:
    return [leaf.shape for leaf in jax.tree.leaves(value)]


def _require_equal_shapes(
    path: str, shapes: Sequence[list[tuple[int, ...]]], *, across: str
) -> None:
    if any(other != shapes[0] for other in shapes[1:]):
        raise ValueError(
            f"The statistics of site {path!r} changed shape across {across}. "
            "Reduce the varying axes in its spec, or calibrate on fixed-shape inputs."
        )


class Accumulator:
    """Running host summary of one probed site; ``value`` is ``None`` until it runs."""

    def __init__(self, path: str, reducer: Reducer) -> None:
        self.path = path
        self.reducer = reducer
        self.value: Any = None
        # Callbacks of several devices may run at the same time.
        self._lock = threading.Lock()

    def update(self, stats: Any) -> None:
        """Merge the on-device summary of one forward pass."""
        # Callback operands may alias buffers that the runtime reuses.
        stats = jax.tree.map(np.array, stats)
        with self._lock:
            if self.value is not None:
                _require_equal_shapes(
                    self.path, (_shapes(self.value), _shapes(stats)), across="batches"
                )
                stats = self.reducer.merge(self.value, stats)
            self.value = stats


def require_replayable(batches: Any) -> None:
    """Reject single-use iterators where *batches* must be read several times."""
    if isinstance(batches, Iterator):
        raise ValueError(
            "batches is a single-use iterator, but this operation reads it several "
            "times. Pass a list, a re-iterable loader, or a function that returns an "
            "iterable."
        )


def iter_batches(
    batches: Batches,
) -> Iterator[Any]:
    """Iterate over *batches*, or over what it returns if it is a function."""
    # ``iter`` also accepts loaders that only define ``__getitem__``.
    is_function = callable(batches) and not isinstance(batches, Iterable)
    return iter(batches() if is_function else batches)


def batch_args(batch: Any) -> tuple[Any, ...]:
    """Return the arguments that *batch* stands for: a plain ``tuple`` is unpacked."""
    return batch if type(batch) is tuple else (batch,)


def split_examples(batch: tuple[Any, ...]) -> tuple[Any, Any, int]:
    """Cut the arrays of *batch* into batches of one example, along a new first axis.

    Also returns the rest of the batch, which all examples share, and their number.
    """
    per_example, shared = eqx.partition(
        batch, lambda leaf: isinstance(leaf, (jax.Array, np.ndarray)) and leaf.ndim > 0
    )
    sizes = {leaf.shape[0] for leaf in jax.tree.leaves(per_example)}
    if len(sizes) != 1:
        raise ValueError(
            "The first axis of every array in a batch must count examples, but the "
            f"arrays have first axes of lengths {sorted(sizes)}."
        )
    [num_examples] = sizes

    def scan_rows(x: Any) -> Any:
        # The sequential Fisher passes consume the examples in order.
        # Explicit meshes require the scan axis to be replicated.
        sharding = getattr(x, "sharding", None)
        if (
            isinstance(sharding, NamedSharding)
            and sharding.mesh.explicit_axes
            and sharding.spec
            and sharding.spec[0] is not None
        ):
            spec = sharding.spec.update(partitions=(None, *sharding.spec[1:]))
            x = jax.device_put(x, sharding.update(spec=spec))
        return x[:, None]

    return jax.tree.map(scan_rows, per_example), shared, num_examples


def add_call_hints(exc: Exception, batch: Any) -> None:
    """Explain an error of ``fn`` that a missing PRNG key or the type of *batch* may cause."""
    if any(word in str(exc).lower() for word in ("key", "prng", "dropout")):
        exc.add_note(
            "Hint: pass inference=True inside fn so that dropout and stochastic "
            "depth do not require a PRNG key."
        )
    if isinstance(batch, list):
        exc.add_note(
            "Hint: the batch is a list, which fn gets as one argument. Use a tuple to pass "
            "its elements as separate arguments."
        )


def run_batches(
    fn: Callable[..., Any],
    model: eqx.Module,
    batches: Batches,
) -> int:
    """Run ``fn(model, *batch)`` on each batch and return the number of batches.

    A plain ``tuple`` is unpacked; any other batch is a single argument. On return,
    every callback has run and all hosts have processed the same number of batches.
    """

    def jobs() -> Iterator[tuple[eqx.Module, Any]]:
        for batch in iter_batches(batches):
            yield model, batch

    return run_model_batches(fn, jobs())


def run_model_batches(
    fn: Callable[..., Any], jobs: Iterable[tuple[eqx.Module, Any]]
) -> int:
    """Run each model on its given batch, sharing counts and failures across hosts."""
    processed = 0
    batch = None
    try:
        for model, batch in jobs:
            args = batch_args(batch)
            outputs = call_resolved(
                model, lambda resolved, args=args: fn(resolved, *args), checkpoint=True
            )
            jax.block_until_ready(outputs)
            processed += 1
        jax.effects_barrier()
    except Exception as exc:
        add_call_hints(exc, batch)
        _share_progress(processed, error=repr(exc))
        raise

    progress = _share_progress(processed, error=None)
    for host, (count, error) in enumerate(progress):
        if error is not None:
            raise ValueError(f"Calibration failed on host {host}: {error}")
        if count != processed:
            raise ValueError(
                f"Hosts processed different numbers of batches: host {host} ran "
                f"{count}, host {jax.process_index()} ran {processed}."
            )
    return processed


# --- Multi-host reduction -----------------------------------------------------


def _share_progress(processed: int, *, error: str | None) -> list[Any]:
    if jax.process_count() == 1:
        return [(processed, error)]
    return _gather_objects((processed, error))


def _gather_objects(value: Any) -> list[Any]:
    """Return the picklable *value* of every host, in process order."""
    from jax.experimental.multihost_utils import process_allgather

    payload = np.frombuffer(pickle.dumps(value), dtype=np.uint8)
    sizes = np.asarray(process_allgather(np.asarray(payload.size, dtype=np.int32)))
    padded = np.zeros(int(sizes.max()), dtype=np.uint8)
    padded[: payload.size] = payload
    gathered = np.asarray(process_allgather(padded))
    return [
        pickle.loads(row[:size].tobytes())
        for row, size in zip(gathered, sizes, strict=True)
    ]


def check_input_layout(
    layout: tuple[Any, ...] = (), *, error: str | None = None
) -> None:
    """Agree on the order of reductions once, before any host starts collecting.

    Hosts can see different batch sizes and encounter new shapes at different times.
    A collective for each new shape could therefore deadlock.
    """
    if jax.process_count() == 1:
        return
    layouts = _gather_objects((layout, error))
    if error is not None:
        return  # The local caller raises the original exception.
    for host, (other, problem) in enumerate(layouts):
        if problem is not None:
            raise ValueError(
                f"Tracing calibration batches failed on host {host}: {problem}"
            )
        if other != layout:
            raise ValueError(
                f"Calibration routing differs from host {host}. Use batches with "
                "the same projection order, shared inputs and scale bridges on all hosts."
            )


def sync_accumulators(accumulators: Iterable[Accumulator]) -> None:
    """Merge each accumulator over all hosts, which must list them in the same order.

    Suited to summaries of a few KiB. A site may be unobserved on some hosts.
    """
    if jax.process_count() == 1:
        return
    for accumulator in accumulators:
        values = [v for v in _gather_objects(accumulator.value) if v is not None]
        if values:
            _require_equal_shapes(
                accumulator.path, [_shapes(value) for value in values], across="hosts"
            )
            accumulator.value = functools.reduce(accumulator.reducer.merge, values)


type MeshReduction = Literal["sum", "max", "min"]


@functools.partial(jax.jit, static_argnames=("reduction", "mesh"))
def _reduce_over_mesh(
    stacked: jax.Array, *, reduction: MeshReduction, mesh: Mesh
) -> jax.Array:
    """Reduce the leading axis of *stacked*, which holds one slice per device of *mesh*."""
    [axis] = mesh.axis_names
    collective = {"sum": jax.lax.psum, "max": jax.lax.pmax, "min": jax.lax.pmin}[
        reduction
    ]
    return jax.shard_map(
        lambda local: collective(local[0], axis),
        mesh=mesh,
        in_specs=PartitionSpec(axis),
        out_specs=PartitionSpec(),
    )(stacked)


def sync_input_stats[T, C](
    path: str,
    arrays: T,
    reductions: T,
    counters: C,
) -> tuple[T, C]:
    """Reduce the summary of one site over hosts that saw different examples.

    Large ``float32`` *arrays* are reduced on the devices, as named by the PyTree
    *reductions* of the same structure, so no host ever holds the matrices of the
    others. ``uint32[..., 2]`` *counters* are added exactly on the host. Do not call this
    when every host ran the same examples, which would then count several times.
    """
    if jax.process_count() == 1:
        return arrays, counters
    gathered = _gather_objects((_shapes(arrays), jax.tree.map(np.asarray, counters)))
    _require_equal_shapes(path, [shapes for shapes, _ in gathered], across="hosts")
    total = functools.reduce(
        lambda a, b: jax.tree.map(add_u64, a, b), [counts for _, counts in gathered]
    )

    first_devices = {d.process_index: d for d in reversed(jax.devices())}
    mesh = Mesh([first_devices[i] for i in sorted(first_devices)], ("host",))
    sharding = NamedSharding(mesh, PartitionSpec("host"))

    def _reduce(local: jax.Array, reduction: MeshReduction) -> jax.Array:
        stacked = jax.make_array_from_process_local_data(
            sharding, np.asarray(local)[None]
        )
        reduced = _reduce_over_mesh(stacked, reduction=reduction, mesh=mesh)
        return jax.device_put(reduced.addressable_data(0), local.sharding)

    return jax.tree.map(_reduce, arrays, reductions), total


# --- Probing at the fixed point of a DEQ ----------------------------------------


@jtu.register_dataclass
@dataclass(frozen=True)
class _SolveStats:
    examples: Any
    non_converged: Any
    depth_sum: Any
    max_depth: Any
    max_error: Any


@dataclass(frozen=True)
class _SolveReducer:
    """Summarize the depth and relative residual of fixed-point solves."""

    tol: float

    def observe(self, depth: jax.Array, error: jax.Array) -> _SolveStats:
        depth = depth.astype(jnp.uint32)
        # Negated so that a NaN residual counts as a failure.
        failed = ~(error <= self.tol)
        return _SolveStats(
            examples=count_true(jnp.ones_like(failed)),
            non_converged=count_true(failed),
            depth_sum=to_u64(jnp.sum(depth, dtype=jnp.uint32)),
            max_depth=jnp.max(depth, initial=0),
            max_error=jnp.max(error.astype(jnp.float32), initial=0.0),
        )

    def merge(self, a: _SolveStats, b: _SolveStats) -> _SolveStats:
        xp = jnp if isinstance(a.max_error, jax.Array) else np
        return _SolveStats(
            examples=add_u64(a.examples, b.examples),
            non_converged=add_u64(a.non_converged, b.non_converged),
            depth_sum=add_u64(a.depth_sum, b.depth_sum),
            max_depth=xp.maximum(a.max_depth, b.max_depth),
            max_error=xp.maximum(a.max_error, b.max_error),
        )


@dataclass(frozen=True)
class DEQConvergenceStats:
    """Fixed-point solves of one ``DEQBlock`` while its cell was probed.

    ``max_residual_error`` is ``None`` when a residual was not finite.
    """

    total_examples: int
    non_converged_count: int
    mean_depth: float
    max_depth: int
    max_residual_error: float | None
    non_converged_fraction: float


def describe_deq_stats(deq_stats: Mapping[str, DEQConvergenceStats]) -> list[str]:
    """Describe each ``DEQBlock`` in one line of the summary of a report."""
    return [
        f"  DEQBlock {path or '<model>'}: {stats.non_converged_count} of "
        f"{stats.total_examples} solves not converged, mean depth {stats.mean_depth:.1f}"
        for path, stats in deq_stats.items()
    ]


class _DEQConvergedProbeWrapper(eqx.Module):
    """Solve *block* without probes, then run its probed cell once at the solution.

    Probes inside the solver loop would observe every iterate on the way from the
    initial state instead of the fixed point.
    """

    block: DEQBlock
    probed_cell: DEQCell
    path: str = eqx.field(static=True)
    sink: Callable[[Any], None] | None = eqx.field(static=True)

    def __call__(
        self,
        x: jax.Array,
        z0: jax.Array | None = None,
        *,
        inference: bool | None = False,
        key: PRNGKeyArray | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        z_star, aux = self.block(x, z0, inference=inference, key=key)
        key_prepare, _, _ = split_for_mode(key, 3, inference=inference)
        context = self.probed_cell.prepare(x, key_prepare, inference=inference)
        z_next = self.probed_cell(z_star, context, inference=inference, key=aux["key"])
        error = aux["error"]
        if self.block.tol == 0:
            # Without a tolerance, the solver reports no residual.
            error = _relative_residual(z_star, z_next)
        emit(
            aux["depth"],
            error,
            reducer=_SolveReducer(self.block.tol),
            tag=self.path,
            sink=self.sink,
        )
        return z_star, aux


def _relative_residual(z: jax.Array, z_next: jax.Array) -> jax.Array:
    z, z_next = z.astype(jnp.float32), z_next.astype(jnp.float32)
    tiny = jnp.finfo(jnp.float32).tiny
    return jnp.linalg.norm(z_next - z) / (jnp.linalg.norm(z_next) + tiny)


def _is_probe(node: Any) -> bool:
    return bool(getattr(node, "_is_calibration_probe", False))


def wrap_probed_deq_blocks[M: eqx.Module](
    clean_model: M, probed_model: M
) -> tuple[M, tuple[Accumulator, ...]]:
    """Make each ``DEQBlock`` of *probed_model* that holds probes solve without them.

    *clean_model* is the model before the probes were installed. Returns the model
    to run and one accumulator per wrapped block, for :func:`deq_convergence`.
    """
    accumulators: list[Accumulator] = []

    def _wrap(key_path: Any, node: Any) -> Any:
        if not isinstance(node, DEQBlock) or not any(
            map(_is_probe, jax.tree.leaves(node, is_leaf=_is_probe))
        ):
            return node
        path = tensor_name(key_path)
        accumulator = Accumulator(path, _SolveReducer(node.tol))
        accumulators.append(accumulator)
        clean_block = get_at_path(clean_model, key_path_to_path(key_path))
        return _DEQConvergedProbeWrapper(
            clean_block, node.cell, path=path, sink=accumulator.update
        )

    wrapped = jtu.tree_map_with_path(
        _wrap, probed_model, is_leaf=lambda node: isinstance(node, DEQBlock)
    )
    return wrapped, tuple(accumulators)


_MAX_NON_CONVERGED_FRACTION = 0.1


def deq_convergence(
    accumulators: Iterable[Accumulator], *, allow_nonconverged: bool
) -> dict[str, DEQConvergenceStats]:
    """Summarize the solves of each block that ran, by block path.

    Raises:
        ValueError: If more than 10% of the solves of a block did not converge, or
            one diverged, unless *allow_nonconverged* is set.
    """
    summaries: dict[str, DEQConvergenceStats] = {}
    for accumulator in accumulators:
        stats = accumulator.value
        total = 0 if stats is None else int(u64_to_int(stats.examples))
        if total == 0:
            continue
        failed = int(u64_to_int(stats.non_converged))
        max_error = float(stats.max_error)
        summary = DEQConvergenceStats(
            total_examples=total,
            non_converged_count=failed,
            mean_depth=int(u64_to_int(stats.depth_sum)) / total,
            max_depth=int(stats.max_depth),
            max_residual_error=max_error if math.isfinite(max_error) else None,
            non_converged_fraction=failed / total,
        )
        summaries[accumulator.path] = summary
        if failed == 0:
            continue
        message = (
            f"DEQBlock {accumulator.path or '<model>'!r} did not converge for {failed} of {total} "
            f"examples (largest relative residual {max_error:.3g}), so its "
            "statistics do not describe a fixed point."
        )
        unusable = (
            summary.non_converged_fraction > _MAX_NON_CONVERGED_FRACTION
            or summary.max_residual_error is None
        )
        if unusable and not allow_nonconverged:
            raise ValueError(
                f"{message} Raise max_steps or tol, or pass "
                "allow_nonconverged_deq=True to accept them."
            )
        logger.warning(message)
    return summaries


# --- Checks before the first forward pass ----------------------------------------


def _paths_where(model: Any, predicate: Callable[[Any], bool]) -> list[str]:
    return [
        tensor_name(key_path) or "<model>"
        for key_path, node in jtu.tree_leaves_with_path(model, is_leaf=predicate)
        if predicate(node)
    ]


def _uses_cudnn_with_probes(node: Any) -> bool:
    return (
        getattr(node, "implementation", None) == "cudnn"
        and getattr(node, "act_quant", None) is not None
    )


def _is_active_dropout(node: Any) -> bool:
    return (
        isinstance(node, (eqx.nn.Dropout, DropPath, DropPathAdd))
        and node.p != 0
        and node.inference is not True
    )


def _has_unfused_branches(node: Any) -> bool:
    return bool(getattr(node, "primary_rpr_conv", ())) or bool(
        getattr(node, "dw_rpr_conv", ())
    )


def validate_probe_preconditions(
    probed_model: Any, *, require_deterministic: bool = False
) -> None:
    """Reject models whose statistics cannot be collected, before any forward pass.

    Layers that are stochastic in training, and unfused multi-branch convolutions,
    log a warning. With *require_deterministic* they are errors, for callers that
    compare several passes over the same batch.
    """
    require_unpacked_qarray(probed_model)
    if fused := _paths_where(probed_model, _uses_cudnn_with_probes):
        raise ValueError(
            "The fused cuDNN attention kernel hides the tensors to observe at: "
            f"{', '.join(fused)}. Pass meristax.core.layers."
            "with_attention_implementation(model, 'xla') instead."
        )
    training_only = {
        "Dropout or stochastic depth is active unless fn passes inference=True; apply "
        "eqx.nn.inference_mode(model) to disable it": _is_active_dropout,
        "Multi-branch convolutions are in their training form; fuse them with "
        "finalize_ghostnet first": _has_unfused_branches,
    }
    for problem, predicate in training_only.items():
        paths = _paths_where(probed_model, predicate)
        if not paths:
            continue
        message = f"{problem}. Found {len(paths)}, first at {paths[0]!r}."
        if require_deterministic:
            raise ValueError(message)
        logger.warning(message)


__all__ = [
    "CALL_PRIMITIVES",
    "DEBUG_EFFECTS",
    "MAX_ZERO_ROW_FRACTION",
    "Accumulator",
    "Batches",
    "DEQConvergenceStats",
    "HarvestError",
    "Reducer",
    "add_call_hints",
    "add_u64",
    "batch_args",
    "check_input_layout",
    "count_true",
    "deq_convergence",
    "describe_deq_stats",
    "emit",
    "harvest",
    "iter_batches",
    "require_replayable",
    "run_batches",
    "run_model_batches",
    "split_examples",
    "sync_accumulators",
    "sync_input_stats",
    "to_u64",
    "u64_to_int",
    "validate_probe_preconditions",
    "wrap_probed_deq_blocks",
]
