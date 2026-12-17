"""Second-order statistics of the vectors that reach each projection weight."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
import numpy as np
from lignax.ptq import InputStats
from loguru import logger

from meristax._safetensors import _host_array
from meristax.core._quantize import require_no_compute_layers
from meristax.core.paths import str_to_path

from ._block_stream import (
    BlockInputs,
    BlockStream,
    BlockStreamUnavailable,
    observe_jitted,
    open_block_streams,
    replay_block,
)
from ._collector_rt import (
    MAX_ZERO_ROW_FRACTION,
    Accumulator,
    Batches,
    DEQConvergenceStats,
    HarvestError,
    Reducer,
    check_input_layout,
    deq_convergence,
    describe_deq_stats,
    emit,
    harvest,
    iter_batches,
    require_replayable,
    run_batches,
    sync_accumulators,
    sync_input_stats,
    u64_to_int,
    validate_probe_preconditions,
    wrap_probed_deq_blocks,
)
from ._configs import DEFAULT_HOST_CACHE_BYTES, is_int
from ._input_sums import (
    REDUCTIONS,
    InputReducer,
    InputSums,
    PatchLayout,
    merge_on_device,
    merge_sums,
)
from ._paths import (
    StashedActQuant,
    compute_model_value_digest,
    detach_act_quant,
    is_inside,
    node_at,
    physical_paths,
    planned_specs,
    reattach_act_quant,
    relative_path,
    with_leaves,
    with_placed_leaves,
)
from ._placement import Placement, place_like, replicate
from ._plan import CONV_TYPES
from ._report import Report
from ._topology import (
    Projection,
    ScaleBridge,
    TracedTopology,
    Trunk,
    trace_signature,
    trace_topology,
    unsupported_reason,
    weight_projections,
)

type InputStatistic = Literal[
    "hessian_diag", "hessian_full", "act_abs_max", "act_minmax"
]
type ExecutionMode = Literal[
    "block_streamed",
    "windowed_full_model",
    "dag_symmetric_fallback",
    "deq_converged_eval",
]
type StatsArray = jax.Array | np.ndarray

_DEFAULT_STATS_DEVICE_BYTES = 1 << 30
_DEFAULT_CONV_CHUNK_BYTES = 64 << 20


# --- Results --------------------------------------------------------------------


@jtu.register_dataclass
@dataclass(frozen=True)
class SiteInputStats:
    """Statistics of the input vectors of one weight, as ``float32`` arrays.

    The vectors of a convolution are its input patches, flattened in the order of
    ``lignax.ptq.fold_weight_2d``. ``hessian_diag`` is the mean square of each component,
    which is the diagonal of ``input_stats.hessian()``. Statistics that were not requested
    are ``None``. ``act_abs_mean_valid`` is false once a shift of the inputs has made
    ``input_stats.act_abs_sum`` unknown.
    """

    input_stats: InputStats | None
    hessian_diag: StatsArray | None
    act_abs_max: StatsArray | None
    act_min: StatsArray | None
    act_max: StatsArray | None
    act_abs_mean_valid: bool = field(default=True, metadata={"static": True})


@dataclass(frozen=True)
class SiteStatsReport:
    """What was observed at one weight, or why nothing was.

    ``sample_count`` is the number of input vectors and ``zero_row_fraction`` the share of
    them that are exactly zero. ``physical_path`` is the path in the given model, when an
    activation wrapper makes it differ from ``logical_path``.
    """

    logical_path: str
    physical_path: str | None
    sample_count: int
    valid_mask_active: bool
    zero_row_fraction: float
    skip_reason: str | None
    macs_per_example: float | None = None
    shift_cancellation_warning: bool = False
    excluded_rows: int = 0


@dataclass(frozen=True)
class StatsCollectionReport(Report):
    """Summary of :func:`collect_input_stats`.

    ``num_waves`` is the number of groups of weights that were observed one after the
    other to bound device memory.
    """

    sites: Mapping[str, SiteStatsReport]
    deq_stats: Mapping[str, DEQConvergenceStats]
    num_waves: int

    def summary(self) -> str:
        """Describe the run and the weights without statistics, as plain text."""
        skipped = [site for site in self.sites.values() if site.skip_reason]
        num_observed = len(self.sites) - len(skipped)
        headline = (
            f"input statistics: {num_observed} of {len(self.sites)} weights observed in "
            f"{self.num_waves} waves"
        )
        lines = [headline]
        lines += [f"  {site.logical_path}: {site.skip_reason}" for site in skipped]
        return "\n".join([*lines, *describe_deq_stats(self.deq_stats)])


@dataclass(frozen=True)
class InputStatsBundle:
    """Input statistics of a model, by logical weight path, in host memory.

    ``model_digest`` identifies the parameter values of the observed model. Weights in the
    same entry of ``shared_groups`` always receive the same vectors and share one
    :class:`SiteInputStats`. ``bridges`` are the layers between which the observed function
    lets :func:`migrate_scales` move scales.
    """

    model_digest: str
    stats_requested: frozenset[str]
    shared_groups: tuple[tuple[str, ...], ...]
    bridges: tuple[ScaleBridge, ...]
    sites: Mapping[str, SiteInputStats]
    deq_stats: Mapping[str, DEQConvergenceStats]
    report: StatsCollectionReport


def require_digest(stats: InputStatsBundle, model_digest: str) -> None:
    """Reject *stats* that were collected on a model with another digest."""
    if stats.model_digest != model_digest:
        raise ValueError(
            "The input statistics were collected on a model with other values. Collect "
            "them again on this model, or pass allow_stale=True to use them anyway."
        )


def require_matching_model(
    stats: InputStatsBundle,
    model: Any,
    *,
    allow_stale: bool,
    device: Placement | None = None,
) -> None:
    """Reject *stats* that were collected on other parameter values than *model* has."""
    if not allow_stale:
        require_digest(stats, compute_model_value_digest(model, device=device))


def num_input_vectors(stats: InputStats) -> int:
    """Return the number of vectors that *stats* sums over."""
    return int(u64_to_int([stats.sample_count_lo, stats.sample_count_hi]))


def group_by_input(stats: Mapping[str, SiteInputStats]) -> list[list[str]]:
    """Group the weights in *stats* that always receive the same vectors.

    They share one object, and need a single factorization of its Hessian.
    """
    groups: dict[int, list[str]] = defaultdict(list)
    for path, site in stats.items():
        groups[id(site)].append(path)
    return list(groups.values())


# --- Probes -------------------------------------------------------------------------


@dataclass(frozen=True)
class _KeepInputs:
    """Reducer that keeps the inputs of each call, for use within one program."""

    def observe(self, *arrays: jax.Array) -> tuple[tuple[jax.Array, ...], ...]:
        return (arrays,)

    def merge(self, a: Any, b: Any) -> Any:
        return a + b


class _InputProbe(eqx.Module):
    """Identity module that reports the inputs of a projection."""

    _is_calibration_probe: ClassVar[bool] = True
    tag: str = eqx.field(static=True)
    channel_axis: int = eqx.field(static=True)
    reducer: Reducer = eqx.field(static=True)
    sink: Callable[[Any], None] | None = eqx.field(static=True)

    def __call__(
        self, x: jax.Array, *, valid_mask: jax.Array | None = None
    ) -> jax.Array:
        arrays = (x,)
        if valid_mask is not None:
            valid_mask = jnp.asarray(valid_mask, dtype=jnp.bool_)
            valid = jnp.broadcast_to(valid_mask, x.shape)
            arrays = (x, jnp.all(valid, axis=self.channel_axis))
        emit(*arrays, reducer=self.reducer, tag=self.tag, sink=self.sink)
        return x


@dataclass(frozen=True)
class _Site:
    """Weights that always receive the same vectors, observed by one probe."""

    paths: tuple[str, ...]
    probe_path: str
    channel_axis: int
    reducer: InputReducer


def _site(
    model: Any,
    projection: Projection,
    paths: tuple[str, ...],
    *,
    stats: frozenset[str],
    chunk_bytes: int,
) -> _Site:
    # A clamp changes the inputs, so its probe goes inside. Adapters around a layer must
    # keep seeing the layer, and receive the same inputs.
    wrapper = node_at(model, projection.path)
    is_clamped = getattr(type(wrapper), "_act_quant_target_attr", None) is not None
    layout, channel_axis = None, -1
    if isinstance(projection.layer, CONV_TYPES):
        layout = PatchLayout.of(projection.layer)
        channel_axis = -projection.layer.num_spatial_dims - 1
    return _Site(
        paths=paths,
        probe_path=projection.layer_path if is_clamped else projection.path,
        channel_axis=channel_axis,
        reducer=InputReducer(projection.fan_in, stats, chunk_bytes, layout),
    )


def _install_probes[M](
    tree: M,
    sites: Iterable[_Site],
    reducer_and_sink: Callable[[_Site], tuple[Reducer, Any]],
    *,
    root: str = "",
) -> M:
    """Observe *sites* in *tree*, the part of the model at *root*.

    Tags are relative to it, so that equal blocks compile once.
    """

    def _stash(site: _Site) -> StashedActQuant:
        tag = relative_path(site.probe_path, root)
        probe = _InputProbe(tag, site.channel_axis, *reducer_and_sink(site))
        return StashedActQuant(str_to_path(tag), probe)

    return reattach_act_quant(tree, tuple(map(_stash, sites)))


# --- Programs that run one block ------------------------------------------------------


@eqx.filter_jit
def _observe_two_streams(
    block: eqx.Module,
    reference_block: eqx.Module,
    inputs: BlockInputs,
    reference_inputs: BlockInputs,
    reducers: Mapping[str, InputReducer],
) -> tuple[Any, Any, dict[str, InputSums]]:
    """Run a block on two versions of the same examples and relate what its weights see.

    Both blocks hold :class:`_KeepInputs` probes. Their raw inputs only meet inside this
    program, where each reducer reads the same chunk of both, so the cross-covariance is
    exact without storing either stream. Returns both outputs and the sums by tag.
    """
    output, seen = harvest(replay_block)(block, inputs)
    reference_output, reference_seen = harvest(replay_block)(
        reference_block, reference_inputs
    )
    sums = {}
    for tag, calls in seen.items():
        reducer = reducers[tag]
        sums[tag] = functools.reduce(
            merge_sums,
            [
                reducer.observe(
                    *observed,
                    reference=reference,
                    reference_valid=mask[0] if mask else None,
                )
                for observed, (reference, *mask) in zip(
                    calls, reference_seen[tag], strict=True
                )
            ],
        )
    return output, reference_output, sums


# --- Visitor ------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservedSite:
    """Input statistics of one weight, as passed to the callback of the visitor.

    Weights with the same inputs share ``stats`` (see :func:`group_by_input`). With two
    streams, ``cross_cov`` is the ``float32`` matrix ``X̃ᵀ(X - X̃) / N``, where ``X̃`` are the
    observed inputs and ``X`` those of the original model, and ``float_mean`` is the mean
    of ``X``. With independent scoring batches, ``scoring`` holds their
    statistics for the same site, collected on the unchanged model.
    """

    stats: SiteInputStats
    sample_count: int
    valid_mask_active: bool
    zero_row_fraction: float
    execution_mode: ExecutionMode
    fallback_reason: str | None
    excluded_rows: int = 0
    cross_cov: jax.Array | None = None
    float_mean: jax.Array | None = None
    scoring: ObservedSite | None = None


type SiteVisitor = Callable[[Mapping[str, ObservedSite]], Mapping[str, Any]]


def _check_batch_routing(
    model: eqx.Module,
    fn: Callable[..., Any],
    weight_paths: Collection[str],
    topology: TracedTopology,
    first: Any,
    batches: Batches,
) -> tuple[TracedTopology, Batches]:
    """Only reuse a probe or move a scale if every batch permits it."""
    if not topology.shared_groups and all(b.skip_reason for b in topology.bridges):
        return topology, batches

    # Model dtypes are fixed here. Keep only recent signatures, never batch arrays.
    seen = deque([trace_signature((), first)], maxlen=8)

    def refine(batch: Any) -> TracedTopology:
        signature = trace_signature((), batch)
        if signature in seen:
            return topology
        other = trace_topology(model, fn, batch, weight_paths=weight_paths)
        seen.append(signature)
        return topology.common_inputs(other)

    if isinstance(batches, (list, tuple)):
        for batch in batches:
            topology = refine(batch)
        return topology, batches

    def checked() -> Iterator[Any]:
        # A loader may be single-use or too large to pre-scan. Once collection
        # starts, the probe layout and the memory windows are fixed.
        for batch in iter_batches(batches):
            common = refine(batch)
            if (
                topology.shared_groups != common.shared_groups
                or topology.bridges != common.bridges
            ):
                raise ValueError(
                    "Shared inputs or scale bridges change across calibration batches. "
                    "Use consistent routing or pass a list or tuple of batches so all "
                    "signatures can be checked before collection."
                )
            yield batch

    return topology, checked() if isinstance(batches, Iterator) else checked


def trace_first_batch(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Batches,
    *,
    weight_paths: Collection[str],
    require_deterministic: bool = False,
    check_routing: bool = True,
) -> tuple[TracedTopology, Batches]:
    """Analyze the first batch and check shared inputs and bridges on new signatures.

    Also returns *batches* to use from now on, which still include the first one if they
    are a single-use iterator. A *model* that cannot be observed is rejected first, also
    if its passes over one batch may differ and *require_deterministic* is set.
    A caller that only uses the first batch for operation counts can skip *check_routing*.
    """
    try:
        float_model, _ = detach_act_quant(model)
        validate_probe_preconditions(
            float_model, require_deterministic=require_deterministic
        )
        iterator = iter_batches(batches)
        first = next(iterator, None)
        if first is None:
            raise ValueError("batches is empty.")
        topology = trace_topology(model, fn, first, weight_paths=weight_paths)
        if isinstance(batches, Iterator):
            batches = itertools.chain([first], iterator)
        if not check_routing:
            return topology, batches
        topology, batches = _check_batch_routing(
            model, fn, weight_paths, topology, first, batches
        )
    except Exception as exc:
        if check_routing:
            check_input_layout(error=repr(exc))
        raise
    check_input_layout(
        (
            tuple(topology.macs_per_example),
            topology.shared_groups,
            topology.bridges,
            tuple(trunk.block_paths for trunk in topology.trunks),
            topology.windowed_paths,
        )
    )
    return topology, batches


def visit_input_stats[M: eqx.Module](
    model: M,
    fn: Callable[..., Any],
    batches: Batches,
    visit: SiteVisitor,
    *,
    paths: Collection[str],
    topology: TracedTopology,
    stats: Collection[str] = ("hessian_full",),
    read_only: bool = False,
    dual_stream: bool = False,
    score_batches: Sequence[Any] = (),
    stream_blocks: bool = True,
    device: Placement | None = None,
    max_stats_device_bytes: int = _DEFAULT_STATS_DEVICE_BYTES,
    conv_chunk_bytes: int = _DEFAULT_CONV_CHUNK_BYTES,
    max_host_cache_bytes: int = DEFAULT_HOST_CACHE_BYTES,
    allow_nonconverged_deq: bool = False,
) -> tuple[M, dict[str, DEQConvergenceStats], dict[str, int]]:
    """Pass the input statistics of the weights at *paths* to *visit*, a few at a time.

    Each call ``visit(sites)`` gets an :class:`ObservedSite` for each weight of one group
    that fits in *max_stats_device_bytes*, on the staging device. It returns new values for
    array leaves of the model, by path, and an empty mapping to change nothing. They take
    the place and sharding of the old ones, and later statistics include their effect.
    Statistics are freed after the call unless it keeps them. Weights that never run are not
    passed to *visit*.

    With *stream_blocks*, the trunks of *topology* run first, one block at a time on
    *device*. A block is visited, then run again with its new values to produce the inputs
    of the next one. New values must belong to the visited block. The remaining weights
    follow, each group with one pass through the whole model where it is. This includes
    trunks that cannot be streamed after all, and the cells of ``DEQBlock`` modules, which
    are observed at their fixed point. ``execution_mode`` and ``fallback_reason`` tell which
    way each weight went.

    *dual_stream* also runs the blocks with the original model, for ``cross_cov`` and
    ``float_mean``, which stay ``None`` for weights outside of a streamed trunk. Each
    group of weights in a block then gets a call of its own, in execution order. Both
    streams share *max_host_cache_bytes*. *read_only* promises that *visit* changes
    nothing, which saves the second run of each block.

    A read-only visit can supply independent *score_batches* to collect a
    second set of statistics per window, using the same probes. The two
    splits share the statistics budget and never share accumulators.

    *model* must not hold activation quantizers, and *topology* must come from
    :func:`trace_first_batch` on it, or on one that only differs in parameter values. All JAX
    processes must make the same call. Their statistics are merged, so each one gets the
    same values. *batches* may be a single-use iterator only if one pass suffices. Returns
    the updated model, convergence statistics for each observed ``DEQBlock``, and
    the excluded row count of each site whose inputs were all masked.

    Raises:
        ValueError: If the inputs of a weight are not finite or its layer has no
            second-order statistics (see :func:`unsupported_reason`), or *visit* returns
            a value it may not change.
    """
    if score_batches and (not read_only or dual_stream):
        raise ValueError(
            "Independent scoring requires a read-only, single-model visit."
        )
    order = {path: i for i, path in enumerate(topology.macs_per_example)}
    run = _StatsRun(
        original=model,
        model=model,
        fn=fn,
        batches=batches,
        visit=visit,
        topology=topology,
        stats=frozenset(stats),
        read_only=read_only,
        dual_stream=dual_stream,
        score_batches=score_batches,
        stream_blocks=stream_blocks,
        device=device,
        max_stats_device_bytes=max_stats_device_bytes,
        conv_chunk_bytes=conv_chunk_bytes,
        max_host_cache_bytes=max_host_cache_bytes,
        allow_nonconverged_deq=allow_nonconverged_deq,
        projections=weight_projections(model),
        pending=sorted(
            dict.fromkeys(paths), key=lambda path: order.get(path, len(order))
        ),
    )
    run.execute()
    return run.model, run.deq_stats, run.fully_masked


def _sync_sums(path: str, sums: InputSums) -> InputSums:
    """Add up the sums of one weight over all JAX processes."""
    local = {
        name: value for name in REDUCTIONS if (value := getattr(sums, name)) is not None
    }
    reductions = {name: REDUCTIONS[name] for name in local}
    arrays, counts = sync_input_stats(path, local, reductions, sums.counts)
    return dataclasses.replace(sums, **arrays, counts=counts)


@jax.jit
def _finite_moments(sums: InputSums) -> jax.Array:
    """Finite input vectors can still overflow when squared or accumulated."""
    valid = jnp.asarray(True)
    if sums.gram is not None:
        # Cauchy-Schwarz bounds the Gram entries by the largest diagonal.
        # A cross moment has no such bound and needs a full check.
        valid &= jnp.all(jnp.isfinite(jnp.diagonal(sums.gram)))
    for array in (sums.square_sum, sums.cross, sums.reference_sum):
        if array is not None:
            valid &= jnp.all(jnp.isfinite(array))
    return valid


@dataclass
class _StatsRun:
    """State of one :func:`visit_input_stats`. ``pending`` lists the unvisited weights."""

    original: Any
    model: Any
    fn: Callable[..., Any]
    batches: Batches
    visit: SiteVisitor
    topology: TracedTopology
    stats: frozenset[str]
    read_only: bool
    dual_stream: bool
    score_batches: Sequence[Any]
    stream_blocks: bool
    device: Placement | None
    max_stats_device_bytes: int
    conv_chunk_bytes: int
    max_host_cache_bytes: int
    allow_nonconverged_deq: bool
    projections: dict[str, Projection]
    pending: list[str]
    deq_stats: dict[str, DEQConvergenceStats] = field(default_factory=dict)
    fully_masked: dict[str, int] = field(default_factory=dict)
    fallback_reasons: dict[str, str] = field(default_factory=dict)
    trunk_changes: dict[str, Any] = field(default_factory=dict)

    def execute(self) -> None:
        for path in self.pending:
            if reason := unsupported_reason(self.projections.get(path)):
                raise ValueError(
                    f"The inputs of {path!r} have no second-order statistics: {reason}."
                )
        trunks = [
            trunk
            for trunk in (self.topology.trunks if self.stream_blocks else ())
            if any(is_inside(path, trunk.block_paths) for path in self.pending)
        ]
        if trunks or len(self._windows(self.pending, paired=False)) > 1:
            require_replayable(self.batches)

        for trunk in trunks:
            try:
                self._visit_trunk(trunk)
            except (BlockStreamUnavailable, HarvestError) as exc:
                logger.warning(f"Observing {trunk.path!r} with the whole model: {exc}")
                self.fallback_reasons |= dict.fromkeys(trunk.block_paths, str(exc))
            finally:
                # Once for the trunk, because each replacement rebuilds the whole model.
                self.model = with_leaves(self.model, self.trunk_changes)
                self.trunk_changes = {}
        for window in self._windows(self.pending, paired=False):
            self._visit_window(window)

    def _windows(self, paths: Collection[str], *, paired: bool) -> list[list[_Site]]:
        """Group *paths* by shared input, then into windows that fit in device memory.

        *paired* compares with a second stream, and gives each group its own window.
        """
        leaders = {
            path: group[0] for group in self.topology.shared_groups for path in group
        }
        members: dict[str, list[str]] = defaultdict(list)
        for path in paths:
            members[leaders.get(path, path)].append(path)

        windows: list[list[_Site]] = []
        used_bytes = 0
        for group in members.values():
            site = _site(
                self.model,
                self.projections[group[0]],
                tuple(group),
                stats=self.stats,
                chunk_bytes=self.conv_chunk_bytes,
            )
            num_bytes = site.reducer.num_bytes(paired=paired) * (
                2 if self.score_batches else 1
            )
            # A visit that makes up for the difference between the streams changes the
            # inputs of later groups, which would make up for the same difference again.
            if (
                not windows
                or paired
                or used_bytes + num_bytes > self.max_stats_device_bytes
            ):
                windows.append([])
                used_bytes = 0
            windows[-1].append(site)
            used_bytes += num_bytes
        return windows

    # --- One block at a time ---

    def _visit_trunk(self, trunk: Trunk) -> None:
        windows = [
            self._windows(
                [p for p in self.pending if is_inside(p, (block_path,))],
                paired=self.dual_stream,
            )
            for block_path in trunk.block_paths
        ]
        last = max(k for k, block_windows in enumerate(windows) if block_windows)

        batches = iter_batches(self.batches)
        if self.score_batches:
            batches = itertools.chain(batches, self.score_batches)
        models = (self.model, self.original) if self.dual_stream else (self.model,)
        with open_block_streams(
            models,
            self.fn,
            batches,
            trunk,
            device=self.device,
            max_host_cache_bytes=self.max_host_cache_bytes,
        ) as streams:
            stream = streams[0]
            reference = streams[1] if self.dual_stream else None
            for k in range(last + 1):
                block_path = trunk.block_paths[k]
                block = stream.load(k)
                for window in windows[k]:
                    block = self._visit_block_window(
                        block,
                        window,
                        block_path,
                        k,
                        stream,
                        reference,
                        advance=k < last and window is windows[k][-1],
                    )
                if k == last:
                    break
                if not (windows[k] and self.read_only):
                    stream.advance_batches(k, block)
                if reference is not None and not windows[k]:
                    reference.advance_batches(k, reference.load(k))

    def _visit_block_window(
        self,
        block: Any,
        sites: Sequence[_Site],
        block_path: str,
        k: int,
        stream: BlockStream,
        reference: BlockStream | None,
        *,
        advance: bool,
    ) -> Any:
        """Observe *sites* of *block* over all batches, and return the visited block.

        With *advance*, outputs that no visit can change are passed to the next block.
        """
        tags = [relative_path(site.probe_path, block_path) for site in sites]
        sums: dict[str, InputSums] = {}
        scoring: dict[str, InputSums] = {}

        def _add(acc: dict[str, InputSums], new: Mapping[str, InputSums]) -> None:
            for tag, value in new.items():
                acc[tag] = merge_on_device(acc[tag], value) if tag in acc else value
            # Otherwise the inputs of every batch could wait on the device at once.
            jax.block_until_ready(acc)

        if reference is None:
            probed = _install_probes(
                block, sites, lambda site: (site.reducer, None), root=block_path
            )
            num_fit = stream.num_batches - len(self.score_batches)
            for i in range(stream.num_batches):
                output, new = observe_jitted(probed, stream.inputs(k, i))
                _add(sums if i < num_fit else scoring, new)
                if advance and self.read_only:
                    stream.advance(k, i, output)
        else:
            probed, probed_reference = (
                _install_probes(
                    tree, sites, lambda _: (_KeepInputs(), None), root=block_path
                )
                for tree in (block, reference.load(k))
            )
            reducers = {
                tag: site.reducer for tag, site in zip(tags, sites, strict=True)
            }
            for i in range(stream.num_batches):
                output, reference_output, new = _observe_two_streams(
                    probed,
                    probed_reference,
                    stream.inputs(k, i),
                    reference.inputs(k, i),
                    reducers,
                )
                _add(sums, new)
                if advance:
                    reference.advance(k, i, reference_output)
                    if self.read_only:
                        stream.advance(k, i, output)

        leaves = self._visit_sites(
            [
                (site, sums.get(tag), scoring.get(tag))
                for tag, site in zip(tags, sites, strict=True)
            ],
            block_path=block_path,
        )
        return with_placed_leaves(
            block,
            {relative_path(path, block_path): leaf for path, leaf in leaves.items()},
        )

    # --- The whole model ---

    def _visit_window(self, sites: Sequence[_Site]) -> None:
        accumulators = {
            site.paths[0]: Accumulator(site.paths[0], site.reducer) for site in sites
        }
        probed = _install_probes(
            self.model,
            sites,
            lambda site: (site.reducer, accumulators[site.paths[0]].update),
        )
        probed, deq_accumulators = wrap_probed_deq_blocks(self.model, probed)
        run_batches(self.fn, probed, self.batches)
        fit = {path: acc.value for path, acc in accumulators.items()}
        if self.score_batches:
            # run_batches has drained all callbacks, so the same compiled
            # probes can start a fresh accumulation for the scoring split.
            for acc in accumulators.values():
                acc.value = None
            run_batches(self.fn, probed, self.score_batches)
        sync_accumulators(deq_accumulators)
        self.deq_stats |= deq_convergence(
            deq_accumulators, allow_nonconverged=self.allow_nonconverged_deq
        )
        self._visit_sites(
            [
                (
                    site,
                    jax.device_put(fit[site.paths[0]], self.device),
                    jax.device_put(accumulators[site.paths[0]].value, self.device)
                    if self.score_batches
                    else None,
                )
                for site in sites
            ]
        )

    def _route(self, path: str) -> tuple[ExecutionMode, str | None]:
        """Return how the whole model observes *path*, and why its block did not."""
        if path in self.topology.deq_paths:
            return "deq_converged_eval", "observed at the fixed point of its DEQBlock"
        mode = "dag_symmetric_fallback" if self.dual_stream else "windowed_full_model"
        if not self.stream_blocks:
            return mode, None
        for block_path, reason in self.fallback_reasons.items():
            if is_inside(path, (block_path,)):
                return mode, reason
        if self.topology.state_index_paths:
            names = ", ".join(self.topology.state_index_paths)
            return mode, f"stateful layers prevent running blocks one by one: {names}"
        return mode, "not in a stack of blocks that run one after the other"

    # --- Results ---

    def _visit_sites(
        self,
        results: Iterable[tuple[_Site, InputSums | None, InputSums | None]],
        *,
        block_path: str | None = None,
    ) -> Mapping[str, Any]:
        """Pass the statistics of *results* to the visitor, and update the model."""
        observed: dict[str, ObservedSite] = {}
        visited: set[str] = set()
        for site, sums, scoring in results:
            visited.update(site.paths)
            if sums is None:
                paired = self.dual_stream and block_path is not None
                sums = site.reducer.empty(paired=paired)
            entry = self._observed_site(site, sums)
            if self.score_batches:
                if scoring is None:
                    scoring = site.reducer.empty(paired=False)
                held_out = self._observed_site(site, scoring)
                if entry is None or held_out is None:
                    raise ValueError(
                        f"No valid inputs for {site.paths[0]!r} in one of the two splits."
                    )
                entry = dataclasses.replace(entry, scoring=held_out)
            if entry is None:
                continue
            for path in site.paths:
                observed[path] = entry
                if block_path is None:
                    mode, reason = self._route(path)
                    observed[path] = dataclasses.replace(
                        entry, execution_mode=mode, fallback_reason=reason
                    )
        self.pending = [path for path in self.pending if path not in visited]
        if not observed:
            return {}

        leaves = self.visit(observed)
        if leaves and self.read_only:
            raise ValueError("A read-only visitor must not return new values.")
        if block_path is None:
            self.model = with_placed_leaves(self.model, leaves)
            return leaves
        for path, leaf in leaves.items():
            if not is_inside(path, (block_path,)):
                raise ValueError(
                    f"{path!r} is outside of the visited block {block_path!r}, whose "
                    "inputs are already fixed."
                )
            self.trunk_changes[path] = place_like(leaf, node_at(self.model, path))
        return leaves

    def _observed_site(self, site: _Site, sums: InputSums) -> ObservedSite | None:
        """Normalize the sums of *site*, or return ``None`` if it received no vector."""
        path = site.paths[0]
        sums = _sync_sums(path, replicate(sums))
        moments_requested = sums.gram is not None or sums.square_sum is not None
        counts, finite = jax.device_get(
            (sums.counts, _finite_moments(sums) if moments_requested else True)
        )
        count, num_nonfinite, num_zero, num_masked, with_mask, mismatched = map(
            int, u64_to_int(counts)
        )
        if mismatched:
            raise ValueError(
                f"Paired validity masks disagree on {mismatched} input vectors of {path!r}."
            )
        if num_nonfinite:
            raise ValueError(
                f"{num_nonfinite} input vectors of {path!r} are not finite (NaN/Inf)."
            )
        if not finite:
            raise ValueError(
                f"The input moments of {path!r} overflow float32. Rescale the inputs "
                "or collect extrema alone if second moments are unnecessary."
            )
        if count == 0:
            if num_masked:
                self.fully_masked.update(dict.fromkeys(site.paths, num_masked))
            return None
        zero_row_fraction = num_zero / count
        if not with_mask and zero_row_fraction > MAX_ZERO_ROW_FRACTION:
            logger.warning(
                f"{zero_row_fraction:.0%} of the input vectors of {path!r} are exactly "
                "zero. If they are padding, use unpadded inputs: they bias every mean."
            )

        moments = None
        if sums.gram is not None:
            low, high = jnp.asarray(sums.counts[0])
            zero = jnp.zeros((), dtype=jnp.uint32)
            moments = InputStats(
                xxt=sums.gram,
                x_sum=sums.x_sum,
                act_abs_sum=sums.abs_sum,
                sample_count_lo=low,
                sample_count_hi=high,
                nonfinite_count_lo=zero,
                nonfinite_count_hi=zero,
            )
        divisor = float(count)
        return ObservedSite(
            stats=SiteInputStats(
                input_stats=moments,
                hessian_diag=None
                if sums.square_sum is None
                else sums.square_sum / divisor,
                act_abs_max=sums.abs_max,
                act_min=sums.minimum,
                act_max=sums.maximum,
            ),
            sample_count=count,
            valid_mask_active=with_mask > 0 or num_masked > 0,
            excluded_rows=num_masked,
            zero_row_fraction=zero_row_fraction,
            execution_mode="block_streamed",
            fallback_reason=None,
            cross_cov=None if sums.cross is None else sums.cross / divisor,
            float_mean=(
                None if sums.reference_sum is None else sums.reference_sum / divisor
            ),
        )


# --- Collection -----------------------------------------------------------------------


def collect_input_stats(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Iterable[Any] | Callable[[], Iterable[Any]],
    *,
    plan: lignax.QuantPlan | None = None,
    stats: Collection[InputStatistic] = ("hessian_full",),
    max_stats_device_bytes: int = _DEFAULT_STATS_DEVICE_BYTES,
    conv_chunk_bytes: int = _DEFAULT_CONV_CHUNK_BYTES,
    allow_unobserved: bool = False,
    allow_nonconverged_deq: bool = False,
    device: Placement | None = None,
) -> InputStatsBundle:
    """Collect statistics of the inputs of each linear and convolution weight.

    Each element of *batches* that is a plain ``tuple`` is unpacked as
    ``fn(model, *batch)``; any other batch is one argument. *plan* selects the weights, and
    ``None`` selects all of them. Activation quantizers are ignored, so the inputs are those
    of the model before ``prepare_activations``.

    *stats* names what to keep: ``"hessian_full"`` for ``lignax.ptq.InputStats``,
    ``"hessian_diag"``, ``"act_abs_max"``, or ``"act_minmax"`` for both signed extrema.
    Grouped convolutions and those with a padding mode other than ``"ZEROS"`` are skipped,
    with the reason in the report.

    If the statistics of all weights need more than *max_stats_device_bytes*, they are
    collected over several passes. The result is in host memory, where full Hessians take
    4 bytes times the squared length of the input vectors, for each group of weights with a
    common input. Input vectors are ``in_features`` long, or flattened patches for
    convolutions, and converted to ``float32`` in chunks of at most *conv_chunk_bytes*.

    With *device*, stacks of blocks run there one block at a time, so a model in host memory
    may be larger than the device. This and several passes read *batches* repeatedly, which
    then cannot be a single-use iterator. A ``DEQBlock`` is observed at its fixed point only.
    Statistics are merged over all JAX processes, which must run the same number of batches.

    Raises:
        ValueError: If inputs are not finite, moments overflow, a selected weight never runs (unless
            *allow_unobserved* is set), or more than 10% of the solves of a ``DEQBlock`` do
            not converge (unless *allow_nonconverged_deq* is set).
    """
    require_no_compute_layers(model, "collect_input_stats")
    requested = frozenset(stats)
    known = get_args(InputStatistic.__value__)
    if not requested or not requested <= set(known):
        raise ValueError(f"stats must name at least one of {known}, got {stats!r}.")
    for name, value in (
        ("max_stats_device_bytes", max_stats_device_bytes),
        ("conv_chunk_bytes", conv_chunk_bytes),
    ):
        if not is_int(value, 1):
            raise ValueError(f"{name} must be an int >= 1, got {value!r}.")

    clean_model, _ = detach_act_quant(model)
    paths = list(
        weight_projections(clean_model)
        if plan is None
        else planned_specs(model, clean_model, plan)
    )
    return observe_weights(
        model,
        fn,
        batches,
        paths,
        stats=requested,
        max_stats_device_bytes=max_stats_device_bytes,
        conv_chunk_bytes=conv_chunk_bytes,
        allow_unobserved=allow_unobserved,
        allow_nonconverged_deq=allow_nonconverged_deq,
        device=device,
    )


def observe_weights(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Batches,
    paths: Collection[str],
    *,
    topology: TracedTopology | None = None,
    stats: frozenset[str],
    max_stats_device_bytes: int = _DEFAULT_STATS_DEVICE_BYTES,
    conv_chunk_bytes: int = _DEFAULT_CONV_CHUNK_BYTES,
    allow_unobserved: bool,
    allow_nonconverged_deq: bool,
    device: Placement | None,
) -> InputStatsBundle:
    """Collect the statistics of :func:`collect_input_stats` for the weights at *paths*.

    *topology* saves a trace. It is that of *model*, or of one with other parameter values,
    for the same *paths*, and *batches* then come from :func:`trace_first_batch` too.
    """
    clean_model, _ = detach_act_quant(model)
    projections = weight_projections(clean_model)
    skip_reasons = {path: unsupported_reason(projections.get(path)) for path in paths}
    targets = [path for path, reason in skip_reasons.items() if reason is None]
    if not targets:
        raise ValueError(f"No weight to collect input statistics for: {skip_reasons}.")
    if topology is None:
        topology, batches = trace_first_batch(
            clean_model, fn, batches, weight_paths=paths
        )

    observed: dict[str, ObservedSite] = {}
    num_waves = 0

    def _keep(sites: Mapping[str, ObservedSite]) -> Mapping[str, Any]:
        nonlocal num_waves
        num_waves += 1
        for group in group_by_input({path: s.stats for path, s in sites.items()}):
            on_host = jax.tree.map(_host_array, sites[group[0]].stats)
            for path in group:
                observed[path] = dataclasses.replace(sites[path], stats=on_host)
        return {}

    _, deq_stats, fully_masked = visit_input_stats(
        clean_model,
        fn,
        batches,
        _keep,
        paths=targets,
        topology=topology,
        stats=stats,
        read_only=True,
        stream_blocks=device is not None,
        device=device,
        max_stats_device_bytes=max_stats_device_bytes,
        conv_chunk_bytes=conv_chunk_bytes,
        allow_nonconverged_deq=allow_nonconverged_deq,
    )
    unobserved = [path for path in targets if path not in observed]
    if unobserved and not allow_unobserved:
        raise ValueError(
            f"No input reached the weights {', '.join(unobserved)}. Pass "
            "allow_unobserved=True to leave them out."
        )

    renamed = physical_paths(model)
    reports = {}
    for path, reason in skip_reasons.items():
        site = observed.get(path)
        reports[path] = SiteStatsReport(
            logical_path=path,
            physical_path=renamed.get(path),
            sample_count=site.sample_count if site else 0,
            valid_mask_active=site.valid_mask_active if site else path in fully_masked,
            excluded_rows=site.excluded_rows if site else fully_masked.get(path, 0),
            zero_row_fraction=site.zero_row_fraction if site else 0.0,
            skip_reason=reason or (None if site else "unobserved"),
            macs_per_example=topology.macs_per_example.get(path),
        )
    return InputStatsBundle(
        model_digest=compute_model_value_digest(model, device=device),
        stats_requested=stats,
        shared_groups=tuple(
            group for group in topology.shared_groups if observed.keys() >= set(group)
        ),
        bridges=topology.bridges,
        sites={path: observed[path].stats for path in targets if path in observed},
        deq_stats=deq_stats,
        report=StatsCollectionReport(
            sites=reports, deq_stats=deq_stats, num_waves=num_waves
        ),
    )


__all__ = [
    "ExecutionMode",
    "InputStatistic",
    "InputStatsBundle",
    "ObservedSite",
    "SiteInputStats",
    "SiteStatsReport",
    "StatsArray",
    "StatsCollectionReport",
    "collect_input_stats",
    "group_by_input",
    "num_input_vectors",
    "observe_weights",
    "require_digest",
    "require_matching_model",
    "trace_first_batch",
    "visit_input_stats",
]
