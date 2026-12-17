"""Activation range calibration over a stream of batches, in constant memory."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from lignax.calibrate import CalibratedParams, Histogram
from loguru import logger

from meristax.core._quantize import (
    has_quantized_activations,
    require_no_compute_layers,
)
from meristax.core.layers._apply import _unwrap_layer

from ._act_plan import (
    PROJECTION_SLOTS,
    ActivationPlan,
    ActivationSite,
    install_activation_quantizers,
    locate_site,
    sites_in_block,
)
from ._bias import align_biases as _align_biases
from ._block_stream import BlockStreamUnavailable, observe_jitted, open_block_streams
from ._collector_rt import (
    MAX_ZERO_ROW_FRACTION,
    Accumulator,
    Batches,
    DEQConvergenceStats,
    HarvestError,
    add_u64,
    count_true,
    deq_convergence,
    describe_deq_stats,
    emit,
    iter_batches,
    require_replayable,
    run_batches,
    sync_accumulators,
    u64_to_int,
    validate_probe_preconditions,
    wrap_probed_deq_blocks,
)
from ._configs import ActivationCalibrationMethod, validate_range_settings
from ._placement import Placement
from ._plan import CONV_TYPES
from ._report import Report
from ._topology import trace_topology, weight_projections

type CalibrationMode = Literal["static", "learned"]


@dataclass(frozen=True)
class SiteCalibrationStats:
    """Observed range statistics and calibrated parameters for one activation site.

    ``clip_min``/``clip_max`` is the range kept by the calibration method and
    ``clipping_fraction`` the share of observed values outside it.
    ``valid_mask_active`` tells whether the model masked invalid elements at this
    site, and ``zero_row_fraction`` is the share of observed feature vectors that
    are exactly zero.
    """

    path: str
    observed: bool
    sample_count: int
    min_val: float | list[float] | None
    max_val: float | list[float] | None
    scale: float | list[float] | None
    zero_point: int | list[int] | None
    eps_clamped: bool
    clip_min: float | list[float] | None = None
    clip_max: float | list[float] | None = None
    clipping_fraction: float | None = None
    valid_mask_active: bool = False
    zero_row_fraction: float | None = None
    excluded_elements: int = 0


@dataclass(frozen=True)
class CalibrationReport(Report):
    """Structured summary returned by :func:`calibrate_activations`."""

    mode: CalibrationMode
    method: ActivationCalibrationMethod
    batches_processed: int
    sites: tuple[SiteCalibrationStats, ...]
    deq_stats: Mapping[str, DEQConvergenceStats] = field(default_factory=dict)

    def summary(self) -> str:
        """Describe the run and the sites that need attention, as plain text."""
        observed = [site for site in self.sites if site.observed]
        headline = (
            f"{self.mode} activation calibration ({self.method}): {len(observed)} of "
            f"{len(self.sites)} sites observed over {self.batches_processed} batches"
        )
        lines = [headline]
        for label, paths in (
            ("not observed", [s.path for s in self.sites if not s.observed]),
            ("scale raised to eps", [s.path for s in observed if s.eps_clamped]),
        ):
            if paths:
                lines.append(f"  {label}: {', '.join(paths)}")
        if observed:
            worst = max(observed, key=lambda site: site.clipping_fraction or 0.0)
            lines.append(
                f"  largest clipping fraction: {worst.clipping_fraction:.3g} "
                f"at {worst.path}"
            )
        return "\n".join([*lines, *describe_deq_stats(self.deq_stats)])


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _RangeStats:
    min_val: Any
    max_val: Any
    sample_count: Any
    excluded_elements: Any
    nonfinite_count: Any
    row_count: Any
    zero_row_count: Any
    masked: Any
    histogram: Histogram | None


@dataclass(frozen=True)
class _RangeReducer:
    """Extrema, counts and optionally a histogram of one site.

    ``reduce_axes`` are the negative event axes that share one scale, or ``None``
    for a single scale. ``feature_axis`` is the negative axis of feature vectors.
    Without ``max_histogram_channels``, no histogram is collected.
    """

    reduce_axes: tuple[int, ...] | None
    feature_axis: int
    max_histogram_channels: int | None

    def observe(self, x: jax.Array, valid: jax.Array | None = None) -> _RangeStats:
        x = x.astype(jnp.float32)
        masked = valid is not None
        if valid is None:
            valid = jnp.ones(x.shape, dtype=jnp.bool_)
        finite = valid & jnp.isfinite(x)

        keepdims = self.reduce_axes is not None
        axes = None
        if self.reduce_axes is not None:
            axes = (0, *(x.ndim + axis for axis in self.reduce_axes))
        histogram = None
        if self.max_histogram_channels is not None:
            histogram = Histogram.observe(
                x,
                reduce_axes=axes,
                keepdims=keepdims,
                valid_mask=valid,
                max_channels=self.max_histogram_channels,
            )
        if histogram is None:
            min_val = jnp.min(
                x, axis=axes, keepdims=keepdims, where=finite, initial=jnp.inf
            )
            max_val = jnp.max(
                x, axis=axes, keepdims=keepdims, where=finite, initial=-jnp.inf
            )
            sample_count = count_true(finite, axes, keepdims=keepdims)
        else:
            min_val, max_val = histogram.min_val, histogram.max_val
            sample_count = jnp.stack(
                (histogram.sample_count_lo, histogram.sample_count_hi), axis=-1
            )
        per_scale = (min_val, max_val, sample_count, histogram)
        if keepdims:
            # Scales have the axes of one example, without the batch axis.
            per_scale = jax.tree.map(
                lambda leaf: leaf[0] if leaf.ndim else leaf, per_scale
            )
        min_val, max_val, sample_count, histogram = per_scale

        rows = jnp.any(valid, axis=self.feature_axis)
        nonzero_rows = jnp.any(valid & (x != 0), axis=self.feature_axis)
        return _RangeStats(
            min_val=min_val,
            max_val=max_val,
            sample_count=sample_count,
            excluded_elements=count_true(~valid),
            nonfinite_count=count_true(valid & ~finite),
            row_count=count_true(rows),
            zero_row_count=count_true(rows & ~nonzero_rows),
            masked=jnp.asarray(masked),
            histogram=histogram,
        )

    def merge(self, a: _RangeStats, b: _RangeStats) -> _RangeStats:
        on_device = isinstance(a.min_val, jax.Array)
        xp = jnp if on_device else np
        histogram = None
        if a.histogram is not None and b.histogram is not None:
            histogram = (
                Histogram.merge(a.histogram, b.histogram)
                if on_device
                else Histogram.merge_host([a.histogram, b.histogram])
            )
        return _RangeStats(
            min_val=xp.minimum(a.min_val, b.min_val),
            max_val=xp.maximum(a.max_val, b.max_val),
            sample_count=add_u64(a.sample_count, b.sample_count),
            excluded_elements=add_u64(a.excluded_elements, b.excluded_elements),
            nonfinite_count=add_u64(a.nonfinite_count, b.nonfinite_count),
            row_count=add_u64(a.row_count, b.row_count),
            zero_row_count=add_u64(a.zero_row_count, b.zero_row_count),
            masked=a.masked | b.masked,
            histogram=histogram,
        )


class _RangeProbe(eqx.Module):
    """Identity module that reports the range of its input during calibration."""

    _is_calibration_probe: ClassVar[bool] = True
    path: str = eqx.field(static=True)
    reducer: _RangeReducer = eqx.field(static=True)
    sink: Callable[[Any], None] | None = eqx.field(static=True)

    def __call__(
        self, x: jax.Array, *, valid_mask: jax.Array | None = None
    ) -> jax.Array:
        limit = self.reducer.max_histogram_channels
        if limit is not None and self.reducer.reduce_axes is not None:
            channels = math.prod(
                size
                for axis, size in enumerate(x.shape, start=-x.ndim)
                if axis not in self.reducer.reduce_axes
            )
            if channels > limit:
                raise ValueError(
                    f"Site {self.path!r} needs {channels} histograms, more than "
                    f"max_histogram_channels={limit}. Raise the limit, use a "
                    "per-tensor spec, or calibrate with method='minmax'."
                )
        arrays = (x,)
        if valid_mask is not None:
            valid_mask = jnp.asarray(valid_mask, dtype=jnp.bool_)
            arrays = (x, jnp.broadcast_to(valid_mask, x.shape))
        emit(*arrays, reducer=self.reducer, tag=self.path, sink=self.sink)
        return x


def _site_reduce_axes(site: ActivationSite) -> tuple[int, ...] | None:
    """Return the negative axes that share one scale, or ``None`` for all axes."""
    levels = site.spec.encoding.scales
    if len(levels) != 1:
        raise ValueError(
            f"calibrate_activations supports single-level scale encodings only; "
            f"site {site.path!r} has {len(levels)} levels."
        )
    granularity = levels[0].granularity
    if not isinstance(granularity, (lignax.Tensor, lignax.Channel)):
        raise ValueError(
            f"calibrate_activations does not support {type(granularity).__name__} "
            f"granularity at site {site.path!r}; use Tensor() or Channel(...)."
        )
    return granularity.reduce_axes


def _site_feature_axis(model: eqx.Module, site: ActivationSite) -> int:
    _, module = locate_site(model, site)
    if site.kind in PROJECTION_SLOTS:
        layer = _unwrap_layer(module)
        if isinstance(layer, CONV_TYPES):
            return -layer.num_spatial_dims - 1
    return -1


def _observed_values(
    stats: _RangeStats, site: ActivationSite
) -> Histogram | np.ndarray:
    """Return what is known of the values at *site*, to calibrate on."""
    if stats.histogram is not None:
        return stats.histogram
    # The two extrema calibrate to the same range as all observed values.
    bounds = (stats.min_val, stats.max_val)
    reduce_axes = _site_reduce_axes(site)
    if reduce_axes is None:
        return np.stack(bounds)
    return np.concatenate(bounds, axis=reduce_axes[0])


@functools.partial(
    jax.jit, static_argnames=("spec", "method", "percentile", "num_candidates")
)
def _solve_range(
    values: Histogram | jax.Array,
    spec: lignax.QSpec,
    *,
    method: ActivationCalibrationMethod,
    percentile: float,
    num_candidates: int,
) -> tuple[CalibratedParams, jax.Array]:
    """Return the calibrated range, and whether some scale had to keep the observed one.

    The calibrated range of values that are nearly always zero may be empty, which would
    clip all the others away.
    """
    observed = lignax.calibrate.minmax(values, spec)
    if method == "minmax":
        return observed, jnp.asarray(False)
    if method == "percentile":
        params = lignax.calibrate.percentile(values, spec, percentile=percentile)
    else:
        params = lignax.calibrate.mse(values, spec, num_candidates=num_candidates)
    is_empty = (
        params.diagnostics.degenerate_fallback
        & ~observed.diagnostics.degenerate_fallback
    )
    leaves, treedef = jax.tree.flatten(params)
    leaves = [
        jnp.where(is_empty, whole, clipped)
        for whole, clipped in zip(jax.tree.leaves(observed), leaves, strict=True)
    ]
    return jax.tree.unflatten(treedef, leaves), jnp.any(is_empty)


def _build_quantizer(
    params: CalibratedParams, spec: lignax.QSpec, mode: CalibrationMode
) -> tuple[Any, np.ndarray, np.ndarray | None]:
    """Return the quantizer with its scale and integer zero point on the host."""
    if mode == "static":
        quantizer = params.to_static_quantizer(spec)
        scale, zero_point = quantizer.scale, quantizer.zero_point
    else:
        if not isinstance(spec.range, lignax.Learned):
            symmetric = spec.encoding.scales[0].symmetric
            spec = dataclasses.replace(
                spec, range=lignax.Learned(init="absmax" if symmetric else "minmax")
            )
        quantizer = params.to_learned_quantizer(spec)
        scale, zero_point = quantizer.scale(), quantizer.zero_point()
    return (
        quantizer,
        np.asarray(scale, dtype=np.float32),
        None if zero_point is None else np.rint(np.asarray(zero_point)),
    )


def _to_numbers[T: (int, float)](values: Any, kind: type[T]) -> T | list[T]:
    flat = [kind(value) for value in np.ravel(values)]
    return flat if np.ndim(values) else flat[0]


def _install_probes[M: eqx.Module](
    model: M,
    accumulators: Mapping[ActivationSite, Accumulator],
    *,
    use_callbacks: bool = True,
) -> M:
    """Observe the sites of *model*, without callbacks for use under ``harvest``."""
    return install_activation_quantizers(
        model,
        tuple(
            (
                site,
                _RangeProbe(
                    site.path,
                    accumulator.reducer,
                    accumulator.update if use_callbacks else None,
                ),
            )
            for site, accumulator in accumulators.items()
        ),
    )


def _observe_block_stacks(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Batches,
    accumulators: Mapping[ActivationSite, Accumulator],
    *,
    device: Placement,
) -> tuple[int, set[ActivationSite]]:
    """Observe the sites inside block stacks, running one block at a time on *device*.

    Returns the number of batches and the observed sites. Those that only a pass through
    the whole model can reach are left out.
    """
    sample_batch = next(iter_batches(batches), None)
    if sample_batch is None:
        return 0, set()
    trunks = trace_topology(
        model, fn, sample_batch, weight_paths=weight_projections(model)
    ).trunks

    num_batches, observed = 0, set()
    for trunk in trunks:
        # Sites are named relative to their block, so that equal blocks compile once.
        blocks: list[dict[ActivationSite, Accumulator]] = []
        sites = set()
        for block_path in trunk.block_paths:
            local_sites = sites_in_block(accumulators, block_path)
            blocks.append(
                {local: accumulators[site] for site, local in local_sites.items()}
            )
            sites |= local_sites.keys()
        if not sites:
            continue
        try:
            with open_block_streams((model,), fn, batches, trunk, device=device) as (
                stream,
            ):
                for k, block_accumulators in enumerate(blocks):
                    block = _install_probes(
                        stream.load(k), block_accumulators, use_callbacks=False
                    )
                    for i in range(stream.num_batches):
                        output, stats = observe_jitted(block, stream.inputs(k, i))
                        stream.advance(k, i, output)
                        for site, accumulator in block_accumulators.items():
                            if site.path in stats:
                                accumulator.update(stats[site.path])
                num_batches = stream.num_batches
        except (BlockStreamUnavailable, HarvestError) as exc:
            logger.warning(f"Calibrating {trunk.path!r} with the whole model: {exc}")
            for block_accumulators in blocks:
                for accumulator in block_accumulators.values():
                    accumulator.value = None
            continue
        observed |= sites
    return num_batches, observed


def _site_result(
    site: ActivationSite,
    stats: _RangeStats,
    *,
    mode: CalibrationMode,
    method: ActivationCalibrationMethod,
    percentile: float,
    num_candidates: int,
) -> tuple[Any, SiteCalibrationStats]:
    """Return the quantizer of an observed site and its report entry."""
    params, kept_observed = _solve_range(
        _observed_values(stats, site),
        site.spec,
        method=method,
        percentile=percentile,
        num_candidates=num_candidates,
    )
    if kept_observed:
        logger.warning(
            f"Nearly all values at {site.path!r} are zero, so method={method!r} would "
            "clip all the others. The whole observed range is kept where this happens."
        )
    quantizer, scale, zero_point = _build_quantizer(params, site.spec, mode)

    counts = u64_to_int(stats.sample_count)
    min_val = _to_numbers(stats.min_val, float)
    max_val = _to_numbers(stats.max_val, float)
    if method == "minmax":
        clip_min, clip_max, clipping_fraction = min_val, max_val, 0.0
    else:
        clip_min = _to_numbers(params.r_min, float)
        clip_max = _to_numbers(params.r_max, float)
        clipping_fraction = float(
            np.average(params.diagnostics.clipping_fraction, weights=counts)
        )
    masked = bool(stats.masked)
    zero_rows = int(u64_to_int(stats.zero_row_count))
    zero_row_fraction = zero_rows / int(u64_to_int(stats.row_count))
    if not masked and zero_row_fraction > MAX_ZERO_ROW_FRACTION:
        logger.warning(
            f"{zero_row_fraction:.0%} of the feature vectors at {site.path!r} are "
            "exactly zero. If they are padding, calibrate on unpadded inputs: "
            "they widen no range, but they bias histogram-based methods."
        )
    return quantizer, SiteCalibrationStats(
        path=site.path,
        observed=True,
        sample_count=int(np.sum(counts)),
        min_val=min_val,
        max_val=max_val,
        scale=_to_numbers(scale, float),
        zero_point=None if zero_point is None else _to_numbers(zero_point, int),
        eps_clamped=bool(np.any(params.diagnostics.eps_clamped)),
        clip_min=clip_min,
        clip_max=clip_max,
        clipping_fraction=clipping_fraction,
        valid_mask_active=masked,
        excluded_elements=int(u64_to_int(stats.excluded_elements)),
        zero_row_fraction=zero_row_fraction,
    )


def plan_calibration(
    model: eqx.Module,
    plan: ActivationPlan,
    *,
    mode: CalibrationMode,
    method: ActivationCalibrationMethod,
    percentile: float,
    num_candidates: int,
    max_histogram_channels: int,
) -> dict[ActivationSite, Accumulator]:
    """Return what observes each site of *plan*, after checks that need no data.

    The arguments are those of :func:`calibrate_activations`.
    """
    if not isinstance(plan, ActivationPlan):
        raise TypeError(f"plan must be an ActivationPlan, got {type(plan).__name__}.")
    if not plan.sites:
        raise ValueError("ActivationPlan has no sites.")
    if mode not in ("static", "learned"):
        raise ValueError(f"mode must be 'static' or 'learned', got {mode!r}.")
    validate_range_settings(
        method=method,
        percentile=percentile,
        num_candidates=num_candidates,
        max_histogram_channels=max_histogram_channels,
    )
    if has_quantized_activations(model):
        raise ValueError(
            "calibrate_activations expects a model without active activation quantizers; "
            "call meristax.quantize.strip_activations(model) first."
        )

    accumulators: dict[ActivationSite, Accumulator] = {}
    for site in plan.sites:
        if site.spec.rounding == "stochastic":
            raise ValueError(
                f"Stochastic activation rounding is not supported at {site.path!r}."
            )
        reducer = _RangeReducer(
            reduce_axes=_site_reduce_axes(site),
            feature_axis=_site_feature_axis(model, site),
            max_histogram_channels=(
                None if method == "minmax" else max_histogram_channels
            ),
        )
        accumulators[site] = Accumulator(site.path, reducer)
    validate_probe_preconditions(_install_probes(model, accumulators))
    return accumulators


def calibrate_activations[M: eqx.Module](
    model: M,
    plan: ActivationPlan,
    fn: Callable[..., Any],
    batches: Iterable[Any] | Callable[[], Iterable[Any]],
    *,
    mode: CalibrationMode = "static",
    method: ActivationCalibrationMethod = "minmax",
    percentile: float = 99.99,
    num_candidates: int = 100,
    max_histogram_channels: int = 4096,
    allow_unobserved: bool = False,
    allow_nonconverged_deq: bool = False,
    align_biases: bool = True,
    device: Placement | None = None,
) -> tuple[M, CalibrationReport]:
    """Stream *batches* through *model* to calibrate static or learned activation quantizers.

    Each element of *batches* that is a plain ``tuple`` is unpacked as
    ``fn(probed_model, *batch)``; any other batch object (such as a single array
    or structured input) is passed as ``fn(probed_model, batch)``. *fn* is not
    wrapped in ``jax.jit`` internally, allowing callers to JIT constant-shape
    workloads while keeping dynamic/static-arg models cache-friendly.

    ``method="minmax"`` keeps the full observed range. ``"percentile"`` keeps the
    central *percentile* percent of the values, and ``"mse"`` picks the range with
    the smallest quantization error among *num_candidates*. Both read a histogram
    that a single pass collects, with one row per scale of a site, up to
    *max_histogram_channels*. Observations are merged over all JAX processes, which
    must run the same number of batches.

    With ``mode="static"`` and *align_biases*, the result goes through
    :func:`meristax.quantize.align_biases`, so that integer kernels and the
    floating-point model add the same bias. Learned quantizers keep training
    their scales, so ``mode="learned"`` leaves the biases alone.

    A ``DEQBlock`` is observed at its fixed point only. Calibration fails if more
    than 10% of its solves do not converge, unless *allow_nonconverged_deq* is set.

    With *device*, stacks of blocks run there one block at a time, so a model in host
    memory may be larger than the device. This reads *batches* several times, so they
    cannot be a single-use iterator. The other sites are observed by calling *fn* on the
    model where it is, and the returned model stays there.
    """
    require_no_compute_layers(model, "calibrate_activations")
    accumulators = plan_calibration(
        model,
        plan,
        mode=mode,
        method=method,
        percentile=percentile,
        num_candidates=num_candidates,
        max_histogram_channels=max_histogram_channels,
    )
    if device is not None:
        require_replayable(batches)

    batches_processed, observed = 0, set()
    if device is not None:
        batches_processed, observed = _observe_block_stacks(
            model, fn, batches, accumulators, device=device
        )
    deq_accumulators: tuple[Accumulator, ...] = ()
    remaining = {
        site: acc for site, acc in accumulators.items() if site not in observed
    }
    if remaining:
        probed_model, deq_accumulators = wrap_probed_deq_blocks(
            model, _install_probes(model, remaining)
        )
        batches_processed = run_batches(fn, probed_model, batches)
    sync_accumulators((*accumulators.values(), *deq_accumulators))
    deq_stats = deq_convergence(
        deq_accumulators, allow_nonconverged=allow_nonconverged_deq
    )

    nonfinite_sites = [
        acc.path
        for acc in accumulators.values()
        if acc.value is not None and u64_to_int(acc.value.nonfinite_count) > 0
    ]
    if nonfinite_sites:
        raise ValueError(
            "Calibration observed non-finite (NaN/Inf) activations at site(s): "
            + ", ".join(nonfinite_sites)
        )

    unobserved_sites = {
        acc.path
        for acc in accumulators.values()
        if acc.value is None or not np.all(u64_to_int(acc.value.sample_count) > 0)
    }
    if unobserved_sites and not allow_unobserved:
        raise ValueError(
            "Calibration did not observe all planned activation sites "
            f"(batches_processed={batches_processed}): "
            + ", ".join(sorted(unobserved_sites))
            + ". Pass allow_unobserved=True to leave unvisited sites unwrapped."
        )

    quantizers: list[tuple[ActivationSite, Any]] = []
    site_stats: list[SiteCalibrationStats] = []
    for site, accumulator in accumulators.items():
        stats = accumulator.value
        if site.path in unobserved_sites:
            counts = 0 if stats is None else u64_to_int(stats.sample_count)
            entry = SiteCalibrationStats(
                path=site.path,
                observed=False,
                sample_count=int(np.sum(counts)),
                min_val=None,
                max_val=None,
                scale=None,
                zero_point=None,
                eps_clamped=False,
                valid_mask_active=stats is not None and bool(stats.masked),
                excluded_elements=0
                if stats is None
                else int(u64_to_int(stats.excluded_elements)),
            )
        else:
            quantizer, entry = _site_result(
                site,
                stats,
                mode=mode,
                method=method,
                percentile=percentile,
                num_candidates=num_candidates,
            )
            quantizers.append((site, quantizer))
        site_stats.append(entry)

    calibrated_model = (
        install_activation_quantizers(model, tuple(quantizers)) if quantizers else model
    )
    if mode == "static" and align_biases:
        calibrated_model = _align_biases(calibrated_model)
    report = CalibrationReport(
        mode=mode,
        method=method,
        batches_processed=batches_processed,
        sites=tuple(site_stats),
        deq_stats=deq_stats,
    )
    return calibrated_model, report


__all__ = [
    "CalibrationReport",
    "SiteCalibrationStats",
    "calibrate_activations",
    "plan_calibration",
]
