"""Streaming O(1)-memory activation calibration using public-API JAX debug effects."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.extend.core
import jax.numpy as jnp
import lignax
import numpy as np
from jax.interpreters import batching, mlir

from meristax.core._quantize import has_quantized_activations

from ._act_plan import (
    ActivationPlan,
    ActivationSite,
    _install_activation_quantizers,
)
from ._bias import align_biases as _align_biases
from ._resolve import call_resolved

type CalibrationMode = Literal["static", "learned"]
type CalibrationMethod = Literal["minmax"]

# Obtain JAX's DebugEffect strictly through public APIs (zero jax._src imports).
_DEBUG_EFFECTS = jax.make_jaxpr(
    lambda: jax.debug.callback(lambda: None, ordered=False)
)().effects

_calibration_emit_p = jax.extend.core.Primitive("meristax_calibration_emit")
_calibration_emit_p.multiple_results = True

_UINT32_MAX = np.uint32(0xFFFFFFFF)
_UINT32_MAX_F32 = np.float32(4294967295.0)


def _saturating_u32_sum(arr: jax.Array, *, axis: int) -> jax.Array:
    raw = jnp.sum(arr, axis=axis, dtype=jnp.uint32)
    approx = jnp.sum(arr.astype(jnp.float32), axis=axis)
    return jnp.where(approx >= _UINT32_MAX_F32, _UINT32_MAX, raw)


def _saturating_u32_mul(arr: jax.Array, factor: int) -> jax.Array:
    if factor <= 0:
        return jnp.zeros_like(arr, dtype=jnp.uint32)
    raw = arr.astype(jnp.uint32) * jnp.asarray(factor, dtype=jnp.uint32)
    approx = arr.astype(jnp.float32) * np.float32(factor)
    return jnp.where(approx >= _UINT32_MAX_F32, _UINT32_MAX, raw)


def _calibration_emit_impl(
    r_min: jax.Array,
    r_max: jax.Array,
    sample_count: jax.Array,
    nonfinite_count: jax.Array,
    *,
    callback: Callable[..., None],
) -> tuple[()]:
    jax.debug.callback(
        callback, r_min, r_max, sample_count, nonfinite_count, ordered=False
    )
    return ()


def _calibration_emit_abstract_eval(
    r_min: Any,
    r_max: Any,
    sample_count: Any,
    nonfinite_count: Any,
    *,
    callback: Callable[..., None],
) -> tuple[list[Any], Any]:
    del r_min, r_max, sample_count, nonfinite_count, callback
    return [], _DEBUG_EFFECTS


def _calibration_emit_batcher(
    batched_args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    batch_dims: tuple[int | None, int | None, int | None, int | None],
    *,
    callback: Callable[..., None],
) -> tuple[tuple[()], tuple[()]]:
    r_min, r_max, sample_count, nonfinite_count = batched_args
    d_min, d_max, d_cnt, d_nf = batch_dims

    batch_size: int | None = None
    for arg, dim in zip(batched_args, batch_dims, strict=True):
        if dim is not None:
            batch_size = int(arg.shape[dim])
            break

    if d_min is not None:
        r_min = jnp.min(r_min, axis=d_min, initial=jnp.inf)
    if d_max is not None:
        r_max = jnp.max(r_max, axis=d_max, initial=-jnp.inf)
    if d_cnt is not None:
        sample_count = _saturating_u32_sum(sample_count, axis=d_cnt)
    elif batch_size is not None:
        sample_count = _saturating_u32_mul(sample_count, batch_size)
    if d_nf is not None:
        nonfinite_count = _saturating_u32_sum(nonfinite_count, axis=d_nf)
    elif batch_size is not None:
        nonfinite_count = _saturating_u32_mul(nonfinite_count, batch_size)

    _calibration_emit_p.bind(
        r_min, r_max, sample_count, nonfinite_count, callback=callback
    )
    return (), ()


_calibration_emit_p.def_impl(_calibration_emit_impl)
_calibration_emit_p.def_effectful_abstract_eval(_calibration_emit_abstract_eval)
mlir.register_lowering(
    _calibration_emit_p,
    mlir.lower_fun(_calibration_emit_impl, multiple_results=True),
)
batching.primitive_batchers[_calibration_emit_p] = _calibration_emit_batcher


@dataclass(frozen=True)
class SiteCalibrationStats:
    """Observed range statistics and calibrated parameters for one activation site."""

    path: str
    observed: bool
    sample_count: int
    min_val: float | list[float] | None
    max_val: float | list[float] | None
    scale: float | list[float] | None
    zero_point: int | list[int] | None
    eps_clamped: bool


@dataclass(frozen=True)
class CalibrationReport:
    """Structured summary returned by :func:`calibrate_activations`."""

    mode: CalibrationMode
    method: CalibrationMethod
    batches_processed: int
    sites: tuple[SiteCalibrationStats, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this report."""
        return {
            "mode": self.mode,
            "method": self.method,
            "batches_processed": self.batches_processed,
            "sites": [dataclasses.asdict(site) for site in self.sites],
        }


class _CalibrationProbe(eqx.Module):
    """Non-mutating on-device range observer installed temporarily during calibration."""

    _is_calibration_probe: ClassVar[bool] = True
    reduce_axes: tuple[int, ...] | None = eqx.field(static=True)
    keepdims: bool = eqx.field(static=True)
    callback: Callable[..., None] = eqx.field(static=True)

    def __call__(
        self,
        x: jax.Array,
        *,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        x_f32 = x.astype(jnp.float32)
        if self.reduce_axes is None:
            axes: tuple[int, ...] | None = None
        else:
            axes = tuple(
                sorted(
                    axis if axis >= 0 else x_f32.ndim + axis
                    for axis in self.reduce_axes
                )
            )

        is_finite = jnp.isfinite(x_f32)
        if valid_mask is None:
            valid = jnp.ones(x_f32.shape, dtype=jnp.bool_)
        else:
            valid = jnp.broadcast_to(
                jnp.asarray(valid_mask, dtype=jnp.bool_), x_f32.shape
            )

        valid_finite = valid & is_finite
        nonfinite_count = jnp.sum(
            (valid & ~is_finite).astype(jnp.uint32), dtype=jnp.uint32
        )
        sample_count = jnp.sum(
            valid_finite.astype(jnp.uint32),
            axis=axes,
            keepdims=self.keepdims,
            dtype=jnp.uint32,
        )
        r_min = jnp.min(
            jnp.where(valid_finite, x_f32, jnp.inf),
            axis=axes,
            keepdims=self.keepdims,
            initial=jnp.inf,
        )
        r_max = jnp.max(
            jnp.where(valid_finite, x_f32, -jnp.inf),
            axis=axes,
            keepdims=self.keepdims,
            initial=-jnp.inf,
        )
        _calibration_emit_p.bind(
            r_min, r_max, sample_count, nonfinite_count, callback=self.callback
        )
        return x


class _SiteAccumulator:
    """Host-side running min/max/count accumulator for a single calibration site."""

    __slots__ = ("nonfinite_count", "r_max", "r_min", "sample_count")

    def __init__(self) -> None:
        self.r_min: np.ndarray | None = None
        self.r_max: np.ndarray | None = None
        self.sample_count: np.ndarray | None = None
        self.nonfinite_count: int = 0

    def update(
        self,
        r_min: Any,
        r_max: Any,
        sample_count: Any,
        nonfinite_count: Any,
    ) -> None:
        min_arr = np.asarray(r_min, dtype=np.float32)
        max_arr = np.asarray(r_max, dtype=np.float32)
        cnt_arr = np.asarray(sample_count, dtype=np.int64)
        self.nonfinite_count += int(np.asarray(nonfinite_count))

        if self.sample_count is None or self.r_min is None or self.r_max is None:
            self.sample_count = cnt_arr.copy()
            self.r_min = np.asarray(
                np.where(cnt_arr > 0, min_arr, np.float32(np.inf)), dtype=np.float32
            )
            self.r_max = np.asarray(
                np.where(cnt_arr > 0, max_arr, np.float32(-np.inf)), dtype=np.float32
            )
            return

        if min_arr.shape != self.r_min.shape:
            raise ValueError(
                f"Calibration site shape changed across batches: "
                f"{self.r_min.shape} vs {min_arr.shape}."
            )
        has_obs = cnt_arr > 0
        self.sample_count = self.sample_count + cnt_arr
        self.r_min = np.asarray(
            np.where(has_obs, np.minimum(self.r_min, min_arr), self.r_min),
            dtype=np.float32,
        )
        self.r_max = np.asarray(
            np.where(has_obs, np.maximum(self.r_max, max_arr), self.r_max),
            dtype=np.float32,
        )


def _probe_reduction_for_spec(
    spec: lignax.QSpec, *, site_path: str
) -> tuple[tuple[int, ...] | None, bool]:
    if len(spec.encoding.scales) != 1:
        raise ValueError(
            f"calibrate_activations supports single-level scale encodings only; "
            f"site {site_path!r} has {len(spec.encoding.scales)} levels."
        )
    gran = spec.encoding.scales[0].granularity
    if isinstance(gran, lignax.Tensor):
        if gran.reduce_axes is None:
            return None, False
        return tuple(gran.reduce_axes), True
    if isinstance(gran, lignax.Channel):
        return tuple(gran.reduce_axes), True
    raise ValueError(
        f"calibrate_activations does not support {type(gran).__name__} granularity "
        f"at site {site_path!r}; use Tensor() or Channel(...)."
    )


def _format_float_stat(arr: np.ndarray) -> float | list[float]:
    if arr.ndim == 0:
        return float(arr)
    return arr.reshape(-1).astype(float).tolist()


def _format_int_stat(arr: np.ndarray | None) -> int | list[int] | None:
    if arr is None:
        return None
    if arr.ndim == 0:
        return int(arr)
    return arr.reshape(-1).astype(int).tolist()


def _compute_eps_clamped(
    r_min: np.ndarray, r_max: np.ndarray, spec: lignax.QSpec
) -> bool:
    fmt = spec.encoding.format
    lvl = spec.encoding.scales[0]
    if lvl.symmetric:
        raw_s = np.maximum(np.abs(r_min), np.abs(r_max)) / float(fmt.qmax)
    else:
        r_min_z = np.minimum(r_min, np.float32(0.0))
        r_max_z = np.maximum(r_max, np.float32(0.0))
        span = float(fmt.qmax - fmt.qmin)
        raw_s = r_max_z / span - r_min_z / span
    return bool(np.any((raw_s > 0.0) & (raw_s < float(spec.eps))))


def _sync_accumulators_multihost(
    accumulators: list[_SiteAccumulator],
) -> None:
    if jax.process_count() <= 1:
        return
    from jax.experimental import multihost_utils

    max_ndim = 8
    local_observed = jnp.asarray(
        [acc.sample_count is not None for acc in accumulators], dtype=jnp.bool_
    )
    all_observed = np.asarray(multihost_utils.process_allgather(local_observed))
    if all_observed.ndim == 1:
        all_observed = all_observed[None, :]

    for idx, acc in enumerate(accumulators):
        if not bool(np.any(all_observed[:, idx])):
            continue

        if acc.sample_count is not None:
            local_ndim = acc.sample_count.ndim
            padded_shape = list(acc.sample_count.shape) + [0] * (max_ndim - local_ndim)
        else:
            local_ndim = -1
            padded_shape = [0] * max_ndim

        shape_meta = jnp.asarray([local_ndim, *padded_shape], dtype=jnp.int32)
        all_meta = np.asarray(multihost_utils.process_allgather(shape_meta))
        if all_meta.ndim == 1:
            all_meta = all_meta[None, :]
        valid_rows = all_meta[all_meta[:, 0] >= 0]
        ndim = int(valid_rows[0, 0])
        shape = tuple(int(d) for d in valid_rows[0, 1 : 1 + ndim])

        if acc.sample_count is not None:
            loc_min = jnp.asarray(acc.r_min, dtype=jnp.float32)
            loc_max = jnp.asarray(acc.r_max, dtype=jnp.float32)
            cnt_u64 = np.asarray(acc.sample_count, dtype=np.uint64)
            loc_cnt = jnp.stack(
                [
                    jnp.asarray(cnt_u64 & np.uint64(0xFFFFFFFF), dtype=jnp.uint32),
                    jnp.asarray(cnt_u64 >> np.uint64(32), dtype=jnp.uint32),
                ],
                axis=-1,
            )
        else:
            loc_min = jnp.full(shape, jnp.inf, dtype=jnp.float32)
            loc_max = jnp.full(shape, -jnp.inf, dtype=jnp.float32)
            loc_cnt = jnp.zeros((*shape, 2), dtype=jnp.uint32)
        nf_u64 = np.uint64(acc.nonfinite_count)
        loc_nf = jnp.asarray(
            [nf_u64 & np.uint64(0xFFFFFFFF), nf_u64 >> np.uint64(32)],
            dtype=jnp.uint32,
        )

        g_min = np.asarray(multihost_utils.process_allgather(loc_min), dtype=np.float32)
        g_max = np.asarray(multihost_utils.process_allgather(loc_max), dtype=np.float32)
        g_cnt_u32 = np.asarray(
            multihost_utils.process_allgather(loc_cnt), dtype=np.int64
        )
        g_nf_u32 = np.asarray(multihost_utils.process_allgather(loc_nf), dtype=np.int64)
        g_cnt = (g_cnt_u32[..., 1] << 32) | g_cnt_u32[..., 0]
        g_nf = (g_nf_u32[..., 1] << 32) | g_nf_u32[..., 0]

        acc.r_min = np.min(g_min, axis=0)
        acc.r_max = np.max(g_max, axis=0)
        acc.sample_count = np.sum(g_cnt, axis=0)
        acc.nonfinite_count = int(np.sum(g_nf))


def calibrate_activations[M: eqx.Module](
    model: M,
    plan: ActivationPlan,
    fn: Callable[..., Any],
    batches: Iterable[Any],
    *,
    mode: CalibrationMode = "static",
    method: CalibrationMethod = "minmax",
    allow_unobserved: bool = False,
    align_biases: bool = True,
) -> tuple[M, CalibrationReport]:
    """Stream *batches* through *model* to calibrate static or learned activation quantizers.

    Each element of *batches* that is a plain ``tuple`` is unpacked as
    ``fn(probed_model, *batch)``; any other batch object (such as a single array
    or structured input) is passed as ``fn(probed_model, batch)``. *fn* is not
    wrapped in ``jax.jit`` internally, allowing callers to JIT constant-shape
    workloads while keeping dynamic/static-arg models cache-friendly.

    With ``mode="static"`` and *align_biases*, the result goes through
    :func:`meristax.quantize.align_biases`, so that integer kernels and the
    floating-point model add the same bias. Learned quantizers keep training
    their scales, so ``mode="learned"`` leaves the biases alone.
    """
    if not isinstance(plan, ActivationPlan):
        raise TypeError(f"plan must be an ActivationPlan, got {type(plan).__name__}.")
    if not plan.sites:
        raise ValueError("ActivationPlan has no sites.")
    if mode not in ("static", "learned"):
        raise ValueError(f"mode must be 'static' or 'learned', got {mode!r}.")
    if method != "minmax":
        raise ValueError(
            f"Unsupported calibration method {method!r}; supported methods: ('minmax',)."
        )
    if has_quantized_activations(model):
        raise ValueError(
            "calibrate_activations expects a model without active activation quantizers; "
            "call meristax.quantize.strip_activations(model) first."
        )

    accumulators: list[_SiteAccumulator] = []
    site_probes: list[tuple[ActivationSite, _CalibrationProbe]] = []
    for site in plan.sites:
        if site.spec.rounding == "stochastic":
            raise ValueError(
                f"Stochastic activation rounding is not supported at {site.path!r}."
            )
        reduce_axes, keepdims = _probe_reduction_for_spec(
            site.spec, site_path=site.path
        )
        acc = _SiteAccumulator()
        accumulators.append(acc)
        probe = _CalibrationProbe(
            reduce_axes=reduce_axes,
            keepdims=keepdims,
            callback=acc.update,
        )
        site_probes.append((site, probe))

    probed_model = _install_activation_quantizers(model, tuple(site_probes))

    batches_processed = 0
    for batch in batches:
        batches_processed += 1
        try:
            if type(batch) is tuple:
                out = call_resolved(probed_model, lambda m, b=batch: fn(m, *b))
            else:
                out = call_resolved(probed_model, lambda m, b=batch: fn(m, b))
        except (TypeError, ValueError, RuntimeError) as exc:
            msg = str(exc)
            if any(tok in msg.lower() for tok in ("key", "prng", "dropout")):
                raise type(exc)(
                    f"{msg} (Hint: pass inference=True inside the calibration fn "
                    "so dropout/stochastic-depth modules do not require a PRNG key.)"
                ) from exc
            raise
        jax.block_until_ready(out)

    jax.effects_barrier()
    _sync_accumulators_multihost(accumulators)

    nonfinite_sites = [
        site.path
        for site, acc in zip(plan.sites, accumulators, strict=True)
        if acc.nonfinite_count > 0
    ]
    if nonfinite_sites:
        raise ValueError(
            "Calibration observed non-finite (NaN/Inf) activations at site(s): "
            + ", ".join(nonfinite_sites)
        )

    unobserved_sites = [
        site.path
        for site, acc in zip(plan.sites, accumulators, strict=True)
        if acc.sample_count is None or not bool(np.all(acc.sample_count > 0))
    ]
    if unobserved_sites and not allow_unobserved:
        raise ValueError(
            "Calibration did not observe all planned activation sites "
            f"(batches_processed={batches_processed}): "
            + ", ".join(unobserved_sites)
            + ". Pass allow_unobserved=True to leave unvisited sites unwrapped."
        )

    installed_pairs: list[tuple[ActivationSite, Any]] = []
    site_stats: list[SiteCalibrationStats] = []

    for site, acc in zip(plan.sites, accumulators, strict=True):
        observed = acc.sample_count is not None and bool(np.all(acc.sample_count > 0))
        if not observed:
            total_cnt = (
                int(np.sum(acc.sample_count)) if acc.sample_count is not None else 0
            )
            site_stats.append(
                SiteCalibrationStats(
                    path=site.path,
                    observed=False,
                    sample_count=total_cnt,
                    min_val=None,
                    max_val=None,
                    scale=None,
                    zero_point=None,
                    eps_clamped=False,
                )
            )
            continue

        assert (
            acc.r_min is not None
            and acc.r_max is not None
            and acc.sample_count is not None
        )
        r_min_j = jnp.asarray(acc.r_min, dtype=jnp.float32)
        r_max_j = jnp.asarray(acc.r_max, dtype=jnp.float32)
        eps_clamped = _compute_eps_clamped(acc.r_min, acc.r_max, site.spec)

        if mode == "static":
            static_spec = (
                site.spec
                if isinstance(site.spec.range, lignax.Fixed)
                else dataclasses.replace(site.spec, range=lignax.fixed)
            )
            quantizer: Any = lignax.StaticQuantizer.from_range(
                r_min_j, r_max_j, static_spec
            )
            scale_arr = np.asarray(quantizer.scale, dtype=np.float32)
            zp_arr = (
                None
                if quantizer.zero_point is None
                else np.asarray(quantizer.zero_point)
            )
        else:
            learned_spec = (
                site.spec
                if isinstance(site.spec.range, lignax.Learned)
                else dataclasses.replace(
                    site.spec,
                    range=lignax.Learned(
                        init=(
                            "absmax"
                            if site.spec.encoding.scales[0].symmetric
                            else "minmax"
                        )
                    ),
                )
            )
            quantizer = lignax.LearnedQuantizer.from_range(
                r_min_j, r_max_j, learned_spec
            )
            scale_arr = np.asarray(quantizer.scale(), dtype=np.float32)
            raw_zp = quantizer.zero_point()
            zp_arr = (
                None if raw_zp is None else np.rint(np.asarray(raw_zp)).astype(np.int64)
            )

        installed_pairs.append((site, quantizer))
        site_stats.append(
            SiteCalibrationStats(
                path=site.path,
                observed=True,
                sample_count=int(np.sum(acc.sample_count)),
                min_val=_format_float_stat(acc.r_min),
                max_val=_format_float_stat(acc.r_max),
                scale=_format_float_stat(scale_arr),
                zero_point=_format_int_stat(zp_arr),
                eps_clamped=eps_clamped,
            )
        )

    calibrated_model = (
        _install_activation_quantizers(model, tuple(installed_pairs))
        if installed_pairs
        else model
    )
    if mode == "static" and align_biases:
        calibrated_model = _align_biases(calibrated_model)
    report = CalibrationReport(
        mode=mode,
        method=method,
        batches_processed=batches_processed,
        sites=tuple(site_stats),
    )
    return calibrated_model, report


__all__ = [
    "CalibrationReport",
    "SiteCalibrationStats",
    "calibrate_activations",
]
