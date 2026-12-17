"""Moving channel scales and shifts between layers, without changing what a model computes."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from lignax.ptq import InputStats
from loguru import logger

from meristax.core._quantize import (
    has_quantized_activations,
    require_no_compute_layers,
)

from ._collector_rt import Batches
from ._configs import MigrationConfig, MigrationMethod
from ._input_stats import (
    InputStatistic,
    InputStatsBundle,
    SiteInputStats,
    StatsArray,
    group_by_input,
    num_input_vectors,
    observe_weights,
    require_digest,
)
from ._paths import (
    compute_model_value_digest,
    detach_act_quant,
    node_at,
    planned_specs,
    with_leaves,
)
from ._placement import Placement, place_like, place_tree
from ._plan import count_reasons, round_to_nearest, weight_plan
from ._report import Report
from ._topology import (
    BridgeMigrationEntry,
    ScaleBridge,
    TracedTopology,
    survey_model,
    unsupported_reason,
    with_endpoint_checks,
)

_NEEDED_STATISTIC: dict[str, InputStatistic] = {
    "smoothquant": "act_abs_max",
    "awq": "hessian_full",
    "repq_ln": "act_minmax",
}


@dataclass(frozen=True)
class MigrationReport(Report):
    """Outcome of :func:`migrate_scales` for each scale bridge of the model.

    The digests identify the parameter values before and after. Deltas and cached features
    of one set of values do not fit the other.
    """

    method: str
    bridges: tuple[BridgeMigrationEntry, ...]
    model_digest_before: str
    model_digest_after: str

    def summary(self) -> str:
        """Describe the migrated and skipped bridges as plain text."""
        migrated = [entry for entry in self.bridges if entry.status == "migrated"]
        lines = [
            f"{self.method}: migrated {len(migrated)} of {len(self.bridges)} bridges"
        ]
        for entry in self.bridges:
            outcome = entry.skip_reason
            if entry.status == "migrated":
                outcome = f"scales {entry.scale_min:.3g} to {entry.scale_max:.3g}"
                if entry.num_clamped_channels:
                    outcome += f", {entry.num_clamped_channels} clamped"
                if entry.shift_folded:
                    outcome += ", with shift"
            lines.append(
                f"  {entry.upstream_path} -> {', '.join(entry.downstream_paths)}: {outcome}"
            )
        return "\n".join(lines)


# --- Transport of input statistics --------------------------------------------------


def _is_dominated(stats: InputStats, shift: np.ndarray) -> bool:
    """Return whether *shift* is so large that the spread of the inputs drowns in rounding.

    The spread is the root mean square distance of the input vectors from their mean.
    """
    count = num_input_vectors(stats)
    mean_square = np.diagonal(np.asarray(stats.xxt)).astype(np.float64) / count
    variance = np.sum(
        mean_square - np.square(np.asarray(stats.x_sum, np.float64) / count)
    )
    return bool(
        np.linalg.norm(shift.astype(np.float64)) > 10 * np.sqrt(max(variance, 0))
    )


def _transport_site(
    site: SiteInputStats, scale: np.ndarray, shift: np.ndarray | None
) -> SiteInputStats:
    """Transport raw moments directly to (x - shift) / scale, rounding once."""
    inverse = 1.0 / scale.astype(np.float64)
    stats = site.input_stats
    diagonal = site.hessian_diag
    if stats is not None:
        count = num_input_vectors(stats)
        total = np.asarray(stats.x_sum, np.float64)
        if shift is not None:
            shift = shift.astype(np.float64)
            # Subtract half the quadratic term from each cross term. This keeps
            # the result symmetric even when the terms nearly cancel.
            centered = total - 0.5 * count * shift
            total = total - count * shift

        # A full float64 copy and the outer products can dwarf the model itself.
        gram = np.asarray(stats.xxt)
        moved = np.empty_like(gram)
        rows = max(1, (1 << 17) // scale.size)
        for start in range(0, scale.size, rows):
            block = slice(start, start + rows)
            values = gram[block]
            if shift is not None:
                cross = np.outer(centered[block], shift)
                cross += np.outer(shift[block], centered)
                values = values - cross
            np.multiply(values, np.outer(inverse[block], inverse), out=moved[block])
        stats = replace(
            stats,
            xxt=moved,
            x_sum=(total * inverse).astype(np.float32),
            act_abs_sum=(
                np.zeros_like(stats.act_abs_sum)
                if shift is not None
                else (np.asarray(stats.act_abs_sum) * inverse).astype(np.float32)
            ),
        )
        if shift is not None and diagonal is not None:
            diagonal = np.diagonal(moved) / count
    elif shift is not None:
        diagonal = None

    if shift is not None:
        return SiteInputStats(
            stats, diagonal, None, None, None, act_abs_mean_valid=False
        )

    def _divide(values: Any) -> np.ndarray | None:
        return (
            None
            if values is None
            else (np.asarray(values) * inverse).astype(np.float32)
        )

    return replace(
        site,
        input_stats=stats,
        hessian_diag=None
        if diagonal is None
        else (np.asarray(diagonal) * inverse**2).astype(np.float32),
        act_abs_max=_divide(site.act_abs_max),
        act_min=_divide(site.act_min),
        act_max=_divide(site.act_max),
    )


def _checked_transform(
    stats: InputStatsBundle, path: str, scale: Any, shift: Any
) -> tuple[np.ndarray, np.ndarray | None]:
    if path not in stats.sites:
        raise ValueError(f"There are no input statistics for {path!r} to transform.")
    site = stats.sites[path]
    scale = np.asarray(scale, dtype=np.float32)
    # An earlier shift may have left no statistic to compare with.
    lengths = (leaf.shape[-1:] for leaf in jax.tree.leaves(site) if np.ndim(leaf) > 0)
    shape = next(lengths, scale.shape)
    if scale.shape != shape or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(
            f"The scale of {path!r} must hold positive finite values of shape {shape}."
        )
    if shift is None:
        return scale, None
    shift = np.asarray(shift, dtype=np.float32)
    if shift.shape != shape or not np.all(np.isfinite(shift)):
        raise ValueError(
            f"The shift of {path!r} must hold finite values of shape {shape}."
        )
    return scale, shift if np.any(shift) else None


def transport_input_stats(
    stats: InputStatsBundle,
    transforms: Mapping[str, tuple[StatsArray, StatsArray | None]],
    *,
    new_model_digest: str,
    expected_model_digest: str | None = None,
    allow_stale: bool = False,
) -> InputStatsBundle:
    """Return the statistics that weights have once their inputs are rescaled and shifted.

    *transforms* maps weight paths to ``(scale, shift)``, two vectors as long as the inputs
    of the weight, or ``None`` instead of a zero shift. The new inputs are
    ``(x - shift) / scale``. For a convolution, the entries follow its flattened patches.

    Second moments and means follow exactly, up to rounding. A nonzero shift makes the mean
    magnitudes and the extrema unavailable, and a diagonal of second moments too if it was
    collected without ``"hessian_full"``. If it is over ten times larger than the spread
    of the inputs, rounding errors may dominate, and ``shift_cancellation_warning`` is set in
    the report of the weight. Collect new statistics instead where possible.

    Raises:
        ValueError: If *expected_model_digest* is given and differs from the model that was
            observed, unless *allow_stale* is set, or if a transform does not fit its weight.
    """
    if expected_model_digest is not None and not allow_stale:
        require_digest(stats, expected_model_digest)
    checked = {
        path: _checked_transform(stats, path, *transform)
        for path, transform in transforms.items()
    }
    sites, reports = dict(stats.sites), dict(stats.report.sites)
    # Weights with the same inputs share one entry, and keep doing so if they move alike.
    moved: dict[tuple[Any, ...], SiteInputStats] = {}
    shifted = []
    for path, (scale, shift) in checked.items():
        site = stats.sites[path]
        key = (id(site), scale.tobytes(), None if shift is None else shift.tobytes())
        if key not in moved:
            try:
                with np.errstate(over="raise", invalid="raise"):
                    moved[key] = _transport_site(site, scale, shift)
            except FloatingPointError as exc:
                raise ValueError(
                    f"The transformed statistics of {path!r} do not fit in float32."
                ) from exc
        sites[path] = moved[key]
        if shift is not None:
            shifted.append(path)
            if site.input_stats is not None and _is_dominated(site.input_stats, shift):
                reports[path] = replace(reports[path], shift_cancellation_warning=True)
    if shifted:
        logger.warning(
            f"Shifting the inputs of {len(shifted)} weights loses their mean magnitudes, "
            "extrema and lone 'hessian_diag', and reduces the precision of their second "
            "moments. Collect new input statistics on the migrated model if you can."
        )

    groups = [
        tuple(paths)
        for group in stats.shared_groups
        for paths in group_by_input({path: sites[path] for path in group})
        if len(paths) > 1
    ]
    return replace(
        stats,
        model_digest=new_model_digest,
        shared_groups=tuple(groups),
        sites=sites,
        report=replace(stats.report, sites=reports),
    )


# --- Pending changes of a model ------------------------------------------------------


def _along(values: Any, axis: int, ndim: int) -> Any:
    """Shape a vector to broadcast along *axis* of an array with *ndim* axes."""
    return values.reshape([-1 if index == axis else 1 for index in range(ndim)])


@dataclass
class _Rescaling:
    """Changes to the parameters of *model* that are not applied yet.

    A weight can end one bridge and start another. Its factors are kept apart until
    :meth:`apply`, so that it is rounded to its own dtype only once, without ``float32``
    copies of many weights. ``input_scales`` and ``input_shifts`` describe the new inputs
    ``(x - shift) / scale`` of each weight, and ``vectors`` holds new norm scales and biases.
    """

    model: Any
    device: Placement | None
    input_scales: dict[str, np.ndarray] = field(default_factory=dict)
    input_shifts: dict[str, np.ndarray] = field(default_factory=dict)
    output_scales: dict[str, np.ndarray] = field(default_factory=dict)
    vectors: dict[str, jax.Array] = field(default_factory=dict)

    def leaf(self, path: str) -> Any:
        """Return the unchanged parameter at *path*, which may be ``None``."""
        return node_at(self.model, path)

    def weight(self, path: str) -> jax.Array:
        """Return the current weight at *path*, in ``float32``."""
        weight = place_tree(self.leaf(path), self.device).astype(jnp.float32)
        if path in self.input_scales:
            weight = weight * _along(self.input_scales[path], 1, weight.ndim)
        if path in self.output_scales:
            weight = weight / _along(self.output_scales[path], 0, weight.ndim)
        return weight

    def vector(self, path: str) -> jax.Array:
        """Return the current norm scale or bias at *path*, flattened, in ``float32``."""
        if path in self.vectors:
            return self.vectors[path]
        vector = place_tree(self.leaf(path), self.device)
        return vector.reshape(-1).astype(jnp.float32)

    def fold(
        self, bridge: ScaleBridge, scale: np.ndarray, shift: np.ndarray | None
    ) -> None:
        """Turn the values ``x`` that cross *bridge* into ``(x - shift) / scale``."""
        rows = slice(None) if bridge.rows is None else slice(*bridge.rows)
        scale_path = f"{bridge.upstream_path}.{bridge.scale_attr}"
        if self.leaf(scale_path).ndim == 1:
            self.vectors[scale_path] = self.vector(scale_path) / scale
        else:
            num_rows = self.leaf(scale_path).shape[0]
            row_scale = np.ones(num_rows, np.float32)
            row_scale[rows] = scale
            self.output_scales[scale_path] = (
                self.output_scales.get(scale_path, 1) * row_scale
            )
        bias_path = f"{bridge.upstream_path}.{bridge.bias_attr}"
        if bridge.bias_attr is not None and self.leaf(bias_path) is not None:
            bias = self.vector(bias_path)
            crossing = bias[rows] if shift is None else bias[rows] - shift
            self.vectors[bias_path] = bias.at[rows].set(crossing / scale)

        for layer_path in bridge.downstream_paths:
            path, bias_path = f"{layer_path}.weight", f"{layer_path}.bias"
            if shift is not None:
                weight = self.weight(path)
                weight = weight.reshape(*weight.shape[:2], -1).sum(axis=-1)
                self.vectors[bias_path] = self.vector(bias_path) + jnp.matmul(
                    weight, shift, precision=jax.lax.Precision.HIGHEST
                )
                self.input_shifts[path] = shift
            self.input_scales[path] = self.input_scales.get(path, 1) * scale

    def input_transform(self, path: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the scale and shift for each entry of the vectors that a weight reads."""
        _, num_channels, *kernel = self.leaf(path).shape
        scale = self.input_scales.get(path, np.ones(num_channels, np.float32))
        shift = self.input_shifts.get(path)
        # The patches of a convolution hold the positions of one channel in a row.
        repeats = math.prod(kernel)
        return (
            np.repeat(scale, repeats),
            None if shift is None else np.repeat(shift, repeats),
        )

    def apply[M](self, model: M) -> M:
        """Return *model*, which may hold activation wrappers elsewhere, with all changes."""
        leaves = {}
        for path in [*self.vectors, *self.input_scales | self.output_scales]:
            old = self.leaf(path)
            new = self.vector(path) if path in self.vectors else self.weight(path)
            new = new.reshape(old.shape).astype(old.dtype)
            if not jnp.all(jnp.isfinite(new)):
                raise ValueError(
                    f"The rescaled {path!r} does not fit in {old.dtype}. Bring scale_min "
                    "and scale_max closer to 1."
                )
            # Moved back at once, so that the staging device holds one weight at a time.
            leaves[path] = place_like(new, old)
        return with_leaves(model, leaves)


# --- Choice of the scales --------------------------------------------------------------


@jax.jit
def _channel_peaks(weights: Sequence[jax.Array]) -> jax.Array:
    return functools.reduce(
        jnp.maximum,
        (jnp.max(jnp.abs(w), axis=(0, *range(2, w.ndim))) for w in weights),
    )


def _smoothquant_scale(
    weights: Sequence[jax.Array], act_abs_max: np.ndarray, alpha: float
) -> np.ndarray:
    """Return ``max|X|**alpha / max|W|**(1 - alpha)`` for each channel.

    SmoothQuant, Eq. 4 (arXiv:2211.10438), with the maximum over all weights that read the
    channel. Channels that are always zero keep their scale.
    """
    # Only the reduced channel vector crosses to the host. A dead input or
    # a column that no weight reads has no range to balance.
    peaks = np.asarray(_channel_peaks(weights), np.float64)
    magnitudes = act_abs_max.astype(np.float64)
    return np.divide(
        magnitudes**alpha,
        peaks ** (1 - alpha),
        where=(magnitudes > 0) & (peaks > 0),
        out=np.ones_like(peaks),
    )


def _repq_scale_and_shift(
    low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the scale and shift that give all channels one asymmetric quantization grid.

    RepQ-ViT, Eqs. 5 to 9 (arXiv:2212.08254): a channel with scale ``s`` and zero point
    ``z`` moves to the mean scale and zero point ``s'`` and ``z'`` of all channels with
    ``scale = s / s'`` and ``shift = s * (z' - z)``. The number of levels cancels, so ``s`` is
    the full range here and ``z`` is not rounded. Ranges include zero, like those of every
    asymmetric quantizer, which also bounds the zero points of nearly constant channels.
    """
    # A range spanning both signs can exceed float32 before normalization.
    low = np.minimum(low.astype(np.float64), 0)
    high = np.maximum(high.astype(np.float64), 0)
    span = high - low
    active = span > 0
    if not np.any(active):
        return np.ones_like(span), np.zeros_like(span)
    zero_point = np.divide(-low, span, out=np.zeros_like(span), where=active)
    scale = np.where(active, span / np.mean(span[active]), 1)
    return scale, span * (np.mean(zero_point[active]) - zero_point)


def _row_errors(
    weight: jax.Array,
    hessian: jax.Array,
    spec: lignax.QSpec,
    *,
    columns: jax.Array | float = 1.0,
    rows: jax.Array | float = 1.0,
) -> jax.Array:
    """Return the mean squared error of each output if the rescaled weight is quantized.

    The weight is quantized as ``weight * columns / rows``, and the error measured after
    undoing both factors.
    """
    scaled = weight * columns / rows
    rounded = round_to_nearest(scaled, spec).dequantize()
    error = weight - rounded * rows / columns
    error = error.reshape(weight.shape[0], -1)
    product = jnp.matmul(error, hessian, precision=jax.lax.Precision.HIGHEST)
    return jnp.sum(product * error, axis=1)


@functools.partial(
    jax.jit, static_argnames=("specs", "upstream_spec", "rows", "config")
)
def _awq_scale(
    weights: tuple[jax.Array, ...],
    hessians: tuple[jax.Array, ...],
    specs: tuple[lignax.QSpec, ...],
    act_abs_mean: jax.Array,
    upstream: tuple[jax.Array, jax.Array] | None,
    upstream_spec: lignax.QSpec | None,
    rows: tuple[int, int] | None,
    config: MigrationConfig,
) -> tuple[jax.Array, jax.Array]:
    """Return the best scale and whether every candidate had finite error.

    AWQ, Eqs. 4 and 5 (arXiv:2306.00978): ``scale = mean|X|**gamma``, normalized to a
    geometric mean of 1, with a grid search over ``gamma``. The error of the linear outputs
    follows from the Hessian of the inputs. If *upstream*, the weight and Hessian of the
    layer that produces the channels, is quantized too, the error of each of its outputs
    counts with the squared norm of the weights that read it.
    """
    active = act_abs_mean > 0
    log_mean = jnp.log(jnp.where(active, act_abs_mean, 1))
    log_mean = log_mean - jnp.sum(log_mean) / jnp.maximum(jnp.sum(active), 1)

    def _raw_scale(gamma: jax.Array) -> jax.Array:
        return jnp.where(active, jnp.exp(gamma * log_mean), 1)

    read_norms = sum(
        jnp.sum(jnp.square(w), axis=(0, *range(2, w.ndim))) for w in weights
    )

    def _error(gamma: jax.Array) -> jax.Array:
        scale = jnp.clip(_raw_scale(gamma), config.scale_min, config.scale_max)
        error = jnp.float32(0)
        for weight, hessian, spec in zip(weights, hessians, specs, strict=True):
            columns = _along(scale, 1, weight.ndim)
            error += jnp.sum(_row_errors(weight, hessian, spec, columns=columns))
        if upstream is not None and upstream_spec is not None:
            weight, hessian = upstream
            crossing = slice(None) if rows is None else slice(*rows)
            divisor = jnp.ones(weight.shape[0]).at[crossing].set(scale)
            errors = _row_errors(
                weight, hessian, upstream_spec, rows=_along(divisor, 0, weight.ndim)
            )
            error += jnp.sum(errors[crossing] * read_norms)
        return error

    gammas = jnp.arange(config.num_grid) / (config.num_grid - 1)
    errors = jax.lax.map(_error, gammas)
    return _raw_scale(gammas[jnp.argmin(errors)]), jnp.all(jnp.isfinite(errors))


# --- Migration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Migration:
    """One run of :func:`rescale_channels`. ``specs`` is keyed by weight path."""

    config: MigrationConfig
    stats: InputStatsBundle
    specs: Mapping[str, lignax.QSpec]
    pending: _Rescaling

    def skip_reason(self, bridge: ScaleBridge) -> str | None:
        """Return why the statistics or formats do not allow rescaling *bridge*, if so."""
        needed = [f"{path}.weight" for path in bridge.downstream_paths]
        if (upstream := self._quantized_upstream(bridge)) is not None:
            needed.append(upstream)
            shape = self.pending.leaf(upstream).shape
            scales = self.specs[upstream].encoding.layout(shape, "float32").scale
            # Scaling some rows would change the grid of the others.
            if bridge.rows is not None and scales.shape[:1] != shape[:1]:
                return "upstream_rows_share_scale"
        if any(path not in self.stats.sites for path in needed):
            return "no_input_statistics"
        return None

    def _quantized_upstream(self, bridge: ScaleBridge) -> str | None:
        """Return the upstream weight whose own quantization error counts, if any."""
        path = f"{bridge.upstream_path}.weight"
        return path if self.config.method == "awq" and path in self.specs else None

    def _channels(
        self, bridge: ScaleBridge, read: Callable[[SiteInputStats], Any]
    ) -> np.ndarray:
        """Return a statistic of each channel, as ``(channels, observations)``."""
        observations = []
        for layer_path in bridge.downstream_paths:
            path = f"{layer_path}.weight"
            values = read(self.stats.sites[path])
            if values is None:
                needed = _NEEDED_STATISTIC[self.config.method]
                raise ValueError(
                    f"{self.config.method!r} needs the statistic {needed!r} of {path!r}. "
                    "It was not collected, or a shift of the inputs made it unknown. "
                    f"Pass statistics from collect_input_stats(..., stats=({needed!r},))."
                )
            scale, _ = self.pending.input_transform(path)
            num_channels = self.pending.leaf(path).shape[1]
            observations.append((np.asarray(values) / scale).reshape(num_channels, -1))
        return np.concatenate(observations, axis=1)

    def _hessian(self, path: str) -> jax.Array:
        stats: Any = place_tree(self.stats.sites[path].input_stats, self.pending.device)
        scale, _ = self.pending.input_transform(path)
        return stats.hessian() / scale / scale[:, None]

    def choose(self, bridge: ScaleBridge) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the scale of each channel, before clipping, and its shift."""
        paths = [f"{path}.weight" for path in bridge.downstream_paths]
        if self.config.method == "repq_ln":
            low = self._channels(bridge, lambda site: site.act_min).min(axis=1)
            high = self._channels(bridge, lambda site: site.act_max).max(axis=1)
            return _repq_scale_and_shift(low, high)

        weights = tuple(self.pending.weight(path) for path in paths)
        if self.config.method == "smoothquant":
            act_abs_max = self._channels(bridge, lambda site: site.act_abs_max)
            return (
                _smoothquant_scale(weights, act_abs_max.max(axis=1), self.config.alpha),
                None,
            )

        def _abs_mean(site: SiteInputStats) -> Any:
            if site.input_stats is None or not site.act_abs_mean_valid:
                return None
            return site.input_stats.act_abs_mean()

        act_abs_mean = self._channels(bridge, _abs_mean).mean(axis=1)
        upstream = upstream_spec = None
        if (upstream_path := self._quantized_upstream(bridge)) is not None:
            upstream = self.pending.weight(upstream_path), self._hessian(upstream_path)
            upstream_spec = self.specs[upstream_path]
        result = _awq_scale(
            weights,
            hessians=tuple(self._hessian(path) for path in paths),
            specs=tuple(self.specs[path] for path in paths),
            act_abs_mean=act_abs_mean,
            upstream=upstream,
            upstream_spec=upstream_spec,
            rows=bridge.rows,
            config=self.config,
        )
        scale, finite = jax.device_get(result)
        if not finite:
            raise ValueError(
                f"AWQ output errors are not finite at {bridge.upstream_path!r}. "
                "Check the weights and calibration data or narrow the scale bounds."
            )
        return scale, None

    def migrate(self, bridge: ScaleBridge) -> BridgeMigrationEntry:
        """Move the scales, and the shift if any, of one bridge."""
        raw_scale, shift = self.choose(bridge)
        scale = np.clip(raw_scale, self.config.scale_min, self.config.scale_max)
        self.pending.fold(
            bridge,
            scale.astype(np.float32, copy=False),
            None if shift is None else shift.astype(np.float32, copy=False),
        )
        return replace(
            bridge.entry(),
            status="migrated",
            scale_min=float(scale.min()),
            scale_max=float(scale.max()),
            scale_p99=float(np.percentile(scale, 99)),
            num_clamped_channels=int(np.sum(scale != raw_scale)),
            shift_folded=shift is not None,
        )


def mark_unusable_bridges(
    bridges: Iterable[ScaleBridge], method: MigrationMethod
) -> tuple[ScaleBridge, ...]:
    """Skip the bridges that *method* cannot use, whatever the data is."""
    if method != "repq_ln":
        return tuple(bridges)
    return tuple(
        bridge
        if bridge.skip_reason or bridge.allow_shift
        else replace(bridge, skip_reason="shift_not_absorbed")
        for bridge in bridges
    )


def nothing_to_migrate(
    model: Any, method: MigrationMethod, skip_reasons: Iterable[str | None]
) -> ValueError:
    """Explain why *method* has no bridge to use. ``None`` is not a reason."""
    reasons = [reason for reason in skip_reasons if reason]
    counts = count_reasons(reasons) or "it has none"
    hints = []
    if "already_quantized" in reasons and has_quantized_activations(model):
        hints.append(
            "Activation quantizers hold ranges of the old scales. Call "
            "strip_activations(model) first, and calibrate the migrated model."
        )
    if method == "repq_ln":
        hints.append(
            "'repq_ln' needs norms with a bias that feed projections with a bias. Use "
            "'smoothquant' or 'awq', which only move scales, for other models."
        )
    hints.append("Set allow_empty=True to go on without migration.")
    return ValueError(
        f"{method!r} can migrate no bridge of this model ({counts}). " + " ".join(hints)
    )


def migrate_scales[M: eqx.Module](
    model: M,
    stats_or_fn: InputStatsBundle | Callable[..., Any],
    batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    *,
    config: MigrationConfig | MigrationMethod = "smoothquant",
    plan: lignax.QuantPlan | lignax.QSpec | None = None,
    allow_empty: bool = False,
    allow_stale: bool = False,
    allow_nonconverged_deq: bool = False,
    device: Placement | None = None,
) -> tuple[M, InputStatsBundle | None, MigrationReport]:
    """Rescale channels between layers so that the model quantizes better.

    Each scale bridge is a norm or projection whose outputs only reach the inputs of
    projections. Dividing the former and multiplying the weights of the latter by the same
    positive vector leaves the float model unchanged, up to rounding. Norms go first, then
    pairs of projections inside a module, which see the new weights. *config* is a
    :class:`MigrationConfig` or one of its methods:

    - ``"smoothquant"`` balances the largest input and weight of each channel.
    - ``"awq"`` minimizes the output error of the quantized weights, so it needs *plan*.
    - ``"repq_ln"`` gives all channels of a norm output the same range, for asymmetric
      per-tensor activation quantizers. It also moves a shift into the biases, so it
      only applies to a norm with bias that feeds projections with bias.

    The second argument is either a function, called as in :func:`collect_input_stats` on
    *batches*, or statistics of *model* from there that include ``"act_abs_max"``,
    ``"hessian_full"`` or ``"act_minmax"``, respectively. Given statistics are returned as
    :func:`transport_input_stats` updates them; with a function, ``None`` is returned.
    More than 10% unconverged solves of a ``DEQBlock`` are an error then, unless
    *allow_nonconverged_deq* is set.

    *plan* names the weights that will be quantized, as a plan or as a spec for
    :func:`weight_plan`. Only bridges into such weights are used. ``None`` stands for all
    projections. With *device*, the computation is staged there one block or weight at a
    time. The new parameters keep the dtype and placement of the old ones. Existing caches
    of features and fine-tuning deltas do not fit the new parameters.

    Raises:
        ValueError: If no bridge can be migrated (unless *allow_empty* is set here or in
            *config*), the statistics lack what the method needs, or they come from other
            parameter values (unless *allow_stale* is set).
    """
    require_no_compute_layers(model, "migrate_scales")
    if not isinstance(config, MigrationConfig):
        config = MigrationConfig(method=config)
    if config.method == "awq" and plan is None:
        raise ValueError(
            "'awq' minimizes the quantization error of the weights, so it needs their "
            "lignax.QSpec or lignax.QuantPlan as plan."
        )
    specs = None
    if plan is not None:
        clean_model, _ = detach_act_quant(model)
        if isinstance(plan, lignax.QSpec):
            plan = weight_plan(clean_model, plan)
        specs = planned_specs(model, clean_model, plan)

    fn = stats = None
    if isinstance(stats_or_fn, InputStatsBundle):
        if batches is not None:
            raise ValueError("batches are only used with a function, not statistics.")
        digest = compute_model_value_digest(model, device=device)
        if not allow_stale:
            require_digest(stats_or_fn, digest)
        stats = replace(stats_or_fn, model_digest=digest)
    elif batches is None:
        raise ValueError("A function needs batches to collect statistics from.")
    else:
        fn = stats_or_fn
    migrated, pending, report = rescale_channels(
        model,
        specs,
        config,
        fn=fn,
        batches=batches,
        stats=stats,
        allow_empty=allow_empty,
        allow_nonconverged_deq=allow_nonconverged_deq,
        device=device,
    )
    if stats is None:
        return migrated, None, report

    new_stats = transport_input_stats(
        stats,
        {path: pending.input_transform(path) for path in pending.input_scales},
        new_model_digest=report.model_digest_after,
    )
    sites = new_stats.report.sites
    entries = tuple(
        replace(
            entry,
            shift_cancellation_warning=entry.shift_folded
            and any(
                sites[f"{path}.weight"].shift_cancellation_warning
                for path in entry.downstream_paths
            ),
        )
        for entry in report.bridges
    )
    return migrated, new_stats, replace(report, bridges=entries)


def rescale_channels[M: eqx.Module](
    model: M,
    specs: Mapping[str, lignax.QSpec] | None,
    config: MigrationConfig,
    *,
    fn: Callable[..., Any] | None,
    batches: Batches | None,
    topology: TracedTopology | None = None,
    stats: InputStatsBundle | None = None,
    allow_empty: bool = False,
    allow_nonconverged_deq: bool,
    device: Placement | None,
) -> tuple[M, _Rescaling, MigrationReport]:
    """Migrate scales into the weights of *specs*, or into all projections without it.

    Uses *stats* with the digest of *model*, or collects what it needs with *fn*.
    *topology* saves a trace then. It is that of *model* for the same weights, and *batches*
    come from :func:`trace_first_batch` too. Also returns the changes, which tell how to
    transport statistics.
    """
    survey = survey_model(model)
    projections = survey.weight_projections
    weight_paths = list(projections)
    if specs is not None:
        specs = {path: spec for path, spec in specs.items() if path in projections}
        weight_paths = list(specs)
    if stats is None and any(
        unsupported_reason(projections[path]) is None for path in weight_paths
    ):
        assert fn is not None and batches is not None
        stats = observe_weights(
            model,
            fn,
            batches,
            weight_paths,
            topology=topology,
            stats=frozenset({_NEEDED_STATISTIC[config.method]}),
            allow_unobserved=True,
            allow_nonconverged_deq=allow_nonconverged_deq,
            device=device,
        )

    pending = _Rescaling(survey.model, device)
    entries = []
    if stats is not None:
        migration = _Migration(config, stats, specs or {}, pending)
        bridges = [
            with_endpoint_checks(bridge, survey, weight_paths)
            for bridge in stats.bridges
        ]
        for bridge in mark_unusable_bridges(bridges, config.method):
            if bridge.skip_reason is None:
                bridge = replace(bridge, skip_reason=migration.skip_reason(bridge))
            entries.append(
                bridge.entry() if bridge.skip_reason else migration.migrate(bridge)
            )
    if not pending.input_scales and not (allow_empty or config.allow_empty):
        raise nothing_to_migrate(
            model, config.method, [entry.skip_reason for entry in entries]
        )

    migrated = pending.apply(model)
    return (
        migrated,
        pending,
        MigrationReport(
            method=config.method,
            bridges=tuple(entries),
            model_digest_before=(
                compute_model_value_digest(model, device=device)
                if stats is None
                else stats.model_digest
            ),
            model_digest_after=compute_model_value_digest(migrated, device=device),
        ),
    )


__all__ = [
    "MigrationReport",
    "mark_unusable_bridges",
    "migrate_scales",
    "nothing_to_migrate",
    "rescale_channels",
    "transport_input_stats",
]
