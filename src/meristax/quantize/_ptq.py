"""Closed-form post-training quantization of linear and convolution weights."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
from jax.typing import DTypeLike
from lignax.allocate import score_hessian_trace
from lignax.ptq import HessianFactor, InputStats

from meristax.core._quantize import (
    is_lookup_embedding,
    require_lookup_dtype,
    require_no_compute_layers,
)
from meristax.core.paths import get_at_path, path_to_str, str_to_path

from ._collector_rt import Batches, DEQConvergenceStats, describe_deq_stats
from ._configs import WeightPTQConfig, WeightPTQMethod
from ._input_stats import (
    ExecutionMode,
    InputStatsBundle,
    ObservedSite,
    group_by_input,
    num_input_vectors,
    require_matching_model,
    trace_first_batch,
    visit_input_stats,
)
from ._paths import (
    detach_act_quant,
    node_at,
    physical_paths,
    planned_specs,
    reattach_act_quant,
    with_leaves,
    with_placed_leaves,
)
from ._placement import (
    Placement,
    place_tree,
    require_own_copies,
    solver_mesh,
    stage,
    with_automatic_sharding,
)
from ._plan import as_rows, dequantize, require_finite_rounding, round_to_nearest
from ._report import Report, audit_health
from ._topology import (
    Projection,
    TracedTopology,
    unsupported_reason,
    weight_projections,
)

_NOT_IN_FIRST_BATCH = "not in the first batch"


@dataclass(frozen=True)
class LeafWeightPTQEntry:
    """How one weight was quantized.

    ``execution_mode`` tells how the inputs of the weight were observed, and is ``None``
    if this call did not run the model for it. ``fallback_reason`` explains why that or
    ``method_effective`` is not the preferred choice. ``sample_to_dim_ratio`` is the number
    of observed input vectors per input feature: below 1, the Hessian is singular and only
    its damping makes it invertible. ``damping_applied`` is the value added to the diagonal
    of the Hessian, after ``cholesky_retries`` increases.

    ``ptq_proxy_mse`` is the mean squared error ``E[|D x|²]`` that the change ``D`` of the
    weight causes in the output vector, and ``rtn_proxy_mse`` the one that plain rounding
    of the original weight would cause. They equal ``tr(D H Dᵀ)`` with the undamped Hessian
    ``H = E[x xᵀ]`` of the observed inputs. ``D`` is relative to the original weight or,
    with error propagation, to the shifted weight that compensates upstream errors. Bias
    correction is not included. Values that need the Hessian are ``None`` without input
    statistics.
    """

    logical_path: str
    physical_path: str | None
    execution_mode: ExecutionMode | None
    fallback_reason: str | None
    method_effective: WeightPTQMethod
    sample_to_dim_ratio: float | None = None
    damping_applied: float | None = None
    cholesky_retries: int = 0
    error_prop_alpha_effective: float = 0.0
    rtn_proxy_mse: float | None = None
    ptq_proxy_mse: float | None = None
    bias_correction_applied: bool = False
    bias_correction_skip_reason: str | None = None
    magr_linf_before: float | None = None
    magr_linf_after: float | None = None
    method_requested: WeightPTQMethod | None = None
    resident_packed: bool = False


@dataclass(frozen=True)
class WeightPTQReport(Report):
    """Summary of :func:`quantize_weights`.

    ``skipped_unobserved_paths`` are the weights that stay in float, because their inputs
    have no statistics and the configuration asks to skip them.
    """

    leaves: Mapping[str, LeafWeightPTQEntry]
    skipped_unobserved_paths: tuple[str, ...]
    deq_stats: Mapping[str, DEQConvergenceStats]
    health_summary: Mapping[str, Any]

    def summary(self) -> str:
        """Describe the run and the weights that need attention, as plain text."""
        methods = Counter(entry.method_effective for entry in self.leaves.values())
        counts = ", ".join(f"{count} with {name}" for name, count in methods.items())
        lines = [f"weight quantization: {len(self.leaves)} weights ({counts})"]
        rtn = sum(entry.rtn_proxy_mse or 0.0 for entry in self.leaves.values())
        ptq = sum(entry.ptq_proxy_mse or 0.0 for entry in self.leaves.values())
        if rtn > 0:
            lines.append(f"  output error relative to plain rounding: {ptq / rtn:.3g}")
        lines += [
            f"  {path}: {entry.method_effective} ({entry.fallback_reason})"
            for path, entry in self.leaves.items()
            if entry.fallback_reason
        ]
        lines += [f"  {path}: kept in float" for path in self.skipped_unobserved_paths]
        return "\n".join([*lines, *describe_deq_stats(self.deq_stats)])


# --- Programs for one weight ------------------------------------------------------------
#
# Each one compiles once per shape of weight. Rounding and scoring stay separate, because on
# CUDA, XLA can return wrong 2-bit codes if it fuses the conversion to them with a reduction.


@jax.jit
def _moments(stats: InputStats) -> tuple[jax.Array, jax.Array]:
    return stats.hessian(), stats.mean()


def input_moments(stats: InputStats) -> tuple[jax.Array, jax.Array]:
    """Return the Hessian and the mean of the observed inputs, for the solvers below."""
    return with_automatic_sharding(_moments(stats))


@functools.partial(jax.jit, static_argnames=("percdamp", "actorder", "keep_root"))
def factor_hessian(
    hessian: jax.Array, *, percdamp: float, actorder: bool, keep_root: bool = False
) -> HessianFactor:
    return lignax.ptq.factor_hessian(
        hessian, percdamp=percdamp, actorder=actorder, keep_root=keep_root
    )


def _gptq(
    weight: jax.Array,
    factor: HessianFactor,
    spec: lignax.QSpec,
    *,
    compute_dtype: DTypeLike,
    out_axis: int,
) -> tuple[lignax.QArray, jax.Array, jax.Array]:
    solver = lignax.ptq.gptq
    if weight.ndim > 2 or out_axis != 0:
        solver = functools.partial(lignax.ptq.gptq_conv, out_axis=out_axis)
    result = solver(weight, factor, spec, compute_dtype=compute_dtype, return_info=True)
    assert isinstance(result, tuple)
    quantized, info = result
    # Keep only the status so XLA can drop the extra triangular solve
    # for the damped baseline. The report measures the deployed error.
    invalid = info.nonfinite_input | (info.nonfinite_output_count > 0)
    return quantized, invalid, info.fell_back_to_rtn


_jitted_gptq = jax.jit(_gptq, static_argnames=("spec", "compute_dtype", "out_axis"))


def solve_gptq(
    path: str,
    weight: jax.Array,
    factor: HessianFactor,
    spec: lignax.QSpec,
    *,
    compute_dtype: DTypeLike,
    out_axis: int = 0,
) -> tuple[lignax.QArray, bool]:
    """Quantize the weight at *path*, whose *out_axis* indexes the outputs, with GPTQ.

    Also return whether the solver fell back to plain rounding.

    Raises:
        ValueError: If the weight or the factored Hessian is not finite.
    """
    # lignax converts the codes in a program of their own. On CUDA, one program for all of
    # it returns wrong 2-bit codes for some shapes, and crashes XLA for others.
    solve = _gptq if spec.encoding.format.bits == 2 else _jitted_gptq
    quantized, invalid, fallback = solve(
        weight, factor, spec, compute_dtype=compute_dtype, out_axis=out_axis
    )
    invalid, fallback = jax.device_get((invalid, fallback))
    if invalid:
        raise ValueError(
            f"The weight {path!r} or the Hessian of its inputs is not finite."
        )
    return quantized, bool(fallback)


@functools.partial(jax.jit, static_argnames=("spec", "compute_dtype"))
def _round_mse(
    weight: jax.Array, spec: lignax.QSpec, *, compute_dtype: DTypeLike
) -> lignax.QArray:
    params = lignax.calibrate.mse(weight, spec)
    return params.quantize(weight, spec, compute_dtype=compute_dtype)


def _quantize_alone(
    path: str,
    weight: jax.Array,
    spec: lignax.QSpec,
    *,
    method: WeightPTQMethod,
    compute_dtype: DTypeLike,
) -> lignax.QArray:
    """Quantize the weight at *path* with a *method* that does not read its inputs."""
    round_weight = _round_mse if method == "mse" else round_to_nearest
    try:
        return round_weight(weight, spec, compute_dtype=compute_dtype)
    except ValueError as exc:
        raise ValueError(f"method={method!r} cannot quantize {path!r}: {exc}") from exc


@functools.partial(jax.jit, static_argnames=("alpha", "num_iters"))
def _apply_magr(
    weight: jax.Array, hessian: jax.Array, *, alpha: float, num_iters: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Shrink the outliers of *weight*, and return its largest magnitude before and after."""
    reduced = lignax.ptq.magr(
        as_rows(weight), hessian, alpha=alpha, num_iters=num_iters
    )
    return (
        reduced.reshape(weight.shape),
        jnp.max(jnp.abs(weight)),
        jnp.max(jnp.abs(reduced)),
    )


@jax.jit
def _output_error(
    target: jax.Array, candidate: jax.Array, hessian: jax.Array
) -> jax.Array:
    """Return the mean squared output error of *candidate* for the weight *target*."""
    return score_hessian_trace(as_rows(target), as_rows(candidate), hessian)


@functools.partial(jax.jit, static_argnames="masked_rows")
def _correct_bias(
    bias: jax.Array,
    original: jax.Array,
    new: jax.Array,
    mean: jax.Array,
    float_mean: jax.Array | None,
    *,
    masked_rows: tuple[tuple[int, int], ...],
) -> tuple[jax.Array, jax.Array]:
    """Add to *bias* what the mean output lost by replacing the weight *original* with *new*.

    This is ``original @ float_mean - new @ mean``. If the mean input of the original model
    is unknown, it is taken to be *mean*. *masked_rows* are ranges of the bias that the
    model never adds, and that stay as they are.
    """

    def _product(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)

    original = as_rows(original)
    delta = _product(original - as_rows(new), mean)
    if float_mean is not None:
        delta += _product(original, float_mean - mean)
    for start, stop in masked_rows:
        delta = delta.at[start:stop].set(0.0)
    corrected = bias.astype(jnp.float32) + delta.reshape(bias.shape)
    stored = corrected.astype(bias.dtype)
    return stored, jnp.all(jnp.isfinite(stored))


# --- Weights of a model --------------------------------------------------------------------


def _masked_bias_rows(
    model: Any, projection: Projection
) -> tuple[tuple[int, int], ...]:
    """Return the rows of a bias that the module around *projection* never adds."""
    path = str_to_path(projection.path)
    if not path:
        return ()
    parent = get_at_path(model, path[:-1])
    masked_slices = getattr(parent, "_quant_masked_bias_slices", tuple)
    return tuple(
        (start, stop) for name, start, stop in masked_slices() if name == path[-1]
    )


@dataclass
class _WeightPTQ:
    """State of one :func:`solve_weights`. ``entries`` collects the quantized weights."""

    model: Any
    specs: Mapping[str, lignax.QSpec]
    projections: Mapping[str, Projection]
    physical_paths: Mapping[str, str]
    config: WeightPTQConfig
    correct_bias: bool
    device: Placement | None
    compute_dtype: DTypeLike | None
    entries: dict[str, LeafWeightPTQEntry] = field(default_factory=dict)

    def _load(self, path: str) -> tuple[jax.Array, DTypeLike]:
        """Return the original weight on the staging device, and its compute dtype."""
        weight = stage(node_at(self.model, path), self.device)
        dtype = weight.dtype if self.compute_dtype is None else self.compute_dtype
        return weight, dtype

    @solver_mesh
    def quantize_blindly(self, path: str, reason: str | None) -> lignax.QArray:
        """Quantize a weight whose inputs are unknown for *reason*."""
        weight, dtype = self._load(path)
        method: WeightPTQMethod = "mse" if self.config.method == "mse" else "rtn"
        lookup = reason == "embedding_lookup"
        if lookup:
            assert self.config.packed_embeddings is not None
            require_lookup_dtype(dtype, path)
            method = self.config.packed_embeddings
        quantized = _quantize_alone(
            path, weight, self.specs[path], method=method, compute_dtype=dtype
        )
        require_finite_rounding(path, weight, quantized)
        self.entries[path] = LeafWeightPTQEntry(
            logical_path=path,
            physical_path=self.physical_paths.get(path),
            execution_mode=None,
            fallback_reason=reason
            if method != self.config.method or not lookup
            else None,
            method_effective=method,
            method_requested=self.config.method,
            resident_packed=lookup,
            bias_correction_skip_reason=(
                "no_input_statistics" if self.correct_bias else None
            ),
        )
        return quantized

    def visit(self, sites: Mapping[str, ObservedSite]) -> dict[str, Any]:
        """Quantize the weights that the model was just observed for."""
        leaves = {}
        for paths in group_by_input({path: s.stats for path, s in sites.items()}):
            site = sites[paths[0]]
            assert site.stats.input_stats is not None
            leaves |= self.quantize_group(
                paths,
                site.stats.input_stats,
                cross_cov=site.cross_cov,
                float_mean=site.float_mean,
            )
            for path in paths:
                entry = self.entries[path]
                reasons = (sites[path].fallback_reason, entry.fallback_reason)
                self.entries[path] = dataclasses.replace(
                    entry,
                    execution_mode=sites[path].execution_mode,
                    fallback_reason="; ".join(filter(None, reasons)) or None,
                )
        return leaves

    @solver_mesh
    def quantize_group(
        self,
        paths: Iterable[str],
        stats: InputStats,
        *,
        cross_cov: jax.Array | None = None,
        float_mean: jax.Array | None = None,
    ) -> dict[str, Any]:
        """Quantize weights that all receive the vectors described by *stats*.

        *cross_cov* and *float_mean* relate them to what the original model receives, as in
        :class:`ObservedSite`. Returns the new weights and biases by path.
        """
        config = self.config
        hessian, mean = input_moments(stats)
        cross_cov, float_mean = with_automatic_sharding((cross_cov, float_mean))
        factor, alpha = None, 0.0
        damping, retries = None, 0
        if config.method == "gptq":
            factor = factor_hessian(
                hessian, percdamp=config.percdamp, actorder=config.actorder
            )
            status = jax.device_get(factor.status)
            retries = int(status.damp_retries)
            if status.converged:
                damping = float(status.effective_damping)
                if cross_cov is not None:
                    alpha = config.error_prop_alpha
        num_vectors = num_input_vectors(stats)

        leaves = {}
        for path in paths:
            weight, dtype = self._load(path)
            spec = self.specs[path]
            original = target = weight.astype(jnp.float32)
            if alpha > 0:
                assert cross_cov is not None and factor is not None
                target = lignax.ptq.asymmetric_weight_target(
                    as_rows(original), cross_cov, factor, alpha=alpha
                ).reshape(original.shape)
            source, linf_before, linf_after = target, None, None
            if config.magr:
                source, linf_before, linf_after = _apply_magr(
                    target,
                    hessian,
                    alpha=config.magr_alpha,
                    num_iters=config.magr_iters,
                )

            reason = None
            if factor is not None:
                quantized, fallback = solve_gptq(
                    path, source, factor, spec, compute_dtype=dtype
                )
                if fallback:
                    reason = (
                        "all_inputs_zero"
                        if damping is not None
                        else "hessian_not_factorizable"
                    )
            else:
                quantized = _quantize_alone(
                    path, source, spec, method=config.method, compute_dtype=dtype
                )
            new = dequantize(quantized)
            error = _output_error(target, new, hessian)
            if config.method == "rtn" and not config.magr:
                rtn_error = error
            else:
                rounded = round_to_nearest(original, spec, compute_dtype=dtype)
                rtn_error = _output_error(target, dequantize(rounded), hessian)

            projection = self.projections[path]
            bias = projection.layer.bias
            bias_finite = None
            if self.correct_bias and bias is not None:
                bias_path = path_to_str((*str_to_path(path)[:-1], "bias"))
                leaves[bias_path], bias_finite = _correct_bias(
                    stage(bias, self.device),
                    original,
                    new,
                    mean,
                    float_mean,
                    masked_rows=_masked_bias_rows(self.model, projection),
                )

            # Wait once for all diagnostics, after dispatching both corrections.
            error, rtn_error, bias_finite, linf_before, linf_after = jax.device_get(
                (error, rtn_error, bias_finite, linf_before, linf_after)
            )
            if not (math.isfinite(rtn_error) and math.isfinite(error)):
                raise ValueError(
                    f"The output errors of {path!r} are not finite. Check its weight and "
                    "its inputs for NaN, infinite or very large values."
                )
            if bias_finite is not None and not bias_finite:
                raise ValueError(
                    f"The corrected bias for {path!r} is not finite in {bias.dtype}."
                )

            entry = LeafWeightPTQEntry(
                logical_path=path,
                physical_path=self.physical_paths.get(path),
                execution_mode=None,
                fallback_reason=reason,
                method_effective="rtn" if reason else config.method,
                method_requested=config.method,
                sample_to_dim_ratio=num_vectors / hessian.shape[0],
                damping_applied=damping,
                cholesky_retries=retries,
                error_prop_alpha_effective=alpha,
                rtn_proxy_mse=float(rtn_error),
                ptq_proxy_mse=float(error),
                bias_correction_applied=bias_finite is not None,
                bias_correction_skip_reason=(
                    "no_bias" if self.correct_bias and bias is None else None
                ),
                magr_linf_before=None if linf_before is None else float(linf_before),
                magr_linf_after=None if linf_after is None else float(linf_after),
            )
            self.entries[path] = entry
            leaves[path] = quantized
        return leaves


def _has_inputs(fn: Callable[..., Any] | None, stats: InputStatsBundle | None) -> bool:
    """Return whether the Hessians and means of the inputs can be computed."""
    return fn is not None or (
        stats is not None and "hessian_full" in stats.stats_requested
    )


def _resolve_bias_correction(config: WeightPTQConfig, *, has_means: bool) -> bool:
    if config.bias_correction == "auto":
        # The Hessian of plain GPTQ is not centered, so it already penalizes mean errors.
        is_plain_gptq = config.method == "gptq" and config.error_prop_alpha == 0
        return has_means and not is_plain_gptq
    if config.bias_correction and not has_means:
        raise ValueError(
            "bias_correction=True needs the mean input of each weight. Pass fn and "
            'batches, or stats collected with stats=("hessian_full",).'
        )
    return config.bias_correction


def _check_folds(model: Any, path: str, spec: lignax.QSpec) -> None:
    """Reject scales that GPTQ cannot apply to a flattened convolution weight."""
    weight = node_at(model, path)
    if weight.ndim > 2:
        try:
            lignax.ptq.fold_weight_2d(weight, spec.encoding)
        except ValueError as exc:
            raise ValueError(f"method='gptq' cannot quantize {path!r}: {exc}") from exc


def _check_observed(
    reasons: Mapping[str, str | None], config: WeightPTQConfig
) -> tuple[str, ...]:
    """Apply ``config.unobserved_weights`` to weights without the statistics they need.

    *reasons* tells why weights have none. Returns those to keep in float. Grouped
    convolutions are never among them: no layer setting or batch could give them a Hessian.
    """
    blocked = {
        path: reason
        for path, reason in reasons.items()
        if reason not in (None, "grouped_conv", "embedding_lookup")
    }
    if not blocked or not (config.method == "gptq" or config.magr):
        return ()
    if config.unobserved_weights == "error":
        names = ", ".join(f"{path} ({reason})" for path, reason in blocked.items())
        hint = ""
        if _NOT_IN_FIRST_BATCH in blocked.values():
            hint = (
                " The structure of the model is read from the first batch alone, so put the "
                "batch first that uses most of it, with all modalities and the longest "
                "inputs."
            )
        raise ValueError(
            f"No input statistics for the weights {names}. Leave them out of the plan, or "
            "set unobserved_weights to 'skip' (keep them in float) or 'rtn' (round them)."
            + hint
        )
    return tuple(blocked) if config.unobserved_weights == "skip" else ()


def lookup_paths(
    model: Any, specs: Mapping[str, lignax.QSpec], config: WeightPTQConfig
) -> tuple[str, ...]:
    """Resolve the opt-in table policy before applying generic solver guards."""
    if config.packed_embeddings is None:
        return ()
    paths = []
    occurrences = Counter(id(a) for a in jax.tree.leaves(model) if eqx.is_array(a))
    for path, spec in specs.items():
        parts = str_to_path(path)
        if not parts or parts[-1] != "weight":
            continue
        owner = get_at_path(model, parts[:-1])
        if not isinstance(owner, eqx.nn.Embedding):
            continue
        if not is_lookup_embedding(owner, spec.encoding, owner.weight.shape):
            raise ValueError(
                f"{path!r} requires an ordinary sub-byte Embedding with last-axis packing."
            )
        if occurrences[id(owner.weight)] != 1 or any(
            isinstance(get_at_path(model, parts[:i]), eqx.nn.Shared)
            for i in range(len(parts))
        ):
            raise ValueError(f"Cannot pack a shared embedding at {path!r}.")
        paths.append(path)
    if not paths:
        raise ValueError(
            "packed_embeddings requires an explicitly selected embedding weight."
        )
    if len(paths) == len(specs) and (
        config.magr or config.error_prop_alpha or config.bias_correction is True
    ):
        raise ValueError(
            "A lookup-only plan cannot use MagR, error propagation or bias correction."
        )
    return tuple(paths)


# Compile the lane operations together so large tables need no full-size
# intermediate arrays between shifts, masks and reshapes.
_pack_lookup = jax.jit(lignax.QArray.pack)


def pack_lookups[M](model: M, report: WeightPTQReport) -> M:
    """Pack only after the last stage needing an executable dense table."""
    paths = [
        entry.physical_path or path
        for path, entry in report.leaves.items()
        if entry.resident_packed
    ]
    return with_leaves(model, {p: _pack_lookup(node_at(model, p)) for p in paths})


def check_weights(
    model: Any,
    specs: Mapping[str, lignax.QSpec],
    config: WeightPTQConfig,
    *,
    runs_model: bool,
    unobserved: Collection[str] = (),
) -> tuple[dict[str, str | None], tuple[str, ...]]:
    """Reject weights that :func:`quantize_weights` cannot quantize as *config* says.

    Returns why each weight of *specs* has no input statistics, or ``None`` if it can have
    them, and the weights that stay in float for that. *runs_model* tells whether the
    statistics come from running the model. *unobserved* names weights that do not run on
    the first batch.
    """
    projections = weight_projections(model)
    reasons = {path: unsupported_reason(projections.get(path)) for path in specs}
    for path in lookup_paths(model, specs, config):
        reasons[path] = "embedding_lookup"
    reasons |= {
        path: _NOT_IN_FIRST_BATCH for path in unobserved if reasons[path] is None
    }
    skipped = _check_observed(reasons, config)
    if runs_model:
        require_own_copies(
            {p: node_at(model, p) for p, reason in reasons.items() if reason is None}
        )
    if config.method == "gptq":
        for path, reason in reasons.items():
            if reason is None:
                _check_folds(model, path, specs[path])
    return reasons, skipped


def quantize_weights[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    *,
    fn: Callable[..., Any] | None = None,
    batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    stats: InputStatsBundle | None = None,
    config: WeightPTQConfig | None = None,
    device: Placement | None = None,
    compute_dtype: DTypeLike | None = None,
    allow_stale: bool = False,
    allow_nonconverged_deq: bool = False,
) -> tuple[M, WeightPTQReport]:
    """Replace the weights that *plan* selects by ``lignax.QArray`` codes.

    ``config.method`` is ``"gptq"``, which rounds each weight to disturb its outputs the
    least on calibration data, or ``"rtn"`` and ``"mse"``, which only look at the weight.
    *plan* may have been built before or after ``prepare_activations``, and activation
    quantizers stay in place but have no effect here.

    Calibration data is either *fn* and *batches*, or *stats* from
    :func:`collect_input_stats` on this very model (*allow_stale* skips that check).
    ``"gptq"`` and ``config.magr`` require one of them. A plan containing only packed
    embeddings needs no data since ``config.packed_embeddings`` selects RTN or MSE for
    every lookup. With the other methods data serves to correct biases and to
    report output errors. Each element of *batches*
    that is a plain ``tuple`` is unpacked as ``fn(model, *batch)``.

    With *fn*, stacks of blocks are quantized one block after the other, so that the
    weights of a block are fitted to the inputs that the quantized blocks before it
    produce. This reads *batches* repeatedly. The remaining weights are quantized after the
    stacks, with one or more passes through the whole model.
    ``config.error_prop_alpha`` also compensates for the errors of all earlier layers,
    which takes one more pass through a block for each group of weights that share an
    input. That needs *fn*, and has no effect outside of stacks and in ``DEQBlock`` cells.

    Grouped convolutions have no Hessian, and are always rounded with ``"rtn"`` or
    ``"mse"``. ``config.unobserved_weights`` decides about other weights without the
    statistics that the method needs, such as those that never run.

    *device* is where blocks are staged to compute. Results go to where the old weights
    are. *compute_dtype* is the dtype that the codes dequantize to, by default that of
    each weight. More than 10% unconverged solves of a ``DEQBlock`` are an error, unless
    *allow_nonconverged_deq* is set.

    Raises:
        ValueError: If the settings contradict each other or lack data, *stats* belong to
            other parameter values, or a weight has no usable statistics.
    """
    require_no_compute_layers(model, "quantize_weights")
    config = WeightPTQConfig() if config is None else config
    if config.spec not in (None, plan):
        raise ValueError("config.spec must be None, because plan selects the weights.")
    # Rejects layer filters, which would be ignored next to a plan.
    config = dataclasses.replace(config, spec=plan)
    if (fn is None) != (batches is None):
        raise ValueError("fn and batches must be passed together.")
    if fn is not None and stats is not None:
        raise ValueError("Pass either fn and batches, or stats, but not both.")
    if config.error_prop_alpha > 0 and fn is None:
        raise ValueError(
            "error_prop_alpha > 0 compares the inputs of the original and of the "
            "quantized model, so it needs fn and batches."
        )
    if stats is not None:
        require_matching_model(stats, model, allow_stale=allow_stale, device=device)

    clean_model, _ = detach_act_quant(model)
    specs = planned_specs(model, clean_model, plan)
    if not specs:
        raise ValueError("plan selects no weight of the model.")
    result, report = solve_weights(
        model,
        specs,
        config,
        fn=fn,
        batches=batches,
        stats=stats,
        device=device,
        compute_dtype=compute_dtype,
        allow_nonconverged_deq=allow_nonconverged_deq,
    )
    return pack_lookups(result, report), report


def solve_weights[M: eqx.Module](
    model: M,
    specs: Mapping[str, lignax.QSpec],
    config: WeightPTQConfig,
    *,
    fn: Callable[..., Any] | None,
    batches: Batches | None,
    stats: InputStatsBundle | None = None,
    topology: TracedTopology | None = None,
    device: Placement | None,
    compute_dtype: DTypeLike | None,
    allow_nonconverged_deq: bool,
) -> tuple[M, WeightPTQReport]:
    """Quantize the weights of *specs*, with arguments that :func:`quantize_weights` accepts.

    *topology* saves a trace. It is that of *model*, or of one with other parameter values,
    for at least the weights of *specs*, and *batches* then come from
    :func:`trace_first_batch` too.
    """
    clean_model, stashed = detach_act_quant(model)
    has_inputs = _has_inputs(fn, stats)
    run = _WeightPTQ(
        model=clean_model,
        specs=specs,
        projections=weight_projections(clean_model),
        physical_paths=physical_paths(model),
        config=config,
        correct_bias=_resolve_bias_correction(config, has_means=has_inputs),
        device=device,
        compute_dtype=compute_dtype,
    )
    # Which weights never run is only known at the end: the first batch may not reach all.
    reasons, _ = check_weights(clean_model, specs, config, runs_model=fn is not None)
    if (
        not has_inputs
        and (config.method == "gptq" or config.magr)
        and any(reason != "embedding_lookup" for reason in reasons.values())
    ):
        raise ValueError(
            "method='gptq' and magr=True need calibration data. Pass fn and batches, or "
            'stats collected with stats=("hessian_full",).'
        )
    targets: Collection[str] = []
    if has_inputs:
        targets = [path for path, reason in reasons.items() if reason is None]

    q_model, deq_stats = clean_model, {}
    if stats is not None:
        deq_stats = stats.deq_stats
        sites = {path: stats.sites[path] for path in targets if path in stats.sites}
        leaves = {}
        for paths in group_by_input(sites):
            input_stats = sites[paths[0]].input_stats
            assert input_stats is not None
            leaves |= run.quantize_group(paths, place_tree(input_stats, device))
        q_model = with_placed_leaves(q_model, leaves)
    elif fn is not None and batches is not None and targets:
        if topology is None:
            topology, batches = trace_first_batch(
                clean_model,
                fn,
                batches,
                weight_paths=targets,
                require_deterministic=config.error_prop_alpha > 0,
            )
        q_model, deq_stats, _ = visit_input_stats(
            clean_model,
            fn,
            batches,
            run.visit,
            paths=targets,
            topology=topology,
            dual_stream=config.error_prop_alpha > 0,
            device=device,
            allow_nonconverged_deq=allow_nonconverged_deq,
        )

    reasons |= {path: "unobserved" for path in targets if path not in run.entries}
    skipped = _check_observed(reasons, config)
    leaves = {
        path: run.quantize_blindly(path, reasons[path])
        for path in specs
        if path not in run.entries and path not in skipped
    }
    q_model = with_placed_leaves(q_model, leaves)

    q_model = reattach_act_quant(q_model, stashed)
    return q_model, WeightPTQReport(
        leaves={path: run.entries[path] for path in specs if path in run.entries},
        skipped_unobserved_paths=skipped,
        deq_stats=deq_stats,
        health_summary=audit_health(q_model),
    )


__all__ = [
    "LeafWeightPTQEntry",
    "WeightPTQReport",
    "check_weights",
    "factor_hessian",
    "input_moments",
    "quantize_weights",
    "solve_gptq",
    "solve_weights",
]
