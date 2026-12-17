"""Closed-form initialization of LoRA adapters from calibration data (CLoQ)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray
from lignax.ptq import HessianFactor, InputStats
from loguru import logger

from meristax.core._quantize import (
    is_quantized_weight,
    logical_weight_shape,
    require_no_compute_layers,
    require_unpacked_qarray,
)
from meristax.core.tags import Tagger

from ._collector_rt import DEQConvergenceStats, describe_deq_stats
from ._configs import is_finite_number
from ._input_stats import (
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
    logical_path,
    node_at,
    physical_paths,
    reattach_act_quant,
    with_leaves,
    with_placed_leaves,
)
from ._placement import (
    Placement,
    align_to_matrix,
    place_like,
    place_tree,
    require_own_copies,
    solver_mesh,
    stage,
)
from ._plan import dequantize, require_finite_rounding, round_to_nearest, weight_error
from ._ptq import factor_hessian, input_moments, solve_gptq
from ._qlora_stream import (
    AdapterTarget,
    QLoRALayers,
    SVDMethod,
    attach_adapters,
    check_adapter_range,
    select_qlora_layers,
    split_singular_values,
    truncated_svd,
)
from ._report import Report

if TYPE_CHECKING:
    from meristax.finetune.peft.lora import LoRAConfig

type BaseMethod = Literal["gptq", "rtn"]

_MIN_PERCDAMP = 0.01
# Coarse formats change a weight by more than half of its norm on their own, so a base is
# suspicious only if it is also much further away than plain rounding.
_LARGE_BASE_RESIDUAL = 0.5
_LARGE_RESIDUAL_RATIO = 2.0


@dataclass(frozen=True)
class LeafCLoQEntry:
    """How the adapter of one weight was initialized.

    ``damping_applied`` is the value added to the diagonal of the input Hessian
    ``H = E[x xᵀ]``, and ``cholesky_diag_min`` and ``cholesky_diag_max`` are the extreme
    pivots of the Cholesky factor of the sum, without inputs that are always zero.
    ``whitened_residual_norm`` is ``‖(W - Q) H^(1/2)‖`` without the damping, the root mean
    square output error that the quantized weight causes on the calibration data, and
    ``whitened_error_norm`` what the adapter leaves of it. With projection segments, both
    only count the rows that the adapter may change. ``relative_base_residual`` is
    ``‖W - Q‖ / ‖W‖``, zero when both are zero. Errors use the stored base and
    adapter factors with products accumulated in float32.
    """

    logical_path: str
    physical_path: str | None
    damping_applied: float
    cholesky_diag_min: float
    cholesky_diag_max: float
    whitened_residual_norm: float
    whitened_error_norm: float
    relative_base_residual: float
    lora_A_max_abs: float
    lora_B_max_abs: float


@dataclass(frozen=True)
class CLoQReport(Report):
    """Summary of :func:`apply_cloq`, with an entry for each calibrated adapter."""

    leaves: Mapping[str, LeafCLoQEntry]
    base_mode: Literal["float_quantized", "quantized_base"]
    deq_stats: Mapping[str, DEQConvergenceStats]

    def summary(self) -> str:
        """Describe how much of the quantization error each adapter removes."""
        lines = [f"CLoQ: {len(self.leaves)} adapters ({self.base_mode})"]
        lines += [
            f"  {path}: output error {entry.whitened_residual_norm:.3g} -> "
            f"{entry.whitened_error_norm:.3g}"
            for path, entry in self.leaves.items()
        ]
        return "\n".join([*lines, *describe_deq_stats(self.deq_stats)])


def _relative_error(weight: jax.Array, residual: jax.Array) -> jax.Array:
    """Scale before squaring so both tiny and large weights retain their relative error."""
    peak = jnp.max(jnp.abs(weight))
    unit = jnp.where(peak > 0, peak, 1.0)
    error = jnp.linalg.norm(residual / unit)
    signal = jnp.linalg.norm(weight / unit)
    return error / jnp.where((signal == 0) & (error == 0), 1.0, signal)


def _output_errors(
    residual: jax.Array, a: jax.Array, b: jax.Array, scaling: float, hessian: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Output RMS before and after the correction, using one dense product with H."""
    peak = jnp.max(jnp.abs(residual))
    unit = jnp.where(peak > 0, peak, 1.0)
    error = (residual - (b @ a) * scaling) / unit
    weighted_error = error @ hessian
    after = jnp.sum(error * weighted_error)
    # Expand ||E + B A||²_H via the small factors. This avoids a second dense
    # product with H and preserves the direct norm of a nearly perfect fit.
    a = a / jnp.sqrt(unit)
    b = b * scaling / jnp.sqrt(unit)
    gram = a @ hessian @ a.T
    before = after + jnp.sum((2.0 * (weighted_error @ a.T) + b @ gram) * b)
    return unit * jnp.sqrt(jnp.maximum(before, 0.0)), unit * jnp.sqrt(
        jnp.maximum(after, 0.0)
    )


@eqx.filter_jit
def _solve_adapter(
    weight: jax.Array,
    base_weight: jax.Array,
    hessian: jax.Array,
    factor: HessianFactor,
    *,
    rank: int,
    scaling: float,
    fan_in_fan_out: bool,
    projection_segments: tuple[Any, ...],
    svd: SVDMethod,
    key: PRNGKeyArray | None,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Minimize ``‖(W - Q - scaling * B A) H^(1/2)‖`` over ``A`` and ``B`` of one rank.

    ``Q`` is *base_weight* as the model will use it, and ``H`` is *hessian* with damping.
    With ``UᵀU = H⁻¹`` from *factor*, ``R U⁻¹`` has the same norm as ``R H^(1/2)``, so the
    solution is the truncated SVD of the whitened residual, times ``U`` on the right. Also
    returns the numbers of :class:`LeafCLoQEntry`.
    """
    from meristax.finetune.peft.lora import _mask_projection_segments

    with jax.default_matmul_precision("highest"):
        weight = weight.astype(jnp.float32)
        residual = weight - base_weight.astype(jnp.float32)
        relative_residual = _relative_error(weight, residual)
        if fan_in_fan_out:
            residual = residual.T
        residual = _mask_projection_segments(residual, projection_segments)
        # The factor gives inputs that are always zero a weight of one, but they cause no
        # error, and must not take up any of the rank.
        residual = jnp.where(factor.dead_mask, 0.0, residual)
        assert factor.root is not None
        u, singular_values, vh = truncated_svd(
            residual[:, factor.perm], rank, svd=svd, key=key, root=factor.root
        )
        whitened_A, lora_B = split_singular_values(u, singular_values, vh, scaling)
        lora_B = _mask_projection_segments(lora_B, projection_segments)
        lora_A = (whitened_A @ factor.u_inv)[:, factor.inv_perm]
        lora_A = jnp.where(factor.dead_mask, 0.0, lora_A)
        # The pivots of inputs that are always zero say nothing about the data.
        pivots = jnp.where(
            factor.dead_mask[factor.perm], jnp.nan, jnp.diag(factor.root)
        )

        # Do not let XLA cancel a narrowing cast followed by a widening cast.
        if base_weight.dtype != jnp.float32:
            lora_A, lora_B = jax.lax.optimization_barrier(
                (lora_A.astype(base_weight.dtype), lora_B.astype(base_weight.dtype))
            )
        a, b = lora_A.astype(jnp.float32), lora_B.astype(jnp.float32)
        before, after = _output_errors(residual, a, b, scaling, hessian)

        diagnostics = {
            "damping_applied": factor.status.effective_damping,
            "cholesky_diag_min": jnp.nanmin(pivots),
            "cholesky_diag_max": jnp.nanmax(pivots),
            "whitened_residual_norm": before,
            "whitened_error_norm": after,
            "relative_base_residual": relative_residual,
            "lora_A_max_abs": jnp.max(jnp.abs(a)),
            "lora_B_max_abs": jnp.max(jnp.abs(b)),
        }
    return lora_A, lora_B, diagnostics


@dataclass
class _CLoQ:
    """State of one :func:`apply_cloq`. ``adapters`` and ``entries`` collect the results.

    ``base`` holds the quantized weights, unless ``quantizes`` asks to make them here.
    """

    base: Any
    layers: QLoRALayers
    targets: Mapping[str, AdapterTarget]
    quantizes: bool
    percdamp: float
    svd: SVDMethod
    device: Placement | None
    physical_paths: Mapping[str, str]
    adapters: dict[str, tuple[jax.Array, jax.Array]] = field(default_factory=dict)
    entries: dict[str, LeafCLoQEntry] = field(default_factory=dict)
    visited: set[str] = field(default_factory=set)

    def visit(self, sites: Mapping[str, ObservedSite]) -> dict[str, lignax.QArray]:
        """Handle weights whose inputs were just observed."""
        weights = {}
        for paths in group_by_input({path: s.stats for path, s in sites.items()}):
            stats = sites[paths[0]].stats.input_stats
            assert stats is not None
            weights |= self.solve_group(paths, stats)
        return weights

    @solver_mesh
    def solve_group(
        self, paths: Iterable[str], stats: InputStats
    ) -> dict[str, lignax.QArray]:
        """Initialize the adapters of weights that all receive the vectors of *stats*.

        Returns their new weights if this run quantizes them. One factorization of the
        Hessian serves all of it.
        """
        paths = list(paths)
        hessian, _ = input_moments(stats)
        factor = factor_hessian(
            hessian,
            percdamp=self.percdamp,
            actorder=True,
            keep_root=any(path in self.targets for path in paths),
        )
        if jnp.all(factor.dead_mask):
            raise ValueError(
                f"Every calibration input of {', '.join(paths)} is zero, so the data does "
                "not tell which quantization errors matter."
            )
        if not factor.status.converged:
            raise ValueError(
                f"The input Hessian of {', '.join(paths)} has no Cholesky factor. "
                "Increase percdamp, or use more calibration data."
            )
        new_weights = {}
        for path in paths:
            self.visited.add(path)
            weight, dtype = self.layers.load(path, self.device)
            weight_factor = align_to_matrix(factor, weight)
            if self.quantizes:
                transposed = path in self.targets and self.layers.config.fan_in_fan_out
                quantized, _ = solve_gptq(
                    path,
                    weight,
                    weight_factor,
                    self.layers.specs[path],
                    compute_dtype=dtype,
                    out_axis=1 if transposed else 0,
                )
                new_weights[path] = quantized
            else:
                quantized = stage(node_at(self.base, path), self.device)
            if path in self.targets:
                self._initialize(path, weight, quantized, hessian, weight_factor)
        return new_weights

    def _initialize(
        self,
        path: str,
        weight: jax.Array,
        quantized: lignax.QArray,
        hessian: jax.Array,
        factor: HessianFactor,
    ) -> None:
        config = self.layers.config
        target = self.targets[path]
        lora_A, lora_B, diagnostics = _solve_adapter(
            weight,
            dequantize(quantized),
            align_to_matrix(hessian, weight),
            factor,
            rank=config.rank,
            scaling=self.layers.scaling,
            fan_in_fan_out=config.fan_in_fan_out,
            projection_segments=target.projection_segments,
            svd=self.svd,
            key=align_to_matrix(target.key, weight),
        )
        # Waiting for each layer bounds the transfers and SVD workspaces in flight to one.
        values = {name: v.item() for name, v in jax.device_get(diagnostics).items()}
        entry = LeafCLoQEntry(
            logical_path=path, physical_path=self.physical_paths.get(path), **values
        )
        dtype = jnp.dtype(quantized.compute_dtype)
        for peak in (entry.lora_A_max_abs, entry.lora_B_max_abs):
            check_adapter_range(path, peak, dtype)
        if not all(map(math.isfinite, values.values())):
            raise ValueError(
                f"Nonfinite CLoQ error for {path!r}. Check the float weight, quantized base and inputs."
            )
        self.entries[path] = entry
        self.adapters[path] = self.layers.place((lora_A, lora_B), path, self.device)


@solver_mesh
def _round_weights[M](model: M, layers: QLoRALayers, device: Placement | None) -> M:
    """Round each planned weight to nearest on *device*, one at a time."""
    weights = {}
    for path, spec in layers.specs.items():
        weight, dtype = layers.load(path, device)
        quantized = round_to_nearest(weight, spec, compute_dtype=dtype)
        require_finite_rounding(path, weight, quantized)
        original = node_at(model, path)
        weights[path] = jax.block_until_ready(place_like(quantized, original))
    return with_leaves(model, weights)


@solver_mesh
def _rounding_residual(
    layers: QLoRALayers, path: str, device: Placement | None
) -> float:
    """Return ``‖W - Q‖ / ‖W‖`` for the plain rounding ``Q`` of a planned weight ``W``."""
    weight, dtype = layers.load(path, device)
    rounded = round_to_nearest(weight, layers.specs[path], compute_dtype=dtype)
    weight = weight.astype(jnp.float32)
    residual = weight_error(weight, rounded)
    return float(_relative_error(weight, residual))


def _validate_quantized_base(base: Any, layers: QLoRALayers) -> None:
    """Check that *base* is the model of *layers* with all planned weights quantized."""
    require_unpacked_qarray(base)

    def _shapes(tree: Any) -> dict[str, tuple[int, ...]]:
        return {
            logical_path(tree, key_path): logical_weight_shape(leaf)
            for key_path, leaf in jtu.tree_leaves_with_path(
                tree, is_leaf=is_quantized_weight
            )
            if eqx.is_array(leaf) or is_quantized_weight(leaf)
        }

    expected, actual = _shapes(layers.model), _shapes(base)
    if expected != actual:
        differing = sorted(
            path
            for path in expected.keys() | actual.keys()
            if expected.get(path) != actual.get(path)
        )
        raise ValueError(
            "quantized_base has other parameters than model, at "
            f"{', '.join(differing)}."
        )
    for path in expected:
        leaf = node_at(base, path)
        spec = layers.specs.get(path)
        encoding = leaf.encoding if isinstance(leaf, lignax.QArray) else None
        if is_quantized_weight(leaf) and encoding is None:
            raise ValueError(
                f"quantized_base holds a {type(leaf).__name__} at {path!r}. Convert it "
                "with lignax.convert first."
            )
        if encoding != (None if spec is None else spec.encoding):
            raise ValueError(
                f"plan and quantized_base disagree about the encoding of {path!r}. Pass "
                "the plan that quantized_base was made with."
            )


def _bundled_stats(
    bundle: InputStatsBundle, paths: Sequence[str]
) -> list[tuple[list[str], InputStats]]:
    """Return the Hessian statistics of *paths*, with the weights that share each."""
    sites = {path: bundle.sites[path] for path in paths if path in bundle.sites}
    groups = [
        (members, stats)
        for members in group_by_input(sites)
        if (stats := sites[members[0]].input_stats) is not None
        and num_input_vectors(stats) > 0
    ]
    observed = {path for members, _ in groups for path in members}
    if missing := [path for path in paths if path not in observed]:
        raise ValueError(
            f"stats hold no observed Hessian for the weights {', '.join(missing)}. "
            'Collect them with stats=("hessian_full",) and the same plan.'
        )
    return groups


def apply_cloq[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    lora_config: LoRAConfig,
    *,
    fn: Callable[..., Any] | None = None,
    batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    stats: InputStatsBundle | None = None,
    quantized_base: M | None = None,
    base_method: BaseMethod = "gptq",
    percdamp: float = _MIN_PERCDAMP,
    svd: SVDMethod = "lowrank",
    compute_dtype: DTypeLike | None = None,
    device: Placement | None = None,
    key: PRNGKeyArray | None = None,
    tagger: Tagger | None = None,
    allow_stale: bool = False,
    allow_nonconverged_deq: bool = False,
) -> tuple[M, CLoQReport]:
    """Quantize *model*, with LoRA adapters that undo most of the output error (CLoQ).

    Each adapter is the one of its rank that minimizes the error of the layer's outputs on
    calibration data, ``‖(W - Q - scaling * B A) H^(1/2)‖``, where ``Q`` is the quantized
    weight and ``H = E[x xᵀ]`` the damped second moment of the inputs. This is a closed-form
    truncated SVD (Deng et al., arXiv:2501.18475). *plan* and ``lora_config.target`` divide
    the layers as in :func:`apply_loftq`: planned targets get such an adapter, planned
    weights outside of the target are only quantized, and other targets get a standard
    adapter on their float weight. *plan* may have been built before or after
    ``prepare_activations``.

    *base_method* is how planned weights are quantized: ``"gptq"`` with the same data, or
    ``"rtn"`` by rounding. Alternatively, *quantized_base* is a version of *model* that
    :func:`quantize_weights` or another method already quantized with the same *plan*.
    Then *model* must hold the float weights that it was made from, after any scale
    migration.

    Calibration data is either *fn* and *batches*, or *stats* from
    :func:`collect_input_stats` on *model* (*allow_stale* skips that check). Each element
    of *batches* that is a plain ``tuple`` is unpacked as ``fn(model, *batch)``. With
    *fn*, a layer is fitted to the inputs that it gets from quantized layers: those of
    earlier blocks for ``"gptq"``, which quantizes each block after observing it, and all
    earlier layers otherwise. *percdamp* is the damping relative to the mean diagonal of
    ``H``, at least 0.01.

    *device* is where layers are staged to compute, and where the returned model is. With
    ``None``, its arrays stay where those of *model* are. *compute_dtype* is the dtype of
    the adapters, and the one that codes dequantize to. It defaults to that of each weight,
    and *quantized_base* has already fixed it. ``svd="lowrank"`` requires a *key*, and so
    do targets that are not planned.

    To save the result, save ``strip_lora(model)`` with ``save_model``, then the adapters
    with ``save_delta``.

    Raises:
        ValueError: If the settings contradict each other, *stats* belong to other
            parameter values, an input Hessian is missing, or the dtype cannot represent
            an adapter. Convolutions with groups have no Hessian, so a plan with them
            needs ``base_method="rtn"`` or *quantized_base*.
        TypeError: If ``lora_config.target`` matches a module that is not linear.
    """
    require_no_compute_layers(model, "apply_cloq")
    if quantized_base is not None:
        require_no_compute_layers(quantized_base, "apply_cloq")
    if (fn is None) != (batches is None):
        raise ValueError("fn and batches must be passed together.")
    if (fn is None) == (stats is None):
        raise ValueError("Pass either fn and batches, or stats, and not both.")
    if base_method not in get_args(BaseMethod.__value__):
        raise ValueError(f"base_method must be 'gptq' or 'rtn', got {base_method!r}.")
    if not (is_finite_number(percdamp) and percdamp >= _MIN_PERCDAMP):
        raise ValueError(
            f"percdamp must be a finite number >= {_MIN_PERCDAMP}, got {percdamp!r}. "
            "Less damping makes adapters of correlated inputs overflow."
        )
    if quantized_base is not None and (
        base_method != "gptq" or compute_dtype is not None
    ):
        raise ValueError(
            "base_method and compute_dtype have no effect with quantized_base, which is "
            "already quantized."
        )
    layers = select_qlora_layers(
        model,
        plan,
        lora_config,
        svd=svd,
        compute_dtype=compute_dtype,
        device=device,
        key=key,
        tagger=tagger,
        caller="apply_cloq",
    )
    if stats is not None:
        require_matching_model(stats, model, allow_stale=allow_stale, device=device)

    template = model if quantized_base is None else quantized_base
    base, stashed = detach_act_quant(template)
    if quantized_base is not None:
        _validate_quantized_base(base, layers)
    elif base_method == "rtn":
        base = _round_weights(base, layers, device)
    targets = {target.weight_path: target for target in layers.targets}
    run = _CLoQ(
        base=base,
        layers=layers,
        targets=targets,
        quantizes=quantized_base is None and base_method == "gptq",
        percdamp=percdamp,
        svd=svd,
        device=device,
        physical_paths=physical_paths(template),
    )
    paths = list(layers.specs if run.quantizes else targets)

    if stats is not None:
        deq_stats = stats.deq_stats
        weights = {}
        for members, input_stats in _bundled_stats(stats, paths):
            weights |= run.solve_group(members, place_tree(input_stats, device))
        base = with_placed_leaves(base, weights)
    else:
        assert fn is not None and batches is not None
        require_own_copies({path: node_at(model, path) for path in layers.specs})
        topology, batches = trace_first_batch(base, fn, batches, weight_paths=paths)
        base, deq_stats, _ = visit_input_stats(
            base,
            fn,
            batches,
            run.visit,
            paths=paths,
            topology=topology,
            read_only=not run.quantizes,
            device=device,
            allow_nonconverged_deq=allow_nonconverged_deq,
        )
    if unobserved := [path for path in paths if path not in run.visited]:
        raise ValueError(f"No input reached the weights {', '.join(unobserved)}.")
    suspicious = [
        path
        for path, entry in run.entries.items()
        if quantized_base is not None
        and entry.relative_base_residual > _LARGE_BASE_RESIDUAL
        and entry.relative_base_residual
        > _LARGE_RESIDUAL_RATIO * _rounding_residual(layers, path, device)
    ]
    if suspicious:
        logger.warning(
            f"The weights {', '.join(suspicious)} of quantized_base differ from those of "
            "model by much more than rounding explains. Is model the float model that "
            "the base was made from, after scale migration?"
        )

    adapted = attach_adapters(
        base,
        layers,
        run.adapters,
        metadata=(
            ("method", "cloq"),
            (
                "cloq_base_method",
                base_method if quantized_base is None else "quantized_base",
            ),
            ("cloq_percdamp", str(percdamp)),
            ("cloq_svd", svd),
        ),
        device=device,
    )
    result = place_tree(reattach_act_quant(adapted, stashed), device)
    return result, CLoQReport(
        leaves={path: run.entries[path] for path in targets},
        base_mode="float_quantized" if quantized_base is None else "quantized_base",
        deq_stats=deq_stats,
    )


__all__ = ["CLoQReport", "LeafCLoQEntry", "apply_cloq"]
