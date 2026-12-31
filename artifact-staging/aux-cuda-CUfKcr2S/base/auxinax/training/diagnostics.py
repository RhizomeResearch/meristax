"""Measured diagnostics and codec-state health metrics for training optimizers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from auxinax._storage import (
    _exp2_int32,
    _half_shifted_log_ulp,
    split_bf16_int8_decode,
)
from auxinax.optim._tensor_factors import _parameter_sharding
from auxinax.optim.codecs import (
    EncodedStateLeaf,
    _is_encoded_state_leaf,
    _reshard_for_grouping,
    _scale_bounds,
)
from auxinax.optim.psgd import _preconditioner_dtype
from auxinax.utils import AxisName, dist_reduce

from ._precision import master_leaf_dtype, uses_master_params
from ._state_tree import _format_tokens, _is_masked_node, _path_leaves, _path_tokens
from .builders import _uses_traced_state_estimate
from .config import (
    SCHEMA_VERSION,
    CompiledGroup,
    OptimizerBundle,
)
from .state_estimation import (
    adam_moment_dtypes,
    group_forces_fp32_moments,
)
from .validation import validate_plan

_TREE_FIELDS = {
    "attr:mu": "first_moment",
    "attr:ema": "first_moment",
    "attr:nu": "second_moment",
    "attr:v_row": "second_moment",
    "attr:v_col": "second_moment",
    "attr:v": "second_moment",
    "attr:Qs_preconditioners": "preconditioner",
    "attr:Ls_lipschitz": "preconditioner_aux",
    "attr:acc_grads": "accumulation",
    "attr:ema_params": "other",
    "attr:swa_params": "other",
    "attr:z": "other",
}

_FIELD_CATEGORIES = {
    **_TREE_FIELDS,
    "attr:momentum": "first_moment",
    "attr:graft_momentum": "first_moment",
    "attr:variance": "second_moment",
    "attr:diagonal": "second_moment",
    "attr:statistics": "preconditioner",
    "attr:roots": "preconditioner",
    "attr:bases": "preconditioner",
    "attr:basis": "preconditioner",
    "attr:basis_left": "preconditioner",
    "attr:basis_right": "preconditioner",
    "attr:projection": "preconditioner",
    "attr:corrections": "preconditioner",
    "attr:needs_scale_init": "preconditioner_aux",
    "attr:count": "counter",
    "attr:freeze_count": "counter",
    "attr:notfinite_count": "counter",
    "attr:total_notfinite": "counter",
    "attr:consecutive_nonfinite": "counter",
    "attr:total_nonfinite": "counter",
    "attr:key": "rng",
    "attr:last_finite": "finite_guard",
    "attr:threshold_reached": "finite_guard",
}


@dataclass(frozen=True)
class StateLeafSummary:
    """One materialized optimizer-state leaf."""

    path: str
    category: str
    shape: tuple[int, ...]
    dtype: str
    bytes: int
    group: str | None = None
    storage: str = "array"
    placement: str = "unsharded"
    codec_id: str | None = None
    group_axis: int | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "category": self.category,
            "shape": self.shape,
            "dtype": self.dtype,
            "bytes": self.bytes,
            "group": self.group,
            "storage": self.storage,
            "placement": self.placement,
            "codec_id": self.codec_id,
            "group_axis": self.group_axis,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class OptimizerStateMemorySummary:
    """Measured optimizer-state memory report."""

    schema_version: int
    optimizer: str
    total_bytes: int
    estimated_state_bytes: int
    by_category: Mapping[str, int]
    by_group: Mapping[str, int]
    by_placement: Mapping[str, int]
    replicated_bytes: int
    globally_sharded_bytes: int
    unsharded_bytes: int
    preconditioner_bytes: int
    preconditioner_factors: tuple[StateLeafSummary, ...]
    leaves: tuple[StateLeafSummary, ...]
    bytes_by_addressable_device: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "optimizer": self.optimizer,
            "total_bytes": self.total_bytes,
            "estimated_state_bytes": self.estimated_state_bytes,
            "by_category": dict(self.by_category),
            "by_group": dict(self.by_group),
            "by_placement": dict(self.by_placement),
            "bytes_by_addressable_device": dict(self.bytes_by_addressable_device),
            "replicated_bytes": self.replicated_bytes,
            "globally_sharded_bytes": self.globally_sharded_bytes,
            "unsharded_bytes": self.unsharded_bytes,
            "preconditioner_bytes": self.preconditioner_bytes,
            "preconditioner_factors": [
                factor.to_dict() for factor in self.preconditioner_factors
            ],
            "leaves": [leaf.to_dict() for leaf in self.leaves],
        }


@dataclass(frozen=True)
class OptimizerStateMemoryEstimate:
    """Static optimizer-state memory estimate before state initialization."""

    schema_version: int
    optimizer: str
    total_bytes: int
    moment_bytes: int
    preconditioner_bytes: int
    preconditioner_aux_bytes: int
    by_category: Mapping[str, int]
    by_group: Mapping[str, int]
    by_placement: Mapping[str, int]
    replicated_bytes: int
    globally_sharded_bytes: int
    unsharded_bytes: int
    preconditioner_factors: tuple[StateLeafSummary, ...]
    leaves: tuple[StateLeafSummary, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "optimizer": self.optimizer,
            "total_bytes": self.total_bytes,
            "moment_bytes": self.moment_bytes,
            "preconditioner_bytes": self.preconditioner_bytes,
            "preconditioner_aux_bytes": self.preconditioner_aux_bytes,
            "by_category": dict(self.by_category),
            "by_group": dict(self.by_group),
            "by_placement": dict(self.by_placement),
            "replicated_bytes": self.replicated_bytes,
            "globally_sharded_bytes": self.globally_sharded_bytes,
            "unsharded_bytes": self.unsharded_bytes,
            "preconditioner_factors": [
                factor.to_dict() for factor in self.preconditioner_factors
            ],
            "leaves": [leaf.to_dict() for leaf in self.leaves],
            "warnings": self.warnings,
        }


class _StateMemoryTotals(NamedTuple):
    total_bytes: int
    by_category: dict[str, int]
    by_group: dict[str, int]
    by_placement: dict[str, int]
    replicated_bytes: int
    globally_sharded_bytes: int
    unsharded_bytes: int
    preconditioner_factors: tuple[StateLeafSummary, ...]


def _state_memory_totals(
    leaves: tuple[StateLeafSummary, ...],
    *,
    placement_buckets: tuple[int, int, int] | None = None,
) -> _StateMemoryTotals:
    by_category: dict[str, int] = {}
    by_group: dict[str, int] = {}
    by_placement: dict[str, int] = {}
    for leaf in leaves:
        by_category[leaf.category] = by_category.get(leaf.category, 0) + leaf.bytes
        by_placement[leaf.placement] = by_placement.get(leaf.placement, 0) + leaf.bytes
        if leaf.group is not None:
            by_group[leaf.group] = by_group.get(leaf.group, 0) + leaf.bytes
    preconditioner_factors = tuple(
        leaf for leaf in leaves if leaf.category == "preconditioner"
    )
    if placement_buckets is None:
        replicated_bytes = by_placement.get("replicated", 0)
        globally_sharded_bytes = by_placement.get("globally_sharded", 0)
        unsharded_bytes = by_placement.get("unsharded", 0)
    else:
        replicated_bytes, globally_sharded_bytes, unsharded_bytes = placement_buckets
    return _StateMemoryTotals(
        total_bytes=sum(leaf.bytes for leaf in leaves),
        by_category=dict(sorted(by_category.items())),
        by_group=dict(sorted(by_group.items())),
        by_placement=dict(sorted(by_placement.items())),
        replicated_bytes=replicated_bytes,
        globally_sharded_bytes=globally_sharded_bytes,
        unsharded_bytes=unsharded_bytes,
        preconditioner_factors=preconditioner_factors,
    )


def _bytes_by_addressable_device(tree: Any) -> dict[str, int]:
    """Count device buffers per local shard, including replicas and native sub-byte layouts."""
    sizes: dict[str, int] = {}
    for value in jax.tree.leaves(tree):
        for shard in getattr(value, "addressable_shards", ()):
            key = str(shard.device)
            sizes[key] = sizes.get(key, 0) + shard.data.on_device_size_in_bytes()
    return sizes


def _child_placement_bytes(leaf: Any) -> tuple[int, int, int]:
    """Return ``(replicated_bytes, globally_sharded_bytes, unsharded_bytes)`` per buffer."""
    replicated = 0
    sharded = 0
    unsharded = 0
    buffers = leaf.buffers if isinstance(leaf, EncodedStateLeaf) else (leaf,)
    for buf in buffers:
        if not (hasattr(buf, "shape") and hasattr(buf, "dtype")):
            continue
        nbytes = int(buf.size * buf.dtype.itemsize)
        placement = _placement_from_array(buf)
        if placement == "replicated":
            replicated += nbytes
        elif placement == "globally_sharded":
            sharded += nbytes
        else:
            unsharded += nbytes
    return replicated, sharded, unsharded


def optimizer_state_memory_summary(
    bundle: OptimizerBundle,
    state: Any,
    *,
    master_params: Any | None = None,
) -> OptimizerStateMemorySummary:
    """Measure optimizer-state storage from an initialized state PyTree.

    Totals count logical array bytes. ``bytes_by_addressable_device`` uses
    each shard's device buffer size, which can differ for sub-byte dtypes.
    Pass ``master_params`` to include master-parameter storage under the
    ``"master_params"`` category.
    """

    plans = bundle.codec_leaf_plans
    groups = {g.source_label: g for g in bundle.report.groups}
    state_leaves: list[StateLeafSummary] = []
    rep_bytes = 0
    sharded_bytes = 0
    unsharded_bytes = 0

    for path, leaf in _path_leaves(state):
        summary = _summarize_leaf(path, leaf, groups, codec_leaf_plans=plans)
        if summary is not None:
            state_leaves.append(summary)
            r, s, u = _child_placement_bytes(leaf)
            rep_bytes += r
            sharded_bytes += s
            unsharded_bytes += u

    for path, leaf in _path_leaves(master_params):
        summary = _summarize_leaf(path, leaf, groups)
        if summary is not None:
            state_leaves.append(
                replace(
                    summary,
                    path=f"master_params/{summary.path}",
                    category="master_params",
                )
            )
            r, s, u = _child_placement_bytes(leaf)
            rep_bytes += r
            sharded_bytes += s
            unsharded_bytes += u

    leaves = tuple(state_leaves)
    totals = _state_memory_totals(
        leaves,
        placement_buckets=(rep_bytes, sharded_bytes, unsharded_bytes),
    )
    return OptimizerStateMemorySummary(
        schema_version=SCHEMA_VERSION,
        optimizer=bundle.optimizer_config.name,
        total_bytes=totals.total_bytes,
        estimated_state_bytes=bundle.report.estimated_state_bytes,
        by_category=totals.by_category,
        by_group=totals.by_group,
        by_placement=totals.by_placement,
        replicated_bytes=totals.replicated_bytes,
        globally_sharded_bytes=totals.globally_sharded_bytes,
        unsharded_bytes=totals.unsharded_bytes,
        preconditioner_bytes=totals.by_category.get("preconditioner", 0),
        preconditioner_factors=totals.preconditioner_factors,
        leaves=leaves,
        bytes_by_addressable_device=_bytes_by_addressable_device(
            (state, master_params)
        ),
    )


def estimate_optimizer_state_memory(
    plan: Any,
    bundle: OptimizerBundle,
    *,
    preconditioner_dtype: Any | None = None,
    include_master_params: bool = False,
) -> OptimizerStateMemoryEstimate:
    """Estimate optimizer-state storage from the plan before ``bundle.init``.

    By default the bundle determines factor storage. For plain single-step
    Kron bundles, set ``preconditioner_dtype`` to estimate real factors in BF16
    or FP32. Complex factors remain complex64. With
    ``include_master_params``, the estimate adds the master parameters (or split
    ``int8`` residuals) the precision policy keeps, under ``"master_params"``.
    """

    normalized = validate_plan(plan)
    if normalized.fingerprint != bundle.report.fingerprint:
        raise ValueError(
            "plan fingerprint does not match optimizer bundle report; "
            "state-memory estimates require the same plan used to build the bundle."
        )

    include_masters = include_master_params and uses_master_params(
        normalized.trainable, bundle.precision_config
    )
    is_split_masters = bundle.precision_config.master_params == "split"
    leaves: list[StateLeafSummary] = []
    has_convolution_spec = "convolution_routes" in bundle.method_config
    kron_factor_dtype = None
    if (
        bundle.optimizer_config.name == "kron_adam"
        and preconditioner_dtype is not None
        and jnp.dtype(preconditioner_dtype)
        != jnp.dtype(bundle.precision_config.preconditioner_dtype)
    ):
        kron_factor_dtype = _preconditioner_dtype(preconditioner_dtype)
        is_plain_kron = (
            bundle.accumulation_config.steps == 1
            and bundle.accumulation_config.flora_rank is None
            and not has_convolution_spec
            and not bundle.quantization_config.enabled
            and all(group.optimizer == "kron_adam" for group in bundle.report.groups)
            and all(group.freeze_after_steps is None for group in bundle.report.groups)
        )
        if not is_plain_kron:
            raise ValueError(
                "conflicting preconditioner_dtype override is only supported for "
                "plain single-step unmixed kron_adam bundles without freeze rules, "
                "Flora, state quantization, or convolution_spec."
            )

    traced = _uses_traced_state_estimate(
        optimizer=bundle.optimizer_config,
        groups=bundle.report.groups,
        precision=bundle.precision_config,
        accumulation=bundle.accumulation_config,
        has_convolution_spec=has_convolution_spec,
        state_quantization=bundle.quantization_config,
    )
    groups = {g.source_label: g for g in bundle.report.groups}
    if traced:
        abstract_state = jax.eval_shape(bundle.init, normalized.trainable)
        for path, leaf in _path_leaves(abstract_state):
            summary = _summarize_leaf(
                path,
                leaf,
                groups,
                codec_leaf_plans=bundle.codec_leaf_plans,
                kron_factor_dtype=kron_factor_dtype,
            )
            if summary is not None:
                leaves.append(summary)

    plan_leaves = (
        _plan_trainable_leaves(normalized.trainable, normalized.labels)
        if not traced or include_masters
        else ()
    )
    for path, leaf, label in plan_leaves:
        if not traced:
            leaves.extend(_estimate_moment_leaves(path, leaf, groups[label], bundle))
        if include_masters:
            if is_split_masters:
                if jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16):
                    leaves.append(
                        StateLeafSummary(
                            path=f"master_params/{_format_tokens(_path_tokens(path))}",
                            category="master_params",
                            shape=tuple(int(dim) for dim in leaf.shape),
                            dtype="int8",
                            bytes=int(leaf.size),
                            group=label,
                        )
                    )
            else:
                dtype = master_leaf_dtype(
                    leaf.dtype, bundle.precision_config.master_param_dtype
                )
                leaves.append(
                    StateLeafSummary(
                        path=f"master_params/{_format_tokens(_path_tokens(path))}",
                        category="master_params",
                        shape=tuple(int(dim) for dim in leaf.shape),
                        dtype=dtype.name,
                        bytes=int(leaf.size * dtype.itemsize),
                        group=label,
                    )
                )

    leaves = [_with_estimated_placement(leaf, bundle) for leaf in leaves]
    totals = _state_memory_totals(tuple(leaves))
    preconditioner_aux_bytes = totals.by_category.get("preconditioner_aux", 0)
    moment_bytes = (
        totals.by_category.get("first_moment", 0)
        + totals.by_category.get("second_moment", 0)
        + totals.by_category.get("moments", 0)
    )
    warnings = (
        []
        if traced
        else [
            (
                "static estimates exclude wrapper counters, finite guards, RNG keys, "
                "schedule-free averaging state, and accumulation buffers."
            )
        ]
    )
    if not include_master_params and uses_master_params(
        normalized.trainable, bundle.precision_config
    ):
        warnings.append(
            "the precision policy keeps master parameters, which this estimate "
            "excludes; pass include_master_params=True to count them."
        )

    return OptimizerStateMemoryEstimate(
        schema_version=SCHEMA_VERSION,
        optimizer=bundle.optimizer_config.name,
        total_bytes=totals.total_bytes,
        moment_bytes=moment_bytes,
        preconditioner_bytes=totals.by_category.get("preconditioner", 0),
        preconditioner_aux_bytes=preconditioner_aux_bytes,
        by_category=totals.by_category,
        by_group=totals.by_group,
        by_placement=totals.by_placement,
        replicated_bytes=totals.replicated_bytes,
        globally_sharded_bytes=totals.globally_sharded_bytes,
        unsharded_bytes=totals.unsharded_bytes,
        preconditioner_factors=totals.preconditioner_factors,
        leaves=tuple(leaves),
        warnings=tuple(warnings),
    )


def low_precision_update_metrics(
    params: Any,
    updates: Any,
    *,
    storage_dtype: Any | None = None,
    master_residuals: Any | None = None,
) -> dict[str, jax.Array]:
    """Return float32 metrics on how parameter updates survive rounding.

    ``below_half_spacing_fraction`` is the fraction of nonzero update elements
    smaller than half the spacing between representable ``storage_dtype``
    values at the parameter; a round-to-nearest store in that dtype discards
    them. ``storage_dtype`` defaults to each leaf's dtype. With split BF16+INT8
    master residuals, pass ``master_residuals`` to reconstruct 24-bit weights
    and evaluate survival against split ULP spacing ``2**ls / 127.0``.
    ``update_to_param_ratio`` is the update RMS over the parameter RMS. Complex
    leaves count their real and imaginary parts as separate elements.

    The function is JIT-compatible. Inside ``shard_map`` or ``pmap`` the values
    cover the local shard only.
    """

    param_sq = jnp.asarray(0.0, dtype=jnp.float32)
    update_sq = jnp.asarray(0.0, dtype=jnp.float32)
    below = jnp.asarray(0.0, dtype=jnp.float32)
    changed = jnp.asarray(0.0, dtype=jnp.float32)
    count = 0
    param_leaves = jax.tree.leaves(params, is_leaf=lambda x: x is None)
    update_leaves = jax.tree.leaves(updates, is_leaf=lambda x: x is None)
    residual_leaves = (
        [None] * len(param_leaves)
        if master_residuals is None
        else jax.tree.leaves(master_residuals, is_leaf=lambda x: x is None)
    )
    for param, update, residual in zip(
        param_leaves,
        update_leaves,
        residual_leaves,
        strict=True,
    ):
        if param is None or update is None or _is_masked_node(update):
            continue
        update_values = _real_components_f32(update)
        if residual is not None:
            param_values = split_bf16_int8_decode(param, residual)
            ls = _half_shifted_log_ulp(param)
            # Keep every float op and comparison strictly in normal FP32 range so
            # XLA CPU/GPU DAZ/FTZ and LLVM bitcast->fcmp rewrites cannot flush
            # subnormal updates or subnormal half-spacings (ls <= -119) to zero.
            update_u32 = jax.lax.bitcast_convert_type(update_values, jnp.uint32)
            is_sub = ((update_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)) == jnp.uint32(
                0
            )
            sub_2p126 = jax.lax.bitcast_convert_type(
                jnp.uint32(0x3F800000) | (update_u32 & jnp.uint32(0x007FFFFF)),
                jnp.float32,
            ) - jnp.float32(1.0)
            nonzero_sub = sub_2p126 > jnp.float32(0.0)
            ls_sub = ls <= jnp.int32(-119)
            half_spacing_2p126 = jnp.float32(0.5 / 127.0) * _exp2_int32(
                jnp.clip(ls + jnp.int32(126), -8, 7)
            )
            half_spacing_norm = jnp.float32(0.5 / 127.0) * _exp2_int32(
                jnp.clip(ls, -118, 119)
            )
            nonzero = jnp.where(is_sub, nonzero_sub, True)
            below_sub = jnp.logical_and(
                nonzero_sub,
                jnp.where(ls_sub, sub_2p126 < half_spacing_2p126, True),
            )
            below_norm = jnp.logical_and(
                ~ls_sub, jnp.abs(update_values) < half_spacing_norm
            )
            below_leaf = jnp.where(is_sub, below_sub, below_norm)
        else:
            dtype = jnp.dtype(param.dtype if storage_dtype is None else storage_dtype)
            param_values = _real_components_f32(param)
            info = jnp.finfo(dtype)
            smallest = jnp.asarray(info.smallest_subnormal, dtype=jnp.float32)
            _, exponent = jnp.frexp(param_values)
            spacing = jnp.maximum(
                jnp.ldexp(jnp.ones_like(param_values), exponent - 1 - int(info.nmant)),
                smallest,
            )
            spacing = jnp.where(param_values == 0.0, smallest, spacing)
            nonzero = update_values != 0.0
            below_leaf = jnp.logical_and(
                nonzero, jnp.abs(update_values) < 0.5 * spacing
            )
        param_sq = param_sq + jnp.sum(jnp.square(param_values))
        update_sq = update_sq + jnp.sum(jnp.square(update_values))
        below = below + jnp.sum(below_leaf, dtype=jnp.float32)
        changed = changed + jnp.sum(nonzero, dtype=jnp.float32)
        count += int(param_values.size)
    size = jnp.asarray(max(count, 1), dtype=jnp.float32)
    param_rms = jnp.sqrt(param_sq / size)
    update_rms = jnp.sqrt(update_sq / size)
    return {
        "param_rms": param_rms,
        "update_rms": update_rms,
        "update_to_param_ratio": update_rms
        / jnp.maximum(param_rms, jnp.finfo(jnp.float32).tiny),
        "below_half_spacing_fraction": below / jnp.maximum(changed, 1.0),
    }


def _scale_floor_f32(codec_id: str, dtype: Any) -> jax.Array:
    if codec_id in ("companded", "blockwise8"):
        floor, _ = _scale_bounds(dtype, squared=False)
        return jnp.float32(floor)
    try:
        floor = float(jnp.finfo(dtype).smallest_normal)
    except (ValueError, TypeError):
        floor = float(jnp.finfo(jnp.float32).tiny)
    return jnp.asarray(floor, dtype=jnp.float32)


def codec_state_health(
    state: Any,
    *,
    master_residuals: Any | None = None,
    partition_axes: AxisName | None = None,
) -> dict[str, jax.Array]:
    """Return JIT-safe, SPMD-aware health telemetry for codec and split-master state."""

    zero = jnp.asarray(0.0, dtype=jnp.float32)
    nonfinite_value_count = zero
    nonfinite_scale_count = zero
    zero_scale_num = zero
    floor_clamped_num = zero
    scale_denom = zero
    zero_group_num = zero
    zero_group_denom = zero

    for leaf in jax.tree.leaves(state, is_leaf=_is_encoded_state_leaf):
        if not isinstance(leaf, EncodedStateLeaf):
            continue
        values = leaf.buffers[0]
        if jnp.issubdtype(jnp.dtype(values.dtype), jnp.inexact):
            nonfinite_value_count = nonfinite_value_count + jnp.sum(
                ~jnp.isfinite(values), dtype=jnp.float32
            )
        if leaf.codec_id == "split" or len(leaf.buffers) < 2:
            continue

        scales = leaf.buffers[1]
        scales_f32 = scales.astype(jnp.float32)
        finite_scales = jnp.isfinite(scales_f32)
        nonfinite_scale_count = nonfinite_scale_count + jnp.sum(
            ~finite_scales, dtype=jnp.float32
        )
        zero_scale_num = zero_scale_num + jnp.sum(
            finite_scales & (scales_f32 == jnp.float32(0.0)), dtype=jnp.float32
        )
        s_floor = _scale_floor_f32(leaf.codec_id, scales.dtype)
        floor_clamped_num = floor_clamped_num + jnp.sum(
            finite_scales & (scales_f32 <= s_floor), dtype=jnp.float32
        )
        scale_denom = scale_denom + jnp.asarray(float(scales.size), dtype=jnp.float32)

        meta = leaf.metadata()
        zero_code = meta.get("zero_code", 0)
        if (
            leaf.codec_id == "companded"
            and "group_axis" in meta
            and "group_size" in meta
        ):
            ax = int(meta["group_axis"])
            group_size = int(meta["group_size"])
            shape = leaf.logical_shape
            grouped_shape = (
                *shape[:ax],
                shape[ax] // group_size,
                group_size,
                *shape[ax + 1 :],
            )
            values_g = _reshard_for_grouping(values, ax, scales)
            grouped = values_g.reshape(grouped_shape)
            all_zero = jnp.all(
                grouped == jnp.asarray(zero_code, dtype=values.dtype), axis=ax + 1
            )
            zero_group_num = zero_group_num + jnp.sum(all_zero, dtype=jnp.float32)
            zero_group_denom = zero_group_denom + jnp.asarray(
                float(all_zero.size), dtype=jnp.float32
            )
        elif leaf.codec_id == "blockwise8" and values.ndim == 2:
            all_zero = jnp.all(
                values == jnp.asarray(zero_code, dtype=values.dtype), axis=1
            )
            zero_group_num = zero_group_num + jnp.sum(all_zero, dtype=jnp.float32)
            zero_group_denom = zero_group_denom + jnp.asarray(
                float(all_zero.size), dtype=jnp.float32
            )
        elif scales.size > 0 and values.size > 0 and values.size % scales.size == 0:
            if meta.get("packed") and values.dtype == jnp.uint8:
                pad_last = int(meta.get("pad_last", 0))
                if leaf.logical_shape and values.shape[-1] > 0:
                    lanes = max(
                        1, (leaf.logical_shape[-1] + pad_last) // values.shape[-1]
                    )
                else:
                    lanes = 2
                width = 8 // lanes
                lane_mask = (1 << width) - 1
                zc = int(zero_code) & lane_mask
                full_byte = 0
                for lane in range(lanes):
                    full_byte |= zc << (lane * width)
                is_zero = values == jnp.uint8(full_byte)
                if pad_last > 0 and values.ndim > 0 and values.shape[-1] > 0:
                    valid_lanes = max(0, lanes - pad_last)
                    tail_byte = 0
                    for lane in range(valid_lanes):
                        tail_byte |= zc << (lane * width)
                    is_zero = is_zero.at[..., -1].set(
                        values[..., -1] == jnp.uint8(tail_byte)
                    )
            else:
                is_zero = values == jnp.asarray(zero_code, dtype=values.dtype)
            if scales.ndim == values.ndim and all(
                v_dim % s_dim == 0
                for v_dim, s_dim in zip(values.shape, scales.shape, strict=True)
            ):
                if jax.sharding.get_abstract_mesh().explicit_axes:
                    v_sh = _parameter_sharding(is_zero)
                    s_sh = _parameter_sharding(scales)
                    if isinstance(v_sh, NamedSharding) and isinstance(
                        s_sh, NamedSharding
                    ):
                        new_spec = tuple(
                            None
                            if (
                                i < len(v_sh.spec)
                                and v_sh.spec[i] is not None
                                and (i >= len(s_sh.spec) or s_sh.spec[i] is None)
                            )
                            else part
                            for i, part in enumerate(v_sh.spec)
                        )
                        if new_spec != v_sh.spec:
                            is_zero = jax.sharding.reshard(
                                is_zero, PartitionSpec(*new_spec)
                            )
                interleaved = []
                reduce_axes = []
                for axis_idx, (v_dim, s_dim) in enumerate(
                    zip(values.shape, scales.shape, strict=True)
                ):
                    interleaved.extend((s_dim, v_dim // s_dim))
                    reduce_axes.append(2 * axis_idx + 1)
                all_zero = jnp.all(
                    is_zero.reshape(tuple(interleaved)), axis=tuple(reduce_axes)
                )
            else:
                if jax.sharding.get_abstract_mesh().explicit_axes:
                    is_zero = jax.sharding.reshard(is_zero, PartitionSpec())
                all_zero = jnp.all(is_zero.reshape(scales.size, -1), axis=1)
            zero_group_num = zero_group_num + jnp.sum(all_zero, dtype=jnp.float32)
            zero_group_denom = zero_group_denom + jnp.asarray(
                float(all_zero.size), dtype=jnp.float32
            )

    if partition_axes is not None:
        nonfinite_value_count = dist_reduce(
            nonfinite_value_count, partition_axes, "sum"
        )
        nonfinite_scale_count = dist_reduce(
            nonfinite_scale_count, partition_axes, "sum"
        )
        zero_scale_num = dist_reduce(zero_scale_num, partition_axes, "sum")
        floor_clamped_num = dist_reduce(floor_clamped_num, partition_axes, "sum")
        scale_denom = dist_reduce(scale_denom, partition_axes, "sum")
        zero_group_num = dist_reduce(zero_group_num, partition_axes, "sum")
        zero_group_denom = dist_reduce(zero_group_denom, partition_axes, "sum")

    def _safe_ratio(num: jax.Array, denom: jax.Array) -> jax.Array:
        return jnp.where(
            denom > jnp.float32(0.0),
            num / jnp.maximum(denom, jnp.float32(1.0)),
            jnp.float32(0.0),
        )

    metrics: dict[str, jax.Array] = {
        "nonfinite_value_count": nonfinite_value_count,
        "nonfinite_scale_count": nonfinite_scale_count,
        "zero_scale_fraction": _safe_ratio(zero_scale_num, scale_denom),
        "floor_clamped_scale_fraction": _safe_ratio(floor_clamped_num, scale_denom),
        "all_zero_group_fraction": _safe_ratio(zero_group_num, zero_group_denom),
    }

    if master_residuals is not None:
        sat_num = zero
        sat_denom = zero
        for residual in jax.tree.leaves(master_residuals, is_leaf=lambda x: x is None):
            if residual is None or not hasattr(residual, "dtype"):
                continue
            sat_num = sat_num + jnp.sum(
                jnp.abs(residual.astype(jnp.int32)) == jnp.int32(127),
                dtype=jnp.float32,
            )
            sat_denom = sat_denom + jnp.asarray(float(residual.size), dtype=jnp.float32)
        if partition_axes is not None:
            sat_num = dist_reduce(sat_num, partition_axes, "sum")
            sat_denom = dist_reduce(sat_denom, partition_axes, "sum")
        metrics["split_residual_saturation_fraction"] = _safe_ratio(sat_num, sat_denom)

    return metrics


def _real_components_f32(value: Any) -> jax.Array:
    value = jnp.asarray(value)
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        return jnp.stack([jnp.real(value), jnp.imag(value)]).astype(jnp.float32)
    return value.astype(jnp.float32)


def _lookup_codec_plan(
    tokens: tuple[str, ...],
    category: str,
    codec_leaf_plans: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if not codec_leaf_plans or category not in ("first_moment", "second_moment"):
        return None
    role = "mu" if category == "first_moment" else "nu"
    for idx, tok in enumerate(tokens):
        if _FIELD_CATEGORIES.get(tok) == category:
            param_key = _format_tokens(tokens[idx + 1 :])
            entry = codec_leaf_plans.get(param_key)
            if entry is not None:
                return entry.get(role)
    return None


def _encoded_leaf_placement(leaf: EncodedStateLeaf) -> str:
    placements = {_placement_from_array(buf) for buf in leaf.buffers}
    if len(placements) == 1:
        return next(iter(placements))
    return "mixed_placement"


def _summarize_leaf(
    path: tuple[Any, ...],
    leaf: Any,
    groups: Mapping[str, CompiledGroup],
    *,
    codec_leaf_plans: Mapping[str, Any] | None = None,
    kron_factor_dtype: jnp.dtype | None = None,
) -> StateLeafSummary | None:
    if leaf is None or _is_masked_node(leaf):
        return None
    tokens = _path_tokens(path)
    path_text = _format_tokens(tokens)
    group = _group_from_tokens(tokens, groups)
    field = _state_field(tokens)
    category = _FIELD_CATEGORIES.get(field, "other")
    storage = _storage_from_field(field, leaf)
    if isinstance(leaf, EncodedStateLeaf):
        meta = leaf.metadata()
        raw_axis = meta.get("group_axis")
        group_axis = int(raw_axis) if raw_axis is not None else None
        buf_dtypes = ",".join(buf.dtype.name for buf in leaf.buffers)
        return StateLeafSummary(
            path=path_text,
            category=category,
            shape=leaf.logical_shape,
            dtype=f"{leaf.codec_id}({buf_dtypes})",
            bytes=leaf.nbytes,
            group=group,
            storage=storage,
            placement=_encoded_leaf_placement(leaf),
            codec_id=leaf.codec_id,
            group_axis=group_axis,
            fallback_reason=None,
        )
    if not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
        return None
    dtype = leaf.dtype
    if (
        kron_factor_dtype is not None
        and field == "attr:Qs_preconditioners"
        and jnp.issubdtype(dtype, jnp.floating)
    ):
        dtype = kron_factor_dtype
    plan_entry = _lookup_codec_plan(tokens, category, codec_leaf_plans)
    fallback_reason = None if plan_entry is None else plan_entry.get("fallback_reason")
    return StateLeafSummary(
        path=path_text,
        category=category,
        shape=tuple(int(dim) for dim in leaf.shape),
        dtype=dtype.name,
        bytes=int(leaf.size * dtype.itemsize),
        group=group,
        storage=storage,
        placement=_placement_from_array(leaf),
        codec_id=None,
        group_axis=None,
        fallback_reason=fallback_reason,
    )


def _with_estimated_placement(
    leaf: StateLeafSummary,
    bundle: OptimizerBundle,
) -> StateLeafSummary:
    return replace(leaf, placement=_estimated_placement(leaf.bytes, bundle))


def _placement_from_array(value: Any) -> str:
    sharding = getattr(value, "sharding", None)
    if sharding is None:
        return "unsharded"
    if bool(getattr(sharding, "is_fully_replicated", False)):
        return "replicated"
    return "globally_sharded"


def _estimated_placement(bytes_: int, bundle: OptimizerBundle) -> str:
    sharding = bundle.sharding_policy
    if not sharding.mesh_axes:
        return "unsharded"
    if (
        sharding.state_placement == "replicate_small_follow_large"
        and bytes_ <= sharding.small_state_threshold
    ):
        return "replicated"
    return "globally_sharded"


def _plan_trainable_leaves(
    trainable: Any,
    labels: Any,
) -> tuple[tuple[tuple[Any, ...], Any, str], ...]:
    label_leaves = jax.tree_util.tree_leaves(labels)
    return tuple(
        (path, leaf, label)
        for (path, leaf), label in zip(
            jax.tree_util.tree_leaves_with_path(trainable),
            label_leaves,
            strict=True,
        )
        if leaf is not None
    )


def _estimate_moment_leaves(
    path: tuple[Any, ...],
    leaf: Any,
    group: CompiledGroup,
    bundle: OptimizerBundle,
) -> tuple[StateLeafSummary, ...]:
    dtype = (
        jnp.dtype(jnp.float32)
        if group_forces_fp32_moments(group)
        else jnp.dtype(bundle.precision_config.moment_dtype)
    )
    path_text = _format_tokens(_path_tokens(path))
    shape = tuple(int(dim) for dim in leaf.shape)
    mu, nu = adam_moment_dtypes(leaf.dtype, dtype)
    return tuple(
        StateLeafSummary(
            path=f"{path_text}/moment:{suffix}",
            category=category,
            shape=shape,
            dtype=storage.name,
            bytes=int(leaf.size * storage.itemsize),
            group=group.source_label,
        )
        for suffix, category, storage in (
            ("mu", "first_moment", mu),
            ("nu", "second_moment", nu),
        )
    )


def _state_field(tokens: tuple[str, ...]) -> str:
    """Find the optimizer field on either side of the parameter path."""
    for index, token in enumerate(tokens):
        # Per-leaf state stores slots after the model path, e.g.
        # leaves.projection.mu. Dense state uses mu.projection instead.
        if token == "attr:leaves":
            break
        # Dion puts each matrix slot directly under the parameter path.
        if token == "key:matrix" and tokens[-1] in {
            "attr:momentum",
            "attr:variance",
            "attr:basis",
        }:
            break
        if token == "attr:acc_grads" and tokens[index + 1 :] == ("attr:key",):
            return "attr:key"
        if token in _TREE_FIELDS:
            return token
    return next((tok for tok in reversed(tokens) if tok.startswith("attr:")), "")


def _storage_from_field(field: str, leaf: Any) -> str:
    if _is_encoded_state_leaf(leaf):
        return "encoded"
    if field == "attr:Qs_preconditioners":
        if len(leaf.shape) == 1:
            return "diagonal_factor"
        if len(leaf.shape) == 2:
            return "matrix_factor"
    if field == "attr:Ls_lipschitz":
        return "scalar_lipschitz"
    return "array"


def _group_from_tokens(
    tokens: tuple[str, ...], groups: Mapping[str, CompiledGroup]
) -> str | None:
    for token in tokens:
        if token.startswith("key:"):
            group = token.removeprefix("key:")
            if group in groups:
                return group
    return None


__all__ = (
    "OptimizerStateMemoryEstimate",
    "OptimizerStateMemorySummary",
    "StateLeafSummary",
    "codec_state_health",
    "estimate_optimizer_state_memory",
    "low_precision_update_metrics",
    "optimizer_state_memory_summary",
)
