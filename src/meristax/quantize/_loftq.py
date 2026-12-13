"""Host-to-device layer-streamed LoftQ alternating quantization and LoRA initialization."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.errors
import lignax.paths
import lignax.spec
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray

from meristax.core._quantize import (
    has_peft_wrappers,
    has_quantized_activations,
    has_quantized_weights,
)
from meristax.core.tags import Path, Tagger, key_path_to_path

if TYPE_CHECKING:
    from meristax.finetune.peft.lora import LoRAConfig

type Placement = jax.Device | jax.sharding.Sharding | None

_LOWRANK_OVERSAMPLING = 8
_LOWRANK_N_ITER = 2


def _align_key_to_matrix(key: PRNGKeyArray, matrix: jax.Array) -> PRNGKeyArray:
    if isinstance(matrix, jax.core.Tracer):
        return key
    sharding = getattr(matrix, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        replicated = jax.sharding.NamedSharding(
            sharding.mesh, jax.sharding.PartitionSpec()
        )
        return jax.device_put(key, replicated)
    devices = matrix.devices()
    if len(devices) == 1 and key.devices() != devices:
        return jax.device_put(key, next(iter(devices)))
    return key


def _truncated_svd(
    matrix: jax.Array,
    rank: int,
    *,
    svd: Literal["lowrank", "full"],
    key: PRNGKeyArray | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute a float32 rank-``rank`` SVD using exact SVD or QR-stabilized subspace iteration."""

    m, n = matrix.shape
    min_dim = min(m, n)
    if svd == "full" or rank + _LOWRANK_OVERSAMPLING >= min_dim:
        u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
        return u[:, :rank], s[:rank], vh[:rank, :]

    assert key is not None
    q_dim = rank + _LOWRANK_OVERSAMPLING
    omega = jr.normal(key, (n, q_dim), dtype=jnp.float32)
    q, _ = jnp.linalg.qr(matrix @ omega, mode="reduced")
    for _ in range(_LOWRANK_N_ITER):
        z, _ = jnp.linalg.qr(matrix.T @ q, mode="reduced")
        q, _ = jnp.linalg.qr(matrix @ z, mode="reduced")
    b_mat = q.T @ matrix
    u_b, s, vh = jnp.linalg.svd(b_mat, full_matrices=False)
    u = q @ u_b
    return u[:, :rank], s[:rank], vh[:rank, :]


def _place_tree(tree: Any, device: Placement) -> Any:
    if device is None:
        return tree
    return jtu.tree_map(
        lambda leaf: jax.device_put(leaf, device) if eqx.is_array(leaf) else leaf,
        tree,
    )


def _target_projection_segments(
    targets: Any,
    module_path: Path,
    w_shape: tuple[int, int],
    lora_config: LoRAConfig,
    lora_mod: Any,
) -> tuple[bool, tuple[Any, ...]]:
    fused = targets.is_fused_qkv(module_path)
    out_dim_logical = w_shape[1] if lora_config.fan_in_fan_out else w_shape[0]
    segments = lora_mod._projection_segments_for_target(
        out_dim_logical,
        lora_config.target,
        fused=fused,
    )
    return fused, segments


_quantize = jax.jit(lignax.quantize, static_argnames=("spec", "compute_dtype"))


@eqx.filter_jit
def _loftq_factorize_weight(
    w_phys: jax.Array,
    qspec: lignax.QSpec,
    *,
    rank: int,
    scaling: float,
    sqrt_scaling: float,
    fan_in_fan_out: bool,
    projection_segments: tuple[Any, ...],
    num_iters: int,
    svd: Literal["lowrank", "full"],
    eff_cd: jnp.dtype,
    layer_key: PRNGKeyArray | None,
    lora_mod: Any,
) -> tuple[Any, jax.Array, jax.Array]:
    """Run ``num_iters`` float32 alternating quantization + SVD steps on one weight matrix."""

    iter_keys = (
        jr.split(layer_key, num_iters)
        if svd == "lowrank" and layer_key is not None
        else None
    )

    def factorize(residual_for_q, iter_idx):
        q_weight = lignax.quantize(residual_for_q, qspec, compute_dtype=eff_cd)
        q_dequant = q_weight.dequantize(jnp.float32)
        r_mat = (w_phys - q_dequant).T if fan_in_fan_out else (w_phys - q_dequant)
        if projection_segments:
            r_mat = lora_mod._mask_projection_segments(r_mat, projection_segments)
        iter_key = iter_keys[iter_idx] if iter_keys is not None else None
        u, sv, vh = _truncated_svd(r_mat, rank, svd=svd, key=iter_key)
        sqrt_sv = jnp.sqrt(jnp.maximum(sv, 0.0))
        lora_B_f32 = (u * sqrt_sv[None, :]) / sqrt_scaling
        lora_A_f32 = (sqrt_sv[:, None] * vh) / sqrt_scaling
        if projection_segments:
            lora_B_f32 = lora_mod._mask_projection_segments(
                lora_B_f32, projection_segments
            )
        return q_weight, lora_A_f32, lora_B_f32

    def refine(iter_idx, factors):
        _, a, b = factors
        delta = (b @ a) * scaling
        return factorize(w_phys - (delta.T if fan_in_fan_out else delta), iter_idx)

    factors = factorize(w_phys, 0)
    if num_iters > 1:
        factors = jax.lax.fori_loop(1, num_iters, refine, factors)
    q_weight, lora_A_f32, lora_B_f32 = factors
    return q_weight, lora_A_f32.astype(eff_cd), lora_B_f32.astype(eff_cd)


def apply_loftq[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    lora_config: LoRAConfig,
    *,
    num_iters: int = 1,
    svd: Literal["lowrank", "full"] = "lowrank",
    compute_dtype: DTypeLike | None = None,
    device: Placement = None,
    key: PRNGKeyArray | None = None,
    tagger: Tagger | None = None,
) -> M:
    """Alternately quantize and initialize LoRA factors (LoftQ) one layer at a time.

    Streams weights from host memory onto *device* across four partitions:
    1. ``target ∩ plan``: *num_iters* float32 alternating quantization + SVD steps;
    2. ``plan \\ target``: direct ``lignax.quantize`` onto *device*;
    3. ``target \\ plan``: standard float ``LoRALinear`` wrapping onto *device*;
    4. remaining array leaves: placed onto *device* when provided.

    Raises:
        ValueError: On invalid arguments, unsupported LoRA configs, non-dynamic or
            stochastic quantization specs, already-quantized or PEFT-wrapped models,
            empty ``target ∩ plan``, rank exceeding matrix dimensions, or missing *key*
            when ``svd == "lowrank"`` or ``target \\ plan`` is non-empty.
        TypeError: On non-linear modules matched by ``lora_config.target``.
    """

    from meristax.finetune.paths import path_to_str
    from meristax.finetune.peft import _compat, lora
    from meristax.finetune.peft import base as peft_base

    if type(num_iters) is not int or num_iters < 1:
        raise ValueError(f"num_iters must be an int >= 1, got {num_iters!r}.")
    if svd not in {"lowrank", "full"}:
        raise ValueError(f"svd must be 'lowrank' or 'full', got {svd!r}.")
    if type(lora_config) not in {lora.LoRAConfig, lora.RsLoRAConfig}:
        raise ValueError(
            "apply_loftq supports only LoRAConfig and RsLoRAConfig; got "
            f"{type(lora_config).__name__}."
        )
    if lora_config.rank < 1:
        raise ValueError(f"lora_config.rank must be >= 1, got {lora_config.rank!r}.")
    if lora_config.alpha <= 0:
        raise ValueError(f"lora_config.alpha must be > 0, got {lora_config.alpha!r}.")
    if lora_config.init != "kaiming_A_zero_B":
        raise ValueError(
            "apply_loftq requires lora_config.init == 'kaiming_A_zero_B'; got "
            f"{lora_config.init!r}."
        )
    if has_quantized_weights(model):
        raise ValueError(
            "apply_loftq expects an unquantized float model, but the model already "
            "holds QArray or FakeQuantized leaves."
        )
    if has_peft_wrappers(model):
        raise ValueError(
            "apply_loftq expects a base model without PEFT wrappers; apply LoftQ "
            "before attaching adapters."
        )
    if not isinstance(plan, lignax.QuantPlan):
        raise TypeError(f"plan must be a lignax.QuantPlan, got {type(plan).__name__}.")

    override_cd: jnp.dtype | None = None
    if compute_dtype is not None:
        override_cd = jnp.dtype(lignax.spec.normalize_float_dtype_name(compute_dtype))

    path_to_keypath: dict[str, tuple[Any, ...]] = {
        canonical_path: key_path
        for key_path, canonical_path, _leaf, _anc in lignax.paths.iter_tree_leaves(
            model
        )
    }
    plan_specs: dict[str, lignax.QSpec] = {}

    def _collect_plan(path: str, leaf: Any, chosen_spec: lignax.QSpec) -> Any:
        plan_specs[path] = chosen_spec
        return leaf

    try:
        lignax.apply_plan(model, plan, _collect_plan)
    except ValueError as exc:
        if has_quantized_activations(model) and "matched zero leaves" in str(exc):
            raise ValueError(
                f"{exc} Rebuild weight_plan(model, ...) after "
                "prepare_activations/calibrate_activations so weight paths match "
                "ActQuantized '.layer' segments."
            ) from exc
        raise

    plan_by_mpath: dict[Path, lignax.QSpec] = {}
    for canonical_path, chosen_spec in plan_specs.items():
        if isinstance(chosen_spec.range, (lignax.Fixed, lignax.Learned)):
            raise ValueError(
                f"apply_loftq requires dynamic quantization ranges, but {canonical_path!r} "
                f"uses {type(chosen_spec.range).__name__}."
            )
        if chosen_spec.rounding != "nearest":
            raise ValueError(
                f"apply_loftq requires rounding='nearest', but {canonical_path!r} "
                f"uses rounding={chosen_spec.rounding!r}."
            )
        mpath = key_path_to_path(path_to_keypath[canonical_path])
        plan_by_mpath[mpath] = chosen_spec

    targets = lora._lora_targets(model, lora_config.target, tagger=tagger)
    target_paths_set = set(targets.paths)

    target_and_plan: list[Path] = []
    target_only: list[Path] = []
    for module_path in sorted(targets.paths, key=path_to_str):
        weight_path = (*module_path, "weight")
        if weight_path in plan_by_mpath:
            target_and_plan.append(module_path)
        else:
            target_only.append(module_path)

    if not target_and_plan:
        if has_quantized_activations(model):
            raise ValueError(
                "apply_loftq found an empty intersection between lora_config.target "
                "and plan on an activation-wrapped model. Rebuild weight_plan(model, ...) "
                "after prepare_activations/calibrate_activations so weight paths match "
                "ActQuantized '.layer' segments."
            )
        raise ValueError(
            "apply_loftq found an empty intersection between lora_config.target and plan."
        )

    plan_only: list[Path] = sorted(
        (
            leaf_path
            for leaf_path in plan_by_mpath
            if not (
                leaf_path
                and leaf_path[-1] == "weight"
                and leaf_path[:-1] in target_paths_set
            )
        ),
        key=path_to_str,
    )

    # Validate linear-like targets, rank bounds, and layouts upfront before any allocation.
    for module_path in target_and_plan:
        module = peft_base.get_path(model, module_path)
        if not _compat.is_linear_like(module):
            raise TypeError(
                f"LoftQ target {path_to_str(module_path)!r} is "
                f"{type(module).__name__}, expected a linear-like module."
            )
        w_shape = _compat.linear_weight_shape(module)
        out_features, in_features = (
            (w_shape[1], w_shape[0]) if lora_config.fan_in_fan_out else w_shape
        )
        if lora_config.rank > min(out_features, in_features):
            raise ValueError(
                f"lora_config.rank={lora_config.rank} exceeds min weight dimension "
                f"{min(out_features, in_features)} at {path_to_str(module_path)!r}."
            )
        eff_cd = (
            _compat.linear_weight_dtype(module) if override_cd is None else override_cd
        )
        plan_by_mpath[(*module_path, "weight")].encoding.layout(w_shape, eff_cd)

    for module_path in target_only:
        module = peft_base.get_path(model, module_path)
        if not _compat.is_linear_like(module):
            raise TypeError(
                f"LoftQ target {path_to_str(module_path)!r} is "
                f"{type(module).__name__}, expected a linear-like module."
            )

    for leaf_path in plan_only:
        orig_leaf = peft_base.get_path(model, leaf_path)
        eff_cd = jnp.dtype(orig_leaf.dtype) if override_cd is None else override_cd
        plan_by_mpath[leaf_path].encoding.layout(tuple(orig_leaf.shape), eff_cd)

    if key is None and (svd == "lowrank" or bool(target_only)):
        raise ValueError(
            "apply_loftq requires key=... when svd='lowrank' or when target \\ plan "
            "contains unquantized LoRA modules."
        )

    if key is not None:
        if device is not None:
            key = jax.device_put(key, device)
        loftq_root_key, float_root_key = jr.split(key, 2)
        loftq_layer_keys: tuple[PRNGKeyArray | None, ...] = tuple(
            jr.split(loftq_root_key, len(target_and_plan))
        )
        float_layer_keys: tuple[PRNGKeyArray, ...] = (
            tuple(jr.split(float_root_key, len(target_only))) if target_only else ()
        )
    else:
        loftq_layer_keys = (None,) * len(target_and_plan)
        float_layer_keys = ()

    scaling = lora._scaling(lora_config.scaling, lora_config.alpha, lora_config.rank)
    sqrt_scaling = math.sqrt(scaling)

    updated: Any = model

    # 1. Partition plan \ target: quantize directly onto device before target
    # modules are wrapped (preserving paths if a custom plan targets non-weight
    # leaves on wrapped modules).
    for leaf_path in plan_only:
        orig_leaf = peft_base.get_path(updated, leaf_path)
        qspec = plan_by_mpath[leaf_path]
        eff_cd = jnp.dtype(orig_leaf.dtype) if override_cd is None else override_cd
        src_leaf = (
            jax.device_put(orig_leaf, device) if device is not None else orig_leaf
        )
        q_leaf = _quantize(src_leaf, qspec, compute_dtype=eff_cd)
        q_leaf = jax.block_until_ready(_place_tree(q_leaf, device))
        updated = eqx.tree_at(
            lambda tree, path=leaf_path: peft_base.get_path(tree, path),
            updated,
            q_leaf,
        )

    # 2. Partition target ∩ plan: layer-streamed LoftQ alternating quantization + SVD.
    for module_path, layer_key in zip(target_and_plan, loftq_layer_keys, strict=True):
        module = peft_base.get_path(updated, module_path)
        qspec = plan_by_mpath[(*module_path, "weight")]
        orig_weight = module.weight
        eff_cd = jnp.dtype(orig_weight.dtype) if override_cd is None else override_cd
        merged_qkv, projection_segments = _target_projection_segments(
            targets,
            module_path,
            (int(orig_weight.shape[0]), int(orig_weight.shape[1])),
            lora_config,
            lora,
        )
        w_phys = (
            jax.device_put(orig_weight, device).astype(jnp.float32)
            if device is not None
            else orig_weight.astype(jnp.float32)
        )
        if layer_key is not None:
            layer_key = _align_key_to_matrix(layer_key, w_phys)
        q_weight, lora_A, lora_B = _loftq_factorize_weight(
            w_phys,
            qspec,
            rank=lora_config.rank,
            scaling=scaling,
            sqrt_scaling=sqrt_scaling,
            fan_in_fan_out=lora_config.fan_in_fan_out,
            projection_segments=projection_segments,
            num_iters=num_iters,
            svd=svd,
            eff_cd=eff_cd,
            layer_key=layer_key,
            lora_mod=lora,
        )
        if device is not None:
            lora_A = jax.device_put(lora_A, device)
            lora_B = jax.device_put(lora_B, device)

        q_module = eqx.tree_at(lambda layer: layer.weight, module, q_weight)
        # Bound in-flight host transfers and SVD workspaces to one layer.
        jax.block_until_ready((q_weight, lora_A, lora_B))
        q_module = _place_tree(q_module, device)
        wrapped = lora._build_lora_wrapper(
            q_module,
            lora_config,
            lora_A=lora_A,
            lora_B=lora_B,
            merged_qkv=merged_qkv,
            projection_segments=projection_segments,
            metadata=(
                ("method", "loftq"),
                ("num_iters", str(num_iters)),
                ("svd", svd),
            ),
        )
        updated = eqx.tree_at(
            lambda tree, path=module_path: peft_base.get_path(tree, path),
            updated,
            wrapped,
        )

    # 3. Partition target \ plan: wrap float modules in standard LoRA on device.
    for module_path, subkey in zip(target_only, float_layer_keys, strict=True):
        module = _place_tree(peft_base.get_path(updated, module_path), device)
        fused, projection_segments = _target_projection_segments(
            targets,
            module_path,
            _compat.linear_weight_shape(module),
            lora_config,
            lora,
        )
        wrapped = lora._build_lora_wrapper(
            module,
            lora_config,
            key=subkey,
            merged_qkv=fused,
            projection_segments=projection_segments,
        )
        wrapped = _place_tree(wrapped, device)
        updated = eqx.tree_at(
            lambda tree, path=module_path: peft_base.get_path(tree, path),
            updated,
            wrapped,
        )

    # 4. Remaining unmatched array leaves: move to device for coherent placement.
    updated = _place_tree(updated, device)
    return updated


__all__ = ["Placement", "apply_loftq"]
