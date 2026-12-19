"""Layer selection, low-rank factorization, and adapter placement shared by QLoRA initializers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray

from meristax.core._quantize import (
    has_peft_wrappers,
    has_quantized_weights,
    require_no_compute_layers,
    strip_act_quant_layer_path,
)
from meristax.core.paths import get_at_path, path_to_str
from meristax.core.tags import Path, Tagger

from ._paths import detach_act_quant, node_at, planned_specs
from ._placement import Placement, place_like, place_tree, stage

if TYPE_CHECKING:
    from meristax.training.config import ProjectionSegment
    from meristax.training.peft.lora import LoRAConfig

type SVDMethod = Literal["lowrank", "full"]

_LOWRANK_OVERSAMPLING = 8
_LOWRANK_N_ITER = 2


@dataclass(frozen=True)
class AdapterTarget:
    """A linear layer that gets a LoRA adapter."""

    path: Path
    merged_qkv: bool
    projection_segments: tuple[ProjectionSegment, ...]
    key: PRNGKeyArray | None = None

    @property
    def weight_path(self) -> str:
        return path_to_str((*self.path, "weight"))


@dataclass(frozen=True)
class QLoRALayers:
    """Layers of a float model that a quantization plan and a LoRA target select.

    Paths refer to *model*, which holds no ``ActQuantized`` wrappers. ``specs`` has an
    entry for each planned weight: those of ``targets``, which also get an initialized
    adapter, and the others. Layers in ``float_targets`` are not planned, and get a
    standard LoRA adapter. Both kinds of targets have one key each, where one is needed.
    """

    model: Any
    specs: Mapping[str, lignax.QSpec]
    targets: tuple[AdapterTarget, ...]
    float_targets: tuple[AdapterTarget, ...]
    config: LoRAConfig
    compute_dtype: jnp.dtype | None

    @property
    def scaling(self) -> float:
        from meristax.training.peft import lora

        return lora._scaling(self.config.scaling, self.config.alpha, self.config.rank)

    def load(self, path: str, device: Placement | None) -> tuple[jax.Array, jnp.dtype]:
        """Return the float weight at *path* on *device*, and its compute dtype."""
        weight = stage(node_at(self.model, path), device)
        return weight, self.compute_dtype or jnp.dtype(weight.dtype)

    def place[T](self, tree: T, path: str, device: Placement | None) -> T:
        """Put what was computed from the weight at *path* where the returned model is."""
        if device is not None:
            return place_tree(tree, device)
        return place_like(tree, node_at(self.model, path))


def _validate_lora_config(config: Any, caller: str) -> None:
    from meristax.training.peft import lora

    if type(config) not in {lora.LoRAConfig, lora.RsLoRAConfig}:
        raise ValueError(
            f"{caller} supports only LoRAConfig and RsLoRAConfig; got "
            f"{type(config).__name__}."
        )
    if type(config.rank) is not int or config.rank < 1:
        raise ValueError(f"lora_config.rank must be an int >= 1, got {config.rank!r}.")
    if not math.isfinite(config.alpha) or config.alpha <= 0:
        raise ValueError(
            f"lora_config.alpha must be finite and > 0, got {config.alpha!r}."
        )
    if config.init != "kaiming_A_zero_B":
        raise ValueError(
            f"{caller} requires lora_config.init == 'kaiming_A_zero_B'; got "
            f"{config.init!r}."
        )


def _with_keys(targets: list[AdapterTarget], key: PRNGKeyArray) -> list[AdapterTarget]:
    keys = jr.split(key, len(targets)) if targets else ()
    return [replace(t, key=k) for t, k in zip(targets, keys, strict=True)]


def select_qlora_layers(
    model: eqx.Module,
    plan: lignax.QuantPlan,
    lora_config: LoRAConfig,
    *,
    svd: SVDMethod,
    compute_dtype: DTypeLike | None,
    device: Placement | None,
    key: PRNGKeyArray | None,
    tagger: Tagger | None,
    caller: str,
) -> QLoRALayers:
    """Match *plan* and ``lora_config.target`` against *model*, and check every layer.

    *plan* may have been built before or after ``prepare_activations``. Nothing is
    computed yet, so an invalid layer fails before any work is done. Errors name *caller*.
    """
    from meristax.training.peft import _compat, lora

    require_no_compute_layers(model, caller)
    if svd not in get_args(SVDMethod.__value__):
        raise ValueError(f"svd must be 'lowrank' or 'full', got {svd!r}.")
    _validate_lora_config(lora_config, caller)
    if has_quantized_weights(model):
        raise ValueError(
            f"{caller} expects an unquantized float model, but the model already "
            "holds QArray or FakeQuantized leaves."
        )
    if has_peft_wrappers(model):
        raise ValueError(
            f"{caller} expects a base model without PEFT wrappers; call it before "
            "attaching adapters."
        )

    clean_model, _ = detach_act_quant(model)
    specs = planned_specs(model, clean_model, plan)

    selected = lora._lora_targets(model, lora_config.target, tagger=tagger)
    planned, unplanned = [], []
    for physical_path in sorted(selected.paths, key=path_to_str):
        path = strip_act_quant_layer_path(model, physical_path)
        module = get_at_path(clean_model, path)
        if not _compat.is_linear_like(module):
            raise TypeError(
                f"LoRA target {path_to_str(path)!r} is {type(module).__name__}, "
                "expected a linear-like module."
            )
        shape = _compat.linear_weight_shape(module)
        fused = selected.is_fused_qkv(physical_path)
        target = AdapterTarget(
            path=path,
            merged_qkv=fused,
            projection_segments=lora._projection_segments_for_target(
                shape[1] if lora_config.fan_in_fan_out else shape[0],
                lora_config.target,
                fused=fused,
            ),
        )
        if target.weight_path not in specs:
            unplanned.append(target)
            continue
        if lora_config.rank > min(shape):
            raise ValueError(
                f"lora_config.rank={lora_config.rank} exceeds min weight dimension "
                f"{min(shape)} at {path_to_str(path)!r}."
            )
        planned.append(target)
    if not planned:
        raise ValueError(
            f"{caller} found an empty intersection between lora_config.target and plan."
        )
    if key is None and (svd == "lowrank" or unplanned):
        raise ValueError(
            f"{caller} requires key=... when svd='lowrank' or when target \\ plan "
            "contains unquantized LoRA modules."
        )

    if key is not None:
        target_key, float_key = jr.split(place_tree(key, device))
        planned = _with_keys(planned, target_key)
        unplanned = _with_keys(unplanned, float_key)
    return QLoRALayers(
        model=clean_model,
        specs=specs,
        targets=tuple(planned),
        float_targets=tuple(unplanned),
        config=lora_config,
        compute_dtype=(
            None
            if compute_dtype is None
            else jnp.dtype(lignax.spec.normalize_float_dtype_name(compute_dtype))
        ),
    )


@jax.default_matmul_precision("highest")
def truncated_svd(
    matrix: jax.Array,
    rank: int,
    *,
    svd: SVDMethod,
    key: PRNGKeyArray | None,
    root: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Truncate the SVD of the residual, optionally whitened as ``matrix @ root``.

    QR-stabilized subspace iteration (Halko et al., Algorithm 4.4) needs only
    products with a few vectors. Apply the root to those vectors to avoid
    forming a full whitened weight for each adapter.
    """

    m, n = matrix.shape
    min_dim = min(m, n)
    if svd == "full" or rank + _LOWRANK_OVERSAMPLING >= min_dim:
        if root is not None:
            matrix = matrix @ root
        u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
        return u[:, :rank], s[:rank], vh[:rank, :]

    assert key is not None
    q_dim = rank + _LOWRANK_OVERSAMPLING
    omega = jr.normal(key, (n, q_dim), dtype=jnp.float32)

    def project(z: jax.Array) -> jax.Array:
        return matrix @ (z if root is None else root @ z)

    def back_project(q: jax.Array) -> jax.Array:
        projected = q.T @ matrix
        return projected if root is None else projected @ root

    q, _ = jnp.linalg.qr(project(omega), mode="reduced")
    for _ in range(_LOWRANK_N_ITER):
        z, _ = jnp.linalg.qr(back_project(q).T, mode="reduced")
        q, _ = jnp.linalg.qr(project(z), mode="reduced")
    b_mat = back_project(q)
    u_b, s, vh = jnp.linalg.svd(b_mat, full_matrices=False)
    return q @ u_b[:, :rank], s[:rank], vh[:rank, :]


def split_singular_values(
    u: jax.Array, singular_values: jax.Array, vh: jax.Array, scaling: float
) -> tuple[jax.Array, jax.Array]:
    """Return ``(A, B)`` with ``scaling * B @ A == u @ diag(singular_values) @ vh``.

    Both factors get the square root of each singular value.
    """
    sqrt_scaling = math.sqrt(scaling)
    sqrt_values = jnp.sqrt(jnp.maximum(singular_values, 0.0))
    lora_A = (sqrt_values[:, None] * vh) / sqrt_scaling
    lora_B = (u * sqrt_values[None, :]) / sqrt_scaling
    return lora_A, lora_B


def check_adapter_range(path: str, peak: float, dtype: jnp.dtype) -> None:
    """Check the fitted factors before narrowing them to the layer dtype."""
    if not peak <= float(jnp.finfo(dtype).max):
        raise ValueError(
            f"The adapter of {path!r} has values up to {peak:.3g}, which {dtype} "
            "cannot represent. Check the inputs and LoRA scaling or use "
            "compute_dtype='float32' for low-precision weights."
        )


def attach_adapters(
    model: Any,
    layers: QLoRALayers,
    adapters: Mapping[str, tuple[jax.Array, jax.Array]],
    *,
    metadata: tuple[tuple[str, str], ...],
    device: Placement | None,
) -> Any:
    """Wrap the targets of *layers* in *model*, whose planned weights are quantized.

    *adapters* holds the factors ``(A, B)`` by weight path, for all but the float targets.
    """
    from meristax.training.peft import lora

    wrapped = []
    for target in layers.targets:
        lora_A, lora_B = adapters[target.weight_path]
        wrapped.append(
            lora._build_lora_wrapper(
                get_at_path(model, target.path),
                layers.config,
                lora_A=lora_A,
                lora_B=lora_B,
                merged_qkv=target.merged_qkv,
                projection_segments=target.projection_segments,
                metadata=metadata,
            )
        )
    for target in layers.float_targets:
        wrapped.append(
            lora._build_lora_wrapper(
                place_tree(get_at_path(model, target.path), device),
                layers.config,
                key=target.key,
                merged_qkv=target.merged_qkv,
                projection_segments=target.projection_segments,
            )
        )
    return eqx.tree_at(
        lambda tree: [
            get_at_path(tree, target.path)
            for target in (*layers.targets, *layers.float_targets)
        ],
        model,
        wrapped,
    )


__all__ = [
    "AdapterTarget",
    "QLoRALayers",
    "SVDMethod",
    "attach_adapters",
    "check_adapter_range",
    "select_qlora_layers",
    "split_singular_values",
    "truncated_svd",
]
