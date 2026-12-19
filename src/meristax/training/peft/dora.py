"""DoRA modules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp

from meristax.core._quantize import (
    REMAT_SAVE_NAME,
    is_compute_linear,
    is_linear_module,
    is_quantized_weight,
    logical_weight_dtype,
    logical_weight_shape,
    materialize_weight_deterministic,
    preserve_narrow_cast,
)
from meristax.core.layers._compute import ComputeLinear
from meristax.core.ops._norm import l2_norm, sqrt_nonnegative

from .._typing import Path, PyTree
from ..config import TargetSpec
from ..paths import path_to_str
from ..tags import Tagger
from . import _common
from ._compat import linear_weight, linear_weight_dtype
from .base import iter_wrappers, map_wrappers
from .lora import ScalingMode, _init_lora, _low_rank_update, _scaling

# A single small direction is cheaper than dispatching a cancellation check
# and several contractions. Cap that fast path at 2 MiB of working storage.
_DIRECT_NORM_BYTES = 2 * 1024 * 1024
_MIXED_CROSS_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class DoRAConfig:
    """Configuration for DoRA linear wrappers."""

    rank: int = 8
    alpha: float = 16.0
    scaling: ScalingMode = "alpha_over_r"
    dropout: float = 0.0
    init: str = "kaiming_A_zero_B"
    magnitude_axis: Literal["logical_output"] = "logical_output"
    magnitude_init: Literal["base_weight_norm"] = "base_weight_norm"
    norm_gradient: Literal["full", "detached"] = "full"
    norm_impl: Literal["auto", "dense", "factored"] = "auto"
    eps: float = 1e-6
    train_base: bool = False
    mergeable: bool = True
    target: TargetSpec = field(
        default_factory=lambda: TargetSpec(
            tags_any=("attention.qkv", "attention.proj"),
        )
    )


class DoRALinear(_common._BatchedPEFTMixin, eqx.Module):
    """Weight-decomposed low-rank adaptation for linear modules."""

    _is_peft_wrapper: ClassVar[bool] = True
    _reads_base_weight: ClassVar[bool] = True
    _supports_compute_base: ClassVar[bool] = True
    base: eqx.nn.Linear | ComputeLinear
    lora_A: jax.Array
    lora_B: jax.Array
    magnitude: jax.Array
    rank: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scaling_mode: ScalingMode = eqx.field(static=True)
    dropout: float = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    norm_gradient: Literal["full", "detached"] = eqx.field(static=True)
    norm_impl: Literal["dense", "factored"] = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.nn.Linear | ComputeLinear,
        *,
        rank: int,
        alpha: float,
        scaling: ScalingMode,
        dropout: float,
        eps: float,
        train_base: bool,
        mergeable: bool,
        key: jax.Array,
        magnitude_init: str = "base_weight_norm",
        norm_gradient: Literal["full", "detached"] = "full",
        norm_impl: Literal["dense", "factored"] = "dense",
        lora_A: jax.Array | None = None,
        lora_B: jax.Array | None = None,
        magnitude: jax.Array | None = None,
    ):
        if rank < 1:
            raise ValueError("DoRA rank must be >= 1.")
        if norm_gradient not in ("full", "detached"):
            raise ValueError("DoRA norm_gradient must be 'full' or 'detached'.")
        if not 0 <= dropout < 1:
            raise ValueError("DoRA dropout must be in [0, 1).")
        limits = jnp.finfo(jnp.promote_types(linear_weight_dtype(base), jnp.float32))
        if not limits.tiny <= eps <= limits.max:
            raise ValueError("DoRA eps must be positive and normal in the norm dtype.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling_mode = scaling
        self.dropout = dropout
        self.eps = eps
        self.train_base = train_base
        self.mergeable = mergeable
        self.norm_gradient = norm_gradient
        self.norm_impl = norm_impl
        if self.norm_impl not in {"dense", "factored"}:
            raise ValueError("DoRA norm_impl must be 'dense' or 'factored'.")
        if self.norm_impl == "dense" and is_quantized_weight(base.weight):
            raise ValueError(
                "DoRALinear with quantized base weights does not support "
                "norm_impl='dense'; use norm_impl='factored' or "
                "DoRAConfig(norm_impl='auto')."
            )
        if lora_A is None or lora_B is None:
            lora_A, lora_B = _init_lora(base, rank, key)
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.magnitude = (
            _init_magnitude(base, magnitude_init) if magnitude is None else magnitude
        )

    @property
    def scaling(self) -> float:
        return _scaling(self.scaling_mode, self.alpha, self.rank)

    def weight(self) -> jax.Array:
        base_weight = preserve_narrow_cast(linear_weight(self.base))
        dtype = jnp.result_type(base_weight, self.lora_A, self.lora_B)
        delta = jnp.matmul(
            self.lora_B,
            self.lora_A,
            precision="highest",
            preferred_element_type=jnp.result_type(dtype, jnp.float32),
        )
        direction = base_weight + self.scaling * delta
        # Differentiating two separately rounded directions can leave a
        # spurious gradient when the base and adapter nearly cancel.
        return (direction * self._magnitude_scale(direction)[:, None]).astype(
            jnp.result_type(dtype, self.magnitude)
        )

    def _magnitude_scale(self, direction: jax.Array | None = None) -> jax.Array:
        dtype = jnp.result_type(self.magnitude, jnp.float32)
        norm = self._direction_norm(direction)
        magnitude = self.magnitude.astype(dtype)
        # Compare in storage precision. XLA can elide a round trip through
        # BF16, and even x / x can differ from one on accelerators.
        same = norm.astype(self.magnitude.dtype) == self.magnitude
        ratio = magnitude / jnp.maximum(norm, self.eps)
        identity = (
            same
            & jnp.all(self.lora_B == 0, axis=1)
            & jnp.isfinite(magnitude)
            & (norm >= self.eps)
        )
        return ratio + jax.lax.stop_gradient(jnp.where(identity, 1 - ratio, 0))

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return self.dropout > 0.0

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        base_dtype = logical_weight_dtype(self.base.weight)
        is_compute = is_compute_linear(self.base)
        low_rank_input = (
            _common.wrapper_dropout(x, self.dropout, key)
            if self.dropout > 0.0 and not inference
            else x
        )
        dtype = jnp.result_type(x, base_dtype, self.lora_A, self.lora_B, jnp.float32)
        # Use the same adapter precision as the norm. TF32 rounding in
        # only the numerator is amplified when the two directions cancel.
        with jax.default_matmul_precision("highest"):
            delta = (
                _low_rank_update(low_rank_input, self.lora_A, self.lora_B, dtype=dtype)
                * self.scaling
            )
        scale = self._magnitude_scale()

        bias = self.base.bias
        if is_compute:
            assert isinstance(self.base, ComputeLinear)
            base = self.base.without_bias()(x).astype(dtype)
        else:

            def project():
                if x.ndim == 1:
                    return jnp.matmul(self.base.weight, x, preferred_element_type=dtype)
                return jnp.matmul(x, self.base.weight.T, preferred_element_type=dtype)

            if bias is not None and jnp.result_type(base_dtype, x) != dtype:
                # Native bias fusion varies between GEMV and GEMM. Select one
                # projection per layer and retain both adapter derivatives.
                native = jnp.all(scale == 1) & jnp.all(self.lora_B == 0)
                base = jax.lax.cond(native, lambda: self.base(x).astype(dtype), project)
                # Cancel the scaled bias in the native branch, including its
                # contribution to the magnitude gradient.
                bias = jnp.where(native, (1 - scale) * bias, bias)
            else:
                base = project()
        base = jax.ad_checkpoint.checkpoint_name(base, REMAT_SAVE_NAME)
        y = scale * (base + delta)
        if bias is not None:
            y = y + bias
        return _common.as_activation(y, x)

    @property
    def _direct_norm(self) -> bool:
        if is_quantized_weight(self.base.weight):
            return False
        base_dtype = logical_weight_dtype(self.base.weight)
        base_shape = logical_weight_shape(self.base.weight)
        dtype = jnp.result_type(base_dtype, self.lora_A, self.lora_B, jnp.float32)
        return (
            self.norm_impl == "dense"
            or math.prod(base_shape) * dtype.itemsize <= _DIRECT_NORM_BYTES
        )

    def _direction_norm(self, direction: jax.Array | None = None) -> jax.Array:
        """Row norms of the adapted weight in at least FP32."""
        base_dtype = logical_weight_dtype(self.base.weight)
        acc_dtype = jnp.result_type(base_dtype, self.lora_A, self.lora_B, jnp.float32)
        if direction is not None:
            direction_norm = l2_norm(direction, axis=1)
        elif is_quantized_weight(self.base.weight):
            dyn, stat = eqx.partition(
                (
                    jax.lax.stop_gradient(self.base.weight),
                    self.lora_A,
                    self.lora_B,
                ),
                eqx.is_array,
            )

            def _run(d):
                d = jax.lax.optimization_barrier(d)
                w_q, la, lb = eqx.combine(d, stat)
                w = materialize_weight_deterministic(w_q, out_dtype=base_dtype)
                return _factored_norm(
                    w,
                    la,
                    lb,
                    self.scaling,
                    acc_dtype=acc_dtype,
                )

            direction_norm = jax.checkpoint(
                _run,
                policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME),
            )(dyn)
        elif self._direct_norm:
            weight = preserve_narrow_cast(self.base.weight).astype(acc_dtype)
            lora_A = self.lora_A.astype(acc_dtype)
            lora_B = self.lora_B.astype(acc_dtype)
            delta = jnp.matmul(lora_B, lora_A, precision="highest")
            direction_norm = l2_norm(weight + delta * self.scaling, axis=1)
        else:
            direction_norm = _factored_norm(
                self.base.weight,
                self.lora_A,
                self.lora_B,
                self.scaling,
                acc_dtype=acc_dtype,
            )
        if self.norm_gradient == "detached":
            direction_norm = jax.lax.stop_gradient(direction_norm)
        return direction_norm


class DoRAMergedLinear(DoRALinear):
    """DoRA wrapper for fused projections such as QKV linears."""


def apply_dora(
    model: PyTree,
    config: DoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply DoRA wrappers to selected linears."""

    config = DoRAConfig() if config is None else config
    targets = _common.resolve_module_targets(
        model, config.target, tagger=tagger, rewrites=("weight",), own=DoRALinear
    )

    def build(module_path: Path, module: Any, subkey: jax.Array) -> DoRALinear:
        if not is_linear_module(module):
            raise TypeError(
                f"DoRA target {path_to_str(module_path)!r} is "
                f"{type(module).__name__}, expected eqx.nn.Linear or ComputeLinear."
            )
        wrapper_type = (
            DoRAMergedLinear if targets.is_fused_qkv(module_path) else DoRALinear
        )
        if config.init != "kaiming_A_zero_B":
            raise ValueError(
                f"Unsupported DoRA init {config.init!r}; expected kaiming_A_zero_B."
            )
        if config.norm_impl == "auto":
            norm_impl: Literal["dense", "factored"] = (
                "factored" if is_quantized_weight(module.weight) else "dense"
            )
        elif config.norm_impl in {"dense", "factored"}:
            norm_impl = config.norm_impl
        else:
            raise ValueError("DoRA norm_impl must be 'auto', 'dense', or 'factored'.")
        return wrapper_type(
            module,
            rank=config.rank,
            alpha=config.alpha,
            scaling=config.scaling,
            dropout=config.dropout,
            eps=config.eps,
            train_base=config.train_base,
            mergeable=config.mergeable,
            magnitude_init=config.magnitude_init,
            norm_gradient=config.norm_gradient,
            norm_impl=norm_impl,
            key=subkey,
        )

    return _common.wrap_targets(model, targets.paths, DoRALinear, key, build)


def merge_dora(model: PyTree) -> PyTree:
    """Fold every DoRA wrapper into its base ``eqx.nn.Linear`` module."""

    return map_wrappers(model, DoRALinear, _fold_dora)


def _fold_dora(module: DoRALinear) -> eqx.Module:
    if not module.mergeable:
        raise ValueError("This DoRA module is not mergeable.")
    _common.require_linear_base(module.base, "DoRA")
    return eqx.tree_at(
        lambda linear: linear.weight,
        module.base,
        module.weight().astype(module.base.weight.dtype),
    )


def iter_dora_modules(model: PyTree) -> tuple[tuple[Path, DoRALinear], ...]:
    """Return path/module pairs for DoRA wrappers in ``model``."""

    return iter_wrappers(model, DoRALinear)


def _base_cross(weight: jax.Array, a: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """Project the base onto the same adapter rows used to form the Gram."""
    widen = jnp.result_type(weight, a) != weight.dtype

    def project(w):
        if widen:
            w = preserve_narrow_cast(w)
        return jnp.matmul(w, a.T, precision="highest", preferred_element_type=dtype)

    # JAX 0.11.2 materializes the widened weight for mixed GEMMs. Bound
    # that scratch during the forward and its pullback. 0.12.1 fuses the cast.
    if (
        widen
        and jax.__version_info__ < (0, 12, 1)
        and weight.size * dtype.itemsize > _MIXED_CROSS_BYTES
    ):
        rows = max(1, _MIXED_CROSS_BYTES // (weight.shape[1] * dtype.itemsize))
        return jax.lax.map(jax.checkpoint(project), weight, batch_size=rows)
    return project(weight)


def _factored_norm(
    weight: jax.Array,
    lora_A: jax.Array,
    lora_B: jax.Array,
    scaling: float,
    *,
    acc_dtype: jnp.dtype,
) -> jax.Array:
    """Row norms of ``weight + scaling * lora_B @ lora_A`` without forming it."""

    base_sq = jax.ad_checkpoint.checkpoint_name(
        jnp.sum(jnp.square(preserve_narrow_cast(weight).astype(acc_dtype)), axis=1),
        REMAT_SAVE_NAME,
    )
    base_cross = jax.ad_checkpoint.checkpoint_name(
        _base_cross(weight, lora_A, acc_dtype),
        REMAT_SAVE_NAME,
    )
    lora_A_acc = lora_A.astype(acc_dtype)
    lora_B_acc = lora_B.astype(acc_dtype)
    gram = jnp.matmul(lora_A_acc, lora_A_acc.T, precision="highest")
    cross = 2.0 * scaling * jnp.sum(lora_B_acc * base_cross, axis=1)
    delta_sq = (scaling**2) * jnp.einsum(
        "or,rs,os->o", lora_B_acc, gram, lora_B_acc, precision="highest"
    )
    squared = base_sq + cross + delta_sq
    # Recompute in row tiles when cancellation loses two decimal digits
    # or more. Dividing by a small, inaccurate norm distorts its gradient.
    cancellation = squared < 1e-2 * (base_sq + delta_sq)
    unsafe = ~jnp.isfinite(squared) | (squared <= jnp.finfo(acc_dtype).tiny)

    def direct_norm():
        @jax.checkpoint
        def row_norm(row):
            w, b = row
            direction = (
                preserve_narrow_cast(w).astype(acc_dtype)
                + jnp.matmul(b, lora_A_acc, precision="highest") * scaling
            )
            return l2_norm(direction, axis=0)

        # A partial final tile avoids one kernel per row for odd widths.
        # Cap short rows too, to bound backward scratch under rematerialization.
        row_bytes = weight.shape[1] * acc_dtype.itemsize
        rows = max(1, min(128, weight.shape[0], _DIRECT_NORM_BYTES // row_bytes))
        return jax.lax.map(row_norm, (weight, lora_B_acc), batch_size=rows)

    return jax.lax.cond(
        jnp.any(cancellation | unsafe),
        direct_norm,
        lambda: sqrt_nonnegative(squared),
    )


def _init_magnitude(
    base: eqx.nn.Linear | ComputeLinear, magnitude_init: str
) -> jax.Array:
    if magnitude_init == "base_weight_norm":
        base_dtype = linear_weight_dtype(base)
        acc_dtype = jnp.promote_types(base_dtype, jnp.float32)
        weight = materialize_weight_deterministic(base.weight, out_dtype=base_dtype)
        return l2_norm(preserve_narrow_cast(weight).astype(acc_dtype), axis=1).astype(
            base_dtype
        )
    raise ValueError(
        "Unsupported DoRA magnitude_init "
        f"{magnitude_init!r}; expected 'base_weight_norm'."
    )


__all__ = (
    "DoRAConfig",
    "DoRALinear",
    "DoRAMergedLinear",
    "apply_dora",
    "iter_dora_modules",
    "merge_dora",
)
