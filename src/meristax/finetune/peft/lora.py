"""LoRA modules and model surgery."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from heapq import merge
from itertools import islice, repeat
from typing import Any, ClassVar, Literal, Protocol, cast

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from meristax.core._quantize import is_quantized_weight, strip_act_quant_layer_path
from meristax.core.parameters import buffer
from meristax.core.paths import replace_at_paths

from .._typing import Path, PyTree
from ..calibration import _solver_matrix, _svd_variance_ratios
from ..config import (
    CalibrationArtifact,
    FineTuneBundle,
    FineTuneBundleError,
    ProjectionSegment,
    TargetSpec,
    WeightLayout,
)
from ..paths import path_to_str, str_to_path
from ..tags import Tagger
from . import _common
from ._compat import (
    bundle_get_path as _bundle_get_path,
)
from ._compat import (
    hash_inexact_pytree,
)
from ._compat import (
    is_linear_like as _is_linear_like,
)
from ._compat import (
    linear_bias as _linear_bias,
)
from ._compat import (
    linear_weight as _linear_weight,
)
from ._compat import (
    linear_weight_dtype as _linear_weight_dtype,
)
from ._compat import (
    linear_weight_shape as _linear_weight_shape,
)
from ._compat import (
    require_dense_linear_weight as _require_dense_linear_weight,
)
from .base import (
    get_path,
    iter_wrappers,
    map_wrappers,
    map_wrappers_innermost_first,
)

ScalingMode = Literal["alpha_over_r", "alpha_over_sqrt_r"]


class _LinearLike(Protocol):
    weight: jax.Array
    bias: jax.Array | None

    def __call__(self, x: jax.Array, *args: object, **kwargs: object) -> jax.Array: ...


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for applying LoRA to linear modules."""

    rank: int = 8
    alpha: float = 16.0
    scaling: ScalingMode = "alpha_over_r"
    dropout: float = 0.0
    target: TargetSpec = field(
        default_factory=lambda: TargetSpec(
            tags_any=("attention.qkv", "attention.proj"),
        )
    )
    init: str = "kaiming_A_zero_B"
    train_base: bool = False
    mergeable: bool = True
    fan_in_fan_out: bool = False
    weight_layout: WeightLayout | None = None


@dataclass(frozen=True)
class RsLoRAConfig(LoRAConfig):
    """Rank-stabilized LoRA configuration."""

    rank: int = 32
    alpha: float = 16.0
    scaling: ScalingMode = "alpha_over_sqrt_r"


@dataclass(frozen=True)
class PiSSAConfig(LoRAConfig):
    """PiSSA initialization configuration for LoRA factors."""

    rank: int = 16
    init: str = "pissa"
    svd: str = "truncated"
    niter: int = 4
    residual_handling: str = "freeze_residual"
    fallback_init: str = "kaiming_A_zero_B"


@dataclass(frozen=True)
class StaticRankMaskedLoRAConfig(LoRAConfig):
    """Static rank-mask LoRA configuration."""

    rank: int = 12
    initial_rank: int = 12
    target_rank: int = 8
    min_rank: int = 1
    max_rank: int = 16
    rank_mask_init: Literal["all_active", "target_rank"] = "all_active"


@dataclass(frozen=True)
class AdaLoRAMetadata:
    """Static metadata for an AdaLoRA SVD-triplet adapter."""

    logical_id: str = ""
    profile_id: str = "safe_default"


@dataclass(frozen=True)
class AdaLoRAConfig(LoRAConfig):
    """Paper-form AdaLoRA SVD-triplet adapter configuration."""

    rank: int = 12
    alpha: float = 16.0
    scaling: ScalingMode = "alpha_over_r"
    init: str = "adalora_zero_singular"


@dataclass(frozen=True)
class LoRAFAConfig(LoRAConfig):
    """LoRA-FA configuration contract."""

    A_init: Literal["gaussian", "orthonormal_rows"] = "orthonormal_rows"
    gradient_mode: Literal["frozen_A", "corrected_v3"] = "corrected_v3"
    gram_ridge: float = 1e-6
    custom_vjp: bool = True


@dataclass(frozen=True)
class RandLoRAConfig(LoRAConfig):
    """RandLoRA frozen-random-basis composition configuration."""

    rank: int = 1
    alpha: float = 1.0
    basis_count: int = 4
    seed: int | None = None
    init_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("RandLoRA rank must be >= 1.")
        if self.basis_count < 1:
            raise ValueError("RandLoRA basis_count must be >= 1.")
        if self.init_scale <= 0.0:
            raise ValueError("RandLoRA init_scale must be positive.")


@dataclass(frozen=True)
class CalibrationSpec:
    """Calibration-data request for data-aware initializers."""

    artifact_kind: str
    sample_count: int | None = None
    data_fingerprint: str | None = None


@dataclass(frozen=True)
class EVAInitializerConfig:
    """Explained Variance Adaptation initializer contract."""

    rank_budget: int
    per_layer_min_rank: int = 0
    per_layer_max_rank: int | None = None
    allocation: Literal["explained_variance"] = "explained_variance"
    activation_centering: bool = False
    svd: Literal["randomized", "full"] = "randomized"
    calibration: CalibrationSpec | None = None


@dataclass(frozen=True)
class FourierFTConfig:
    """FourierFT sparse spectral delta configuration contract."""

    num_coefficients: int
    frequency_selection: Literal["random", "low_frequency", "explicit"] = "random"
    coefficient_dtype: str = "float32"
    reconstruction: Literal["conjugate_symmetric", "real_projection"] = (
        "conjugate_symmetric"
    )
    scale: float = 1.0
    seed: int | None = None
    frequency_indices: tuple[int, ...] = ()
    target: TargetSpec = field(
        default_factory=lambda: TargetSpec(
            tags_any=("attention.qkv", "attention.proj"),
        )
    )


def _lora_accumulation(*operands: jax.Array) -> jnp.dtype | None:
    # Even at unit scale the hidden projection or its cotangent can exceed
    # FP16 range before a small (or zero) second factor is applied.
    if all(x.dtype == jnp.float16 for x in operands):
        return jnp.dtype(jnp.float32)
    return None


def _low_rank_update(
    x: jax.Array,
    a: jax.Array,
    b: jax.Array,
    *,
    dtype: jnp.dtype | None = None,
    rank_scale: jax.Array | None = None,
) -> jax.Array:
    """Apply B A along the last axis with an optional diagonal rank scale."""
    if dtype is None:
        dtype = _lora_accumulation(x, a)
    hidden = (
        jnp.matmul(a, x, preferred_element_type=dtype)
        if x.ndim == 1
        else jnp.matmul(x, a.T, preferred_element_type=dtype)
    )
    if rank_scale is not None:
        hidden = hidden * rank_scale
    return b @ hidden if x.ndim == 1 else hidden @ b.T


def _low_rank_delta(a: jax.Array, b: jax.Array, scale: float) -> jax.Array:
    """Keep the scaled product wide until its caller chooses the destination."""
    return (
        jnp.matmul(
            b, a, precision="highest", preferred_element_type=_lora_accumulation(a, b)
        )
        * scale
    )


def _lora_inputs(
    base: _LinearLike,
    x: jax.Array,
    dropout: float,
    merged: bool,
    key: jax.Array | None,
    inference: bool | None,
) -> tuple[jax.Array, jax.Array]:
    """Route the base key independently and restrict dropout to the adapter branch."""
    active = dropout > 0.0 and not merged
    dropout_key, base_key = _common.wrapper_keys(
        key, dropout=active, base=base, inference=inference
    )
    y = _common.call_base(base, x, key=base_key, inference=inference)
    if active and not inference:
        x = _common.wrapper_dropout(x, dropout, dropout_key)
    return y, x


class LoRALinear(_common._BatchedPEFTMixin, eqx.Module):
    """LoRA wrapper for linear-like modules."""

    _is_peft_wrapper: ClassVar[bool] = True
    base: _LinearLike
    lora_A: jax.Array
    lora_B: jax.Array
    rank_mask: jax.Array | None
    base_weight_delta: jax.Array | None = buffer()
    rank: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scaling_mode: ScalingMode = eqx.field(static=True)
    dropout: float = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    fan_in_fan_out: bool = eqx.field(static=True)
    merged: bool = eqx.field(static=True)
    projection_segments: tuple[ProjectionSegment, ...] = eqx.field(static=True)
    metadata: tuple[tuple[str, str], ...] = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        *,
        rank: int,
        alpha: float,
        scaling: ScalingMode,
        dropout: float,
        train_base: bool,
        mergeable: bool,
        key: jax.Array | None = None,
        fan_in_fan_out: bool = False,
        lora_A: jax.Array | None = None,
        lora_B: jax.Array | None = None,
        rank_mask: jax.Array | None = None,
        base_weight_delta: jax.Array | None = None,
        merged: bool = False,
        projection_segments: tuple[ProjectionSegment, ...] = (),
        metadata: tuple[tuple[str, str], ...] = (),
    ):
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1.")
        _linear_weight_shape(base)
        self.base = cast(_LinearLike, base)
        self.rank = rank
        self.alpha = alpha
        self.scaling_mode = scaling
        self.dropout = dropout
        self.train_base = train_base
        self.mergeable = mergeable
        self.fan_in_fan_out = fan_in_fan_out
        self.merged = merged
        self.projection_segments = projection_segments
        self.metadata = metadata

        if lora_A is None or lora_B is None:
            if key is None:
                raise ValueError(
                    "LoRALinear requires key when lora_A or lora_B is not provided."
                )
            lora_A, lora_B = _init_lora(
                base,
                rank,
                key,
                fan_in_fan_out=fan_in_fan_out,
            )
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.rank_mask = rank_mask
        self.base_weight_delta = base_weight_delta

    @property
    def scaling(self) -> float:
        return _scaling(self.scaling_mode, self.alpha, self.rank)

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return (self.dropout > 0 and not self.merged) or _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        y, x_drop = _lora_inputs(
            self.base, x, self.dropout, self.merged, key, inference
        )
        if self.merged:
            return _common.as_activation(y, x)
        update = _low_rank_update(x_drop, self.lora_A, self._active_lora_B())
        return _common.as_activation(y + update * self.scaling, x)

    def _active_lora_B(self) -> jax.Array:
        lora_B = self.lora_B
        if self.rank_mask is not None:
            lora_B = lora_B * self.rank_mask[None, :]
        return _mask_projection_segments(lora_B, self.projection_segments)

    def delta_weight(self) -> jax.Array:
        """Return the dense LoRA delta in base weight layout."""

        return self._merge_delta().astype(jnp.result_type(self.lora_A, self.lora_B))

    def _merge_delta(self) -> jax.Array:
        delta = _low_rank_delta(self.lora_A, self._active_lora_B(), self.scaling)
        return delta.T if self.fan_in_fan_out else delta

    def merge(self):
        """Return a module with the LoRA delta folded into ``base.weight``."""

        return _merge_additive_lora(self, "LoRA")

    def unmerge(self):
        """Return a module with the LoRA delta removed from ``base.weight``."""

        return _unmerge_additive_lora(self)


class LoRAMergedLinear(LoRALinear):
    """LoRA wrapper for fused projections such as QKV linears."""


class LoRAFALinear(_common._BatchedPEFTMixin, eqx.Module):
    """LoRA-FA wrapper with frozen A and trainable B."""

    _is_peft_wrapper: ClassVar[bool] = True
    base: _LinearLike
    frozen_A: jax.Array = buffer()
    lora_fa_B: jax.Array
    correction_matrix: jax.Array = buffer()
    rank: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scaling_mode: ScalingMode = eqx.field(static=True)
    gradient_mode: Literal["frozen_A", "corrected_v3"] = eqx.field(static=True)
    gram_ridge: float = eqx.field(static=True)
    custom_vjp: bool = eqx.field(static=True)
    dropout: float = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    merged: bool = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        *,
        rank: int,
        alpha: float,
        scaling: ScalingMode,
        A_init: Literal["gaussian", "orthonormal_rows"],
        gradient_mode: Literal["frozen_A", "corrected_v3"],
        gram_ridge: float,
        custom_vjp: bool,
        train_base: bool,
        mergeable: bool,
        key: jax.Array,
        frozen_A: jax.Array | None = None,
        lora_fa_B: jax.Array | None = None,
        correction_matrix: jax.Array | None = None,
        dropout: float = 0.0,
        merged: bool = False,
    ):
        if rank < 1:
            raise ValueError("LoRA-FA rank must be >= 1.")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA-FA alpha must be finite and positive.")
        if not math.isfinite(gram_ridge) or gram_ridge < 0:
            raise ValueError("LoRA-FA gram_ridge must be finite and nonnegative.")
        if not 0 <= dropout < 1:
            raise ValueError("LoRA-FA dropout must be in [0, 1).")
        if gradient_mode not in {"frozen_A", "corrected_v3"}:
            raise ValueError(
                "LoRAFAConfig.gradient_mode must be 'frozen_A' or 'corrected_v3'."
            )
        out_features, in_features = _linear_weight_shape(base)
        weight_dtype = _linear_weight_dtype(base)
        self.base = cast(_LinearLike, base)
        self.rank = rank
        self.alpha = alpha
        self.scaling_mode = scaling
        self.gradient_mode = gradient_mode
        self.gram_ridge = gram_ridge
        self.custom_vjp = custom_vjp
        self.dropout = dropout
        self.train_base = train_base
        self.mergeable = mergeable
        self.merged = merged
        self.frozen_A = (
            _init_lora_fa_A(rank, in_features, key, weight_dtype, A_init)
            if frozen_A is None
            else frozen_A
        )
        self.lora_fa_B = (
            jnp.zeros((out_features, rank), dtype=weight_dtype)
            if lora_fa_B is None
            else lora_fa_B
        )
        self.correction_matrix = (
            _lora_fa_correction_matrix(self.frozen_A, gram_ridge)
            if correction_matrix is None
            else correction_matrix
        )

    @property
    def lora_A(self) -> jax.Array:
        """Expose the frozen A factor for inspection without making it trainable."""

        return self.frozen_A

    @property
    def lora_B(self) -> jax.Array:
        """Expose the trainable B factor using the ordinary LoRA convention."""

        return self.lora_fa_B

    @property
    def scaling(self) -> float:
        return _scaling(self.scaling_mode, self.alpha, self.rank)

    @property
    def _needs_key(self) -> bool:
        return (self.dropout > 0 and not self.merged) or _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        y, x_drop = _lora_inputs(
            self.base, x, self.dropout, self.merged, key, inference
        )
        if self.merged:
            return _common.as_activation(y, x)
        a = jax.lax.stop_gradient(self.frozen_A)
        b = self.lora_fa_B
        dtype = None
        if self.custom_vjp:
            dtype = jnp.result_type(a, b, x, jnp.float32)
            b = b.astype(dtype)
            if self.gradient_mode == "corrected_v3":
                b = _with_fa_gradient(
                    b, self.correction_matrix.astype(dtype), self.scaling
                )
        update = _low_rank_update(x_drop, a, b, dtype=dtype) * self.scaling
        return _common.as_activation(y + update, x)

    def delta_weight(self) -> jax.Array:
        """Return the dense LoRA-FA delta in base weight layout."""

        return self._merge_delta().astype(
            jnp.result_type(self.frozen_A, self.lora_fa_B)
        )

    def _merge_delta(self) -> jax.Array:
        return _low_rank_delta(self.frozen_A, self.lora_fa_B, self.scaling)

    def corrected_B_gradient(self, raw_grad_B: jax.Array) -> jax.Array:
        """Return the v3 projected LoRA-FA gradient for the B factor."""

        if self.gradient_mode == "frozen_A":
            return raw_grad_B
        return _correct_fa_gradient(raw_grad_B, self.correction_matrix, self.scaling)

    def merge(self):
        """Return a module with the LoRA-FA delta folded into ``base.weight``."""

        return _merge_additive_lora(self, "LoRA-FA")

    def unmerge(self):
        """Return a module with the LoRA-FA delta removed from ``base.weight``."""

        return _unmerge_additive_lora(self)


class RandLoRALinear(_common._BatchedPEFTMixin, eqx.Module):
    """RandLoRA wrapper with frozen random bases and trainable composition scales."""

    _is_peft_wrapper: ClassVar[bool] = True
    base: _LinearLike
    random_A: jax.Array = buffer()
    random_B: jax.Array = buffer()
    basis_scales: jax.Array
    rank: int = eqx.field(static=True)
    basis_count: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scaling_mode: ScalingMode = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    merged: bool = eqx.field(static=True)
    seed: int | None = eqx.field(static=True)
    projection_segments: tuple[ProjectionSegment, ...] = eqx.field(static=True)
    metadata: tuple[tuple[str, str], ...] = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        *,
        rank: int,
        basis_count: int,
        alpha: float,
        scaling: ScalingMode,
        init_scale: float,
        train_base: bool,
        mergeable: bool,
        key: jax.Array,
        seed: int | None = None,
        random_A: jax.Array | None = None,
        random_B: jax.Array | None = None,
        basis_scales: jax.Array | None = None,
        merged: bool = False,
        projection_segments: tuple[ProjectionSegment, ...] = (),
        metadata: tuple[tuple[str, str], ...] = (),
    ):
        if rank < 1:
            raise ValueError("RandLoRA rank must be >= 1.")
        if basis_count < 1:
            raise ValueError("RandLoRA basis_count must be >= 1.")
        if init_scale <= 0.0:
            raise ValueError("RandLoRA init_scale must be positive.")
        out_features, in_features = _linear_weight_shape(base)
        weight_dtype = _linear_weight_dtype(base)
        if seed is not None:
            key = jr.PRNGKey(seed)
        key_a, key_b = jr.split(key, 2)
        self.base = cast(_LinearLike, base)
        self.rank = rank
        self.basis_count = basis_count
        self.alpha = alpha
        self.scaling_mode = scaling
        self.train_base = train_base
        self.mergeable = mergeable
        self.merged = merged
        self.seed = seed
        self.projection_segments = projection_segments
        self.metadata = metadata
        self.random_A = (
            jr.normal(
                key_a,
                (basis_count, rank, in_features),
                dtype=weight_dtype,
            )
            * (init_scale / jnp.sqrt(in_features))
            if random_A is None
            else random_A
        )
        self.random_B = (
            jr.normal(
                key_b,
                (basis_count, out_features, rank),
                dtype=weight_dtype,
            )
            * (init_scale / jnp.sqrt(rank))
            if random_B is None
            else random_B
        )
        self.basis_scales = (
            jnp.zeros((basis_count,), dtype=weight_dtype)
            if basis_scales is None
            else basis_scales
        )

    @property
    def scaling(self) -> float:
        return _scaling(self.scaling_mode, self.alpha, self.rank)

    @property
    def _needs_key(self) -> bool:
        # A base that needs the key and mode gets them through this wrapper.
        return _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        y = _common.call_base(self.base, x, key=key, inference=inference)
        if self.merged:
            return _common.as_activation(y, x)
        hidden = jnp.einsum(
            "bri,...i->...br",
            jax.lax.stop_gradient(self.random_A),
            x,
            preferred_element_type=_lora_accumulation(x, self.random_A),
        )
        update = jnp.einsum(
            "bor,...br->o...",
            jax.lax.stop_gradient(self.random_B),
            hidden * self.basis_scales[:, None],
        )
        update = _mask_projection_segments(update, self.projection_segments)
        return _common.as_activation(y + jnp.moveaxis(update, 0, -1) * self.scaling, x)

    def delta_weight(self) -> jax.Array:
        """Return the dense update composed from all random bases."""

        dtype = jnp.result_type(self.random_A, self.random_B, self.basis_scales)
        return self._merge_delta().astype(dtype)

    def _merge_delta(self) -> jax.Array:
        dtype = _lora_accumulation(self.random_A, self.random_B, self.basis_scales)
        delta = (
            jnp.einsum(
                "b,bor,bri->oi",
                self.basis_scales,
                jax.lax.stop_gradient(self.random_B),
                jax.lax.stop_gradient(self.random_A),
                precision="highest",
                preferred_element_type=dtype,
            )
            * self.scaling
        )
        return _mask_projection_segments(delta, self.projection_segments)

    def merge(self):
        """Return a module with the RandLoRA delta folded into ``base.weight``."""

        return _merge_additive_lora(self, "RandLoRA")

    def unmerge(self):
        """Return a module with the RandLoRA delta removed from ``base.weight``."""

        return _unmerge_additive_lora(self)


class FourierFTLinear(_common._BatchedPEFTMixin, eqx.Module):
    """Sparse spectral delta wrapper for linear-like modules."""

    _is_peft_wrapper: ClassVar[bool] = True
    base: _LinearLike
    frequency_indices: jax.Array
    coefficients_real: jax.Array
    coefficients_imag: jax.Array
    weight_shape: tuple[int, int] = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    reconstruction: Literal["conjugate_symmetric", "real_projection"] = eqx.field(
        static=True
    )
    frequency_selection: Literal["random", "low_frequency", "explicit"] = eqx.field(
        static=True
    )
    seed: int | None = eqx.field(static=True)
    transform_normalization: str = eqx.field(static=True)
    reshape_convention: str = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    merged: bool = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        *,
        frequency_indices: jax.Array,
        coefficient_dtype: str,
        reconstruction: Literal["conjugate_symmetric", "real_projection"],
        frequency_selection: Literal["random", "low_frequency", "explicit"],
        seed: int | None,
        scale: float,
        train_base: bool,
        mergeable: bool,
        coefficients_real: jax.Array | None = None,
        coefficients_imag: jax.Array | None = None,
        merged: bool = False,
    ):
        weight_shape = _linear_weight_shape(base)
        dtype = _coefficient_dtype(coefficient_dtype)
        self.base = cast(_LinearLike, base)
        self.frequency_indices = frequency_indices.astype(jnp.int32)
        self.weight_shape = weight_shape
        self.scale = scale
        self.reconstruction = reconstruction
        self.frequency_selection = frequency_selection
        self.seed = seed
        self.transform_normalization = "jax.numpy.fft.ifft default 1/n inverse scaling"
        self.reshape_convention = "row_major_flatten_out_in"
        self.train_base = train_base
        self.mergeable = mergeable
        self.merged = merged
        self.coefficients_real = (
            jnp.zeros((self.frequency_indices.shape[0],), dtype=dtype)
            if coefficients_real is None
            else coefficients_real
        )
        self.coefficients_imag = (
            jnp.zeros((self.frequency_indices.shape[0],), dtype=dtype)
            if coefficients_imag is None
            else coefficients_imag
        )

    @property
    def _needs_key(self) -> bool:
        # A base that needs the key and mode gets them through this wrapper.
        return _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        y = _common.call_base(self.base, x, key=key, inference=inference)
        if self.merged:
            return _common.as_activation(y, x)
        delta = self.delta_weight()
        update = delta @ x if x.ndim == 1 else x @ delta.T
        return _common.as_activation(y + update, x)

    def delta_weight(self) -> jax.Array:
        """Reconstruct the real dense update by inverse DFT."""

        return self._merge_delta().astype(self.coefficients_real.dtype)

    def _merge_delta(self) -> jax.Array:
        size = self.weight_shape[0] * self.weight_shape[1]
        coeffs = self.coefficients_real + 1j * self.coefficients_imag
        spectrum = jnp.zeros((size,), dtype=coeffs.dtype)
        indices = self.frequency_indices % size
        if self.reconstruction == "conjugate_symmetric":
            self_conjugate = (indices == 0) | ((size % 2 == 0) & (indices == size // 2))
            coeffs = jnp.where(
                self_conjugate, self.coefficients_real.astype(coeffs.dtype), coeffs
            )
            spectrum = spectrum.at[indices].add(coeffs)
            conjugate_indices = (-indices) % size
            mirrored = jnp.where(self_conjugate, 0, jnp.conj(coeffs))
            spectrum = spectrum.at[conjugate_indices].add(mirrored)
        elif self.reconstruction == "real_projection":
            spectrum = spectrum.at[indices].add(coeffs)
        else:
            raise ValueError(
                f"Unsupported FourierFT reconstruction {self.reconstruction!r}."
            )
        # The transform runs in complex64 even for bfloat16 coefficients.
        delta = jnp.fft.ifft(spectrum, n=size).real.reshape(self.weight_shape)
        return delta * self.scale

    def merge(self):
        """Return a module with the FourierFT delta folded into ``base.weight``."""

        return _merge_additive_lora(self, "FourierFT")

    def unmerge(self):
        """Return a module with the FourierFT delta removed from ``base.weight``."""

        return _unmerge_additive_lora(self)


class AdaLoRAModule(_common._BatchedPEFTMixin, eqx.Module):
    """AdaLoRA SVD-triplet wrapper with JIT-stable maximum rank."""

    _is_peft_wrapper: ClassVar[bool] = True
    base: _LinearLike
    P: jax.Array
    singular: jax.Array
    Q: jax.Array
    final_mask: jax.Array | None
    scaling: float = eqx.field(static=True)
    metadata: AdaLoRAMetadata = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    merged: bool = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        *,
        rank: int,
        alpha: float,
        key: jax.Array,
        train_base: bool = False,
        mergeable: bool = True,
        P: jax.Array | None = None,
        singular: jax.Array | None = None,
        Q: jax.Array | None = None,
        final_mask: jax.Array | None = None,
        metadata: AdaLoRAMetadata | None = None,
        merged: bool = False,
    ):
        if rank < 1:
            raise ValueError("AdaLoRA rank must be >= 1.")
        out_features, in_features = _linear_weight_shape(base)
        weight_dtype = _linear_weight_dtype(base)
        key_p, key_q = jr.split(key, 2)
        scale = jnp.asarray(1e-3, dtype=weight_dtype)
        self.base = cast(_LinearLike, base)
        self.P = (
            jr.normal(key_p, (out_features, rank), dtype=weight_dtype) * scale
            if P is None
            else P
        )
        self.singular = (
            jnp.zeros((rank,), dtype=weight_dtype) if singular is None else singular
        )
        self.Q = (
            jr.normal(key_q, (rank, in_features), dtype=weight_dtype) * scale
            if Q is None
            else Q
        )
        self.final_mask = final_mask
        self.scaling = float(alpha / rank)
        self.metadata = AdaLoRAMetadata() if metadata is None else metadata
        self.train_base = train_base
        self.mergeable = mergeable
        self.merged = merged

    @property
    def _needs_key(self) -> bool:
        # A base that needs the key and mode gets them through this wrapper.
        return _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        y = _common.call_base(self.base, x, key=key, inference=inference)
        if not self.merged:
            left = self._scaled_left_factor()
            y = y + _low_rank_update(x, self.Q, left) * self.scaling
        return _common.as_activation(y, x)

    def _scaled_left_factor(self) -> jax.Array:
        singular = self.singular
        if self.final_mask is not None:
            singular = singular * self.final_mask.astype(singular.dtype)
        return _common.scale_adapter_factor(self.P, singular[None, :])

    def delta_weight(self) -> jax.Array:
        return self._merge_delta().astype(
            jnp.result_type(self.P, self.Q, self.singular)
        )

    def _merge_delta(self) -> jax.Array:
        left = self._scaled_left_factor()
        return jnp.matmul(left, self.Q, precision="highest") * self.scaling

    def orthogonality_loss(self) -> jax.Array:
        p = self.P.astype(jnp.float32)
        q = self.Q.astype(jnp.float32)
        p_term = p.T @ p - jnp.eye(p.shape[1], dtype=jnp.float32)
        q_term = q @ q.T - jnp.eye(q.shape[0], dtype=jnp.float32)
        return jnp.sum(p_term**2) + jnp.sum(q_term**2)

    def merge(self):
        """Return a module with the AdaLoRA delta folded into ``base.weight``."""

        return _merge_additive_lora(self, "AdaLoRA")

    def unmerge(self):
        """Return a module with the AdaLoRA delta removed from ``base.weight``."""

        return _unmerge_additive_lora(self)


# Wrappers that add a weight delta to their base's output, with the method tag
# their trainable leaves carry. Merges, strips and merge_peft read them here.
_LORA_FAMILY_TAGS: dict[type, str] = {
    LoRALinear: "lora",
    LoRAFALinear: "lora_fa",
    RandLoRALinear: "randlora",
    FourierFTLinear: "fourierft",
    AdaLoRAModule: "adalora",
}
_LORA_FAMILY_WRAPPERS: tuple[type, ...] = tuple(_LORA_FAMILY_TAGS)


def _build_lora_wrapper(
    base: eqx.Module,
    config: LoRAConfig,
    *,
    lora_A: jax.Array | None = None,
    lora_B: jax.Array | None = None,
    key: jax.Array | None = None,
    merged_qkv: bool = False,
    projection_segments: tuple[ProjectionSegment, ...] = (),
    rank: int | None = None,
    rank_mask: jax.Array | None = None,
    base_weight_delta: jax.Array | None = None,
    metadata: tuple[tuple[str, str], ...] = (),
) -> LoRALinear:
    """Construct a LoRA or fused-QKV LoRA wrapper from *base* and *config*."""

    wrapper_type = LoRAMergedLinear if merged_qkv else LoRALinear
    return wrapper_type(
        base,
        rank=config.rank if rank is None else rank,
        alpha=config.alpha,
        scaling=config.scaling,
        dropout=config.dropout,
        train_base=config.train_base,
        mergeable=config.mergeable,
        fan_in_fan_out=config.fan_in_fan_out,
        key=key,
        lora_A=lora_A,
        lora_B=lora_B,
        rank_mask=rank_mask,
        base_weight_delta=base_weight_delta,
        projection_segments=projection_segments,
        metadata=metadata,
    )


def _require_lora_target(module: eqx.Module, path: Path, method: str) -> None:
    if not _is_linear_like(module):
        raise TypeError(
            f"{method} target {path_to_str(path)!r} is "
            f"{type(module).__name__}, expected a linear-like module."
        )


def apply_lora(
    model: PyTree,
    config: LoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply LoRA wrappers to selected linear modules."""

    config = LoRAConfig() if config is None else config
    targets = _lora_targets(model, config.target, tagger=tagger)

    def build(module_path: Path, module: eqx.Module, subkey: jax.Array) -> LoRALinear:
        _require_lora_target(module, module_path, "LoRA")
        weight_shape = _linear_weight_shape(module)
        fused = targets.is_fused_qkv(module_path)
        segments = _projection_segments_for_target(
            weight_shape[1 if config.fan_in_fan_out else 0],
            config.target,
            fused=fused,
        )
        lora_A = lora_B = None
        metadata: tuple[tuple[str, str], ...] = ()
        rank = config.rank
        freeze_residual = False
        if config.init == "pissa":
            lora_A, lora_B, freeze_residual, metadata = _pissa_init(
                module, config, subkey, segments
            )
            rank = int(lora_A.shape[0])
        elif config.init != "kaiming_A_zero_B":
            raise ValueError(
                f"Unsupported LoRA init {config.init!r}; expected kaiming_A_zero_B or pissa."
            )
        wrapper = _build_lora_wrapper(
            module,
            config,
            lora_A=lora_A,
            lora_B=lora_B,
            key=subkey,
            merged_qkv=fused,
            projection_segments=segments,
            rank=rank,
            rank_mask=_rank_mask(config, rank),
            metadata=metadata,
        )
        return _pissa_prepare(wrapper) if freeze_residual else wrapper

    return _common.wrap_targets(model, targets.paths, LoRALinear, key, build)


def apply_adalora(
    model: PyTree,
    config: AdaLoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply paper-form AdaLoRA SVD-triplet wrappers to selected linears."""

    config = AdaLoRAConfig() if config is None else config
    if config.dropout:
        raise ValueError("AdaLoRA wrappers do not apply dropout; set dropout=0.0.")
    # AdaLoRAModule derives its scaling as alpha / rank, so pass the alpha that
    # reproduces the configured scaling mode.
    effective_alpha = _scaling(config.scaling, config.alpha, config.rank) * config.rank
    module_paths = _whole_projection_paths(
        model, config.target, "AdaLoRA", tagger=tagger
    )

    def build(
        module_path: Path, module: eqx.Module, subkey: jax.Array
    ) -> AdaLoRAModule:
        _require_lora_target(module, module_path, "AdaLoRA")
        logical_path = strip_act_quant_layer_path(model, module_path)
        return AdaLoRAModule(
            module,
            rank=config.rank,
            alpha=effective_alpha,
            train_base=config.train_base,
            mergeable=config.mergeable,
            key=subkey,
            metadata=AdaLoRAMetadata(logical_id=path_to_str(logical_path)),
        )

    return _common.wrap_targets(model, module_paths, AdaLoRAModule, key, build)


def apply_lora_fa(
    model: PyTree,
    config: LoRAFAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply LoRA-FA wrappers with frozen A and trainable B."""

    config = LoRAFAConfig() if config is None else config
    module_paths = _whole_projection_paths(
        model, config.target, "LoRA-FA", tagger=tagger
    )

    def build(module_path: Path, module: eqx.Module, subkey: jax.Array) -> LoRAFALinear:
        _require_lora_target(module, module_path, "LoRA-FA")
        if config.fan_in_fan_out:
            raise ValueError(
                "LoRA-FA currently requires canonical out_in weight layout."
            )
        return LoRAFALinear(
            module,
            rank=config.rank,
            alpha=config.alpha,
            scaling=config.scaling,
            A_init=config.A_init,
            gradient_mode=config.gradient_mode,
            gram_ridge=config.gram_ridge,
            custom_vjp=config.custom_vjp,
            dropout=config.dropout,
            train_base=config.train_base,
            mergeable=config.mergeable,
            key=subkey,
        )

    return _common.wrap_targets(model, module_paths, LoRAFALinear, key, build)


def apply_randlora(
    model: PyTree,
    config: RandLoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply RandLoRA wrappers with frozen random low-rank bases."""

    config = RandLoRAConfig() if config is None else config
    targets = _lora_targets(model, config.target, tagger=tagger)

    def build(
        module_path: Path, module: eqx.Module, subkey: jax.Array
    ) -> RandLoRALinear:
        _require_lora_target(module, module_path, "RandLoRA")
        if config.fan_in_fan_out:
            raise ValueError(
                "RandLoRA currently requires canonical out_in weight layout."
            )
        return RandLoRALinear(
            module,
            rank=config.rank,
            basis_count=config.basis_count,
            alpha=config.alpha,
            scaling=config.scaling,
            init_scale=config.init_scale,
            train_base=config.train_base,
            mergeable=config.mergeable,
            key=subkey,
            seed=config.seed,
            projection_segments=_projection_segments_for_target(
                _linear_weight_shape(module)[0],
                config.target,
                fused=targets.is_fused_qkv(module_path),
            ),
            metadata=(
                ("method", "randlora"),
                ("basis_count", str(config.basis_count)),
                ("rank", str(config.rank)),
                ("seed", str(config.seed)),
                ("composition", "sum_i scale_i * B_i @ A_i"),
            ),
        )

    return _common.wrap_targets(model, targets.paths, RandLoRALinear, key, build)


def apply_eva_lora(
    model: PyTree,
    config: EVAInitializerConfig,
    *,
    activation_artifacts: Mapping[str, jax.Array | CalibrationArtifact],
    key: jax.Array,
    target: TargetSpec | None = None,
    lora_alpha: float = 16.0,
    tagger: Tagger | None = None,
) -> PyTree:
    """Initialize LoRA A factors from EVA activation right-singular directions."""

    target = LoRAConfig().target if target is None else target
    targets = _lora_targets(model, target, tagger=tagger)
    logical_by_path = {
        path: path_to_str(strip_act_quant_layer_path(model, path))
        for path in targets.paths
        if not _common.inside_wrapper(model, path, LoRALinear)
    }
    factors = _eva_rank_allocation(
        tuple(logical_by_path.values()), activation_artifacts, config
    )

    def build(
        module_path: Path, module: eqx.Module, subkey: jax.Array
    ) -> LoRALinear | None:
        _require_lora_target(module, module_path, "EVA")
        path_name = logical_by_path[module_path]
        directions = factors[path_name]
        rank, width = directions.shape
        out_features, in_features = _linear_weight_shape(module)
        if width != in_features:
            raise ValueError(
                f"EVA directions for {path_name!r} have width {width}, expected input width {in_features}."
            )
        if rank == 0:
            return None
        dtype = _linear_weight_dtype(module)
        lora_A, lora_B = _place_lora_factors(
            directions.astype(dtype),
            jnp.zeros((out_features, rank), dtype=dtype),
            getattr(module, "weight", None),
        )
        segments = _projection_segments_for_target(
            out_features, target, fused=targets.is_fused_qkv(module_path)
        )
        return _build_lora_wrapper(
            module,
            LoRAConfig(rank=rank, alpha=lora_alpha, target=target),
            key=subkey,
            lora_A=lora_A,
            lora_B=lora_B,
            merged_qkv=bool(segments),
            projection_segments=segments,
            metadata=(
                ("method", "eva"),
                *_eva_artifact_metadata(activation_artifacts[path_name]),
            ),
        )

    return _common.wrap_targets(model, tuple(logical_by_path), LoRALinear, key, build)


def apply_fourierft(
    model: PyTree,
    config: FourierFTConfig,
    *,
    key: jax.Array | None = None,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply FourierFT sparse spectral wrappers to selected linears."""

    module_paths = _whole_projection_paths(
        model, config.target, "FourierFT", tagger=tagger
    )
    if key is None:
        key = jr.PRNGKey(0 if config.seed is None else config.seed)

    def build(
        module_path: Path, module: eqx.Module, subkey: jax.Array
    ) -> FourierFTLinear:
        _require_lora_target(module, module_path, "FourierFT")
        out_features, in_features = _linear_weight_shape(module)
        indices = _fourier_frequency_indices(
            out_features * in_features,
            config.num_coefficients,
            config.frequency_selection,
            explicit=config.frequency_indices,
            key=subkey,
        )
        return FourierFTLinear(
            module,
            frequency_indices=indices,
            coefficient_dtype=config.coefficient_dtype,
            reconstruction=config.reconstruction,
            frequency_selection=config.frequency_selection,
            seed=config.seed,
            scale=config.scale,
            train_base=False,
            mergeable=True,
        )

    return _common.wrap_targets(model, module_paths, FourierFTLinear, key, build)


def merge_fourierft(model: PyTree, *, unwrap: bool = False) -> PyTree:
    """Merge every FourierFT module in ``model``.

    With *unwrap*, every wrapper is replaced by its base module carrying the
    merged weight (already merged wrappers included), so the model holds no
    PEFT wrapper of these types.
    """

    return map_wrappers(model, FourierFTLinear, _common.merge_or_unwrap(unwrap))


def unmerge_fourierft(model: PyTree) -> PyTree:
    """Unmerge every merged FourierFT module in ``model``."""

    return map_wrappers(model, FourierFTLinear, lambda module: module.unmerge())


def merge_lora(model: PyTree, *, unwrap: bool = False) -> PyTree:
    """Merge every supported LoRA-family module in ``model``.

    With *unwrap*, every wrapper is replaced by its base module carrying the
    merged weight (already merged wrappers included), so the model holds no
    PEFT wrapper of these types. Stacked LoRA-family wrappers merge innermost
    first; a wrapper over another method's wrapper raises ``ValueError``
    (:func:`meristax.finetune.merge_peft` folds such stacks).

    PiSSA wrappers unwrap to the residual base plus the trained update.
    """

    return map_wrappers_innermost_first(
        model, _LORA_FAMILY_WRAPPERS, _common.merge_or_unwrap(unwrap)
    )


def merge_lora_fa(model: PyTree, *, unwrap: bool = False) -> PyTree:
    """Merge every LoRA-FA module in ``model``.

    With *unwrap*, every wrapper is replaced by its base module carrying the
    merged weight (already merged wrappers included), so the model holds no
    PEFT wrapper of these types.
    """

    return map_wrappers(model, LoRAFALinear, _common.merge_or_unwrap(unwrap))


def merge_randlora(model: PyTree, *, unwrap: bool = False) -> PyTree:
    """Merge every RandLoRA module in ``model``.

    With *unwrap*, every wrapper is replaced by its base module carrying the
    merged weight (already merged wrappers included), so the model holds no
    PEFT wrapper of these types.
    """

    return map_wrappers(model, RandLoRALinear, _common.merge_or_unwrap(unwrap))


def unmerge_lora_fa(model: PyTree) -> PyTree:
    """Unmerge every merged LoRA-FA module in ``model``."""

    return map_wrappers(model, LoRAFALinear, lambda module: module.unmerge())


def unmerge_randlora(model: PyTree) -> PyTree:
    """Unmerge every merged RandLoRA module in ``model``."""

    return map_wrappers(model, RandLoRALinear, lambda module: module.unmerge())


def unmerge_lora(model: PyTree) -> PyTree:
    """Unmerge every supported merged LoRA-family module in ``model``."""

    return map_wrappers_innermost_first(
        model, _LORA_FAMILY_WRAPPERS, lambda module: module.unmerge()
    )


def extract_lora_delta(
    model: PyTree,
    *,
    base_model_name: str | None = None,
    base_checkpoint_id: str | None = None,
    user_metadata: dict[str, Any] | None = None,
) -> FineTuneBundle:
    """Extract a portable LoRA-only delta bundle."""

    def base_shape(path: Path, base: Any) -> tuple[int, int]:
        if getattr(base, "_is_peft_wrapper", False):
            raise FineTuneBundleError(
                f"Cannot extract a LoRA delta at {path_to_str(path)!r} over a stacked "
                f"{type(base).__name__}. Save the adapter against a linear base."
            )
        return _linear_weight_shape(base)

    entries = []
    for path, module in iter_lora_modules(model):
        base_weight_delta = module.base_weight_delta
        base_bias = _linear_bias(module.base)
        entries.append(
            {
                "path": path_to_str(path),
                "class": module.__class__.__name__,
                "rank": module.rank,
                "alpha": module.alpha,
                "scaling": module.scaling_mode,
                "dropout": module.dropout,
                "train_base": module.train_base,
                "mergeable": module.mergeable,
                "fan_in_fan_out": module.fan_in_fan_out,
                "factor_convention": "delta = B @ A",
                "projection_segments": _common.segments_to_entries(
                    module.projection_segments
                ),
                "merged": module.merged,
                "base_weight_shape": base_shape(path, module.base),
                "base_bias_shape": None
                if base_bias is None
                else tuple(base_bias.shape),
                "lora_A": module.lora_A,
                "lora_B": module.lora_B,
                "rank_mask": module.rank_mask,
                "base_weight_delta": base_weight_delta,
                "metadata": module.metadata,
            }
        )
    for path, module in iter_randlora_modules(model):
        base_bias = _linear_bias(module.base)
        entries.append(
            {
                "path": path_to_str(path),
                "class": "RandLoRALinear",
                "rank": module.rank,
                "basis_count": module.basis_count,
                "alpha": module.alpha,
                "scaling": module.scaling_mode,
                "train_base": module.train_base,
                "mergeable": module.mergeable,
                "factor_convention": "delta = sum_i scale_i * B_i @ A_i",
                "projection_segments": _common.segments_to_entries(
                    module.projection_segments
                ),
                "merged": module.merged,
                "seed": module.seed,
                "base_weight_shape": base_shape(path, module.base),
                "base_bias_shape": None
                if base_bias is None
                else tuple(base_bias.shape),
                "random_A": module.random_A,
                "random_B": module.random_B,
                "basis_scales": module.basis_scales,
                "metadata": module.metadata,
            }
        )
    for path, module in iter_lora_fa_modules(model):
        base_bias = _linear_bias(module.base)
        entries.append(
            {
                "path": path_to_str(path),
                "class": "LoRAFALinear",
                "rank": module.rank,
                "alpha": module.alpha,
                "scaling": module.scaling_mode,
                "gradient_mode": module.gradient_mode,
                "gram_ridge": module.gram_ridge,
                "custom_vjp": module.custom_vjp,
                "dropout": module.dropout,
                "train_base": module.train_base,
                "mergeable": module.mergeable,
                "merged": module.merged,
                "base_weight_shape": base_shape(path, module.base),
                "base_bias_shape": None
                if base_bias is None
                else tuple(base_bias.shape),
                "frozen_A": module.frozen_A,
                "lora_fa_B": module.lora_fa_B,
                "correction_matrix": module.correction_matrix,
            }
        )
    for path, module in iter_fourierft_modules(model):
        base_bias = _linear_bias(module.base)
        entries.append(
            {
                "path": path_to_str(path),
                "class": "FourierFTLinear",
                "frequency_indices": module.frequency_indices,
                "coefficient_dtype": str(module.coefficients_real.dtype),
                "coefficients_real": module.coefficients_real,
                "coefficients_imag": module.coefficients_imag,
                "weight_shape": module.weight_shape,
                "scale": module.scale,
                "reconstruction": module.reconstruction,
                "frequency_selection": module.frequency_selection,
                "seed": module.seed,
                "train_base": module.train_base,
                "mergeable": module.mergeable,
                "merged": module.merged,
                "base_weight_shape": base_shape(path, module.base),
                "base_bias_shape": None
                if base_bias is None
                else tuple(base_bias.shape),
            }
        )
    for path, module in iter_adalora_modules(model):
        base_bias = _linear_bias(module.base)
        rank = int(module.singular.shape[0])
        entries.append(
            {
                "path": path_to_str(path),
                "class": "AdaLoRAModule",
                "rank": rank,
                "alpha": module.scaling * rank,
                "P": module.P,
                "singular": module.singular,
                "Q": module.Q,
                "final_mask": module.final_mask,
                "metadata": {
                    "logical_id": module.metadata.logical_id,
                    "profile_id": module.metadata.profile_id,
                },
                "train_base": module.train_base,
                "mergeable": module.mergeable,
                "merged": module.merged,
                "base_weight_shape": base_shape(path, module.base),
                "base_bias_shape": None
                if base_bias is None
                else tuple(base_bias.shape),
            }
        )

    return FineTuneBundle(
        method="lora",
        schema_version=1,
        base_model_name=base_model_name,
        base_checkpoint_id=base_checkpoint_id,
        architecture_hash=architecture_hash(strip_lora(model)),
        adapter_config={"entries": entries},
        trainable_labels=None,
        delta_tree=None,
        metadata={} if user_metadata is None else user_metadata,
    )


_AdditiveWrapper = (
    LoRALinear | LoRAFALinear | RandLoRALinear | FourierFTLinear | AdaLoRAModule
)


def _merge_additive_lora(module: _AdditiveWrapper, method_name: str):
    if not module.mergeable:
        raise ValueError(f"This {method_name} module is not mergeable.")
    if module.merged:
        raise ValueError(f"{method_name} module is already merged.")
    return _fold_delta(module, method_name, merged=True)


def _unmerge_additive_lora(module: _AdditiveWrapper):
    if not module.merged:
        return module
    return _fold_delta(module, type(module).__name__, merged=False)


def _fold_delta(module: _AdditiveWrapper, method_name: str, *, merged: bool):
    # LoRA-family wrappers add their delta to their base's output, so a stack
    # of them computes the innermost linear plus every delta, whichever of
    # them are merged: each folds into that linear's weight.
    path: Path = ("base",)
    while isinstance(get_path(module, path), _LORA_FAMILY_WRAPPERS):
        path = (*path, "base")
    linear = get_path(module, path)
    _common.require_linear_base(linear, method_name)
    weight = _linear_weight(linear)
    # A wider adapter update can cancel the base even when the update alone
    # would overflow or lose the residual in the storage dtype.
    delta = module._merge_delta()
    folded = weight + delta if merged else weight - delta
    updated = eqx.tree_at(
        lambda tree: get_path(tree, path).weight,
        module,
        folded.astype(weight.dtype),
    )
    return _common.replace_fields(updated, merged=merged)


def load_lora_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    """Apply a LoRA bundle to a compatible base model."""

    if bundle.method != "lora":
        raise FineTuneBundleError(
            f"Expected a LoRA bundle, got method={bundle.method!r}."
        )

    check_architecture_hash(base_model, bundle, "LoRA")

    updated = base_model
    replacements = {}
    prefixes: set[Path] = set()
    for entry in bundle.adapter_config["entries"]:
        path = str_to_path(entry["path"])
        # A later entry may address a wrapper installed by a previous one.
        # Apply pending changes before resolving either kind of overlap.
        ancestors = tuple(path[:i] for i in range(len(path) + 1))
        if path in prefixes or not replacements.keys().isdisjoint(ancestors):
            updated = replace_at_paths(updated, replacements)
            replacements.clear()
            prefixes.clear()
        module = _bundle_get_path(updated, path, method_name="LoRA")
        if not _is_linear_like(module):
            raise FineTuneBundleError(
                f"LoRA delta expects linear-like module at {entry['path']}, "
                f"got {type(module).__name__}."
            )
        if _linear_weight_shape(module) != tuple(entry["base_weight_shape"]):
            raise FineTuneBundleError(
                f"LoRA delta expects path {entry['path']} with weight shape "
                f"{entry['base_weight_shape']}, got {_linear_weight_shape(module)}."
            )
        expected_bias_shape = entry["base_bias_shape"]
        bias = _linear_bias(module)
        actual_bias_shape = None if bias is None else tuple(bias.shape)
        if actual_bias_shape != expected_bias_shape:
            raise FineTuneBundleError(
                f"LoRA delta expects path {entry['path']} with bias shape "
                f"{expected_bias_shape}, got {actual_bias_shape}."
            )
        if entry["class"] == "LoRAFALinear":
            lora_module = LoRAFALinear(
                module,
                rank=int(entry["rank"]),
                alpha=float(entry["alpha"]),
                scaling=entry["scaling"],
                A_init="orthonormal_rows",
                gradient_mode=entry["gradient_mode"],
                gram_ridge=float(entry["gram_ridge"]),
                custom_vjp=bool(entry["custom_vjp"]),
                dropout=float(entry.get("dropout", 0.0)),
                train_base=bool(entry["train_base"]),
                mergeable=bool(entry["mergeable"]),
                key=jr.PRNGKey(0),
                frozen_A=entry["frozen_A"],
                lora_fa_B=entry["lora_fa_B"],
                correction_matrix=entry["correction_matrix"],
            )
        elif entry["class"] == "FourierFTLinear":
            lora_module = FourierFTLinear(
                module,
                frequency_indices=entry["frequency_indices"],
                coefficient_dtype=entry["coefficient_dtype"],
                reconstruction=entry["reconstruction"],
                frequency_selection=entry["frequency_selection"],
                seed=entry["seed"],
                scale=float(entry["scale"]),
                train_base=bool(entry["train_base"]),
                mergeable=bool(entry["mergeable"]),
                coefficients_real=entry["coefficients_real"],
                coefficients_imag=entry["coefficients_imag"],
            )
        elif entry["class"] == "AdaLoRAModule":
            metadata = entry["metadata"]
            lora_module = AdaLoRAModule(
                module,
                rank=int(entry["rank"]),
                alpha=float(entry["alpha"]),
                train_base=bool(entry["train_base"]),
                mergeable=bool(entry["mergeable"]),
                key=jr.PRNGKey(0),
                P=entry["P"],
                singular=entry["singular"],
                Q=entry["Q"],
                final_mask=entry["final_mask"],
                metadata=AdaLoRAMetadata(
                    logical_id=str(metadata["logical_id"]),
                    profile_id=str(metadata["profile_id"]),
                ),
            )
        elif entry["class"] == "RandLoRALinear":
            lora_module = RandLoRALinear(
                module,
                rank=int(entry["rank"]),
                basis_count=int(entry["basis_count"]),
                alpha=float(entry["alpha"]),
                scaling=entry["scaling"],
                init_scale=1.0,
                train_base=bool(entry["train_base"]),
                mergeable=bool(entry["mergeable"]),
                key=jr.PRNGKey(0),
                seed=entry["seed"],
                random_A=entry["random_A"],
                random_B=entry["random_B"],
                basis_scales=entry["basis_scales"],
                merged=False,
                projection_segments=_common.segments_from_entries(
                    entry["projection_segments"]
                ),
                metadata=_metadata_pairs(entry["metadata"]),
            )
        else:
            base_weight_delta = entry["base_weight_delta"]
            if base_weight_delta is not None:
                if is_quantized_weight(getattr(module, "weight", None)):
                    raise FineTuneBundleError(
                        f"LoRA delta at {entry['path']} carries a PiSSA "
                        "base_weight_delta, which cannot be applied to a quantized "
                        "base weight; use a LoftQ bundle instead."
                    )
                module = eqx.tree_at(
                    lambda linear: linear.weight,
                    module,
                    _linear_weight(module)
                    + base_weight_delta.astype(_linear_weight(module).dtype),
                )

            wrapper_type = (
                LoRAMergedLinear if entry["class"] == "LoRAMergedLinear" else LoRALinear
            )
            lora_module = wrapper_type(
                module,
                rank=int(entry["rank"]),
                alpha=float(entry["alpha"]),
                scaling=entry["scaling"],
                dropout=float(entry["dropout"]),
                train_base=bool(entry["train_base"]),
                mergeable=bool(entry["mergeable"]),
                fan_in_fan_out=bool(entry["fan_in_fan_out"]),
                key=jr.PRNGKey(0),
                lora_A=entry["lora_A"],
                lora_B=entry["lora_B"],
                rank_mask=entry["rank_mask"],
                base_weight_delta=base_weight_delta,
                merged=False,
                projection_segments=_common.segments_from_entries(
                    entry["projection_segments"]
                ),
                metadata=_metadata_pairs(entry["metadata"]),
            )
        if entry["merged"]:
            lora_module = lora_module.merge()
        replacements[path] = lora_module
        prefixes.update(ancestors)

    return replace_at_paths(updated, replacements)


def strip_lora(model: PyTree) -> PyTree:
    """Replace LoRA-family wrappers with their unmerged base linears."""

    return map_wrappers_innermost_first(
        unmerge_lora(model),
        _LORA_FAMILY_WRAPPERS,
        lambda module: (
            _restore_base_weight(module)
            if isinstance(module, LoRALinear)
            else module.base
        ),
    )


def iter_lora_modules(model: PyTree) -> tuple[tuple[Path, LoRALinear], ...]:
    """Return path/module pairs for LoRA wrappers in ``model``."""

    return iter_wrappers(model, LoRALinear)


def iter_adalora_modules(model: PyTree) -> tuple[tuple[Path, AdaLoRAModule], ...]:
    """Return path/module pairs for AdaLoRA wrappers in ``model``."""

    return iter_wrappers(model, AdaLoRAModule)


def iter_lora_fa_modules(model: PyTree) -> tuple[tuple[Path, LoRAFALinear], ...]:
    """Return path/module pairs for LoRA-FA wrappers in ``model``."""

    return iter_wrappers(model, LoRAFALinear)


def iter_fourierft_modules(model: PyTree) -> tuple[tuple[Path, FourierFTLinear], ...]:
    """Return path/module pairs for FourierFT wrappers in ``model``."""

    return iter_wrappers(model, FourierFTLinear)


def iter_randlora_modules(model: PyTree) -> tuple[tuple[Path, RandLoRALinear], ...]:
    """Return path/module pairs for RandLoRA wrappers in ``model``."""

    return iter_wrappers(model, RandLoRALinear)


def lora_rank_groups(model: PyTree) -> dict[str, int]:
    """Return canonical LoRA/AdaLoRA path strings and static maximum ranks."""

    groups = {
        path_to_str(path): module.rank for path, module in iter_lora_modules(model)
    }
    groups.update(
        {
            path_to_str(path): int(module.singular.shape[0])
            for path, module in iter_adalora_modules(model)
        }
    )
    return groups


def apply_lora_rank_pattern(
    model: PyTree,
    rank_pattern: Mapping[str, Any],
    *,
    strict: bool = True,
    final: bool = False,
) -> PyTree:
    """Apply fixed-shape rank masks by canonical path string.

    Static LoRA wrappers receive a persistent ``rank_mask``. AdaLoRA wrappers
    zero non-selected singular values during allocation while leaving gradients
    unmasked; pass ``final=True`` to install the final persistent support mask.
    """

    modules = {
        path_to_str(path): (path, module)
        for path, module in (*iter_lora_modules(model), *iter_adalora_modules(model))
    }
    if strict:
        unknown = sorted(set(rank_pattern) - set(modules))
        if unknown:
            raise ValueError(
                "Rank pattern contains unknown LoRA/AdaLoRA module paths: "
                f"{', '.join(unknown)}."
            )

    replacements: dict[Path, jax.Array | None] = {}
    for name, value in rank_pattern.items():
        if name not in modules:
            continue
        path, module = modules[name]
        if module.merged:
            method = "LoRA" if isinstance(module, LoRALinear) else "AdaLoRA"
            raise ValueError(
                f"Cannot apply rank mask for merged {method} module {name!r}; "
                "unmerge the module before changing rank masks."
            )
        mask = jnp.asarray(value, dtype=jnp.bool_)
        rank = (
            module.rank if isinstance(module, LoRALinear) else module.singular.shape[0]
        )
        if mask.shape != (rank,):
            raise ValueError(
                f"Rank mask for {name!r} must have shape ({rank},), got {mask.shape}."
            )
        # The mask leaves stay disjoint even when the wrappers are stacked.
        if isinstance(module, LoRALinear):
            replacements[(*path, "rank_mask")] = mask
        else:
            replacements[(*path, "singular")] = jnp.where(mask, module.singular, 0)
            replacements[(*path, "final_mask")] = mask if final else None
    return replace_at_paths(model, replacements)


def architecture_hash(model: PyTree) -> str:
    """Hash parameter paths, shapes, and dtypes for compatibility checks."""

    return hash_inexact_pytree(
        model,
        include_head=True,
        include_values=False,
        logical_ids_only=False,
        prefix="",
    )


def check_architecture_hash(
    base_model: PyTree, bundle: FineTuneBundle, method_name: str
) -> None:
    """Raise ``FineTuneBundleError`` if *bundle* was saved for another architecture.

    Every saved bundle records its hash; a bundle built by hand without one is
    not checked.
    """

    if not bundle.architecture_hash:
        return
    actual = architecture_hash(base_model)
    if actual != bundle.architecture_hash:
        raise FineTuneBundleError(
            f"{method_name} delta architecture hash mismatch: "
            f"expected {bundle.architecture_hash}, got {actual}."
        )


def _whole_projection_paths(
    model: PyTree,
    target: TargetSpec,
    method: str,
    *,
    tagger: Tagger | None,
) -> tuple[Path, ...]:
    targets = _lora_targets(model, target, tagger=tagger)
    if (
        target.target_kind == "projection_segment"
        and _common.selected_qkv_segment_names(target)
    ):
        for path in targets.paths:
            if targets.is_fused_qkv(path):
                raise ValueError(
                    f"{method} cannot select individual segments of the fused QKV projection "
                    f"{path_to_str(path)!r}. Use LoRA for selected rows or target the whole projection."
                )
    return targets.paths


def _lora_targets(
    model: PyTree,
    target: TargetSpec,
    *,
    tagger: Tagger | None,
) -> _common.ModuleTargets:
    targets = _common.resolve_module_targets(
        model,
        target,
        tagger=tagger,
        rewrites=("weight",),
        allow_empty=target.target_kind == "projection_segment",
    )
    if _common.target_mentions_qkv_segment(target):
        paths = set(targets.paths).union(targets.fused_qkv)
        targets = replace(targets, paths=tuple(sorted(paths, key=path_to_str)))
    if not targets.paths and not target.allow_empty:
        raise ValueError("TargetSpec resolved no LoRA linear modules.")
    return targets


def _metadata_pairs(metadata: Any) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(_common.metadata_strings(metadata).items()))


def _projection_segments_for_target(
    out_features: int,
    target: TargetSpec,
    *,
    fused: bool,
) -> tuple[ProjectionSegment, ...]:
    if not fused or target.target_kind != "projection_segment":
        return ()
    return _common.qkv_projection_segments(out_features, target)


def _mask_projection_segments(
    delta: jax.Array,
    segments: tuple[ProjectionSegment, ...],
) -> jax.Array:
    if not segments:
        return delta
    mask = jnp.zeros((delta.shape[0],), dtype=delta.dtype)
    for segment in segments:
        if segment.axis != 0:
            raise ValueError(
                "LoRA projection segments currently use logical output axis 0."
            )
        mask = mask.at[segment.start : segment.stop].set(1)
    return delta * jax.lax.broadcast_in_dim(mask, delta.shape, (0,))


def _init_lora(
    base: eqx.Module,
    rank: int,
    key: jax.Array,
    *,
    fan_in_fan_out: bool = False,
) -> tuple[jax.Array, jax.Array]:
    key_a, _ = jr.split(key, 2)
    weight_shape = _linear_weight_shape(base)
    weight_dtype = _linear_weight_dtype(base)
    in_features, out_features = (
        (weight_shape[0], weight_shape[1])
        if fan_in_fan_out
        else (weight_shape[1], weight_shape[0])
    )
    bound = jnp.sqrt(6.0 / in_features)
    lora_A = jr.uniform(
        key_a,
        (rank, in_features),
        minval=-bound,
        maxval=bound,
        dtype=weight_dtype,
    )
    lora_B = jnp.zeros((out_features, rank), dtype=weight_dtype)
    return lora_A, lora_B


def _place_lora_factors(
    lora_A: jax.Array,
    lora_B: jax.Array,
    weight: object,
) -> tuple[jax.Array, jax.Array]:
    """Carry the logical input/output partitions through a replicated solve."""

    if isinstance(weight, jax.Array):
        sharding = jax.typeof(weight).sharding
        if sharding.mesh.explicit_axes and any(sharding.spec):
            row, col = sharding.spec
            lora_A = jax.reshard(
                lora_A, NamedSharding(sharding.mesh, PartitionSpec(None, col))
            )
            lora_B = jax.reshard(
                lora_B, NamedSharding(sharding.mesh, PartitionSpec(row, None))
            )
    return lora_A, lora_B


@jax.jit
def _all_finite(arrays: PyTree) -> jax.Array:
    flags = [jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(arrays)]
    return jnp.all(jnp.stack(flags))


def _finite_initialization[T](arrays: T, message: str) -> T:
    finite = _all_finite(arrays)
    if isinstance(finite, jax.core.Tracer):
        return eqx.error_if(arrays, ~finite, message)
    if not bool(finite):
        raise ValueError(message)
    return arrays


def _pissa_init(
    base: eqx.Module,
    config: LoRAConfig,
    key: jax.Array,
    segments: tuple[ProjectionSegment, ...],
) -> tuple[jax.Array, jax.Array, bool, tuple[tuple[str, str], ...]]:
    options = config if isinstance(config, PiSSAConfig) else PiSSAConfig()
    if options.svd not in {"truncated", "exact", "full"}:
        raise ValueError("PiSSAConfig.svd must be 'truncated', 'exact', or 'full'.")
    if options.niter < 0:
        raise ValueError("PiSSAConfig.niter must be non-negative.")
    if options.residual_handling not in {"freeze_residual", "none"}:
        raise ValueError(
            "PiSSAConfig.residual_handling must be 'freeze_residual' or 'none'."
        )
    weight = _require_dense_linear_weight(
        getattr(base, "weight", None),
        context=(
            "PiSSA initialization is not supported on quantized weights; use "
            "meristax.quantize.apply_loftq instead"
        ),
    )
    logical_weight = weight.T if config.fan_in_fan_out else weight
    matrix = _finite_initialization(
        _solver_matrix(logical_weight), "PiSSA requires a finite base weight."
    )
    out_features = matrix.shape[0]
    rows = None
    if segments:
        # Excluded K/Q/V rows must not consume any of the singular directions.
        rows = jnp.concatenate([jnp.arange(s.start, s.stop) for s in segments])
        matrix = matrix[rows]

    rank = min(config.rank, *matrix.shape)
    if rank < 1:
        raise ValueError("PiSSA requires a positive rank and a non-empty weight.")
    scaling = _scaling(config.scaling, config.alpha, rank)
    if not math.isfinite(scaling) or scaling <= 0:
        raise ValueError("PiSSA requires finite, positive LoRA scaling.")

    # Half-precision SVD is unsupported on several backends. Round each
    # factor once, after splitting the scaled singular values between A and B.
    try:
        u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
    except (np.linalg.LinAlgError, NotImplementedError) as error:
        if options.fallback_init != "kaiming_A_zero_B":
            raise
        warnings.warn(
            f"PiSSA SVD failed ({error}). Using kaiming_A_zero_B initialization.",
            RuntimeWarning,
            stacklevel=5,
        )
        lora_A, lora_B = _init_lora(
            base,
            rank,
            key,
            fan_in_fan_out=config.fan_in_fan_out,
        )
        lora_A, lora_B = _place_lora_factors(lora_A, lora_B, logical_weight)
        metadata = _pissa_metadata(options, effective_rank=rank, fallback=True)
        return lora_A, lora_B, False, metadata

    sqrt_s = jnp.sqrt(s[:rank] / scaling)
    lora_B = (u[:, :rank] * sqrt_s[None, :]).astype(weight.dtype)
    lora_A = (sqrt_s[:, None] * vh[:rank]).astype(weight.dtype)
    # A failed SVD may return NaNs without raising. A successful solve may
    # still overflow when storing the scaled factors in the weight dtype.
    lora_A, lora_B = _finite_initialization(
        (lora_A, lora_B),
        f"PiSSA factors must be finite in {weight.dtype}. Check scaling or use a wider weight dtype.",
    )
    if rows is not None:
        lora_B = (
            jnp.zeros((out_features, rank), dtype=weight.dtype).at[rows].set(lora_B)
        )
    lora_A, lora_B = _place_lora_factors(lora_A, lora_B, logical_weight)
    metadata = _pissa_metadata(options, effective_rank=rank, fallback=False)
    return lora_A, lora_B, options.residual_handling == "freeze_residual", metadata


def _pissa_prepare(wrapper: LoRALinear) -> LoRALinear:
    # Use the same active ranks, projection segments and scaling as merge.
    delta = -wrapper.delta_weight()
    residual = _finite_initialization(
        wrapper.base.weight + delta,
        "PiSSA residual must be finite. Use a wider weight dtype.",
    )
    return eqx.tree_at(
        lambda m: (m.base.weight, m.base_weight_delta),
        wrapper,
        (residual, delta),
        is_leaf=lambda x: x is None,
    )


def _pissa_metadata(
    config: PiSSAConfig,
    *,
    effective_rank: int,
    fallback: bool,
) -> tuple[tuple[str, str], ...]:
    return (
        ("method", "pissa_fallback" if fallback else "pissa"),
        ("svd", config.svd),
        ("svd_effective", "none" if fallback else "exact_dense_top_rank"),
        ("niter", str(config.niter)),
        ("rank", str(effective_rank)),
        ("residual_handling", config.residual_handling),
        ("fallback_init", config.fallback_init if fallback else "none"),
        (
            "principal_product",
            "none"
            if fallback or config.residual_handling == "none"
            else "base_weight_delta = -scaling * B0 @ A0",
        ),
    )


def _scaling(mode: ScalingMode, alpha: float, rank: int) -> float:
    # Host-side math on static fields: a JAX op here would be staged into a
    # trace, and float() of the tracer fails under jit and eval_shape.
    if mode == "alpha_over_r":
        return float(alpha / rank)
    if mode == "alpha_over_sqrt_r":
        return float(alpha / math.sqrt(rank))
    raise ValueError(f"Unsupported LoRA scaling mode {mode!r}.")


def _restore_base_weight(module: LoRALinear) -> eqx.Module:
    if module.base_weight_delta is None:
        return cast(eqx.Module, module.base)
    return eqx.tree_at(
        lambda linear: linear.weight,
        module.base,
        _linear_weight(module.base)
        - module.base_weight_delta.astype(_linear_weight(module.base).dtype),
    )


def _rank_mask(config: LoRAConfig, rank: int) -> jax.Array | None:
    if not isinstance(config, StaticRankMaskedLoRAConfig):
        return None
    if not config.min_rank <= config.target_rank <= config.max_rank:
        raise ValueError("target_rank must lie between min_rank and max_rank.")
    if not config.min_rank <= config.initial_rank <= config.max_rank:
        raise ValueError("initial_rank must lie between min_rank and max_rank.")
    if config.rank_mask_init == "all_active":
        active_rank = config.initial_rank
    elif config.rank_mask_init == "target_rank":
        active_rank = config.target_rank
    else:
        raise ValueError("rank_mask_init must be either 'all_active' or 'target_rank'.")
    return jnp.arange(rank) < active_rank


def _init_lora_fa_A(
    rank: int,
    in_features: int,
    key: jax.Array,
    dtype,
    init: Literal["gaussian", "orthonormal_rows"],
) -> jax.Array:
    if init == "gaussian":
        return (
            jr.normal(key, (rank, in_features), dtype=dtype) / jnp.sqrt(in_features)
        ).astype(dtype)
    if init != "orthonormal_rows":
        raise ValueError(
            "LoRAFAConfig.A_init must be 'gaussian' or 'orthonormal_rows'."
        )
    if rank > in_features:
        # Only in_features rows can be orthonormal; QR would return fewer.
        raise ValueError(
            f"LoRA-FA orthonormal_rows needs rank <= {in_features} (the input "
            f"width), got rank={rank}; lower the rank or use A_init='gaussian'."
        )
    matrix = jr.normal(key, (in_features, rank), dtype=jnp.float32)
    q, _ = jnp.linalg.qr(matrix, mode="reduced")
    return q.T.astype(dtype)


def _correct_fa_gradient(grad_b, correction, scaling):
    # LoRA-FA, Algorithm 1. Keep the two divisions in at least FP32.
    dtype = jnp.result_type(grad_b, correction, jnp.float32)
    adjusted = jnp.matmul(
        grad_b.astype(dtype), correction.astype(dtype), precision="highest"
    )
    return adjusted / scaling / scaling


@jax.custom_vjp
def _with_fa_gradient(b, correction, scaling):
    """Correct only B's cotangent. Autodiff through frozen A needs no saved input."""
    return b


def _fa_forward(b, correction, scaling):
    return b, (correction, scaling)


def _fa_backward(saved, grad_b):
    correction, scaling = saved
    return _correct_fa_gradient(grad_b, correction, scaling), None, None


_with_fa_gradient.defvjp(_fa_forward, _fa_backward)


@jax.default_matmul_precision("highest")
def _lora_fa_correction_matrix(A: jax.Array, gram_ridge: float) -> jax.Array:
    # Gaussian factors may have more rows than columns. Keep the regularized
    # pseudoinverse in FP32 even for low-precision adapters.
    a = A.astype(jnp.float32)
    gram = a @ a.T
    return jnp.linalg.pinv(
        gram + gram_ridge * jnp.eye(gram.shape[0], dtype=gram.dtype), hermitian=True
    )


def _coefficient_dtype(name: str):
    if name in {"float32", "f32"}:
        return jnp.float32
    if name in {"float64", "f64"}:
        return jnp.float64
    if name in {"bfloat16", "bf16"}:
        return jnp.bfloat16
    raise ValueError(f"Unsupported FourierFT coefficient dtype {name!r}.")


def _fourier_frequency_indices(
    size: int,
    count: int,
    selection: Literal["random", "low_frequency", "explicit"],
    *,
    explicit: tuple[int, ...],
    key: jax.Array,
) -> jax.Array:
    if size < 1:
        raise ValueError("FourierFT requires a non-empty weight.")
    if count < 1:
        raise ValueError("FourierFT num_coefficients must be >= 1.")
    if selection == "explicit":
        if len(explicit) != count:
            raise ValueError(
                "Explicit FourierFT frequencies must match num_coefficients."
            )
        indices = jnp.asarray(explicit, dtype=jnp.int32) % size
    elif selection == "low_frequency":
        indices = jnp.arange(min(count, size), dtype=jnp.int32)
    elif selection == "random":
        indices = jr.choice(key, size, shape=(min(count, size),), replace=False).astype(
            jnp.int32
        )
    else:
        raise ValueError(f"Unsupported FourierFT frequency_selection {selection!r}.")
    canonical = jnp.minimum(indices, (-indices) % size)
    _, unique_positions = jnp.unique(canonical, return_index=True)
    unique_positions = jnp.sort(unique_positions)
    return indices[unique_positions]


def _eva_observations(name: str, count: int, centered: bool) -> int:
    # A full feature covariance also yields eigenvectors in the unobserved
    # subspace. Apply the same rank limit as an economy SVD of the inputs.
    if centered and count < 2:
        raise ValueError(
            f"Centering EVA activations for {name!r} requires at least two observations."
        )
    return count - int(centered)


def _eva_directions(
    name: str,
    artifact: jax.Array | CalibrationArtifact,
    config: EVAInitializerConfig,
) -> tuple[np.ndarray, jax.Array]:
    """Return normalized scores and the corresponding right singular vectors."""

    if isinstance(artifact, CalibrationArtifact):
        _validate_eva_calibration_artifact(name, artifact, config)
        statistics = artifact.statistics
    elif config.calibration is not None:
        raise ValueError(
            "EVA calibration requires immutable CalibrationArtifact entries; "
            f"got bare statistics for {name!r}."
        )
    else:
        statistics = artifact

    if isinstance(statistics, Mapping):
        activations = statistics.get("activations", statistics.get("input_activations"))
        if activations is None:
            scores, vh = _eva_precomputed_directions(
                name, statistics, config.activation_centering
            )
            if isinstance(artifact, CalibrationArtifact):
                limit = _eva_observations(
                    name, artifact.sample_count, statistics.get("centered") is True
                )
                return scores[:limit], vh[:limit]
            return scores, vh
        statistics = activations

    matrix = jnp.asarray(statistics)
    if not matrix.ndim or not matrix.size:
        raise ValueError(f"EVA activation matrix for {name!r} must be non-empty.")
    matrix = _solver_matrix(matrix.reshape((-1, matrix.shape[-1])))
    limit = _eva_observations(name, matrix.shape[0], config.activation_centering)
    if config.activation_centering:
        matrix = matrix - jnp.mean(matrix, axis=0, keepdims=True)
    matrix = _finite_initialization(
        matrix, f"EVA activations for {name!r} must be finite."
    )
    _, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
    return _svd_variance_ratios(name, vh, s)[:limit], vh[:limit]


def _eva_precomputed_directions(
    name: str,
    statistics: Mapping[str, Any],
    center: bool,
) -> tuple[np.ndarray, jax.Array]:
    # Centering applies to observations. It is meaningless on a stack of
    # right singular vectors, and a truncated SVD cannot recover the mean.
    if center and statistics.get("centered") is not True:
        raise ValueError(f"EVA requires centered calibration statistics for {name!r}.")
    directions = statistics.get("right_singular_vectors", statistics.get("vh"))
    if directions is not None:
        vh = jnp.asarray(directions)
        ratios = _svd_variance_ratios(
            name,
            vh,
            statistics.get("singular_values"),
            statistics.get("total_variance"),
        )
        return ratios, vh
    if "covariance" not in statistics:
        raise ValueError(
            f"EVA calibration statistics for {name!r} must include activations, "
            "an SVD, or a covariance matrix."
        )

    matrix = jnp.asarray(statistics["covariance"])
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("EVA activation covariance must be a square matrix.")
    matrix = _finite_initialization(
        _solver_matrix(matrix), f"EVA covariance for {name!r} must be finite."
    )
    values, vectors = jnp.linalg.eigh(matrix)
    vh = vectors.T[::-1]
    spectrum = np.asarray(values, dtype=np.float64)[::-1]
    if spectrum.size and spectrum[-1] < -1e-5 * spectrum[0]:
        raise ValueError(f"EVA covariance for {name!r} must be positive semidefinite.")
    singular_values = np.sqrt(np.maximum(spectrum, 0))
    return _svd_variance_ratios(name, vh, singular_values), vh


def _validate_eva_calibration_artifact(
    logical_id: str,
    artifact: CalibrationArtifact,
    config: EVAInitializerConfig,
) -> None:
    allowed_kinds = {"activation_svd", "activation_covariance"}
    if artifact.kind not in allowed_kinds:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} has kind {artifact.kind!r}; "
            f"expected one of {tuple(sorted(allowed_kinds))!r}."
        )
    if not artifact.base_checkpoint_hash:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} is missing base_checkpoint_hash."
        )
    if (
        artifact.logical_parameter_ids
        and logical_id not in artifact.logical_parameter_ids
    ):
        raise ValueError(
            f"EVA calibration artifact for {logical_id!r} does not include that logical ID."
        )
    if artifact.sample_count <= 0:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} must have sample_count > 0."
        )
    if artifact.accumulation_dtype not in {"float32", "fp32", "float64", "fp64"}:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} must accumulate statistics in fp32 or fp64."
        )
    if not artifact.data_fingerprint:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} is missing data_fingerprint."
        )
    if not artifact.distributed_reduction:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} is missing distributed_reduction."
        )
    if config.calibration is None:
        return
    if artifact.kind != config.calibration.artifact_kind:
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} kind mismatch: "
            f"expected {config.calibration.artifact_kind!r}, got {artifact.kind!r}."
        )
    if (
        config.calibration.sample_count is not None
        and artifact.sample_count != config.calibration.sample_count
    ):
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} sample_count mismatch: "
            f"expected {config.calibration.sample_count}, got {artifact.sample_count}."
        )
    if (
        config.calibration.data_fingerprint is not None
        and artifact.data_fingerprint != config.calibration.data_fingerprint
    ):
        raise ValueError(
            f"EVA calibration artifact {logical_id!r} data_fingerprint mismatch: "
            f"expected {config.calibration.data_fingerprint!r}, "
            f"got {artifact.data_fingerprint!r}."
        )


def _eva_artifact_metadata(
    artifact: jax.Array | CalibrationArtifact,
) -> tuple[tuple[str, str], ...]:
    if not isinstance(artifact, CalibrationArtifact):
        return ()
    return (
        ("calibration_kind", artifact.kind),
        ("calibration_sample_count", str(artifact.sample_count)),
        ("calibration_data_fingerprint", artifact.data_fingerprint),
        ("calibration_reduction", artifact.distributed_reduction),
        ("calibration_base_checkpoint_hash", artifact.base_checkpoint_hash),
    )


def _eva_rank_allocation(
    names: tuple[str, ...],
    activation_artifacts: Mapping[str, jax.Array | CalibrationArtifact],
    config: EVAInitializerConfig,
) -> dict[str, jax.Array]:
    """Select leading directions using the global budget and per-layer bounds."""

    minimum = config.per_layer_min_rank
    maximum = config.per_layer_max_rank
    if config.rank_budget < 1:
        raise ValueError("EVA rank_budget must be >= 1.")
    if minimum < 0:
        raise ValueError("EVA per_layer_min_rank must be non-negative.")
    if maximum is not None and maximum < max(1, minimum):
        raise ValueError(
            "EVA per_layer_max_rank must be positive and >= per_layer_min_rank."
        )
    remaining = config.rank_budget - len(names) * minimum
    if remaining < 0:
        raise ValueError(
            "EVA rank_budget is smaller than the requested per-layer minimum."
        )
    missing = sorted(set(names) - set(activation_artifacts))
    if missing:
        raise ValueError(f"Missing EVA activation artifacts for: {', '.join(missing)}.")

    limit = min(minimum + remaining, maximum or config.rank_budget)
    allocation = dict.fromkeys(names, minimum)
    directions: dict[str, jax.Array] = {}
    candidates = []
    for name in names:
        ratios, vh = _eva_directions(name, activation_artifacts[name], config)
        if len(ratios) < minimum:
            raise ValueError(
                f"EVA statistics for {name!r} cannot satisfy per_layer_min_rank={minimum}."
            )
        vh = _finite_initialization(vh, f"EVA directions for {name!r} must be finite.")
        directions[name] = vh[:limit]
        # Spectra are already sorted. Merge just the required prefix, breaking
        # exact ties by logical ID, then by the original component order.
        candidates.append(zip(-ratios[minimum:limit], repeat(name)))
    for _, name in islice(merge(*candidates), remaining):
        allocation[name] += 1
    return {name: vh[: allocation[name]] for name, vh in directions.items()}


def lora_config_to_dict(config: LoRAConfig) -> dict[str, Any]:
    """Serialize a LoRA config without callable selector fields."""

    data = asdict(config)
    data["target"] = _common.target_spec_to_dict(config.target)
    return data


__all__ = (
    "AdaLoRAConfig",
    "AdaLoRAMetadata",
    "AdaLoRAModule",
    "CalibrationSpec",
    "EVAInitializerConfig",
    "FourierFTConfig",
    "FourierFTLinear",
    "LoRAConfig",
    "LoRAFAConfig",
    "LoRAFALinear",
    "LoRALinear",
    "LoRAMergedLinear",
    "PiSSAConfig",
    "RandLoRAConfig",
    "RandLoRALinear",
    "RsLoRAConfig",
    "StaticRankMaskedLoRAConfig",
    "apply_adalora",
    "apply_eva_lora",
    "apply_fourierft",
    "apply_lora",
    "apply_lora_fa",
    "apply_lora_rank_pattern",
    "apply_randlora",
    "architecture_hash",
    "extract_lora_delta",
    "iter_adalora_modules",
    "iter_fourierft_modules",
    "iter_lora_fa_modules",
    "iter_lora_modules",
    "iter_randlora_modules",
    "load_lora_delta",
    "lora_config_to_dict",
    "lora_rank_groups",
    "merge_fourierft",
    "merge_lora",
    "merge_lora_fa",
    "merge_randlora",
    "strip_lora",
    "unmerge_fourierft",
    "unmerge_lora",
    "unmerge_lora_fa",
    "unmerge_randlora",
)
