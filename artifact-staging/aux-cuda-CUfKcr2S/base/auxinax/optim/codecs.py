"""Immutable optimizer-state codecs and flat-buffer ``EncodedStateLeaf`` storage."""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from auxinax._storage import (
    _key_to_words,
    _split_bf16_int8_decode_impl,
    _store_float_leaf,
    _uniform_f32_from_words_impl,
    _widen_bf16_exact,
    split_bf16_int8_encode,
)
from auxinax.optim._tensor_factors import _parameter_sharding
from auxinax.utils import (
    _is_aux_leaf,
    _is_single_device_sharding,
    zeros_like_preserving_sharding,
)

SYMMETRIC_INT8_CODEBOOK_ID = "auxinax.symmetric_int8.neg127_pos127.v1"
DYNAMIC_SIGNED_CODEBOOK_ID = "bitsandbytes.dynamic.signed.8bit.v1"
DYNAMIC_UNSIGNED_CODEBOOK_ID = "bitsandbytes.dynamic.unsigned.8bit.v1"

CodecRole = Literal["mu", "nu"]
FallbackReason = (
    Literal["below_min_size", "incompatible_shape", "non_real_dtype"] | None
)


@dataclass(frozen=True)
class _FrozenDict:
    """Hashable immutable representation of nested metadata dicts in PyTree aux_data."""

    items: tuple[tuple[str, Any], ...]


def _freeze_metadata_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(
                f"EncodedStateLeaf metadata cannot contain non-finite float {value!r}."
            )
        return value
    if isinstance(value, _FrozenDict):
        return value
    if isinstance(value, Mapping):
        entries = []
        for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
            if type(k) is not str:
                raise TypeError(
                    "EncodedStateLeaf metadata dict keys must be str, "
                    f"got {type(k).__name__}."
                )
            entries.append((k, _freeze_metadata_value(v)))
        return _FrozenDict(tuple(entries))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata_value(item) for item in value)
    raise TypeError(
        "EncodedStateLeaf metadata supports only JSON-canonical primitives "
        f"(None, bool, int, finite float, str, list/tuple, dict), got {type(value).__name__}."
    )


def _thaw_metadata_value(value: Any) -> Any:
    if isinstance(value, _FrozenDict):
        return {k: _thaw_metadata_value(v) for k, v in value.items}
    if isinstance(value, tuple):
        return [_thaw_metadata_value(item) for item in value]
    return value


def _normalize_metadata_items(
    items: Mapping[str, Any] | Iterable[tuple[str, Any]],
) -> tuple[tuple[str, Any], ...]:
    pairs = items.items() if isinstance(items, Mapping) else items
    normalized: dict[str, Any] = {}
    for entry in pairs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(
                "EncodedStateLeaf.metadata_items entries must be (str, value) 2-tuples."
            )
        k, v = entry
        if type(k) is not str:
            raise TypeError(
                f"EncodedStateLeaf metadata key must be str, got {type(k).__name__}."
            )
        normalized[k] = _freeze_metadata_value(v)
    return tuple(sorted(normalized.items(), key=lambda pair: pair[0]))


@dataclass(frozen=True, eq=False)
class EncodedStateLeaf:
    """Flat-buffer PyTree container for one codec-encoded optimizer-state leaf.

    Deliberately omits ``__jax_array__``, ``.shape``, and ``.dtype`` so array
    predicates (``hasattr(leaf, "dtype")``) never misclassify it as a raw array.
    """

    buffers: tuple[jax.Array, ...]
    codec_id: str
    role: CodecRole
    logical_shape: tuple[int, ...]
    metadata_items: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.buffers, tuple) or len(self.buffers) == 0:
            raise TypeError(
                "EncodedStateLeaf.buffers must be a non-empty tuple of array buffers."
            )
        for index, buf in enumerate(self.buffers):
            if not (hasattr(buf, "shape") and hasattr(buf, "dtype")):
                raise TypeError(
                    "EncodedStateLeaf.buffers must contain flat array buffers "
                    f"(got {type(buf).__name__} at index {index})."
                )
        if not isinstance(self.codec_id, str) or not self.codec_id:
            raise ValueError("EncodedStateLeaf.codec_id must be a non-empty string.")
        if self.role not in ("mu", "nu"):
            raise ValueError(
                f"EncodedStateLeaf.role must be 'mu' or 'nu', got {self.role!r}."
            )
        logical_shape = tuple(int(dim) for dim in self.logical_shape)
        if any(dim < 0 for dim in logical_shape):
            raise ValueError(
                f"EncodedStateLeaf.logical_shape dimensions must be non-negative: {logical_shape!r}."
            )
        object.__setattr__(self, "logical_shape", logical_shape)
        object.__setattr__(
            self, "metadata_items", _normalize_metadata_items(self.metadata_items)
        )

    def metadata(self) -> dict[str, Any]:
        """Return strictly JSON-canonical metadata (no Python tuples)."""
        return {k: _thaw_metadata_value(v) for k, v in self.metadata_items}

    @property
    def nbytes(self) -> int:
        """Return logical bytes across buffers, counting each element by dtype itemsize."""
        return sum(int(buf.size * buf.dtype.itemsize) for buf in self.buffers)


def _encoded_state_leaf_flatten_with_keys(
    leaf: EncodedStateLeaf,
) -> tuple[
    tuple[tuple[Any, Any], ...],
    tuple[str, CodecRole, tuple[int, ...], tuple[tuple[str, Any], ...]],
]:
    children = tuple(
        (jax.tree_util.SequenceKey(i), buf) for i, buf in enumerate(leaf.buffers)
    )
    aux = (leaf.codec_id, leaf.role, leaf.logical_shape, leaf.metadata_items)
    return children, aux


def _encoded_state_leaf_flatten(
    leaf: EncodedStateLeaf,
) -> tuple[
    tuple[jax.Array, ...],
    tuple[str, CodecRole, tuple[int, ...], tuple[tuple[str, Any], ...]],
]:
    aux = (leaf.codec_id, leaf.role, leaf.logical_shape, leaf.metadata_items)
    return leaf.buffers, aux


def _encoded_state_leaf_unflatten(
    aux: tuple[str, CodecRole, tuple[int, ...], tuple[tuple[str, Any], ...]],
    children: Iterable[Any],
) -> EncodedStateLeaf:
    # Bypass buffer type validation during tree_unflatten so JAX tree_map utilities
    # (e.g. mapping leaves to PartitionSpecs or shardings) work cleanly.
    codec_id, role, logical_shape, metadata_items = aux
    leaf = object.__new__(EncodedStateLeaf)
    object.__setattr__(leaf, "buffers", tuple(children))
    object.__setattr__(leaf, "codec_id", codec_id)
    object.__setattr__(leaf, "role", role)
    object.__setattr__(leaf, "logical_shape", logical_shape)
    object.__setattr__(leaf, "metadata_items", metadata_items)
    return leaf


jax.tree_util.register_pytree_with_keys(
    EncodedStateLeaf,
    _encoded_state_leaf_flatten_with_keys,
    _encoded_state_leaf_unflatten,
    _encoded_state_leaf_flatten,
)


def _is_encoded_state_leaf(x: Any) -> bool:
    return isinstance(x, EncodedStateLeaf)


def _is_state_or_aux_leaf(x: Any) -> bool:
    return _is_aux_leaf(x) or isinstance(x, EncodedStateLeaf)


def tree_state_nbytes(tree: Any) -> int:
    """Count logical array bytes in an optimizer-state PyTree."""
    total = 0
    for leaf in jax.tree.leaves(tree, is_leaf=_is_state_or_aux_leaf):
        if isinstance(leaf, EncodedStateLeaf):
            total += leaf.nbytes
        elif hasattr(leaf, "dtype") and hasattr(leaf, "size"):
            total += int(leaf.size * leaf.dtype.itemsize)
    return total


def _scale_sharding_like(
    param: Any,
    scale_shape: tuple[int, ...],
    *,
    reduced_axes: tuple[int, ...] = (),
) -> Any:
    """Derive divisibility-safe sharding for a scale or packed buffer from ``param``.

    Inherits ``PartitionSpec[i]`` only when axis ``i`` is not in ``reduced_axes``,
    ``scale_shape[i] > 1``, and ``scale_shape[i]`` is divisible by the product
    of mesh axis sizes named in ``spec[i]``; otherwise replicates that axis.
    0D or all-singleton buffers (such as ``global_scale``) receive ``PartitionSpec()``.
    """
    sharding = _parameter_sharding(param)
    if sharding is None:
        return None
    if isinstance(sharding, NamedSharding):
        if len(scale_shape) == 0 or all(dim == 1 for dim in scale_shape):
            return NamedSharding(sharding.mesh, PartitionSpec())
        ndim = len(scale_shape)
        reduced_set = {ax % ndim for ax in reduced_axes if -ndim <= ax < ndim}
        spec_parts: list[Any] = []
        for axis, dim in enumerate(scale_shape):
            axis_spec = sharding.spec[axis] if axis < len(sharding.spec) else None
            if axis in reduced_set or dim <= 1 or axis_spec is None:
                spec_parts.append(None)
                continue
            axes = (axis_spec,) if isinstance(axis_spec, str) else tuple(axis_spec)
            mesh_prod = math.prod(sharding.mesh.shape[a] for a in axes)
            spec_parts.append(axis_spec if dim % mesh_prod == 0 else None)
        return NamedSharding(sharding.mesh, PartitionSpec(*spec_parts))
    return sharding if _is_single_device_sharding(sharding) else None


def _constrain_buffer_sharding(value: jax.Array, sharding: Any) -> jax.Array:
    if sharding is None or getattr(value, "sharding", None) == sharding:
        return value
    if isinstance(sharding, NamedSharding) and sharding.mesh.explicit_axes:
        # A constraint only asserts explicit placement. Eager buffers also
        # need the parameter's actual devices, which a spec alone cannot name.
        if isinstance(sharding.mesh, jax.sharding.AbstractMesh):
            return jax.sharding.reshard(value, sharding.spec)
        return jax.device_put(value, sharding)
    return jax.lax.with_sharding_constraint(value, sharding)


def _constrain_like_param(value: jax.Array, param: Any) -> jax.Array:
    return _constrain_buffer_sharding(value, _parameter_sharding(param))


def _reshard_for_grouping(x: jax.Array, ax: int, scales_template: Any) -> jax.Array:
    """Replicate ``ax`` under Explicit meshes only when ``scales`` cannot shard it."""
    if not jax.sharding.get_abstract_mesh().explicit_axes:
        return x
    x_sharding = _parameter_sharding(x)
    s_sharding = _parameter_sharding(scales_template)
    if (
        isinstance(x_sharding, NamedSharding)
        and isinstance(s_sharding, NamedSharding)
        and ax < len(x_sharding.spec)
        and x_sharding.spec[ax] is not None
        and (ax >= len(s_sharding.spec) or s_sharding.spec[ax] is None)
    ):
        new_spec = tuple(
            None if i == ax else part for i, part in enumerate(x_sharding.spec)
        )
        return jax.sharding.reshard(x, PartitionSpec(*new_spec))
    return x


def _init_fallback_leaf(param: Any, dtype: jnp.dtype) -> jax.Array:
    leaf_dtype = (
        jnp.complex64
        if jnp.issubdtype(param.dtype, jnp.complexfloating)
        and not jnp.issubdtype(dtype, jnp.complexfloating)
        else dtype
    )
    return _constrain_like_param(
        zeros_like_preserving_sharding(param, leaf_dtype), param
    )


def _encode_fallback_leaf(
    x_f32: jax.Array,
    template_leaf: Any,
    *,
    key: jax.Array | None = None,
) -> jax.Array:
    target_dtype = jnp.dtype(template_leaf.dtype)
    stochastic = target_dtype == jnp.dtype(jnp.bfloat16) and key is not None
    return _store_float_leaf(
        x_f32,
        target_dtype,
        key=key,
        stochastic=stochastic,
        preserve_complex=True,
        reference=template_leaf,
    )


@dataclass(frozen=True)
class CodecLeafPlan:
    """Pure static per-leaf encoding decision produced by ``StateCodec.inspect_leaf``."""

    encoded: bool
    codec_id: str | None
    fallback_reason: FallbackReason = None
    group_axis: int | None = None


def _moment_dtype(value: jax.typing.DTypeLike, name: str) -> jnp.dtype:
    dtype = jnp.dtype(jax.dtypes.canonicalize_dtype(value))
    if not jnp.issubdtype(dtype, jnp.inexact) or dtype == jnp.float8_e8m0fnu:
        raise ValueError(
            f"{name} must be a floating dtype that represents negative values "
            f"and zero, got {dtype.name!r}. Use a StateCodec for quantized moments."
        )
    return dtype


@dataclass(frozen=True)
class StateCodec(ABC):
    """Base interface for immutable optimizer-state codecs."""

    codec_id: ClassVar[str]

    @property
    def ema_only(self) -> bool:
        return False

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        return None

    def resolved_fallback_dtype(
        self, default: jax.typing.DTypeLike = jnp.float32
    ) -> jnp.dtype:
        fb = self.fallback_dtype
        return _moment_dtype(default if fb is None else fb, "fallback_dtype")

    @abstractmethod
    def needs_prng_key(self, role: CodecRole) -> bool:
        """Return whether encoding ``role`` consumes a PRNG key."""

    @abstractmethod
    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        """Return pure static encoding vs. fallback metadata for ``param``."""

    @abstractmethod
    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        """Initialize zero-valued state storage for ``param``."""

    @abstractmethod
    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        """Encode FP32 moment ``x_f32`` matching ``template_leaf``."""

    @abstractmethod
    def decode_leaf(
        self,
        stored_leaf: Any,
        *,
        role: CodecRole,
    ) -> jax.Array:
        """Decode stored moment back to FP32 (or complex64 for complex fallback)."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-canonical manifest descriptor."""


@dataclass(frozen=True)
class PairedStateCodec(StateCodec):
    """Route first-moment (``mu``) and second-moment (``nu``) roles to distinct codecs."""

    codec_id: ClassVar[str] = "paired"

    mu: StateCodec
    nu: StateCodec

    def __post_init__(self) -> None:
        if not isinstance(self.mu, StateCodec) or not isinstance(self.nu, StateCodec):
            raise TypeError(
                "PairedStateCodec requires StateCodec instances for both mu and nu."
            )
        if isinstance(self.mu, PairedStateCodec) or isinstance(
            self.nu, PairedStateCodec
        ):
            raise ValueError("PairedStateCodec cannot nest another PairedStateCodec.")

    @property
    def ema_only(self) -> bool:
        return bool(self.mu.ema_only or self.nu.ema_only)

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        if self.mu.fallback_dtype == self.nu.fallback_dtype:
            return self.mu.fallback_dtype
        return None

    def _for_role(self, role: CodecRole) -> StateCodec:
        if role == "mu":
            return self.mu
        if role == "nu":
            return self.nu
        raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")

    def needs_prng_key(self, role: CodecRole) -> bool:
        return self._for_role(role).needs_prng_key(role)

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        return self._for_role(role).inspect_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=resolved_fallback,
        )

    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        return self._for_role(role).init_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=resolved_fallback,
        )

    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        return self._for_role(role).encode_leaf(
            x_f32, template_leaf, role=role, key=key
        )

    def decode_leaf(self, stored_leaf: Any, *, role: CodecRole) -> jax.Array:
        return self._for_role(role).decode_leaf(stored_leaf, role=role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "mu": self.mu.to_dict(),
            "nu": self.nu.to_dict(),
        }


@dataclass(frozen=True)
class _DefaultFallbackCodec(StateCodec):
    """Internal wrapper binding a default fallback dtype without altering codec metadata."""

    codec_id: ClassVar[str] = "bound_fallback"

    inner: StateCodec
    default_fallback: jnp.dtype

    @property
    def ema_only(self) -> bool:
        return bool(self.inner.ema_only)

    @property
    def fallback_dtype(self) -> jnp.dtype:
        return self.inner.resolved_fallback_dtype(self.default_fallback)

    def needs_prng_key(self, role: CodecRole) -> bool:
        return self.inner.needs_prng_key(role)

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        del resolved_fallback
        return self.inner.inspect_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=self.fallback_dtype,
        )

    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        del resolved_fallback
        return self.inner.init_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=self.fallback_dtype,
        )

    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        return self.inner.encode_leaf(x_f32, template_leaf, role=role, key=key)

    def decode_leaf(self, stored_leaf: Any, *, role: CodecRole) -> jax.Array:
        return self.inner.decode_leaf(stored_leaf, role=role)

    def to_dict(self) -> dict[str, Any]:
        return self.inner.to_dict()


def _bind_fallback_dtype(
    codec: StateCodec, default_fallback: jax.typing.DTypeLike
) -> StateCodec:
    """Bind ``default_fallback`` for any codec whose ``fallback_dtype is None``."""
    target = jnp.dtype(default_fallback)
    if target == jnp.dtype(jnp.float32):
        return codec
    if isinstance(codec, PairedStateCodec):
        return PairedStateCodec(
            mu=_bind_fallback_dtype(codec.mu, target),
            nu=_bind_fallback_dtype(codec.nu, target),
        )
    if isinstance(codec, _DefaultFallbackCodec):
        return _bind_fallback_dtype(codec.inner, target)
    if codec.fallback_dtype is not None:
        return codec
    return _DefaultFallbackCodec(inner=codec, default_fallback=target)


def _codec_is_ema_only(codec: StateCodec) -> bool:
    return bool(codec.ema_only)


def _widen_scale_f32(scales: jax.Array) -> jax.Array:
    """Widen stored scales to FP32 without XLA eliding the intermediate downcast."""
    if scales.dtype == jnp.float32:
        return scales
    if scales.dtype == jnp.bfloat16:
        return _widen_bf16_exact(scales)
    return jax.lax.optimization_barrier(scales).astype(jnp.float32)


def _metadata_get(leaf: EncodedStateLeaf, key: str) -> Any:
    for item_key, item_value in leaf.metadata_items:
        if item_key == key:
            return item_value
    raise KeyError(key)


@lru_cache(maxsize=8)
def _scale_bounds(scale_dtype: jnp.dtype, squared: bool) -> tuple[float, float]:
    limits = jnp.finfo(scale_dtype)
    floor = max(float(limits.smallest_subnormal), float(jnp.finfo(jnp.float32).tiny))
    upper = float(limits.max)
    if squared:
        # A scale rounded up to 2**64 would overflow when decoding variance.
        upper = min(upper, math.ldexp(2.0 - 2.0**-limits.nmant, 63))
    return floor, upper


def _store_scales(
    peak: jax.Array, scale_dtype: jnp.dtype, *, levels: int = 1, squared: bool = False
) -> jax.Array:
    floor, upper = _scale_bounds(scale_dtype, squared)
    scales = jnp.clip(peak / levels, floor, upper)
    scales = jnp.where(peak > 0, scales, jnp.float32(1))
    return jnp.where(jnp.isfinite(peak), scales, peak).astype(scale_dtype)


def _normalize_groups(
    groups: jax.Array, scales: jax.Array, axis: int, *, large_scales: bool = True
) -> jax.Array:
    """Divide by the stored scale without flushing a large scale's reciprocal."""
    s = _widen_scale_f32(scales)
    if large_scales and scales.dtype != jnp.float16:
        factor = jnp.where(s > 2.0**125, jnp.float32(0.125), jnp.float32(1.0))
        groups = groups * jnp.expand_dims(factor, axis=axis)
        s = s * factor
    return groups / jnp.expand_dims(s, axis=axis)


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def _companded_encode_kernel(
    x: jax.Array,
    ax: int,
    group_size: int,
    scale_dtype: jnp.dtype,
    role: CodecRole,
) -> tuple[jax.Array, jax.Array]:
    shape = x.shape
    n_groups = shape[ax] // group_size
    grouped_shape = (*shape[:ax], n_groups, group_size, *shape[ax + 1 :])
    group_dim = ax + 1
    grouped = x.reshape(grouped_shape)
    if role == "mu":
        peak = jnp.max(jnp.abs(grouped), axis=group_dim)
        scales = _store_scales(peak, scale_dtype)
        u = jnp.clip(_normalize_groups(grouped, scales, group_dim), -1.0, 1.0)
        y = (2 * u) / (1 + jnp.abs(u))
        levels, dtype = 127, jnp.int8
    elif role == "nu":
        positive = jnp.where(
            jnp.isfinite(grouped), jnp.maximum(grouped, 0), jnp.abs(grouped)
        )
        peak = jnp.sqrt(jnp.max(positive, axis=group_dim))
        scales = _store_scales(peak, scale_dtype, squared=True)
        u = _normalize_groups(jnp.sqrt(positive), scales, group_dim, large_scales=False)
        y = jnp.clip(u, 0.0, 1.0)
        levels, dtype = 255, jnp.uint8
    else:
        raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")
    rounded = jnp.where(jnp.isfinite(y), jnp.floor(levels * y + 0.5), 0.0)
    return rounded.astype(dtype).reshape(shape), scales


@partial(jax.jit, static_argnums=(2, 3, 4))
def _companded_decode_kernel(
    values_g: jax.Array,
    scales: jax.Array,
    ax: int,
    group_size: int,
    role: CodecRole,
) -> jax.Array:
    shape = values_g.shape
    n_groups = shape[ax] // group_size
    grouped_shape = (*shape[:ax], n_groups, group_size, *shape[ax + 1 :])
    s_bcast = jnp.expand_dims(_widen_scale_f32(scales), axis=ax + 1)

    if role == "mu":
        y = values_g.reshape(grouped_shape).astype(jnp.float32) / jnp.float32(127.0)
        u = y / (jnp.float32(2.0) - jnp.abs(y))
        return (u * s_bcast).reshape(shape)
    if role == "nu":
        v_sqrt = (
            values_g.reshape(grouped_shape).astype(jnp.float32) / jnp.float32(255.0)
        ) * s_bcast
        return jnp.square(v_sqrt).reshape(shape)
    raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")


@partial(jax.jit, static_argnums=(2,))
def _split_codec_decode_kernel(
    bf16_hi: jax.Array,
    int8_lo: jax.Array,
    clamp_nonneg: bool,
) -> jax.Array:
    decoded = _split_bf16_int8_decode_impl(bf16_hi, int8_lo)
    if clamp_nonneg:
        decoded = jnp.where(
            jnp.isfinite(decoded),
            jnp.maximum(decoded, jnp.float32(0.0)),
            decoded,
        )
    return decoded


def _validate_non_bool_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def _scale_dtype(dtype: jax.typing.DTypeLike) -> jnp.dtype:
    dtype = jnp.dtype(jax.dtypes.canonicalize_dtype(dtype))
    if dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
        raise ValueError(
            f"scale_dtype must be bfloat16, float16, or float32, got {dtype.name!r}."
        )
    return dtype


def _canonicalize_optional_fallback(
    fallback_dtype: jax.typing.DTypeLike | None,
) -> jnp.dtype | None:
    if fallback_dtype is None:
        return None
    return _moment_dtype(fallback_dtype, "fallback_dtype")


@dataclass(frozen=True)
class CompandedCodec(StateCodec):
    """FlashOptim-style groupwise companded 8-bit EMA codec (1.0625 B/elem at G=32).

    Selects the rightmost non-forbidden logical axis whose extent is divisible by
    ``group_size`` with zero padding so encoded shapes stay mesh-invariant.
    ``mu`` uses signed softsign ``int8`` and ``nu`` uses pre-absmax ``sqrt``
    ``uint8``.
    """

    codec_id: ClassVar[str] = "companded"
    ema_only: ClassVar[bool] = True

    group_size: int = 32
    scale_dtype: Any = jnp.bfloat16
    min_size: int = 4096
    _fallback_dtype: Any = None
    forbidden_axes: tuple[int, ...] = ()

    def __init__(
        self,
        group_size: int = 32,
        scale_dtype: jax.typing.DTypeLike = jnp.bfloat16,
        min_size: int = 4096,
        fallback_dtype: jax.typing.DTypeLike | None = None,
        forbidden_axes: tuple[int, ...] = (),
    ) -> None:
        gs = _validate_non_bool_int("group_size", group_size, minimum=2)
        sd = _scale_dtype(scale_dtype)
        ms = _validate_non_bool_int("min_size", min_size, minimum=0)
        fb = _canonicalize_optional_fallback(fallback_dtype)
        if not isinstance(forbidden_axes, (tuple, list)):
            raise TypeError("forbidden_axes must be a tuple of ints.")
        axes = []
        for ax in forbidden_axes:
            if isinstance(ax, bool) or not isinstance(ax, int):
                raise TypeError(
                    f"forbidden_axes entries must be ints, got {type(ax).__name__}."
                )
            axes.append(int(ax))
        object.__setattr__(self, "group_size", gs)
        object.__setattr__(self, "scale_dtype", sd)
        object.__setattr__(self, "min_size", ms)
        object.__setattr__(self, "_fallback_dtype", fb)
        object.__setattr__(self, "forbidden_axes", tuple(axes))

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        return self._fallback_dtype

    def needs_prng_key(self, role: CodecRole) -> bool:
        del role
        return False

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        del role, resolved_fallback
        if not jnp.issubdtype(jnp.dtype(param.dtype), jnp.floating):
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="non_real_dtype"
            )
        ndim = len(param.shape)
        size = int(param.size)
        if ndim == 0 or size == 0 or size < self.min_size:
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="below_min_size"
            )
        blocked = {
            ax % ndim
            for ax in (*self.forbidden_axes, *forbidden_axes)
            if -ndim <= ax < ndim
        }
        for ax in range(ndim - 1, -1, -1):
            if ax not in blocked and int(param.shape[ax]) % self.group_size == 0:
                return CodecLeafPlan(
                    encoded=True,
                    codec_id=self.codec_id,
                    fallback_reason=None,
                    group_axis=ax,
                )
        return CodecLeafPlan(
            encoded=False, codec_id=None, fallback_reason="incompatible_shape"
        )

    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        plan = self.inspect_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=resolved_fallback,
        )
        if not plan.encoded or plan.group_axis is None:
            return _init_fallback_leaf(
                param, self.resolved_fallback_dtype(resolved_fallback)
            )
        ax = plan.group_axis
        shape = tuple(int(d) for d in param.shape)
        val_dtype = jnp.int8 if role == "mu" else jnp.uint8
        values = _constrain_like_param(
            zeros_like_preserving_sharding(param, val_dtype), param
        )
        scale_shape = (
            *shape[:ax],
            shape[ax] // self.group_size,
            *shape[ax + 1 :],
        )
        scale_sharding = _scale_sharding_like(param, scale_shape)
        scales = _constrain_buffer_sharding(
            jnp.ones(scale_shape, dtype=self.scale_dtype), scale_sharding
        )
        return EncodedStateLeaf(
            buffers=(values, scales),
            codec_id=self.codec_id,
            role=role,
            logical_shape=shape,
            metadata_items=(
                ("group_axis", ax),
                ("group_size", self.group_size),
                ("scale_dtype", self.scale_dtype.name),
                ("zero_code", 0),
            ),
        )

    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        if not isinstance(template_leaf, EncodedStateLeaf):
            return _encode_fallback_leaf(x_f32, template_leaf, key=key)
        ax = int(_metadata_get(template_leaf, "group_axis"))
        group_size = int(_metadata_get(template_leaf, "group_size"))

        x = _reshard_for_grouping(
            jnp.asarray(x_f32, dtype=jnp.float32), ax, template_leaf.buffers[1]
        )
        values, scales = _companded_encode_kernel(
            x, ax, group_size, self.scale_dtype, role
        )
        values = _constrain_like_param(values, template_leaf.buffers[0])
        scales = _constrain_like_param(scales, template_leaf.buffers[1])
        return EncodedStateLeaf(
            buffers=(values, scales),
            codec_id=template_leaf.codec_id,
            role=template_leaf.role,
            logical_shape=template_leaf.logical_shape,
            metadata_items=template_leaf.metadata_items,
        )

    def decode_leaf(self, stored_leaf: Any, *, role: CodecRole) -> jax.Array:
        if not isinstance(stored_leaf, EncodedStateLeaf):
            if jnp.issubdtype(jnp.dtype(stored_leaf.dtype), jnp.complexfloating):
                return stored_leaf.astype(jnp.complex64)
            return stored_leaf.astype(jnp.float32)
        values, scales = stored_leaf.buffers
        ax = int(_metadata_get(stored_leaf, "group_axis"))
        group_size = int(_metadata_get(stored_leaf, "group_size"))
        values_g = _reshard_for_grouping(values, ax, scales)
        decoded = _companded_decode_kernel(values_g, scales, ax, group_size, role)
        return _constrain_like_param(decoded, values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "group_size": self.group_size,
            "scale_dtype": self.scale_dtype.name,
            "min_size": self.min_size,
            "fallback_dtype": None
            if self._fallback_dtype is None
            else self._fallback_dtype.name,
            "forbidden_axes": list(self.forbidden_axes),
        }


@dataclass(frozen=True)
class SplitCodec(StateCodec):
    """Elementwise 24-bit ``bf16+int8`` half-shifted ULP codec (3 B/elem)."""

    codec_id: ClassVar[str] = "split"
    ema_only: ClassVar[bool] = False

    stochastic_rounding: bool = False
    min_size: int = 0
    _fallback_dtype: Any = None

    def __init__(
        self,
        stochastic_rounding: bool = False,
        min_size: int = 0,
        fallback_dtype: jax.typing.DTypeLike | None = None,
    ) -> None:
        if type(stochastic_rounding) is not bool:
            raise TypeError(
                f"stochastic_rounding must be bool, got {type(stochastic_rounding).__name__}."
            )
        ms = _validate_non_bool_int("min_size", min_size, minimum=0)
        fb = _canonicalize_optional_fallback(fallback_dtype)
        object.__setattr__(self, "stochastic_rounding", stochastic_rounding)
        object.__setattr__(self, "min_size", ms)
        object.__setattr__(self, "_fallback_dtype", fb)

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        return self._fallback_dtype

    def needs_prng_key(self, role: CodecRole) -> bool:
        del role
        return self.stochastic_rounding

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        del role, forbidden_axes, resolved_fallback
        if not jnp.issubdtype(jnp.dtype(param.dtype), jnp.floating):
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="non_real_dtype"
            )
        if int(param.size) == 0 or int(param.size) < self.min_size:
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="below_min_size"
            )
        return CodecLeafPlan(
            encoded=True,
            codec_id=self.codec_id,
            fallback_reason=None,
            group_axis=None,
        )

    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        plan = self.inspect_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=resolved_fallback,
        )
        if not plan.encoded:
            return _init_fallback_leaf(
                param, self.resolved_fallback_dtype(resolved_fallback)
            )
        bf16_hi = _constrain_like_param(
            zeros_like_preserving_sharding(param, jnp.bfloat16), param
        )
        int8_lo = _constrain_like_param(
            zeros_like_preserving_sharding(param, jnp.int8), param
        )
        return EncodedStateLeaf(
            buffers=(bf16_hi, int8_lo),
            codec_id=self.codec_id,
            role=role,
            logical_shape=tuple(int(d) for d in param.shape),
            metadata_items=(("stochastic_rounding", self.stochastic_rounding),),
        )

    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        del role
        if not isinstance(template_leaf, EncodedStateLeaf):
            return _encode_fallback_leaf(x_f32, template_leaf, key=key)
        bf16_hi, int8_lo = split_bf16_int8_encode(
            x_f32, stochastic=self.stochastic_rounding, key=key
        )
        bf16_hi = _constrain_like_param(bf16_hi, template_leaf.buffers[0])
        int8_lo = _constrain_like_param(int8_lo, template_leaf.buffers[1])
        return EncodedStateLeaf(
            buffers=(bf16_hi, int8_lo),
            codec_id=template_leaf.codec_id,
            role=template_leaf.role,
            logical_shape=template_leaf.logical_shape,
            metadata_items=template_leaf.metadata_items,
        )

    def decode_leaf(self, stored_leaf: Any, *, role: CodecRole) -> jax.Array:
        if not isinstance(stored_leaf, EncodedStateLeaf):
            if jnp.issubdtype(jnp.dtype(stored_leaf.dtype), jnp.complexfloating):
                return stored_leaf.astype(jnp.complex64)
            return stored_leaf.astype(jnp.float32)
        bf16_hi, int8_lo = stored_leaf.buffers
        decoded = _split_codec_decode_kernel(bf16_hi, int8_lo, role == "nu")
        return _constrain_like_param(decoded, bf16_hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "stochastic_rounding": self.stochastic_rounding,
            "min_size": self.min_size,
            "fallback_dtype": None
            if self._fallback_dtype is None
            else self._fallback_dtype.name,
        }


def _linspace_bin_means(start: float, stop: float, points: int) -> list[float]:
    if points <= 1:
        return []
    step = (stop - start) / (points - 1)
    boundaries = [start + step * index for index in range(points)]
    return [(left + right) / 2.0 for left, right in itertools.pairwise(boundaries)]


@lru_cache(maxsize=2)
def _dynamic_codebook_values(*, signed: bool) -> tuple[float, ...]:
    data: list[float] = []
    total_bits = 8
    max_exponent_bits = 7
    non_sign_bits = total_bits - 1
    for index in range(max_exponent_bits):
        exponent_scale = 10 ** (-(max_exponent_bits - 1) + index)
        fraction_items = (
            2 ** (index + non_sign_bits - max_exponent_bits) + 1
            if signed
            else 2 ** (index + non_sign_bits - max_exponent_bits + 1) + 1
        )
        means = _linspace_bin_means(0.1, 1.0, fraction_items)
        data.extend(exponent_scale * value for value in means)
        if signed:
            data.extend(-exponent_scale * value for value in means)
    data.append(0.0)
    data.append(1.0)
    if len(data) != 2**total_bits:
        raise AssertionError("dynamic codebook must contain 256 values.")
    return tuple(sorted(data))


def _dynamic_codebook(*, signed: bool) -> jax.Array:
    # A lookup with sharded indices needs the constant on the same mesh.
    layout = PartitionSpec() if jax.sharding.get_abstract_mesh().explicit_axes else None
    return jnp.asarray(
        _dynamic_codebook_values(signed=signed), dtype=jnp.float32, out_sharding=layout
    )


@lru_cache(maxsize=2)
def _dynamic_zero_code(*, signed: bool) -> int:
    codebook = _dynamic_codebook_values(signed=signed)
    return min(range(len(codebook)), key=lambda index: abs(codebook[index]))


@lru_cache(maxsize=2)
def _dynamic_codebook_bounds(*, signed: bool) -> tuple[float, float]:
    codebook = _dynamic_codebook_values(signed=signed)
    return float(codebook[0]), float(codebook[-1])


def _decode_dynamic_codebook_fast(codes: jax.Array, *, signed: bool) -> jax.Array:
    """Zero-gather algebraic BitsAndBytes dynamic codebook decode (<= 2 ULP)."""
    c = codes.astype(jnp.int32)
    if signed:
        offset = jnp.abs(c - jnp.int32(127))
        u = jax.lax.bitcast_convert_type(
            offset.astype(jnp.float32) + jnp.float32(0.5), jnp.uint32
        )
        d = (u >> jnp.uint32(23)).astype(jnp.int32) - jnp.int32(127)
        is_zero = c == jnp.int32(127)
    else:
        u = jax.lax.bitcast_convert_type(
            c.astype(jnp.float32) + jnp.float32(1.5), jnp.uint32
        )
        d = (u >> jnp.uint32(23)).astype(jnp.int32) - jnp.int32(128)
        is_zero = c == jnp.int32(0)
    frac = jax.lax.bitcast_convert_type(
        (u & jnp.uint32(0x007FFFFF)) | jnp.uint32(0x3F800000), jnp.float32
    )
    p10 = jnp.where((d & jnp.int32(1)) != 0, jnp.float32(1e-5), jnp.float32(1e-6))
    p10 = jnp.where((d & jnp.int32(2)) != 0, p10 * jnp.float32(100.0), p10)
    p10 = jnp.where((d & jnp.int32(4)) != 0, p10 * jnp.float32(10000.0), p10)
    mag = p10 * (jnp.float32(0.1) + jnp.float32(0.9) * (frac - jnp.float32(1.0)))
    mag = jnp.where(
        is_zero,
        jnp.float32(0.0),
        jnp.where(c == jnp.int32(255), jnp.float32(1.0), mag),
    )
    return jnp.where(c < jnp.int32(127), -mag, mag) if signed else mag


def _encode_dynamic_codebook(
    normalized: jax.Array,
    *,
    signed: bool,
    stochastic_rounding: bool,
    key: jax.Array | None,
    out_sharding: Any = None,
) -> jax.Array:
    """Zero-gather, zero-transcendental encoder for the 8-bit dynamic codebook.

    Maps each normalized scalar directly to its decade ``d in [0, 6]`` via the
    FP32 bit exponent plus a 3-select power-of-10 rescaling, avoiding both
    ``jnp.searchsorted`` and codebook ``gather`` loops so XLA GPU fuses the
    encode step with parameter updates at O(max_leaf) transient HBM.
    """
    ax = jnp.abs(normalized) if signed else jnp.maximum(normalized, jnp.float32(0.0))
    ax_c = jnp.clip(ax, jnp.float32(1e-7), jnp.float32(1.0))
    e2 = (jax.lax.bitcast_convert_type(ax_c, jnp.uint32) >> jnp.uint32(23)).astype(
        jnp.int32
    ) - jnp.int32(127)
    d = jnp.clip(
        ((e2 * jnp.int32(77)) >> jnp.int32(8)) + jnp.int32(7),
        jnp.int32(0),
        jnp.int32(6),
    )
    inv_p10 = jnp.where((d & jnp.int32(1)) != 0, jnp.float32(1e5), jnp.float32(1e6))
    inv_p10 = jnp.where((d & jnp.int32(2)) != 0, inv_p10 * jnp.float32(1e-2), inv_p10)
    inv_p10 = jnp.where((d & jnp.int32(4)) != 0, inv_p10 * jnp.float32(1e-4), inv_p10)
    s_ax = ax_c * inv_p10
    too_hi = (d < jnp.int32(6)) & (s_ax >= jnp.float32(1.0))
    too_lo = (d > jnp.int32(0)) & (s_ax < jnp.float32(0.1))
    d = jnp.where(too_hi, d + jnp.int32(1), jnp.where(too_lo, d - jnp.int32(1), d))
    s_ax = jnp.where(
        too_hi,
        s_ax * jnp.float32(0.1),
        jnp.where(too_lo, s_ax * jnp.float32(10.0), s_ax),
    )
    n_bins = jnp.int32(1) << (d if signed else d + jnp.int32(1))
    t = (s_ax - jnp.float32(0.1)) * (
        n_bins.astype(jnp.float32) * jnp.float32(1.0 / 0.9)
    )

    if not stochastic_rounding:
        # Cross-decade midpoint sits at s_ax = 0.1 + 0.18 / n_bins, i.e., t = 0.2.
        j = jnp.where(
            (d > jnp.int32(0)) & (t < jnp.float32(0.2)),
            jnp.int32(-1),
            jnp.clip(
                jnp.floor(t).astype(jnp.int32), jnp.int32(0), n_bins - jnp.int32(1)
            ),
        )
        base = n_bins if signed else n_bins - jnp.int32(1)
        mid0 = jnp.float32(2.75e-7 if signed else 1.625e-7)
        k = jnp.where(ax < mid0, jnp.int32(0), base + j)
        if signed:
            neg = normalized < jnp.float32(0.0)
            code = jnp.where(neg, jnp.int32(127) - k, jnp.int32(127) + k)
            code = jnp.where(
                (~neg) & (ax >= jnp.float32(0.996484375)), jnp.int32(255), code
            )
        else:
            code = jnp.where(ax >= jnp.float32(0.9982421875), jnp.int32(255), k)
        return jnp.where(jnp.isnan(normalized), jnp.int32(0), code).astype(jnp.uint8)

    if key is None:
        raise ValueError("stochastic rounding requires a PRNG key.")
    t_sr = t - jnp.float32(0.5)
    if signed:
        neg = normalized < jnp.float32(0.0)
        raw_j = jnp.where(neg, jnp.ceil(t_sr), jnp.floor(t_sr)).astype(jnp.int32)
        max_j = jnp.where(neg & (d < jnp.int32(6)), n_bins, n_bins - jnp.int32(1))
        j = jnp.where(
            (~neg) & (d > jnp.int32(0)) & (raw_j < jnp.int32(0)),
            jnp.int32(-1),
            jnp.clip(raw_j, jnp.int32(0), max_j),
        )
        k = jnp.where((~neg) & (ax < jnp.float32(5.5e-7)), jnp.int32(0), n_bins + j)
        lo_i32 = jnp.where(neg, jnp.int32(127) - k, jnp.int32(127) + k)
        lo_i32 = jnp.where((~neg) & (ax >= jnp.float32(1.0)), jnp.int32(255), lo_i32)
    else:
        raw_j = jnp.floor(t_sr).astype(jnp.int32)
        j = jnp.where(
            (d > jnp.int32(0)) & (raw_j < jnp.int32(0)),
            jnp.int32(-1),
            jnp.clip(raw_j, jnp.int32(0), n_bins - jnp.int32(1)),
        )
        k = jnp.where(
            ax < jnp.float32(3.25e-7), jnp.int32(0), (n_bins - jnp.int32(1)) + j
        )
        lo_i32 = jnp.where(ax >= jnp.float32(1.0), jnp.int32(255), k)
    lo_c = jnp.clip(
        jnp.where(jnp.isnan(normalized), jnp.int32(0), lo_i32),
        jnp.int32(0),
        jnp.int32(255),
    )
    # Keep clamped index arithmetic in int32 before final uint8 cast: XLA GPU
    # (JAX 0.11-0.12) miscompiles `where(u8 < 255, u8 + 1, u8).astype(i32) == 255`.
    upper_c = jnp.minimum(lo_c + jnp.int32(1), jnp.int32(255))
    lower_val = _decode_dynamic_codebook_fast(lo_c, signed=signed)
    upper_val = _decode_dynamic_codebook_fast(upper_c, signed=signed)
    denom = upper_val - lower_val
    prob = jnp.where(
        jnp.isfinite(normalized) & (denom > 0.0),
        jnp.clip((normalized - lower_val) / denom, 0.0, 1.0),
        jnp.float32(0.0),
    )
    choose_upper = (
        _uniform_f32_from_words_impl(_key_to_words(key), normalized.shape, out_sharding)
        < prob
    )
    return jnp.where(choose_upper, upper_c, lo_c).astype(jnp.uint8)


def _round_scaled(
    scaled: jax.Array,
    *,
    stochastic_rounding: bool,
    key: jax.Array | None,
    out_sharding: Any = None,
) -> jax.Array:
    if not stochastic_rounding:
        return jnp.round(scaled)
    if key is None:
        raise ValueError("stochastic rounding requires a PRNG key.")
    lower = jnp.floor(scaled)
    probability = scaled - lower
    u = _uniform_f32_from_words_impl(_key_to_words(key), scaled.shape, out_sharding)
    return lower + (u < probability).astype(scaled.dtype)


def _blockwise_partition(param: jax.Array, blocks: int, width: int) -> PartitionSpec:
    """Preserve partitions that survive the flat block reshape on an explicit mesh."""
    if param.ndim >= 2 and param.shape[-1] == width:
        spec = jax.typeof(param).sharding.spec
        return PartitionSpec(spec[0], spec[-1])
    # A leading shard of whole blocks stays contiguous through both reshapes.
    # A tail or a block split across devices requires a different layout.
    if param.size == blocks * width and param.ndim:
        sharding = _scale_sharding_like(param, (blocks,))
        if isinstance(sharding, NamedSharding):
            return sharding.spec
    return PartitionSpec()


def _unblocked_partition(layout: PartitionSpec, ndim: int) -> PartitionSpec:
    if ndim < 2:
        return PartitionSpec(*layout[:ndim])
    return PartitionSpec(layout[0], *((None,) * (ndim - 2)), layout[1])


@partial(
    jax.jit,
    static_argnames=("block_size", "role_quantizer", "scale_dtype", "out_sharding"),
)
def _blockwise8_encode_kernel(
    x: jax.Array,
    block_size: int,
    role_quantizer: str,
    scale_dtype: jnp.dtype,
    *,
    key_words: jax.Array | None,
    out_sharding: Any = None,
) -> tuple[jax.Array, jax.Array]:
    size = math.prod(x.shape)
    blocks_count = max(1, math.ceil(size / block_size))
    padding = blocks_count * block_size - size
    if padding:
        x = jnp.pad(x.reshape(-1), (0, padding))
    blocks = jnp.reshape(x, (blocks_count, block_size), out_sharding=out_sharding)
    max_abs = jnp.max(jnp.abs(blocks), axis=1)
    symmetric = role_quantizer == "symmetric_int8"
    stored_scales = _store_scales(max_abs, scale_dtype, levels=127 if symmetric else 1)
    normalized = _normalize_groups(blocks, stored_scales, 1, large_scales=not symmetric)
    stochastic = key_words is not None
    if symmetric:
        scaled = jnp.clip(normalized, -127.0, 127.0)
        rounded = _round_scaled(
            scaled,
            stochastic_rounding=stochastic,
            key=key_words,
            out_sharding=out_sharding,
        )
        values = jnp.where(
            jnp.isfinite(rounded),
            jnp.clip(rounded, -127.0, 127.0),
            jnp.float32(0.0),
        ).astype(jnp.int8)
    else:
        signed = role_quantizer == "dynamic_signed"
        cb_min, cb_max = _dynamic_codebook_bounds(signed=signed)
        normalized = jnp.clip(
            normalized,
            jnp.float32(cb_min),
            jnp.float32(cb_max),
        )
        values = _encode_dynamic_codebook(
            normalized,
            signed=signed,
            stochastic_rounding=stochastic,
            key=key_words,
            out_sharding=out_sharding,
        )
    return values, stored_scales


@partial(jax.jit, static_argnums=(2, 3))
def _blockwise8_decode_kernel(
    values: jax.Array,
    scales: jax.Array,
    codebook_id: str,
    shape: tuple[int, ...],
) -> jax.Array:
    size = math.prod(shape)
    layout = (
        jax.typeof(values).sharding.spec
        if jax.sharding.get_abstract_mesh().explicit_axes
        else None
    )
    if codebook_id == SYMMETRIC_INT8_CODEBOOK_ID:
        decoded_vals = values.astype(jnp.float32)
    elif codebook_id in (DYNAMIC_SIGNED_CODEBOOK_ID, DYNAMIC_UNSIGNED_CODEBOOK_ID):
        book = _dynamic_codebook(signed=codebook_id == DYNAMIC_SIGNED_CODEBOOK_ID)
        decoded_vals = book.at[values.astype(jnp.int32)].get(out_sharding=layout)
    else:
        raise ValueError(f"Unknown codebook_id: {codebook_id!r}.")
    scales_f32 = _widen_scale_f32(scales)
    decoded = decoded_vals * scales_f32[:, None]
    if decoded.size != size:
        decoded = decoded.reshape(-1)[:size]
    target = _unblocked_partition(layout, len(shape)) if layout is not None else None
    return jnp.reshape(decoded, shape, out_sharding=target)


@dataclass(frozen=True)
class Blockwise8Codec(StateCodec):
    """BitsAndBytes-style flat blockwise 8-bit codebook codec (``adamw8``)."""

    codec_id: ClassVar[str] = "blockwise8"
    ema_only: ClassVar[bool] = True

    block_size: int = 2048
    min_size: int = 4096
    scale_dtype: Any = jnp.float32
    _fallback_dtype: Any = None
    stochastic_rounding: bool = False
    quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic"

    def __init__(
        self,
        block_size: int = 2048,
        min_size: int = 4096,
        scale_dtype: jax.typing.DTypeLike = jnp.float32,
        fallback_dtype: jax.typing.DTypeLike | None = None,
        stochastic_rounding: bool = False,
        quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic",
    ) -> None:
        bs = _validate_non_bool_int("block_size", block_size, minimum=1)
        ms = _validate_non_bool_int("min_size", min_size, minimum=0)
        sd = _scale_dtype(scale_dtype)
        fb = _canonicalize_optional_fallback(fallback_dtype)
        if type(stochastic_rounding) is not bool:
            raise TypeError(
                f"stochastic_rounding must be bool, got {type(stochastic_rounding).__name__}."
            )
        if quantizer not in ("dynamic", "symmetric_int8"):
            raise ValueError(
                f"Blockwise8Codec.quantizer must be 'dynamic' or 'symmetric_int8', got {quantizer!r}."
            )
        object.__setattr__(self, "block_size", bs)
        object.__setattr__(self, "min_size", ms)
        object.__setattr__(self, "scale_dtype", sd)
        object.__setattr__(self, "_fallback_dtype", fb)
        object.__setattr__(self, "stochastic_rounding", stochastic_rounding)
        object.__setattr__(self, "quantizer", quantizer)

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        return self._fallback_dtype

    def needs_prng_key(self, role: CodecRole) -> bool:
        del role
        return self.stochastic_rounding

    def _role_spec(self, role: CodecRole) -> tuple[str, str, int]:
        if self.quantizer == "symmetric_int8":
            return "symmetric_int8", SYMMETRIC_INT8_CODEBOOK_ID, 0
        if role == "mu":
            return (
                "dynamic_signed",
                DYNAMIC_SIGNED_CODEBOOK_ID,
                _dynamic_zero_code(signed=True),
            )
        if role == "nu":
            return (
                "dynamic_unsigned",
                DYNAMIC_UNSIGNED_CODEBOOK_ID,
                _dynamic_zero_code(signed=False),
            )
        raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        del role, resolved_fallback
        if not jnp.issubdtype(jnp.dtype(param.dtype), jnp.floating):
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="non_real_dtype"
            )
        if int(param.size) == 0 or int(param.size) < self.min_size:
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="below_min_size"
            )
        # A flat block must never share a scale between independent scanned layers.
        for axis in forbidden_axes:
            if -param.ndim <= axis < param.ndim:
                stride = math.prod(param.shape[axis % param.ndim + 1 :])
                if param.shape[axis] > 1 and stride % self.block_size:
                    return CodecLeafPlan(
                        encoded=False,
                        codec_id=None,
                        fallback_reason="incompatible_shape",
                    )
        return CodecLeafPlan(
            encoded=True,
            codec_id=self.codec_id,
            fallback_reason=None,
            group_axis=None,
        )

    def init_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array | EncodedStateLeaf:
        plan = self.inspect_leaf(
            param,
            role=role,
            forbidden_axes=forbidden_axes,
            resolved_fallback=resolved_fallback,
        )
        if not plan.encoded:
            return _init_fallback_leaf(
                param, self.resolved_fallback_dtype(resolved_fallback)
            )
        role_quantizer, codebook_id, zero_code = self._role_spec(role)
        symmetric = role_quantizer == "symmetric_int8"
        val_dtype = jnp.int8 if symmetric else jnp.uint8
        shape = tuple(int(d) for d in param.shape)
        size = int(param.size)
        blocks_count = max(1, math.ceil(size / self.block_size))

        if jax.sharding.get_abstract_mesh().explicit_axes:
            spec = _blockwise_partition(param, blocks_count, self.block_size)
            values = jnp.full(
                (blocks_count, self.block_size),
                zero_code,
                dtype=val_dtype,
                out_sharding=spec,
            )
            scales = jnp.ones(
                (blocks_count,),
                dtype=self.scale_dtype,
                out_sharding=PartitionSpec(*spec[:1]),
            )
        else:
            # Mirror quantize reshape/padding so GSPMD derives consistent shardings.
            codes = zeros_like_preserving_sharding(param, val_dtype) + jnp.asarray(
                zero_code, dtype=val_dtype
            )
            padding = blocks_count * self.block_size - size
            if padding:
                codes = jnp.pad(
                    codes.reshape(-1), (0, padding), constant_values=zero_code
                )
            values = codes.reshape(blocks_count, self.block_size)
            scales = jnp.ones_like(values[:, 0], dtype=self.scale_dtype)
        return EncodedStateLeaf(
            buffers=(values, scales),
            codec_id=self.codec_id,
            role=role,
            logical_shape=shape,
            metadata_items=(
                ("block_size", self.block_size),
                ("codebook_id", codebook_id),
                ("quantizer", role_quantizer),
                ("scale_dtype", self.scale_dtype.name),
                ("zero_code", zero_code),
            ),
        )

    def encode_leaf(
        self,
        x_f32: jax.Array,
        template_leaf: Any,
        *,
        role: CodecRole,
        key: jax.Array | None = None,
    ) -> jax.Array | EncodedStateLeaf:
        del role
        if not isinstance(template_leaf, EncodedStateLeaf):
            return _encode_fallback_leaf(x_f32, template_leaf, key=key)
        block_size = int(_metadata_get(template_leaf, "block_size"))
        role_quantizer = str(_metadata_get(template_leaf, "quantizer"))

        x = jnp.asarray(x_f32, dtype=jnp.float32)
        out_sharding = None
        if jax.sharding.get_abstract_mesh().explicit_axes:
            out_sharding = jax.typeof(template_leaf.buffers[0]).sharding
            x = jax.sharding.reshard(x, _unblocked_partition(out_sharding.spec, x.ndim))
        words = None
        if self.stochastic_rounding:
            if key is None:
                raise ValueError("stochastic rounding requires a PRNG key.")
            words = _key_to_words(key)
        values, stored_scales = _blockwise8_encode_kernel(
            x,
            block_size,
            role_quantizer,
            self.scale_dtype,
            key_words=words,
            out_sharding=out_sharding,
        )
        return EncodedStateLeaf(
            buffers=(values, stored_scales),
            codec_id=template_leaf.codec_id,
            role=template_leaf.role,
            logical_shape=template_leaf.logical_shape,
            metadata_items=template_leaf.metadata_items,
        )

    def decode_leaf(self, stored_leaf: Any, *, role: CodecRole) -> jax.Array:
        del role
        if not isinstance(stored_leaf, EncodedStateLeaf):
            if jnp.issubdtype(jnp.dtype(stored_leaf.dtype), jnp.complexfloating):
                return stored_leaf.astype(jnp.complex64)
            return stored_leaf.astype(jnp.float32)
        values, scales = stored_leaf.buffers
        codebook_id = str(_metadata_get(stored_leaf, "codebook_id"))
        return _blockwise8_decode_kernel(
            values, scales, codebook_id, stored_leaf.logical_shape
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "block_size": self.block_size,
            "min_size": self.min_size,
            "scale_dtype": self.scale_dtype.name,
            "fallback_dtype": None
            if self._fallback_dtype is None
            else self._fallback_dtype.name,
            "stochastic_rounding": self.stochastic_rounding,
            "quantizer": self.quantizer,
        }


MomentStorage = jax.typing.DTypeLike | StateCodec | None


def _resolve_moment_storage(
    mu_dtype: MomentStorage,
    *,
    allow_ema_codec: bool,
    allow_split_codec: bool,
    preserve_none: bool = False,
    caller: str,
) -> jnp.dtype | StateCodec | None:
    """Validate and canonicalize ``mu_dtype`` (or ``state_dtype``) across optimizers."""
    if isinstance(mu_dtype, tuple):
        raise TypeError(
            f"{caller}: raw tuple moment storage is not supported; pass "
            "PairedStateCodec(mu=..., nu=...) instead."
        )
    if mu_dtype is None:
        return None if preserve_none else jnp.dtype(jnp.float32)
    if isinstance(mu_dtype, StateCodec):
        if _codec_is_ema_only(mu_dtype):
            if not allow_ema_codec:
                raise ValueError(
                    f"{caller} does not support EMA-only StateCodec "
                    f"{mu_dtype.codec_id!r} ({type(mu_dtype).__name__})."
                )
        elif not allow_split_codec:
            raise ValueError(
                f"{caller} does not support StateCodec "
                f"{mu_dtype.codec_id!r} ({type(mu_dtype).__name__})."
            )
        return mu_dtype
    return _moment_dtype(mu_dtype, f"{caller} direct moment storage")


__all__ = (
    "Blockwise8Codec",
    "CompandedCodec",
    "EncodedStateLeaf",
    "MomentStorage",
    "PairedStateCodec",
    "SplitCodec",
    "StateCodec",
    "tree_state_nbytes",
)
