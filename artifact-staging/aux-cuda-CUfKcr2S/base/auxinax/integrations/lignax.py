"""Optional Lignax ``QSpec`` adapter for Auxinax optimizer-state codecs."""

from __future__ import annotations

import json
import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from auxinax.optim._tensor_factors import _parameter_sharding
from auxinax.optim.codecs import (
    CodecLeafPlan,
    CodecRole,
    EncodedStateLeaf,
    StateCodec,
    _canonicalize_optional_fallback,
    _constrain_buffer_sharding,
    _constrain_like_param,
    _encode_fallback_leaf,
    _init_fallback_leaf,
    _scale_sharding_like,
    _validate_non_bool_int,
)

if TYPE_CHECKING:
    from lignax import QSpec


def _import_lignax() -> Any:
    try:
        import lignax
    except ImportError as exc:
        raise ImportError(
            "LignaxQSpecCodec requires lignax>=0.3.0,<0.4.0 to be installed."
        ) from exc
    return lignax


def _canonicalize_spec_dict(spec: Any, *, name: str) -> dict[str, Any]:
    try:
        raw = spec.to_dict()
        dumped = json.dumps(raw, allow_nan=False)
        parsed = json.loads(dumped)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be JSON-serializable via QSpec.to_dict(): {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name}.to_dict() must return a dict.")
    return parsed


def _validate_dynamic_spec(lignax_mod: Any, spec: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(spec, lignax_mod.QSpec):
        raise TypeError(
            f"{name} must be a lignax.QSpec instance, got {type(spec).__name__}."
        )
    if spec.encoding.row_ndim != 1:
        raise ValueError(f"{name} must use row_ndim=1 for optimizer-state storage.")
    if isinstance(spec.range, (lignax_mod.Fixed, lignax_mod.Learned)):
        raise ValueError(
            f"{name} uses range estimator {type(spec.range).__name__!r}, which is "
            "incompatible with dynamic optimizer-state quantization. Use a dynamic "
            "estimator such as range=lignax.absmax or range=lignax.minmax."
        )
    fmt = spec.encoding.format
    if isinstance(fmt, lignax_mod.CodebookFormat) and 0.0 not in fmt.levels:
        raise ValueError(
            f"{name} requires an exact zero level to initialize optimizer moments."
        )
    return _canonicalize_spec_dict(spec, name=name)


def _format_is_signed(fmt: Any) -> bool:
    return float(fmt.qmin) < 0.0


def _zero_code_for_format(lignax_mod: Any, fmt: Any) -> int:
    if isinstance(fmt, lignax_mod.CodebookFormat):
        return fmt.levels.index(0.0)
    return 0


def _touched_axes_for_level(
    lignax_mod: Any,
    granularity: Any,
    view: Any,
    ndim: int,
) -> set[int]:
    axes = {int(ax) for ax in view.norm_reduce_axes}
    if isinstance(granularity, lignax_mod.Block):
        axes.add(int(granularity.axis) % ndim)
    elif isinstance(granularity, lignax_mod.Block2D):
        for ax in granularity.axes:
            axes.add(int(ax) % ndim)
    return axes


def _group_axis_for_spec(lignax_mod: Any, spec: Any, ndim: int) -> int | None:
    gran = spec.encoding.scales[0].granularity
    if isinstance(gran, lignax_mod.Block):
        return int(gran.axis) % ndim
    if isinstance(gran, lignax_mod.Block2D):
        return int(gran.axes[-1]) % ndim
    return None


def _unit_scale_buffer(sds: jax.ShapeDtypeStruct, sharding: Any) -> jax.Array:
    if sds.dtype == jnp.dtype("float8_e8m0fnu"):
        buf = jax.lax.bitcast_convert_type(
            jnp.full(sds.shape, 0x7F, dtype=jnp.uint8),
            jnp.dtype("float8_e8m0fnu"),
        )
    else:
        buf = jnp.ones(sds.shape, dtype=sds.dtype)
    return _constrain_buffer_sharding(buf, sharding)


def _poison_nonfinite_scale(scale: jax.Array, finite_mask: jax.Array) -> jax.Array:
    if scale.dtype == jnp.dtype("float8_e8m0fnu"):
        nan_val = jax.lax.bitcast_convert_type(
            jnp.uint8(0xFF), jnp.dtype("float8_e8m0fnu")
        )
    else:
        nan_val = jnp.asarray(jnp.nan, dtype=scale.dtype)
    return jnp.where(finite_mask, scale, nan_val)


def _init_values_buffer(
    lignax_mod: Any,
    param: Any,
    fmt: Any,
    layout: Any,
    zero_code: int,
) -> jax.Array:
    if layout.packed:
        lanes = int(lignax_mod.spec.lanes_per_byte(fmt.bits))
        width = 8 // lanes
        lane_mask = (1 << width) - 1
        zc = int(zero_code) & lane_mask
        full_byte = 0
        for lane in range(lanes):
            full_byte |= zc << (lane * width)
        values = jnp.full(layout.values.shape, full_byte, dtype=jnp.uint8)
        if layout.pad_last > 0 and zc != 0:
            valid_lanes = lanes - int(layout.pad_last)
            tail_byte = 0
            for lane in range(valid_lanes):
                tail_byte |= zc << (lane * width)
            values = values.at[..., -1].set(jnp.uint8(tail_byte))
        return _constrain_buffer_sharding(
            values, _scale_sharding_like(param, layout.values.shape)
        )
    if zero_code == 0:
        values = jnp.zeros(layout.values.shape, dtype=layout.values.dtype)
    else:
        values = jnp.full(layout.values.shape, zero_code, dtype=layout.values.dtype)
    return _constrain_like_param(values, param)


def _reshard_for_lignax_explicit(
    arr: jax.Array,
    *,
    lignax_mod: Any,
    spec: Any,
    scale_template: Any,
    values_template: Any | None = None,
    packed: bool = False,
    pad_last: int = 0,
) -> jax.Array:
    """Replicate axes that lignax reshape/pack/codebook ops cannot keep sharded under Explicit meshes."""
    if not jax.sharding.get_abstract_mesh().explicit_axes:
        return arr
    arr_sharding = _parameter_sharding(arr)
    if not isinstance(arr_sharding, NamedSharding):
        return arr
    if isinstance(spec.encoding.format, lignax_mod.CodebookFormat):
        return jax.sharding.reshard(arr, PartitionSpec())

    s_sharding = _parameter_sharding(scale_template)
    v_sharding = (
        _parameter_sharding(values_template) if values_template is not None else None
    )
    new_spec = list(arr_sharding.spec)
    changed = False
    for ax, axis_spec in enumerate(new_spec):
        if axis_spec is None:
            continue
        scale_replicated = isinstance(s_sharding, NamedSharding) and (
            ax >= len(s_sharding.spec) or s_sharding.spec[ax] is None
        )
        packed_trailing_conflict = (
            packed
            and ax == arr.ndim - 1
            and (
                pad_last > 0
                or (
                    isinstance(v_sharding, NamedSharding)
                    and (ax >= len(v_sharding.spec) or v_sharding.spec[ax] is None)
                )
            )
        )
        if scale_replicated or packed_trailing_conflict:
            new_spec[ax] = None
            changed = True
    if not changed:
        return arr
    return jax.sharding.reshard(arr, PartitionSpec(*new_spec))


@dataclass(frozen=True)
class LignaxQSpecCodec(StateCodec):
    """StateCodec adapter wrapping dynamic :class:`lignax.QSpec` formats.

    Stores active non-``None`` :class:`lignax.QArray` arrays flat inside
    :class:`~auxinax.optim.codecs.EncodedStateLeaf` buffers, preserving
    ``CodebookFormat`` zero codes (such as NF4 code ``7 == 0.0``),
    asymmetric ``zero_point`` buffers, two-level ``global_scale`` buffers,
    and per-group non-finite scale poisoning.

    Codebooks must contain an exact zero. Other custom formats must decode
    zero-filled native codes at unit scale to zero and round-trip zero exactly.
    """

    codec_id: ClassVar[str] = "lignax_qspec"
    ema_only: ClassVar[bool] = True

    mu_spec: Any
    nu_spec: Any | None = None
    min_size: int = 4096
    _fallback_dtype: Any = None
    packed: bool = False
    _resolved_nu_spec: Any = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    _mu_spec_dict: Any = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    _nu_spec_dict: Any = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def __init__(
        self,
        mu_spec: QSpec,
        nu_spec: QSpec | None = None,
        *,
        min_size: int = 4096,
        fallback_dtype: jax.typing.DTypeLike | None = None,
        packed: bool = False,
    ) -> None:
        lignax_mod = _import_lignax()
        if type(packed) is not bool:
            raise TypeError(f"packed must be bool, got {type(packed).__name__}.")
        ms = _validate_non_bool_int("min_size", min_size, minimum=0)
        fb = _canonicalize_optional_fallback(fallback_dtype)

        mu_dict = _validate_dynamic_spec(lignax_mod, mu_spec, name="mu_spec")
        if nu_spec is None:
            resolved_nu = mu_spec
            nu_dict = mu_dict
            if _format_is_signed(mu_spec.encoding.format):
                warnings.warn(
                    "LignaxQSpecCodec received a signed mu_spec with nu_spec=None; "
                    "using a signed format for non-negative second moments nu halves "
                    "effective resolution. Pass an unsigned nu_spec to avoid this.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            resolved_nu = nu_spec
            nu_dict = _validate_dynamic_spec(lignax_mod, nu_spec, name="nu_spec")

        object.__setattr__(self, "mu_spec", mu_spec)
        object.__setattr__(self, "nu_spec", nu_spec)
        object.__setattr__(self, "min_size", ms)
        object.__setattr__(self, "_fallback_dtype", fb)
        object.__setattr__(self, "packed", packed)
        object.__setattr__(self, "_resolved_nu_spec", resolved_nu)
        object.__setattr__(self, "_mu_spec_dict", mu_dict)
        object.__setattr__(self, "_nu_spec_dict", nu_dict)

    @property
    def fallback_dtype(self) -> jnp.dtype | None:
        return self._fallback_dtype

    def _spec_for_role(self, role: CodecRole) -> Any:
        if role == "mu":
            return self.mu_spec
        if role == "nu":
            return self._resolved_nu_spec
        raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")

    def _spec_dict_for_role(self, role: CodecRole) -> dict[str, Any]:
        if role == "mu":
            return self._mu_spec_dict
        if role == "nu":
            return self._nu_spec_dict
        raise ValueError(f"role must be 'mu' or 'nu', got {role!r}.")

    def needs_prng_key(self, role: CodecRole) -> bool:
        return bool(self._spec_for_role(role).rounding == "stochastic")

    def inspect_leaf(
        self,
        param: Any,
        *,
        role: CodecRole,
        forbidden_axes: tuple[int, ...] = (),
        resolved_fallback: jax.typing.DTypeLike = jnp.float32,
    ) -> CodecLeafPlan:
        del resolved_fallback
        if not jnp.issubdtype(jnp.dtype(param.dtype), jnp.floating):
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="non_real_dtype"
            )
        shape = tuple(int(d) for d in param.shape)
        size = math.prod(shape) if shape else int(param.size)
        if len(shape) == 0 or size == 0 or size < self.min_size:
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="below_min_size"
            )
        lignax_mod = _import_lignax()
        spec = self._spec_for_role(role)
        ndim = len(shape)
        forbidden_set: set[int] = set()
        for ax in forbidden_axes:
            if isinstance(ax, bool) or not isinstance(ax, int):
                raise TypeError(f"forbidden_axes must contain ints, got {ax!r}.")
            if -ndim <= ax < ndim:
                forbidden_set.add(ax % ndim)
        try:
            for level in spec.encoding.scales:
                view = lignax_mod.spec.compute_blocked_view(level.granularity, shape)
                if forbidden_set & _touched_axes_for_level(
                    lignax_mod, level.granularity, view, ndim
                ):
                    return CodecLeafPlan(
                        encoded=False,
                        codec_id=None,
                        fallback_reason="incompatible_shape",
                    )
            spec.encoding.layout(shape, "float32", packed=self.packed)
        except ValueError:
            return CodecLeafPlan(
                encoded=False, codec_id=None, fallback_reason="incompatible_shape"
            )
        return CodecLeafPlan(
            encoded=True,
            codec_id=self.codec_id,
            fallback_reason=None,
            group_axis=_group_axis_for_spec(lignax_mod, spec, ndim),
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
        lignax_mod = _import_lignax()
        spec = self._spec_for_role(role)
        shape = tuple(int(d) for d in param.shape)
        layout = spec.encoding.layout(shape, "float32", packed=self.packed)
        inner_view = lignax_mod.spec.compute_blocked_view(
            spec.encoding.scales[0].granularity, shape
        )
        zero_code = _zero_code_for_format(lignax_mod, spec.encoding.format)
        values = _init_values_buffer(
            lignax_mod, param, spec.encoding.format, layout, zero_code
        )
        scale_sharding = _scale_sharding_like(
            param,
            tuple(layout.scale.shape),
            reduced_axes=tuple(int(ax) for ax in inner_view.norm_reduce_axes),
        )
        scale = _unit_scale_buffer(layout.scale, scale_sharding)

        buffers: list[jax.Array] = [values, scale]
        if layout.zero_point is not None:
            zp = _constrain_buffer_sharding(
                jnp.zeros(layout.zero_point.shape, dtype=layout.zero_point.dtype),
                scale_sharding,
            )
            buffers.append(zp)
        if layout.global_scale is not None:
            outer_view = lignax_mod.spec.compute_blocked_view(
                spec.encoding.scales[1].granularity, shape
            )
            gs_sharding = _scale_sharding_like(
                param,
                tuple(layout.global_scale.shape),
                reduced_axes=tuple(int(ax) for ax in outer_view.norm_reduce_axes),
            )
            gs = _unit_scale_buffer(layout.global_scale, gs_sharding)
            buffers.append(gs)

        return EncodedStateLeaf(
            buffers=tuple(buffers),
            codec_id=self.codec_id,
            role=role,
            logical_shape=shape,
            metadata_items=(
                ("group_axis", plan.group_axis),
                ("has_global_scale", layout.global_scale is not None),
                ("has_zero_point", layout.zero_point is not None),
                ("packed", bool(layout.packed)),
                ("pad_last", int(layout.pad_last)),
                ("spec", self._spec_dict_for_role(role)),
                ("zero_code", int(zero_code)),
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
        lignax_mod = _import_lignax()
        spec = self._spec_for_role(role)
        meta = template_leaf.metadata()
        shape = template_leaf.logical_shape
        x = jnp.asarray(x_f32, dtype=jnp.float32)
        if role == "nu":
            x = jnp.where(jnp.isfinite(x), jnp.maximum(x, jnp.float32(0.0)), x)

        packed_flag = bool(meta["packed"])
        pad_last = int(meta["pad_last"])
        x_q = _reshard_for_lignax_explicit(
            x,
            lignax_mod=lignax_mod,
            spec=spec,
            scale_template=template_leaf.buffers[1],
            values_template=template_leaf.buffers[0],
            packed=packed_flag,
            pad_last=pad_last,
        )
        q = lignax_mod.quantize(
            x_q,
            spec,
            key=key if spec.rounding == "stochastic" else None,
            compute_dtype="float32",
        )
        if packed_flag:
            q = q.pack()

        inner_view = lignax_mod.spec.compute_blocked_view(
            spec.encoding.scales[0].granularity, shape
        )
        inner_finite = jnp.all(
            jnp.isfinite(x_q).reshape(inner_view.x_view_shape),
            axis=inner_view.view_reduce_axes,
        ).reshape(inner_view.scale_shape)
        scale = _poison_nonfinite_scale(q.scale, inner_finite)

        raw_buffers: list[jax.Array] = [q.values, scale]
        if bool(meta["has_zero_point"]):
            raw_buffers.append(q.zero_point)
        if bool(meta["has_global_scale"]):
            outer_view = lignax_mod.spec.compute_blocked_view(
                spec.encoding.scales[1].granularity, shape
            )
            outer_finite = jnp.all(
                jnp.isfinite(x_q).reshape(outer_view.x_view_shape),
                axis=outer_view.view_reduce_axes,
            ).reshape(outer_view.scale_shape)
            raw_buffers.append(_poison_nonfinite_scale(q.global_scale, outer_finite))

        constrained = tuple(
            _constrain_like_param(buf, tpl)
            for buf, tpl in zip(raw_buffers, template_leaf.buffers, strict=True)
        )
        return EncodedStateLeaf(
            buffers=constrained,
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
        lignax_mod = _import_lignax()
        spec = self._spec_for_role(role)
        meta = stored_leaf.metadata()
        idx = 0
        values = stored_leaf.buffers[idx]
        idx += 1
        scale = stored_leaf.buffers[idx]
        idx += 1
        zero_point = None
        if bool(meta["has_zero_point"]):
            zero_point = stored_leaf.buffers[idx]
            idx += 1
        global_scale = None
        if bool(meta["has_global_scale"]):
            global_scale = stored_leaf.buffers[idx]
            idx += 1
        packed_flag = bool(meta["packed"])
        pad_last = int(meta["pad_last"])
        values_q = _reshard_for_lignax_explicit(
            values,
            lignax_mod=lignax_mod,
            spec=spec,
            scale_template=scale,
            values_template=values,
            packed=packed_flag,
            pad_last=pad_last,
        )
        scale_q = scale
        zp_q = zero_point
        gs_q = global_scale
        if jax.sharding.get_abstract_mesh().explicit_axes and isinstance(
            spec.encoding.format, lignax_mod.CodebookFormat
        ):
            scale_q = jax.sharding.reshard(scale_q, PartitionSpec())
            if zp_q is not None:
                zp_q = jax.sharding.reshard(zp_q, PartitionSpec())
            if gs_q is not None:
                gs_q = jax.sharding.reshard(gs_q, PartitionSpec())
        q = lignax_mod.QArray(
            values=values_q,
            scale=scale_q,
            zero_point=zp_q,
            global_scale=gs_q,
            encoding=spec.encoding,
            compute_dtype="float32",
            packed=packed_flag,
            pad_last=pad_last,
        )
        decoded = q.dequantize(dtype=jnp.float32)
        if not packed_flag:
            return _constrain_like_param(decoded, values)
        return _constrain_buffer_sharding(
            decoded, _scale_sharding_like(values, tuple(decoded.shape))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "mu_spec": deepcopy(self._mu_spec_dict),
            "nu_spec": None if self.nu_spec is None else deepcopy(self._nu_spec_dict),
            "min_size": self.min_size,
            "fallback_dtype": None
            if self._fallback_dtype is None
            else self._fallback_dtype.name,
            "packed": self.packed,
        }


__all__ = ["LignaxQSpecCodec"]
