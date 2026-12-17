"""End-to-end scale tuning with immutable integer codes."""

from __future__ import annotations

import functools
import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax

from meristax.core._quantize import (
    is_fake_quantized,
    is_fixed_code_weight,
    is_qarray,
    require_no_compute_layers,
    require_unpacked_qarray,
)
from meristax.core.parameters import tagged

_DEFAULT_MIN_SCALE = 1e-8


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _ste_lower_bound(scale: jax.Array, min_scale: float) -> jax.Array:
    """Inward-passing lower-bound STE keeping dequantization scales strictly positive."""
    return jnp.maximum(scale, jnp.asarray(min_scale, dtype=scale.dtype))


def _ste_lower_bound_fwd(
    scale: jax.Array, min_scale: float
) -> tuple[jax.Array, jax.Array]:
    return jnp.maximum(scale, jnp.asarray(min_scale, dtype=scale.dtype)), scale


def _ste_lower_bound_bwd(
    min_scale: float, scale: jax.Array, g: jax.Array
) -> tuple[jax.Array]:
    floor = jnp.asarray(min_scale, dtype=scale.dtype)
    zero = jnp.asarray(0.0, dtype=g.dtype)
    # Pass gradients above the floor and recovery gradients (g < 0) pushing scale back up.
    pass_grad = (scale > floor) | (g < zero)
    return (jnp.where(pass_grad, g, jnp.zeros_like(g)),)


_ste_lower_bound.defvjp(_ste_lower_bound_fwd, _ste_lower_bound_bwd)


class _FixedCodes(eqx.Module):
    """Keep deployment storage frozen and differentiate only the dequantizer."""

    _is_fixed_code_weight: ClassVar[bool] = True
    base: lignax.QArray
    scale: jax.Array = tagged("quant.scale")
    zero_point: jax.Array | None = tagged("quant.zero_point")
    min_scale: float = eqx.field(static=True, default=_DEFAULT_MIN_SCALE)

    def _offset(self):
        if self.zero_point is None:
            return self.base.zero_point
        fmt = self.base.encoding.format
        zp = jnp.clip(self.zero_point, fmt.qmin, fmt.qmax)
        return zp + jax.lax.stop_gradient(jnp.round(zp) - zp)

    def dequantize(self) -> jax.Array:
        scale = _ste_lower_bound(self.scale, self.min_scale)
        return lignax.dequantize(
            self.base.values,
            scale,
            self._offset(),
            encoding=self.base.encoding,
            out_dtype=self.base.compute_dtype,
        )

    def freeze(self) -> lignax.QArray:
        scale = jnp.maximum(
            self.scale, jnp.asarray(self.min_scale, dtype=self.scale.dtype)
        )
        zp = self._offset()
        return lignax.QArray.from_parts(
            self.base.values,
            scale,
            self.base.encoding,
            zero_point=None if zp is None else zp.astype(self.base.values.dtype),
            compute_dtype=self.base.compute_dtype,
        )


def prepare_fixed_codes[M](
    model: M, *, train_zero_points: bool = False, min_scale: float = _DEFAULT_MIN_SCALE
) -> M:
    """Expose FP32 scales of converted integer weights for fixed-code tuning.

    Use with ``quant_scales_trainable_spec()`` and ``call_resolved``. Scales are
    clamped below at ``min_scale`` via an inward-passing straight-through floor
    during dequantization and hard-clamped in ``freeze_codes``. Asymmetric zero
    points are frozen by default; opting in uses a clipped straight-through
    rounded zero point. Call ``freeze_codes`` before saving the deployment model.
    """
    require_no_compute_layers(model, "prepare_fixed_codes")
    if (
        isinstance(min_scale, bool)
        or not isinstance(min_scale, (int, float))
        or not math.isfinite(min_scale)
        or min_scale <= 0.0
    ):
        raise ValueError(
            f"min_scale must be a finite positive float, got {min_scale!r}."
        )
    min_scale_f = float(min_scale)
    require_unpacked_qarray(model)
    leaves, structure = jax.tree.flatten(
        model,
        is_leaf=lambda x: (
            is_qarray(x) or is_fake_quantized(x) or is_fixed_code_weight(x)
        ),
    )
    if not any(map(is_qarray, leaves)) or any(
        is_fake_quantized(x) or is_fixed_code_weight(x) for x in leaves
    ):
        raise ValueError(
            "Fixed-code tuning requires converted QArray weights. Call lignax.convert first."
        )

    def prepare(weight):
        lignax.validate_node_integrity(weight)
        if (
            not isinstance(weight.encoding.format, lignax.IntFormat)
            or weight.scale.dtype != jnp.float32
            or weight.global_scale is not None
        ):
            raise ValueError(
                "Fixed-code tuning requires single-level integer weights with FP32 scales."
            )
        zp = weight.zero_point
        return _FixedCodes(
            weight,
            weight.scale.copy(),
            zp.astype(jnp.float32) if train_zero_points and zp is not None else None,
            min_scale=min_scale_f,
        )

    return structure.unflatten(prepare(x) if is_qarray(x) else x for x in leaves)


def freeze_codes[M](model: M) -> M:
    """Return frozen QArrays with the tuned scales and original integer codes."""
    require_no_compute_layers(model, "freeze_codes")
    return jax.tree.map(
        lambda x: x.freeze() if is_fixed_code_weight(x) else x,
        model,
        is_leaf=is_fixed_code_weight,
    )


__all__ = [
    "freeze_codes",
    "prepare_fixed_codes",
]
