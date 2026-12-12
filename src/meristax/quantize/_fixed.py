"""End-to-end scale tuning with immutable integer codes."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax

from meristax.core._quantize import (
    is_fake_quantized,
    is_fixed_code_weight,
    is_qarray,
    require_unpacked_qarray,
)
from meristax.core.parameters import tagged


class _FixedCodes(eqx.Module):
    """Keep deployment storage frozen and differentiate only the dequantizer."""

    _is_fixed_code_weight: ClassVar[bool] = True
    base: lignax.QArray
    scale: jax.Array = tagged("quant.scale")
    zero_point: jax.Array | None = tagged("quant.zero_point")

    def _offset(self):
        if self.zero_point is None:
            return self.base.zero_point
        fmt = self.base.encoding.format
        zp = jnp.clip(self.zero_point, fmt.qmin, fmt.qmax)
        return zp + jax.lax.stop_gradient(jnp.round(zp) - zp)

    def dequantize(self) -> jax.Array:
        return lignax.dequantize(
            self.base.values,
            self.scale,
            self._offset(),
            encoding=self.base.encoding,
            out_dtype=self.base.compute_dtype,
        )

    def freeze(self) -> lignax.QArray:
        zp = self._offset()
        return lignax.QArray.from_parts(
            self.base.values,
            self.scale,
            self.base.encoding,
            zero_point=None if zp is None else zp.astype(self.base.values.dtype),
            compute_dtype=self.base.compute_dtype,
        )


def prepare_fixed_codes[M](model: M, *, train_zero_points: bool = False) -> M:
    """Expose FP32 scales of converted integer weights for fixed-code tuning.

    Use with ``quant_scales_trainable_spec()`` and ``call_resolved``. Asymmetric
    zero points are frozen by default. Opting in uses a clipped straight-through
    rounded zero point. Call ``freeze_codes`` before saving the deployment model.
    """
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
        weight._check_integrity()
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
        )

    return structure.unflatten(prepare(x) if is_qarray(x) else x for x in leaves)


def freeze_codes[M](model: M) -> M:
    """Return frozen QArrays with the tuned scales and original integer codes."""
    return jax.tree.map(
        lambda x: x.freeze() if is_fixed_code_weight(x) else x,
        model,
        is_leaf=is_fixed_code_weight,
    )
