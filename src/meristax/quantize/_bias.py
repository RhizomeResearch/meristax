"""Bias alignment for layers that run on integer kernels."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
import numpy as np

from meristax.core._quantize import is_qarray, is_static_quantizer
from meristax.core.layers._quantize import ActQuantized

from ._placement import place_like, replicate
from ._plan import PROJECTION_TYPES

_INT32_CODES = 2.0**31


def _aligned_bias(node: ActQuantized) -> Any:
    """Return the bias of ``node.layer`` on its accumulator grid, or ``None`` to keep it."""
    layer = node.layer
    if not isinstance(layer, PROJECTION_TYPES):
        return None
    bias, weight = layer.bias, layer.weight
    if bias is None or bias.dtype != jnp.float32:
        return None
    if not is_qarray(weight) or not is_static_quantizer(node.quantizer):
        return None
    if not (
        isinstance(weight.encoding.format, lignax.IntFormat)
        and isinstance(node.quantizer.spec.encoding.format, lignax.IntFormat)
        and weight.scale.dtype == node.quantizer.scale.dtype == jnp.float32
        and node.quantizer.scale.size == 1
        and (weight.scale.size == 1 or weight.scale.shape == (*bias.shape, 1))
    ):
        return None
    # NumPy cannot read an array of which other processes hold a shard.
    bias_values, weight_scale, input_scale = (
        np.asarray(array, dtype=np.float32)
        for array in replicate((bias, weight.scale, node.quantizer.scale))
    )
    # Compute in float32 like the runtime, including ties-to-even rounding.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        step = input_scale.reshape(()) * weight_scale.reshape(
            bias.shape if weight_scale.size > 1 else ()
        )
        codes = np.rint(bias_values / step)
        if not np.all((codes >= -_INT32_CODES) & (codes < _INT32_CODES)):
            return None
        rounded = codes * step
    if not np.all(np.isfinite(rounded)) or np.any(step < np.finfo(np.float32).tiny):
        return None
    return place_like(jnp.asarray(rounded), bias)


def align_biases[M: eqx.Module](model: M) -> M:
    """Round the bias of every quantized layer to the grid of its integer accumulator.

    An integer kernel adds the bias to a sum of ``input code * weight code``
    products, so it first rounds the bias to a multiple of
    ``input scale * weight scale``. The floating-point model adds the bias as
    it is. The two then differ by up to half such a step before the next
    quantizer, which is enough to move a value across a rounding boundary. A
    bias that already is such a multiple is the same number in both.

    This applies to ``ActQuantized`` linear layers and convolutions with
    integer weights, static integer inputs and FP32 bias and scales. The
    input needs a single scale and the weight a single scale or one per
    output. Leave the bias alone if its int32 codes or FP32 accumulator
    steps cannot be represented.

    ``calibrate_activations(mode="static")`` calls this on its result. Call it
    yourself when the weights are converted after the activations are
    calibrated, or when biases change afterwards.
    """

    def align(node: Any) -> Any:
        if not isinstance(node, ActQuantized):
            return node
        bias = _aligned_bias(node)
        if bias is None:
            return node
        return eqx.tree_at(lambda wrapped: wrapped.layer.bias, node, bias)

    return jtu.tree_map(
        align, model, is_leaf=lambda node: isinstance(node, ActQuantized)
    )
