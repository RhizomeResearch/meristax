"""Bias alignment for layers that run on integer kernels."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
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
    if not is_qarray(weight) or weight.global_scale is not None:
        return None
    if not is_static_quantizer(node.quantizer):
        return None
    # NumPy cannot read an array of which other processes hold a shard.
    bias_values, weight_scale, input_scale = (
        np.asarray(array, dtype=np.float32)
        for array in replicate((bias, weight.scale, node.quantizer.scale))
    )
    per_output = weight_scale.size == weight_scale.shape[0] == bias.shape[0]
    if input_scale.size != 1 or not (weight_scale.size == 1 or per_output):
        return None
    # float32 throughout, the precision in which the runtime derives the same grid.
    step = input_scale.reshape(()) * weight_scale.reshape(
        (-1,) + (1,) * (bias.ndim - 1)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        codes = np.rint(bias_values / step)
    # A zero scale gives no grid, and the runtime stores these codes as int32.
    if not np.all(np.abs(codes) < _INT32_CODES):
        return None
    return place_like(jnp.asarray(codes * step, dtype=bias.dtype), bias)


def align_biases[M: eqx.Module](model: M) -> M:
    """Round the bias of every quantized layer to the grid of its integer accumulator.

    An integer kernel adds the bias to a sum of ``input code * weight code``
    products, so it first rounds the bias to a multiple of
    ``input scale * weight scale``. The floating-point model adds the bias as
    it is. The two then differ by up to half such a step before the next
    quantizer, which is enough to move a value across a rounding boundary. A
    bias that already is such a multiple is the same number in both.

    The bias moves by at most half an accumulator step, far below the step of
    the activation quantizers around the layer. A layer is aligned when it is an
    ``ActQuantized`` ``Linear``, ``Conv`` or ``ConvTranspose`` with a static
    per-tensor input quantizer, a converted ``QArray`` weight with one scale per
    tensor or per output channel, and a ``float32`` bias. Every other layer is
    returned as it is.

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
