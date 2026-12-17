"""Lignax-free activation quantization containers and invocation helpers."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import equinox as eqx
import jax

from .._quantize import has_compute_layers
from ..parameters import tagged
from ._apply import (
    _apply_linear,
    _apply_module_last_dim,
    _call_vector_module,
    _needs_key,
    _unwrap_layer,
)

# Result of ``_quant_scale_bridges()``, which a module defines to tell
# ``meristax.quantize`` that a scale per channel can move between two of its own
# projections without changing its output. Each entry names the upstream projection,
# the downstream ones, and the slice of upstream rows it covers, or None for all rows.
# A subclass that overrides a method of the module must define it again.
type QuantScaleBridges = tuple[tuple[str, tuple[str, ...], tuple[int, int] | None], ...]


def _reject_stochastic_quantizer(quantizer: Any, *, site: str) -> None:
    spec = getattr(quantizer, "spec", None)
    if getattr(spec, "rounding", None) == "stochastic":
        raise ValueError(
            f"Stochastic activation rounding is not supported at {site!r}; "
            "use deterministic rounding ('nearest' or 'floor')."
        )


def _apply_act_quant(
    quantizer: Any,
    x: jax.Array,
    *,
    n_group: int | None = None,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Apply an activation quantizer or calibration probe without importing lignax."""
    if quantizer is None:
        return x
    if getattr(quantizer, "_is_calibration_probe", False):
        return quantizer(x, valid_mask=valid_mask)
    if (
        n_group is not None
        and type(quantizer).__module__.startswith("lignax.")
        and type(quantizer).__name__ == "LearnedQuantizer"
    ):
        return quantizer(x, n_group=n_group)
    return quantizer(x)


def _quantize_attention_operands(
    act_quant: AttentionActQuant | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantize the operands of the query-key and probability-value products."""
    if act_quant is None:
        return q, k, v
    return (
        _apply_act_quant(act_quant.q, q),
        _apply_act_quant(act_quant.k, k),
        _apply_act_quant(act_quant.v, v),
    )


def _quantize_attention_probs(
    act_quant: AttentionActQuant | None,
    probs: jax.Array,
    *,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Quantize attention probabilities, before any dropout."""
    if act_quant is None:
        return probs
    return _apply_act_quant(act_quant.probs, probs, valid_mask=valid_mask)


class ActQuantized(eqx.Module):
    """Wrap a projection module to quantize its input tensor, its result, or both."""

    _is_act_quant_wrapper: ClassVar[bool] = True
    layer: Any
    quantizer: Any = tagged("quant.activation", "quant.activation.input")
    output_quantizer: Any = tagged(
        "quant.activation", "quant.activation.output", default=None
    )

    def __init__(
        self, layer: Any, quantizer: Any, output_quantizer: Any = None
    ) -> None:
        if quantizer is None and output_quantizer is None:
            raise ValueError(
                "ActQuantized requires a non-None quantizer or output_quantizer."
            )
        if getattr(layer, "_is_act_quant_wrapper", False):
            raise ValueError(
                "ActQuantized cannot wrap another ActQuantized module; "
                "strip existing activation wrappers first."
            )
        if has_compute_layers(layer):
            raise ValueError(
                "ActQuantized cannot wrap a module containing active compute layers; "
                "call meristax.quantize.strip_compute(model) first."
            )
        for site, slot in (("input", quantizer), ("output", output_quantizer)):
            if slot is not None:
                _reject_stochastic_quantizer(slot, site=site)
        self.layer = layer
        self.quantizer = quantizer
        self.output_quantizer = output_quantizer

    @property
    def _needs_key(self) -> bool:
        return _needs_key(self.layer)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = _unwrap_layer(object.__getattribute__(self, "layer"))
        if dataclasses.is_dataclass(inner):
            for field in dataclasses.fields(inner):
                if field.name == name and field.metadata.get("static", False):
                    return getattr(inner, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
        site: int | None = 0,
        flatten_leading: bool = False,
    ) -> jax.Array:
        x_q = _apply_act_quant(self.quantizer, x)
        apply = _apply_module_last_dim if flatten_leading else _apply_linear
        y = apply(self.layer, x_q, key=key, inference=inference, site=site)
        return _apply_act_quant(self.output_quantizer, y)

    def __call__(
        self,
        x: jax.Array,
        *args: Any,
        key: Any = None,
        inference: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        x_q = _apply_act_quant(self.quantizer, x)
        if not (args or kwargs):
            y = _call_vector_module(self.layer, x_q, key=key, inference=inference)
        elif _needs_key(self.layer):
            y = self.layer(x_q, *args, key=key, inference=inference, **kwargs)
        else:
            y = self.layer(x_q, *args, **kwargs)
        return _apply_act_quant(self.output_quantizer, y)


class AttentionActQuant(eqx.Module):
    """Per-site activation quantizers for attention Q, K, V, and post-softmax probs."""

    _is_attention_act_quant: ClassVar[bool] = True
    q: Any = tagged("quant.activation", "quant.activation.q", default=None)
    k: Any = tagged("quant.activation", "quant.activation.k", default=None)
    v: Any = tagged("quant.activation", "quant.activation.v", default=None)
    probs: Any = tagged("quant.activation", "quant.activation.probs", default=None)

    def __init__(
        self,
        q: Any = None,
        k: Any = None,
        v: Any = None,
        probs: Any = None,
    ) -> None:
        if q is None and k is None and v is None and probs is None:
            raise ValueError(
                "AttentionActQuant requires at least one non-None quantizer "
                "(q, k, v, or probs)."
            )
        for site, quantizer in (("q", q), ("k", k), ("v", v), ("probs", probs)):
            if quantizer is not None:
                _reject_stochastic_quantizer(quantizer, site=site)
        self.q = q
        self.k = k
        self.v = v
        self.probs = probs


__all__ = [
    "ActQuantized",
    "AttentionActQuant",
    "QuantScaleBridges",
    "_apply_act_quant",
    "_quantize_attention_operands",
    "_quantize_attention_probs",
]
