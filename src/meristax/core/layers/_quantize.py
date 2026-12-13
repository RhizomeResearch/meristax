"""Lignax-free activation quantization containers and invocation helpers."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import equinox as eqx
import jax

from ..parameters import tagged
from ._apply import (
    _apply_linear,
    _apply_module_last_dim,
    _call_vector_module,
    _needs_key,
    _unwrap_layer,
)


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


class ActQuantized(eqx.Module):
    """Wrap a projection module to quantize its input activation tensor."""

    _is_act_quant_wrapper: ClassVar[bool] = True
    layer: Any
    quantizer: Any = tagged("quant.activation", "quant.activation.input")

    def __init__(self, layer: Any, quantizer: Any) -> None:
        if quantizer is None:
            raise ValueError("ActQuantized requires a non-None quantizer.")
        if getattr(layer, "_is_act_quant_wrapper", False):
            raise ValueError(
                "ActQuantized cannot wrap another ActQuantized module; "
                "strip existing activation wrappers first."
            )
        _reject_stochastic_quantizer(quantizer, site="input")
        self.layer = layer
        self.quantizer = quantizer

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
        site: int = 0,
        flatten_leading: bool = False,
    ) -> jax.Array:
        x_q = _apply_act_quant(self.quantizer, x)
        if flatten_leading:
            return _apply_module_last_dim(
                self.layer, x_q, key=key, inference=inference, site=site
            )
        return _apply_linear(self.layer, x_q, key=key, inference=inference, site=site)

    def __call__(
        self,
        x: jax.Array,
        *args: Any,
        key: Any = None,
        inference: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        x_q = _apply_act_quant(self.quantizer, x)
        if args or kwargs:
            if _needs_key(self.layer):
                return self.layer(x_q, *args, key=key, inference=inference, **kwargs)
            return self.layer(x_q, *args, **kwargs)
        return _call_vector_module(self.layer, x_q, key=key, inference=inference)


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
    "_apply_act_quant",
]
