"""AdamW with blockwise 8-bit optimizer-state moments backed by ``Blockwise8Codec``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
import optax

from auxinax.optim.adam import adamw, scale_by_adam
from auxinax.optim.codecs import (
    DYNAMIC_SIGNED_CODEBOOK_ID,
    DYNAMIC_UNSIGNED_CODEBOOK_ID,
    SYMMETRIC_INT8_CODEBOOK_ID,
    Blockwise8Codec,
    _dynamic_codebook_values,  # noqa: F401
    tree_state_nbytes,
)
from auxinax.utils import AxisName, _reject_complex_tree


def _reject_complex_adam8(
    inner: optax.GradientTransformation | optax.GradientTransformationExtraArgs,
) -> optax.GradientTransformationExtraArgs:
    """Reject complex parameters and updates with an ``AdamW8`` path diagnostic."""

    def init_fn(params: optax.Params) -> Any:
        _reject_complex_tree(params, "AdamW8")
        return inner.init(params)

    def update_fn(
        updates: optax.Updates,
        state: Any,
        params: optax.Params | None = None,
        **extra_args: Any,
    ) -> tuple[optax.Updates, Any]:
        _reject_complex_tree(updates, "AdamW8")
        if params is not None:
            _reject_complex_tree(params, "AdamW8")
        if isinstance(inner, optax.GradientTransformationExtraArgs):
            return inner.update(updates, state, params, **extra_args)
        return inner.update(updates, state, params)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def scale_by_adam8(
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    *,
    block_size: int = 2048,
    min_size: int = 4096,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    fallback_dtype: jax.typing.DTypeLike = jnp.float32,
    stochastic_rounding: bool = False,
    quantize: bool = True,
    quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic",
    nesterov: bool = False,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """Rescale gradients by Adam while storing eligible moments as 8-bit blocks."""
    codec = Blockwise8Codec(
        block_size=block_size,
        min_size=min_size,
        scale_dtype=scale_dtype,
        fallback_dtype=fallback_dtype,
        stochastic_rounding=stochastic_rounding,
        quantizer=quantizer,
    )
    return _reject_complex_adam8(
        scale_by_adam(
            b1=b1,
            b2=b2,
            eps=eps,
            eps_root=eps_root,
            mu_dtype=codec if quantize else fallback_dtype,
            nesterov=nesterov,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            axis_name=axis_name,
            key=key,
        )
    )


def adamw8(
    learning_rate: optax.ScalarOrSchedule,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = 1e-8,
    eps_root: jax.typing.ArrayLike = 0.0,
    weight_decay: optax.ScalarOrSchedule = 1e-4,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    *,
    block_size: int = 2048,
    min_size: int = 4096,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    fallback_dtype: jax.typing.DTypeLike = jnp.float32,
    stochastic_rounding: bool = False,
    quantize: bool = True,
    quantizer: Literal["dynamic", "symmetric_int8"] = "dynamic",
    nesterov: bool = False,
    caution: bool = False,
    partition_axis_names: AxisName | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    """AdamW whose eligible moment leaves use blockwise 8-bit codebook state."""
    codec = Blockwise8Codec(
        block_size=block_size,
        min_size=min_size,
        scale_dtype=scale_dtype,
        fallback_dtype=fallback_dtype,
        stochastic_rounding=stochastic_rounding,
        quantizer=quantizer,
    )
    return _reject_complex_adam8(
        adamw(
            learning_rate=learning_rate,
            b1=b1,
            b2=b2,
            eps=eps,
            eps_root=eps_root,
            mu_dtype=codec if quantize else fallback_dtype,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            nesterov=nesterov,
            caution=caution,
            partition_axis_names=partition_axis_names,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            axis_name=axis_name,
            key=key,
        )
    )


__all__ = (
    "DYNAMIC_SIGNED_CODEBOOK_ID",
    "DYNAMIC_UNSIGNED_CODEBOOK_ID",
    "SYMMETRIC_INT8_CODEBOOK_ID",
    "adamw8",
    "scale_by_adam8",
    "tree_state_nbytes",
)
