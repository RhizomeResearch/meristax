"""Stable reductions shared by feature extraction and fine-tuning heads."""

import jax
import jax.numpy as jnp

from meristax.core.ops._norm import l2_norm


def l2_normalize(x: jax.Array, eps: float, axis: int = -1) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    norm = l2_norm(working, axis, keepdims=True)
    return (working / jnp.maximum(norm, eps)).astype(jnp.result_type(x, 0.0))


def weighted_mean(x: jax.Array, weights: jax.Array, axis: int, eps: float) -> jax.Array:
    dtype = jnp.result_type(x, jnp.float32)
    weights = weights.astype(dtype)
    total = jnp.sum(weights, axis=axis)
    summed = jnp.sum(x.astype(dtype) * weights, axis=axis)
    result = summed / jnp.maximum(total, eps)
    return result.astype(jnp.result_type(x, 0.0))


def _broadcast_valid_mask(
    x: jax.Array,
    valid: jax.Array,
    *,
    feature_axis: int | None = None,
) -> jax.Array:
    mask = valid.astype(jnp.bool_)
    if mask.ndim == x.ndim - 1:
        expand_axis = x.ndim - 1 if feature_axis is None else feature_axis
        return jnp.expand_dims(mask, axis=expand_axis)
    while mask.ndim < x.ndim:
        mask = jnp.expand_dims(mask, axis=-1)
    return mask


def masked_mean(
    x: jax.Array,
    valid: jax.Array,
    axis: int,
    *,
    feature_axis: int | None = None,
) -> jax.Array:
    """Float32 mean over ``valid`` (``True = valid``) entries, returning 0 if empty."""
    mask = _broadcast_valid_mask(x, valid, feature_axis=feature_axis)
    result = weighted_mean(x, mask, axis, 1.0)
    return jnp.where(jnp.any(mask, axis=axis), result, 0)


def masked_max(
    x: jax.Array,
    valid: jax.Array,
    axis: int,
    *,
    feature_axis: int | None = None,
) -> jax.Array:
    """Float32 max over ``valid`` (``True = valid``) entries, safe on empty masks."""
    mask = _broadcast_valid_mask(x, valid, feature_axis=feature_axis)
    acc_dtype = jnp.result_type(x, jnp.float32)
    has_valid = jnp.any(mask, axis=axis, keepdims=True)
    # Double-where keeps -inf out of empty-mask forward and backward passes.
    safe_mask = jnp.where(has_valid, mask, True)
    masked = jnp.where(
        safe_mask,
        x.astype(acc_dtype),
        jnp.asarray(-jnp.inf, dtype=acc_dtype),
    )
    reduced = jnp.where(
        jnp.squeeze(has_valid, axis=axis),
        jnp.max(masked, axis=axis),
        jnp.asarray(0.0, dtype=acc_dtype),
    )
    return reduced.astype(jnp.result_type(x, 0.0))


def generalized_mean(
    x: jax.Array, axis: int | tuple[int, ...], p: float, eps: float
) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    powered = jnp.maximum(working, eps) ** p
    return (jnp.mean(powered, axis=axis) ** (1.0 / p)).astype(jnp.result_type(x, 0.0))
