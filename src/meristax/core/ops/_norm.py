"""Euclidean norms with a finite derivative for zero vectors."""

from functools import partial

import jax
import jax.numpy as jnp


def sqrt_nonnegative(x: jax.Array) -> jax.Array:
    """Square root on nonnegative values, taking zero as the derivative at zero."""
    zero = x == 0
    return jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, x)))


def l2_norm(x: jax.Array, axis: int, *, keepdims: bool = False) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    if x.shape[axis] == 0:
        return jnp.sum(jnp.abs(working), axis=axis, keepdims=keepdims)
    norm = _norm(working, axis)
    return norm if keepdims else jnp.squeeze(norm, axis)


def _scaled_norm(x, axis):
    # Exact powers of two keep nonzero peaks in a safe exponent range
    # without changing rounding on ordinary inputs.
    magnitude = jnp.abs(x)
    peak = jnp.max(jax.lax.stop_gradient(magnitude), axis=axis, keepdims=True)
    threshold, down, up = (
        (40, -96, 80) if peak.dtype == jnp.float32 else (320, -768, 640)
    )
    scale = jnp.where(
        peak > 2.0**threshold,
        2.0**down,
        jnp.where(peak < 2.0**-threshold, 2.0**up, 1.0),
    ).astype(peak.dtype)
    squared = jnp.sum(jnp.square(magnitude * scale), axis=axis, keepdims=True)
    return sqrt_nonnegative(squared), scale


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _norm(x, axis):
    length, scale = _scaled_norm(x, axis)
    return length / scale


@_norm.defjvp
def _norm_jvp(axis, primals, tangents):
    (x,), (dx,) = primals, tangents
    length, scale = _scaled_norm(x, axis)
    # Differentiate via the unit vector. Differentiating the final division
    # directly can overflow the cotangent of a tiny scaled sum of squares.
    direction = (x * scale) / jnp.where(length == 0, 1, length)
    tangent = jnp.sum(jnp.real(jnp.conj(direction) * dx), axis=axis, keepdims=True)
    return length / scale, tangent
