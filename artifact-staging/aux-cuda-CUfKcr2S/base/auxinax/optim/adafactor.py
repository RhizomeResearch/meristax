"""Adafactor with FP32 statistics placed on the parameter mesh."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

from auxinax.utils import (
    _add_decayed_weights,
    _require_trainable_tree,
    _safe_increment,
    _scaled_array_l2_norm,
    _sqrt_norm,
    _squared_magnitude_f32,
    _unzip_leaf_tuple_tree,
)

from ._tensor_factors import factor_sharding, validate_dimension


def _relative_step_size(count, peak_lr=0.01):
    """The paper's flat/inverse-square-root schedule, with group LR scaling."""
    t = jnp.asarray(count, dtype=jnp.float32) + 1
    return peak_lr * jnp.minimum(1.0, 100.0 * jax.lax.rsqrt(t))


@jax.jit(static_argnames=("bounded",))
def _rms(x, *, bounded=False):
    if bounded or x.dtype == jnp.float16:
        return _sqrt_norm(jnp.sum(_squared_magnitude_f32(x)) / max(x.size, 1))
    norm, scale = _scaled_array_l2_norm(x.astype(jnp.float32))
    return (norm / math.sqrt(max(x.size, 1))) / scale


@jax.jit(static_argnames=("axes",))
def _precondition(g, row, col, dense, weight, decay, eps, axes):
    g = g.astype(jnp.float32)
    # Step one has weight one. Carry the whole epsilon floor thereafter:
    # decay * eps and weight * eps could both flush to zero independently.
    if axes is None:
        dense = decay * (dense - eps) + _squared_magnitude_f32(g, weight=weight) + eps
        return g * jax.lax.rsqrt(dense), row, col, dense

    # Scale before squaring and summing. The larger divisor keeps
    # both partial sums bounded by their final weighted means.
    i, j = axes
    n, m = g.shape[i], g.shape[j]
    squares = _squared_magnitude_f32(g, weight=weight / n)
    row_signal = decay * (row - eps) + jnp.sum(squares, axis=i)
    col = decay * (col - eps) + jnp.sum(squares, axis=j) * (n / m) + eps
    mean = jnp.sum(row_signal / m, axis=j - int(j > i), keepdims=True) + eps
    row = row_signal + eps
    # A zero-gradient row beside a large row can flush row / mean
    # to zero. Take the roots separately to keep its scale finite.
    row_factor = jnp.sqrt(mean) * jax.lax.rsqrt(row)
    u = g * jnp.expand_dims(row_factor, i)
    return u * jnp.expand_dims(jax.lax.rsqrt(col), j), row, col, dense


def adafactor(
    learning_rate: optax.ScalarOrSchedule | None = None,
    *,
    factored: bool = True,
    min_dim_size_to_factor: int = 128,
    decay_rate: float = 0.8,
    clipping_threshold: float | None = 1.0,
    multiply_by_parameter_scale: bool = True,
    parameter_scale_floor: float = 1e-3,
    momentum: float | None = None,
    weight_decay: float = 0.0,
    eps: float = 1e-30,
) -> optax.GradientTransformation:
    """Adafactor with Optax's factor layout and FP32 statistics for BF16 and FP16.

    By default the relative step size is min(0.01, 1/sqrt(t)) for t starting
    at one. A scalar or schedule overrides it. The weight decay coefficient is the fraction
    of the parameter subtracted each step, independent of the learning rate.
    Set factored=False for dense statistics.
    """
    validate_dimension("min_dim_size_to_factor", min_dim_size_to_factor)
    if (
        not math.isfinite(decay_rate)
        or decay_rate <= 0
        or not jnp.finfo(jnp.float32).tiny <= eps <= jnp.finfo(jnp.float32).max
    ):
        raise ValueError("decay_rate and eps must be finite and positive in FP32.")
    if clipping_threshold is not None and not (0 < clipping_threshold < math.inf):
        raise ValueError("clipping_threshold must be positive or None.")
    if momentum is not None and not 0 <= momentum < 1:
        raise ValueError("momentum must be in [0, 1).")
    if not 0 < parameter_scale_floor < math.inf:
        raise ValueError("parameter_scale_floor must be finite and positive.")

    def factor_axes(shape):
        if not factored or len(shape) < 2:
            return None
        smaller, larger = np.argsort(shape)[-2:]
        if shape[smaller] < min_dim_size_to_factor:
            return None
        return int(larger), int(smaller)

    def init(params):
        _require_trainable_tree(params, caller="adafactor")
        leaves, tree = jax.tree.flatten(params)
        rows, cols, dense = [], [], []
        for p in leaves:
            if jnp.issubdtype(p.dtype, jnp.complexfloating):
                raise ValueError("Adafactor requires real parameters.")
            axes = factor_axes(p.shape)
            empty = jnp.zeros((1,), jnp.float32, device=factor_sharding(p))
            if axes is not None:
                for dest, removed in zip((rows, cols), axes, strict=True):
                    keep = tuple(i for i in range(p.ndim) if i != removed)
                    dest.append(
                        jnp.zeros(
                            tuple(p.shape[i] for i in keep),
                            jnp.float32,
                            device=factor_sharding(p, *keep),
                        )
                    )
                dense.append(empty)
            else:
                rows.append(empty)
                cols.append(jnp.zeros_like(empty))
                dense.append(jnp.zeros_like(p, dtype=jnp.float32))
        return optax.FactoredState(
            jnp.zeros((), jnp.int32),
            tree.unflatten(rows),
            tree.unflatten(cols),
            tree.unflatten(dense),
        )

    def update(updates, state, params=None):
        count = _safe_increment(state.count)
        weight = count.astype(jnp.float32) ** -decay_rate
        decay = 1.0 - weight
        floor = jnp.asarray(eps, jnp.float32)

        def precondition(g, row, col, dense):
            return _precondition(
                g, row, col, dense, weight, decay, floor, factor_axes(g.shape)
            )

        output = jax.tree.map(precondition, updates, state.v_row, state.v_col, state.v)
        directions, rows, cols, dense = _unzip_leaf_tuple_tree(output, 4, like=updates)
        return directions, optax.FactoredState(count, rows, cols, dense)

    transforms = [optax.GradientTransformation(init, update)]
    if clipping_threshold is not None:

        def clip(u, _):
            # Dense directions satisfy u² <= step**decay_rate. With an
            # int32 step and exponent <= 2 even a 2**63-term sum fits.
            bounded = decay_rate <= 2 and factor_axes(u.shape) is None
            return u / jnp.maximum(1.0, _rms(u, bounded=bounded) / clipping_threshold)

        transforms.append(optax.stateless_with_tree_map(clip))
    rate = _relative_step_size if learning_rate is None else learning_rate
    transforms.append(optax.scale_by_learning_rate(rate, flip_sign=False))
    if multiply_by_parameter_scale:

        def scale_update(u, params):
            if params is None:
                raise ValueError("Parameter-scaled Adafactor requires params.")
            return u * jnp.maximum(_rms(params), parameter_scale_floor)

        transforms.append(optax.stateless_with_tree_map(scale_update))
    if momentum is not None:
        transforms.append(
            optax.ema(momentum, debias=False, accumulator_dtype=jnp.float32)
        )
    if weight_decay:
        transforms.append(_add_decayed_weights(weight_decay))
    transforms.append(optax.scale(-1.0))
    return optax.chain(*transforms)
