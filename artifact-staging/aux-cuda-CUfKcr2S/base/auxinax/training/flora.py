"""One-sided Flora sketches for accumulating microbatch gradient numerators."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._tensor_factors import factor_sharding, normal_sketches, place_factor
from auxinax.utils import _safe_increment

from .transforms import at_window_boundary


class FloraBuffer(NamedTuple):
    data: Any
    key: jax.Array


def _eligible(x, config):
    return (
        x.ndim == 2
        and not jnp.issubdtype(x.dtype, jnp.complexfloating)
        and min(x.shape) >= config.flora_min_dim
        and config.flora_rank < min(x.shape)
        and max(x.shape) <= 16 * min(x.shape)
    )


def _none_leaf(x: Any) -> bool:
    return x is None


def init_buffer(params, config, *, exclude_mask: Any | None = None):
    def zeros(p, excluded):
        if p is None:
            return None
        if excluded or not _eligible(p, config):
            return jnp.zeros_like(p, dtype=jnp.result_type(p, jnp.float32))
        m, n = p.shape
        shape, axes = (
            ((m, config.flora_rank), (0, None))
            if m >= n
            else ((config.flora_rank, n), (None, 1))
        )
        return jnp.zeros(shape, jnp.float32, device=factor_sharding(p, *axes))

    if exclude_mask is None:
        data = jax.tree.map(lambda p: zeros(p, False), params, is_leaf=_none_leaf)
    else:
        data = jax.tree.map(
            lambda p, m: zeros(p, bool(m) if m is not None else False),
            params,
            exclude_mask,
            is_leaf=_none_leaf,
        )
    # The implementation is part of a typed key's JIT signature. Legacy RBG
    # and unsafe RBG keys otherwise share the same uint32[4] representation.
    return FloraBuffer(data, jax.random.key(config.flora_seed))


def _map_project(buffer, templates, *, restore, exclude_mask=None):
    leaves, tree = jax.tree.flatten(templates, is_leaf=_none_leaf)
    slots = tree.flatten_up_to(buffer.data)
    mask = tree.flatten_up_to(exclude_mask) if exclude_mask is not None else None
    # Rank is strictly smaller than both dimensions. The buffer layout thus
    # records eligibility, even when gradient and parameter dtypes differ.
    shapes = {}
    for i, (p, slot) in enumerate(zip(leaves, slots, strict=True)):
        if p is None or slot is None or p.shape == slot.shape:
            continue
        if mask is not None and mask[i]:
            raise ValueError(
                "Flora requires dense buffers for excluded leaves. Pass bundle= "
                "to init_accumulation_state to use this optimizer's exclusions."
            )
        m, n = p.shape
        shapes[i] = (n, slot.shape[1]) if m >= n else (slot.shape[0], m)
    result = slots if restore else leaves
    draws = normal_sketches(buffer.key, list(shapes.values()))
    for i, projection in zip(shapes, draws, strict=True):
        p = leaves[i]
        tall = p.shape[0] >= p.shape[1]
        # The projection carries the short axis back into the dense update.
        axes = (1, None) if tall else (None, 0)
        projection = place_factor(projection, p, *axes) * min(shapes[i]) ** -0.5
        if restore:
            projection = projection.T
        x = result[i].astype(jnp.float32)
        left, right = (x, projection) if tall else (projection, x)
        layout = jax.typeof(p if restore else slots[i]).sharding
        result[i] = jnp.matmul(
            left,
            right,
            precision="highest",
            out_sharding=layout.spec if layout.mesh.explicit_axes else None,
        )
    return tree.unflatten(result)


def accumulate(buffer, grads, *, exclude_mask: Any | None = None):
    projected = _map_project(buffer, grads, restore=False, exclude_mask=exclude_mask)
    return FloraBuffer(
        jax.tree.map(
            lambda acc, g: (
                None if acc is None or g is None else jnp.add(acc, g.astype(acc.dtype))
            ),
            buffer.data,
            projected,
            is_leaf=_none_leaf,
        ),
        buffer.key,
    )


def reconstruct(buffer, templates):
    return _map_project(buffer, templates, restore=True)


def next_window(buffer):
    return FloraBuffer(
        jax.tree.map(
            lambda x: None if x is None else jnp.zeros_like(x),
            buffer.data,
            is_leaf=_none_leaf,
        ),
        jax.random.split(buffer.key)[0],
    )


class _FloraSteps(NamedTuple):
    mini_step: jax.Array
    gradient_step: jax.Array
    inner_opt_state: Any
    acc_grads: FloraBuffer


def flora_multisteps(
    inner, config, *, has_collectives=False, exclude_mask: Any | None = None
):
    inner = optax.with_extra_args_support(inner)

    def init(params):
        return _FloraSteps(
            jnp.zeros((), jnp.int32),
            jnp.zeros((), jnp.int32),
            inner.init(params),
            init_buffer(params, config, exclude_mask=exclude_mask),
        )

    def update(updates, state, params=None, **extra_args):
        grads = updates
        buffer = accumulate(state.acc_grads, grads)
        boundary = state.mini_step + 1 == config.steps

        def apply(operand):
            _, inner_state, accumulated = operand
            dense = reconstruct(accumulated, grads)
            if config.normalization != "none":
                dense = jax.tree.map(
                    lambda x: None if x is None else x / config.steps,
                    dense,
                    is_leaf=_none_leaf,
                )
            delta, inner_state = inner.update(dense, inner_state, params, **extra_args)
            return delta, inner_state, next_window(accumulated)

        # Reconstructed gradients have the full shape and the buffer's dtype.
        # Trace the inner optimizer without materializing dense arrays.
        avals = jax.tree.map(
            lambda g, slot: jax.ShapeDtypeStruct(
                g.shape, slot.dtype, sharding=jax.typeof(g).sharding
            ),
            grads,
            buffer.data,
        )
        shapes = jax.eval_shape(
            lambda g: inner.update(g, state.inner_opt_state, params, **extra_args),
            avals,
        )[0]
        zeros = jax.tree.map(
            lambda p, s: (
                None if p is None or s is None else jnp.zeros_like(p, dtype=s.dtype)
            ),
            grads,
            shapes,
            is_leaf=_none_leaf,
        )
        updates, inner_state, buffer = at_window_boundary(
            boundary,
            apply,
            (zeros, state.inner_opt_state, buffer),
            has_collectives=has_collectives,
        )
        return updates, _FloraSteps(
            jnp.where(boundary, 0, state.mini_step + 1),
            jnp.where(
                boundary, _safe_increment(state.gradient_step), state.gradient_step
            ),
            inner_state,
            buffer,
        )

    return optax.GradientTransformationExtraArgs(init, update)
