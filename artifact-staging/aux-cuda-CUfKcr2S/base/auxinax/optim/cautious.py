"""Cautious masking of positive preconditioned gradient directions."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

from auxinax.utils import (
    AxisName,
    MaskOrFn,
    _is_aux_leaf,
    _is_mask_callable,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    dist_reduce,
)


def _cautious_mask(gradient, direction, axes=None):
    """Masked direction and local counts for each independently scaled tensor."""
    keep = jnp.signbit(gradient) == jnp.signbit(direction)
    accepted = jnp.sum(keep, axis=axes, keepdims=axes is not None, dtype=jnp.float32)
    size = keep.size if axes is None else math.prod(keep.shape[i] for i in axes)
    return jnp.where(keep, direction, 0), accepted, jnp.full_like(accepted, size)


def _cautious_direction(gradient, direction, partition_axis_names=None):
    if _is_aux_leaf(direction):
        return direction
    masked, accepted, size = _cautious_mask(gradient, direction)
    accepted, size = dist_reduce(
        jnp.stack((accepted, size)), partition_axis_names, "sum"
    )
    return (masked * (size / jnp.maximum(accepted, 1))).astype(direction.dtype)


def _apply_cautious_mask_subtree(m, g_sub, d_sub, partition_axis_names):
    if _is_aux_leaf(m) or (isinstance(m, (bool, np.bool_)) and not bool(m)):
        return d_sub
    if isinstance(m, (bool, np.bool_)):
        return jax.tree.map(
            lambda g, d: _cautious_direction(g, d, partition_axis_names),
            g_sub,
            d_sub,
            is_leaf=_is_aux_leaf,
        )
    if isinstance(m, jax.Array) and m.ndim == 0 and m.dtype == jnp.bool_:
        return jax.tree.map(
            lambda g, d: (
                d
                if _is_aux_leaf(d)
                else jnp.where(m, _cautious_direction(g, d, partition_axis_names), d)
            ),
            g_sub,
            d_sub,
            is_leaf=_is_aux_leaf,
        )
    raise ValueError(
        "cautious_preconditioner mask leaves must be bool, None, optax.MaskedNode, "
        f"or 0-D boolean jax.Array; got {type(m).__name__}."
    )


def cautious_preconditioner(
    inner: optax.GradientTransformation,
    *,
    partition_axis_names: AxisName | None = None,
    mask: MaskOrFn = None,
) -> optax.GradientTransformationExtraArgs:
    """Mask a positive direction by gradient sign, dividing each tensor by its retained fraction.

    Wrap a direction transform such as ``scale_by_adam()``. Chain decay and the
    negative learning-rate scale afterwards. The inner transform owns all state.
    Global sharded arrays work directly under JIT. For local shards in a named
    map, supply only the mesh axes that partition the tensor. Pass ``mask`` (a
    boolean PyTree prefix or ``params -> tree`` callable) to leave selected
    leaves or subtrees unmasked.
    """
    base = optax.with_extra_args_support(inner)

    def init(params):
        _require_trainable_tree(params, caller="cautious_preconditioner")
        _reject_complex_tree(params, "Cautious preconditioning")
        return base.init(params)

    def update(updates, state, params=None, **extra_args):
        _reject_complex_tree(updates, "Cautious preconditioning")
        direction, state = base.update(updates, state, params, **extra_args)
        _reject_complex_tree(direction, "Cautious preconditioning")
        if mask is None:
            masked = jax.tree.map(
                lambda g, d: _cautious_direction(g, d, partition_axis_names),
                updates,
                direction,
                is_leaf=_is_aux_leaf,
            )
            return masked, state
        if _is_mask_callable(mask):
            if params is None:
                raise ValueError(
                    "cautious_preconditioner with a callable mask requires `params`."
                )
            resolved_mask = _resolve_mask(mask, params)
        else:
            resolved_mask = mask
        masked = jax.tree.map(
            lambda m, g_sub, d_sub: _apply_cautious_mask_subtree(
                m, g_sub, d_sub, partition_axis_names
            ),
            resolved_mask,
            updates,
            direction,
            is_leaf=_is_aux_leaf,
        )
        return masked, state

    return optax.GradientTransformationExtraArgs(init, update)
