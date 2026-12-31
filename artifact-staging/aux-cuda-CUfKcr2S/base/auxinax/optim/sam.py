"""Sharpness-aware perturbation primitives."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from auxinax.utils import (
    AxisName,
    _is_aux_leaf,
    _scaled_l2_norm,
    resolve_partition_norm_axis_name,
)


def global_l2_norm(
    tree: Any,
    *,
    axis_name: AxisName | None = None,
    partition_axis_names: AxisName | None = None,
    replicated_axis_names: AxisName | None = None,
) -> jax.Array:
    """Return the global L2 norm over local leaves and parameter-shard axes."""

    norm_axis_name = resolve_partition_norm_axis_name(
        axis_name=axis_name,
        partition_axis_names=partition_axis_names,
        replicated_axis_names=replicated_axis_names,
    )
    norm, scale = _scaled_l2_norm(tree, norm_axis_name)
    return norm / scale


def sam_perturbation(
    grads: Any,
    *,
    params: Any | None = None,
    rho: float = 0.05,
    adaptive: bool = False,
    eta: float = 0.0,
    eps: float = 1e-12,
    mask: Any | None = None,
    adaptive_mask: Any | None = None,
    axis_name: AxisName | None = None,
    partition_axis_names: AxisName | None = None,
    replicated_axis_names: AxisName | None = None,
) -> tuple[Any, jax.Array]:
    """Construct the SAM/ASAM ascent perturbation for a trainable PyTree.

    ASAM uses the common diagonal normalization derived from the constraint
    ``||T_w^{-1} epsilon|| <= rho``: with ``T_w = abs(w) + eta``, the returned
    perturbation is proportional to ``T_w ** 2 * grad`` and normalized by
    ``||T_w * grad||``. An included leaf with a false adaptive_mask uses T=1.
    """

    if not 0.0 < rho < math.inf:
        raise ValueError("rho must be positive.")
    if not 0.0 <= eta < math.inf:
        raise ValueError("eta must be non-negative.")
    if not 0.0 < eps < math.inf:
        raise ValueError("eps must be positive.")
    if adaptive and params is None:
        raise ValueError("adaptive SAM requires params.")

    if adaptive_mask is not None and not adaptive:
        raise ValueError("adaptive_mask requires adaptive SAM.")
    included = jax.tree.map(lambda _: True, grads) if mask is None else mask
    if adaptive:
        selected = included if adaptive_mask is None else adaptive_mask
        factors = jax.tree.map(
            lambda g, p, use: (
                g
                if _is_aux_leaf(g)
                else jnp.where(use, jnp.abs(p).astype(jnp.float32) + eta, 1.0)
            ),
            grads,
            params,
            selected,
            is_leaf=_is_aux_leaf,
        )
    else:
        factors = jax.tree.map(lambda _: 1.0, grads)
    direction = jax.tree.map(
        lambda g, factor, use: (
            g
            if _is_aux_leaf(g)
            else jnp.where(use, g.astype(jnp.result_type(g, jnp.float32)) * factor, 0)
        ),
        grads,
        factors,
        included,
        is_leaf=_is_aux_leaf,
    )
    axes = resolve_partition_norm_axis_name(
        axis_name=axis_name,
        partition_axis_names=partition_axis_names,
        replicated_axis_names=replicated_axis_names,
    )
    norm, prescale = _scaled_l2_norm(direction, axes)
    scale = rho / (norm + eps * prescale)
    perturbation = jax.tree.map(
        lambda d, factor, use: (
            d if _is_aux_leaf(d) else jnp.where(use, d * prescale * scale * factor, 0)
        ),
        direction,
        factors,
        included,
        is_leaf=_is_aux_leaf,
    )
    return perturbation, global_l2_norm(
        perturbation,
        axis_name=axis_name,
        partition_axis_names=partition_axis_names,
        replicated_axis_names=replicated_axis_names,
    )


def add_perturbation(params: Any, perturbation: Any) -> Any:
    """Return ``params + perturbation`` while preserving absent leaves."""

    return jax.tree.map(
        lambda e, p: p if _is_aux_leaf(e) or _is_aux_leaf(p) else p + e,
        perturbation,
        params,
        is_leaf=_is_aux_leaf,
    )


__all__ = ("add_perturbation", "global_l2_norm", "sam_perturbation")
