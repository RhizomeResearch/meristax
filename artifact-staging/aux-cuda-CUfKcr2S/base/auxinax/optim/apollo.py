"""APOLLO projected-scaling AdamW optimizer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    _has_nonzero_or_scheduled,
    _is_aux_leaf,
    _max_component,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_scalar,
    _run_if,
    _safe_increment,
    _scaled_array_l2_norm,
)

from ._projected_adam import (
    corrected_step_size,
    direction_and_moments,
    init_moments,
    moment_pair_nbytes,
    resolve_storage,
    update_leaves,
    validate_adam,
)
from ._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    normal_sketches_from_keys,
    place_factor,
    validate_dimension,
)
from .codecs import MomentStorage

Scaling = Literal["channel", "tensor"]
Orientation = Literal["left", "right", "full"]
REFERENCE_EPS = 1e-6
SCALING_FACTOR_EPS = 1e-8


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class APOLLOLeafState:
    """Per-leaf APOLLO or fallback Adam state."""

    projection: jax.Array
    mu: Any
    nu: Any
    prev_update_norm: jax.Array
    orientation: Orientation = field(metadata={"static": True})
    projected: bool = field(metadata={"static": True})
    shape: tuple[int, ...] = field(metadata={"static": True})
    leaf_index: int = field(metadata={"static": True})


class ScaleByAPOLLOState(NamedTuple):
    """State for APOLLO projected-scaling Adam."""

    count: jax.Array
    leaves: Any
    key: jax.Array | None


def _validate_apollo_projection(
    *, rank, projection_refresh_interval, scaling, scale, norm_growth_limiter
):
    validate_dimension("APOLLO rank", rank)
    if projection_refresh_interval is not None:
        validate_dimension("projection_refresh_interval", projection_refresh_interval)
    if scaling not in {"channel", "tensor"}:
        raise ValueError("APOLLO scaling must be 'channel' or 'tensor'.")
    if scale is not None and not 0.0 < scale < math.inf:
        raise ValueError("APOLLO scale must be finite and positive.")
    if not 1.0 < norm_growth_limiter < math.inf:
        raise ValueError("norm_growth_limiter must be finite and greater than 1.")


def apollo_adamw(
    learning_rate: optax.ScalarOrSchedule,
    *,
    rank: int = 256,
    projection_seed: int = 0,
    projection_refresh_interval: int | None = 200,
    scaling: Scaling = "channel",
    mini: bool = False,
    scale: float | None = None,
    scale_front: bool = False,
    disable_norm_growth_limiter: bool = False,
    norm_growth_limiter: float = 1.01,
    b1: jax.typing.ArrayLike = 0.9,
    b2: jax.typing.ArrayLike = 0.999,
    eps: jax.typing.ArrayLike = REFERENCE_EPS,
    eps_root: jax.typing.ArrayLike = 0.0,
    mu_dtype: MomentStorage = jnp.float32,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
) -> optax.GradientTransformation:
    """AdamW using APOLLO low-rank projected gradient-scaling factors.

    ``weight_decay_mask`` is a tree with the structure of the params, or a
    callable returning one. Boolean scalars select whole leaves, and arrays
    select individual entries. By default every leaf decays.
    """

    validate_adam(b1, b2, eps, eps_root, weight_decay)
    _validate_apollo_projection(
        rank=rank,
        projection_refresh_interval=projection_refresh_interval,
        scaling=scaling,
        scale=scale,
        norm_growth_limiter=norm_growth_limiter,
    )
    if scale is None:
        scale = 128.0 if mini else 1.0
    resolved_rank = 1 if mini else rank
    resolved_scaling: Scaling = "tensor" if mini else scaling
    resolved_mu_storage = resolve_storage(mu_dtype, caller="apollo_adamw")
    decay_requires_params = _has_nonzero_or_scheduled(weight_decay)

    def init_fn(params):
        _require_trainable_tree(params, caller="apollo_adamw")
        _reject_complex_tree(params, "APOLLO")
        flat, tree = jax.tree.flatten(params, is_leaf=_is_aux_leaf)
        shapes = {
            i: (min(resolved_rank, min(p.shape)), min(p.shape))
            for i, p in enumerate(flat)
            if _eligible(p)
        }
        # A grouped convolution can supply a different seed per group. Save
        # the stream for redraws even if the resumed factory uses another key.
        key = jax.random.key(projection_seed) if shapes else None
        projections = dict(zip(shapes, _draw_projections(key, 0, shapes), strict=True))
        leaves = tree.unflatten(
            [
                _init_leaf_state(
                    i, p, projections.get(i), mu_storage=resolved_mu_storage
                )
                for i, p in enumerate(flat)
            ]
        )
        return ScaleByAPOLLOState(
            count=jnp.zeros([], jnp.int32),
            leaves=leaves,
            key=key if projection_refresh_interval is not None else None,
        )

    @auto_partition_matrix_update
    @jax.default_matmul_precision("highest")
    def update_fn(updates, state, params=None):
        _reject_complex_tree(updates, "APOLLO")
        if params is not None:
            _reject_complex_tree(params, "APOLLO")
        count_inc = _safe_increment(state.count)
        wd_step = _resolve_scalar(weight_decay, state.count)
        lr = _resolve_scalar(learning_rate, state.count)

        leaves = _refresh_projections(
            state.leaves,
            count=state.count,
            key=state.key,
            projection_refresh_interval=projection_refresh_interval,
        )
        step_size = corrected_step_size(lr, count_inc, b1, b2)
        first_step = state.count == 0
        new_updates, new_leaves = update_leaves(
            updates,
            leaves,
            params,
            caller="apollo_adamw",
            step=lambda grad, leaf: _update_leaf(
                grad,
                leaf,
                step_size=step_size,
                first_step=first_step,
                scaling=resolved_scaling,
                scale_front=scale_front,
                disable_norm_growth_limiter=disable_norm_growth_limiter,
                norm_growth_limiter=norm_growth_limiter,
                b1=b1,
                b2=b2,
                eps=eps,
                eps_root=eps_root,
                scale=scale,
                mu_storage=resolved_mu_storage,
            ),
            learning_rate=lr,
            weight_decay=wd_step,
            weight_decay_mask=weight_decay_mask,
            decay_requires_params=decay_requires_params,
        )
        return new_updates, state._replace(count=count_inc, leaves=new_leaves)

    return optax.GradientTransformation(init_fn, update_fn)


def apollo_state_nbytes(
    shape: tuple[int, ...],
    *,
    rank: int = 256,
    mini: bool = False,
    moment_dtype: MomentStorage = jnp.float32,
    projection_dtype: jax.typing.DTypeLike = jnp.float32,
) -> int:
    """Estimate APOLLO state for one leaf, including its tracked norm.

    The optimizer stores projections in FP32. Override ``projection_dtype``
    only to estimate the cost of a different representation.
    """

    validate_dimension("APOLLO rank", rank)
    projection_itemsize = jax.dtypes.canonicalize_dtype(projection_dtype).itemsize
    if len(shape) != 2:
        return moment_pair_nbytes(shape, moment_dtype, caller="apollo_state_nbytes") + 4

    rows, cols = shape
    orientation = _resolve_orientation(rows, cols)
    projected_dim = rows if orientation == "left" else cols
    channel_dim = cols if orientation == "left" else rows
    resolved_rank = min(1 if mini else rank, projected_dim)
    projection_items = resolved_rank * projected_dim
    return (
        int(projection_items * projection_itemsize)
        + moment_pair_nbytes(
            (resolved_rank, channel_dim), moment_dtype, caller="apollo_state_nbytes"
        )
        + 4
    )


def _init_leaf_state(
    leaf_index: int,
    param: Any,
    projection,
    *,
    mu_storage: MomentStorage,
) -> Any:
    if _is_aux_leaf(param):
        return param
    if not _eligible(param):
        empty = jnp.zeros((0,), dtype=jnp.float32)
        mu, nu = init_moments(param, mu_storage)
        return APOLLOLeafState(
            empty,
            mu,
            nu,
            jnp.zeros([], dtype=jnp.float32),
            "full",
            False,
            tuple(param.shape),
            leaf_index,
        )

    rows, cols = param.shape
    orientation = _resolve_orientation(rows, cols)
    channel_dim = cols if orientation == "left" else rows
    resolved_rank = projection.shape[0]
    axis = 0 if orientation == "left" else 1
    projection = place_factor(projection, param, None, axis)
    subspace_sharding = factor_sharding(param, None, 1 - axis)
    mu, nu = init_moments(
        param,
        mu_storage,
        shape=(resolved_rank, channel_dim),
        sharding=subspace_sharding,
    )
    return APOLLOLeafState(
        projection,
        mu,
        nu,
        jnp.zeros([], dtype=jnp.float32),
        orientation,
        True,
        tuple(param.shape),
        leaf_index,
    )


def _update_leaf(
    grad: Any,
    state: Any,
    *,
    step_size,
    first_step,
    scaling: Scaling,
    scale: float,
    scale_front: bool,
    disable_norm_growth_limiter: bool,
    norm_growth_limiter: float,
    b1,
    b2,
    eps,
    eps_root,
    mu_storage: MomentStorage,
) -> tuple[jax.Array, APOLLOLeafState]:
    # Low-precision products and squares lose the small gradient components
    # the moments accumulate.
    grad = grad.astype(jnp.float32)
    moment_grad = (
        _project(grad, state.projection, state.orientation) if state.projected else grad
    )
    update, mu, nu = direction_and_moments(
        moment_grad, state.mu, state.nu, b1, b2, eps, eps_root, mu_storage
    )
    update_norm = state.prev_update_norm
    if state.projected:
        axis = None if scaling == "tensor" else 0
        factors = _norm(update, axis) / (_norm(moment_grad, axis) + SCALING_FACTOR_EPS)
        if scaling == "channel" and state.orientation == "right":
            factors = factors[:, None]
        scale_factor = math.sqrt(scale)
        if scale_front:
            factors = factors * scale_factor
        if disable_norm_growth_limiter:
            update = grad * factors
        else:
            update, update_norm = _limited_update(
                grad,
                factors,
                previous_norm=update_norm,
                first_step=first_step,
                growth=norm_growth_limiter,
            )
        if not scale_front:
            update = update * scale_factor
    return -step_size * update, replace(
        state, mu=mu, nu=nu, prev_update_norm=update_norm.astype(jnp.float32)
    )


def _refresh_projections(
    leaves: Any,
    *,
    count,
    key: jax.Array | None,
    projection_refresh_interval: int | None,
) -> Any:
    """Redraw every projected leaf's projection on refresh steps."""

    if key is None or projection_refresh_interval is None:
        return leaves
    flat, treedef = jax.tree.flatten(leaves, is_leaf=_is_state_or_passthrough)
    projected = [
        index
        for index, leaf in enumerate(flat)
        if isinstance(leaf, APOLLOLeafState) and leaf.projected
    ]

    def redraw(_):
        shapes = {flat[i].leaf_index: flat[i].projection.shape for i in projected}
        return _draw_projections(key, count, shapes)

    # One skip for all leaves: each _run_if is a while loop that splits the
    # update's CUDA graph, which costs ~20 us per loop on A100 GPUs.
    projections = _run_if(
        (count > 0) & (count % projection_refresh_interval == 0),
        redraw,
        [flat[index].projection for index in projected],
    )
    for index, projection in zip(projected, projections, strict=True):
        flat[index] = replace(flat[index], projection=projection)
    return jax.tree.unflatten(treedef, flat)


def _draw_projections(root, step, shapes):
    if not shapes:
        return []

    def key(index):
        return jax.random.fold_in(jax.random.fold_in(root, index), step)

    indices = jnp.asarray(list(shapes), dtype=jnp.uint32)
    # unsafe_rbg also generates keys via its bit sampler.
    if str(jax.random.key_impl(root)) == "unsafe_rbg":
        keys = jax.lax.map(key, indices)
    else:
        keys = jax.vmap(key)(indices)
    draws = normal_sketches_from_keys(keys, shapes.values())
    return [
        draw / math.sqrt(shape[0])
        for draw, shape in zip(draws, shapes.values(), strict=True)
    ]


def _project(
    grad: jax.Array,
    projection: jax.Array,
    orientation: Orientation,
) -> jax.Array:
    if orientation == "left":
        return projection.astype(grad.dtype) @ grad
    if orientation == "right":
        return (grad @ projection.T.astype(grad.dtype)).T
    raise ValueError("full fallback leaves are not projected.")


def _norm(x, axis):
    norm, scale = _scaled_array_l2_norm(x, axis)
    return norm / scale


def _limited_update(grad, factors, *, previous_norm, first_step, growth):
    """Apply Fira's growth bound without overflowing near a null projection."""
    # A nearly orthogonal gradient can have a tiny projected norm despite a
    # large full-space norm. Keep gains at most one until after clipping.
    gain = jnp.maximum(1, _max_component(factors))
    update = grad * (factors / gain)
    norm, scale = _scaled_array_l2_norm(update)
    bound = (previous_norm + SCALING_FACTOR_EPS) * growth
    limited = ~first_step & (norm > bound * scale / gain)
    multiplier = jnp.where(limited, bound / jnp.where(limited, norm, 1), gain)
    update = (update * jnp.where(limited, scale, 1)) * multiplier
    return update, jnp.where(limited, bound, norm / scale * gain)


def _eligible(param: Any) -> bool:
    return hasattr(param, "shape") and len(param.shape) == 2


def _resolve_orientation(rows: int, cols: int) -> Literal["left", "right"]:
    return "right" if rows >= cols else "left"


def _is_state_or_passthrough(value: Any) -> bool:
    return isinstance(value, APOLLOLeafState) or _is_aux_leaf(value)


__all__ = (
    "APOLLOLeafState",
    "ScaleByAPOLLOState",
    "apollo_adamw",
    "apollo_state_nbytes",
)
