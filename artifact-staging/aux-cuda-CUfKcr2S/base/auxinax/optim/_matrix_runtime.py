"""Shared runtime plumbing for matrix optimizer transforms."""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from auxinax.optim.codecs import (
    MomentStorage,
    StateCodec,
    _resolve_moment_storage,
)
from auxinax.optim.magma import apply_magma_internal
from auxinax.utils import (
    MomentumAccumulator,
    _apply_weight_decay_tree,
    _global_clip,
    _has_nonzero_or_scheduled,
    _init_first_moment_tree,
    _init_magma_state,
    _is_aux_leaf,
    _map_non_aux,
    _prepare_first_moment_runtime,
    _resolve_mask,
    _resolve_scalar,
    _scaled_array_l2_norm,
    _tree_update_moment_f32,
    _validate_positive_static_scalar,
)

GradClipMaxAmps = float | tuple[float, float] | None
MaskOrFn = Any | Callable[[optax.Params], Any] | None


class MatrixRuntimeStep(NamedTuple):
    """Prepared per-step state shared by matrix optimizer transforms."""

    count: jax.Array
    gradients: optax.Updates
    mu_f32: optax.Updates
    target_for_shape: optax.Updates
    mu_cast: optax.Updates
    next_key: jax.Array
    magma_key: jax.Array | None


def _tree_where_scalar(pred: jax.Array, a: Any, b: Any) -> Any:
    return jax.tree.map(
        lambda x, y: x if _is_aux_leaf(x) else jnp.where(pred, x, y),
        a,
        b,
        is_leaf=_is_aux_leaf,
    )


def _normalize_rows(x: jax.Array, eps: jax.typing.ArrayLike) -> jax.Array:
    """Divide each matrix row by max(||row||, eps) in scaled coordinates."""
    norm, scale = _scaled_array_l2_norm(x, axis=-1, keepdims=True)
    return (x * scale) / jnp.maximum(norm, jnp.float32(eps) * scale)


def _clip_per_tensor_rms(
    update: jax.Array,
    max_rms: float | jax.Array,
    max_val: float | jax.Array,
    axis_name: str | None = None,
    *,
    input_scale: float | jax.Array = 1.0,
) -> jax.Array:
    update, _, _ = _global_clip(
        update, max_rms, axis_name, rms=True, input_scale=input_scale
    )
    if jnp.issubdtype(update.dtype, jnp.complexfloating):
        magnitude = jnp.abs(update)
        return update * (max_val / jnp.maximum(magnitude, max_val))
    return jnp.clip(update, -max_val, max_val)


def _with_global_clip(
    tx: optax.GradientTransformation,
    max_norm: float | None,
    axis_name: str | None,
    permissive: bool | Callable[[Any], jax.Array],
) -> optax.GradientTransformationExtraArgs:
    """Clip once before partitioning. Rejected spikes preserve the whole step."""
    inner = optax.with_extra_args_support(tx)
    if max_norm is None:
        return inner
    _validate_positive_static_scalar("raw_global_grad_clip", max_norm)

    def update(updates, state, params=None, **extra_args):
        scaled, spike, finite = _global_clip(updates, max_norm, axis_name)
        allowed = permissive(state) if callable(permissive) else permissive
        skip = ~finite | (spike & jnp.logical_not(allowed))
        scaled = _map_non_aux(lambda g: jnp.where(skip, 0, g), scaled)
        direction, candidate = inner.update(scaled, state, params, **extra_args)
        direction = _map_non_aux(
            lambda u: jax.lax.select(skip, jnp.zeros_like(u), u), direction
        )
        return direction, _tree_where_scalar(skip, state, candidate)

    return optax.GradientTransformationExtraArgs(inner.init, update)


def _matrix_moment_storage(
    mu_dtype: MomentStorage,
    *,
    momentum_accumulator: MomentumAccumulator,
    use_magma: bool,
    caller: str,
) -> jnp.dtype | StateCodec:
    storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=(momentum_accumulator == "ema"),
        allow_split_codec=True,
        caller=caller,
    )
    assert storage is not None
    if isinstance(storage, StateCodec) and use_magma:
        raise ValueError(
            f"{caller} does not support use_magma=True with StateCodec "
            f"{type(storage).__name__}."
        )
    return storage


def init_matrix_magma_state(params: optax.Params, use_magma: bool) -> optax.Params:
    """Initialize optional Magma state for matrix optimizer transforms."""
    return _init_magma_state(params) if use_magma else ()


def init_matrix_momentum_state(
    params: optax.Params,
    dtype: MomentStorage,
) -> optax.Params:
    """Initialize a masked-tree-safe first-moment state."""
    return _init_first_moment_tree(params, dtype)


def prepare_matrix_runtime_step(
    updates: optax.Updates,
    *,
    count: jax.Array,
    mu: optax.Updates,
    key: jax.Array,
    beta: jax.typing.ArrayLike,
    nesterov: bool,
    shape_nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    mu_dtype: MomentStorage,
    use_magma: bool,
    keep_mu_f32: bool = True,
) -> MatrixRuntimeStep:
    """Prepare momentum and shaping targets for one step."""
    momentum = _prepare_first_moment_runtime(
        updates,
        mu,
        count,
        key,
        beta,
        mu_dtype,
        nesterov=nesterov and shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        nesterov_moment_count_offset=1,
        reserve_sr_key=use_magma,
        extra_key_count=int(use_magma),
        keep_mu_f32=keep_mu_f32,
    )
    return MatrixRuntimeStep(
        count=momentum.count,
        gradients=updates,
        mu_f32=momentum.mu,
        target_for_shape=momentum.direction,
        mu_cast=momentum.mu_stored,
        next_key=cast(jax.Array, momentum.key),
        magma_key=momentum.extra_keys[0] if use_magma else None,
    )


def apply_matrix_post_shape_lookahead(
    shaped_updates: optax.Updates,
    runtime: MatrixRuntimeStep,
    *,
    beta: jax.typing.ArrayLike,
    nesterov: bool,
    shape_nesterov: bool,
    momentum_accumulator: MomentumAccumulator,
) -> optax.Updates:
    """Apply post-shaping Nesterov lookahead when requested."""
    if nesterov and not shape_nesterov:
        return _tree_update_moment_f32(
            runtime.gradients,
            shaped_updates,
            beta,
            momentum_accumulator=momentum_accumulator,
        )
    return shaped_updates


def finish_matrix_runtime_step(
    updates: optax.Updates,
    runtime: MatrixRuntimeStep,
    *,
    params: optax.Params | None,
    magma_s: optax.Params,
    use_magma: bool,
    magma_p: float,
    magma_tau: float,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: MaskOrFn,
    grad_clip_max_amps: GradClipMaxAmps,
    axis_name: str | None,
    guard_fn: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[optax.Updates, optax.Params]:
    """Apply shared post-processing after optimizer-specific matrix shaping."""
    new_updates = updates

    if guard_fn is not None:
        new_updates = _map_non_aux(guard_fn, new_updates)

    if grad_clip_max_amps is not None:
        max_rms, max_val = (
            grad_clip_max_amps
            if isinstance(grad_clip_max_amps, tuple)
            else (grad_clip_max_amps, 10.0)
        )
        new_updates = _map_non_aux(
            lambda u: _clip_per_tensor_rms(u, max_rms, max_val, axis_name),
            new_updates,
        )

    has_weight_decay = _has_nonzero_or_scheduled(weight_decay)
    if has_weight_decay and params is None:
        raise ValueError(
            "`params` must be provided to matrix optimizer updates when "
            "`weight_decay` is nonzero or scheduled."
        )

    if has_weight_decay:
        params = cast(optax.Params, params)
        wd_step = _resolve_scalar(
            weight_decay,
            runtime.count - jnp.asarray(1, dtype=runtime.count.dtype),
        )
        new_updates = _apply_weight_decay_tree(
            new_updates,
            params,
            wd_step,
            _resolve_mask(weight_decay_mask, params),
        )

    if use_magma:
        return apply_magma_internal(
            raw_gradients=runtime.gradients,
            first_moments=runtime.mu_f32,
            base_updates=new_updates,
            magma_s_prev=magma_s,
            key=runtime.magma_key,
            p=magma_p,
            tau=magma_tau,
            axis_name=axis_name,
        )

    return new_updates, magma_s


__all__ = [
    "GradClipMaxAmps",
    "MatrixRuntimeStep",
    "apply_matrix_post_shape_lookahead",
    "finish_matrix_runtime_step",
    "init_matrix_magma_state",
    "init_matrix_momentum_state",
    "prepare_matrix_runtime_step",
]
