"""Adam arithmetic shared by methods derived from the Hugging Face AdamW."""

import math
from typing import Any

import jax
import jax.numpy as jnp

from auxinax.utils import (
    _bias_correction,
    _is_aux_leaf,
    _resolve_mask,
    _squared_magnitude_f32,
    _unzip_leaf_tuple_tree,
    _validate_beta_static_scalar,
    _validate_nonnegative_static_scalar,
)

from .adam import _compressed_second_moment, _supported_momentum
from .codecs import (
    MomentStorage,
    SplitCodec,
    StateCodec,
    _resolve_moment_storage,
    tree_state_nbytes,
)


def decode_moments(mu, nu, b2, *, codec):
    """Read both moments in their original coordinates before any basis change."""
    if codec is None:
        m, v = mu.astype(jnp.float32), nu.astype(jnp.float32)
    else:
        m, v = codec.decode_leaf(mu, role="mu"), codec.decode_leaf(nu, role="nu")
    if _compressed_second_moment(nu):
        m = _supported_momentum(m, v, b2)
    return m, v


def moments(grad, mu, nu, b1, b2, *, codec=None, reset=None):
    grad = grad.astype(jnp.float32)
    mu_f32, nu_f32 = decode_moments(mu, nu, b2, codec=codec)
    if reset is not None:
        mu_f32 = jnp.where(reset, 0, mu_f32)
        nu_f32 = jnp.where(reset, 0, nu_f32)
    return (
        b1 * mu_f32 + (1 - b1) * grad,
        b2 * nu_f32 + _squared_magnitude_f32(grad, weight=1 - b2),
    )


def corrected_step_size(lr, step, b1, b2):
    return lr * jnp.sqrt(_bias_correction(b2, step)) / _bias_correction(b1, step)


def decay_after_step(delta, param, lr, weight_decay):
    if param is None:
        return delta
    return delta - lr * weight_decay * (param.astype(jnp.float32) + delta)


def validate_adam(b1, b2, eps, eps_root, weight_decay):
    _validate_beta_static_scalar("b1", b1)
    _validate_beta_static_scalar("b2", b2)
    _validate_nonnegative_static_scalar("eps", eps)
    _validate_nonnegative_static_scalar("eps_root", eps_root)
    if not callable(weight_decay):
        _validate_nonnegative_static_scalar("weight_decay", weight_decay)


def resolve_storage(storage: MomentStorage, *, caller: str) -> jnp.dtype | StateCodec:
    """Projected optimizers have no rounding key in their checkpoint state."""
    resolved = _resolve_moment_storage(
        storage, allow_ema_codec=False, allow_split_codec=True, caller=caller
    )
    if isinstance(resolved, StateCodec) and (
        resolved.needs_prng_key("mu") or resolved.needs_prng_key("nu")
    ):
        raise ValueError(
            f"{caller} does not support stochastic StateCodecs such as "
            f"{type(resolved).__name__}(stochastic_rounding=True)."
        )
    if isinstance(resolved, StateCodec):
        return resolved
    if resolved is None or not jnp.issubdtype(resolved, jnp.floating):
        raise ValueError(
            f"{caller}: moments must use a real floating dtype or a StateCodec."
        )
    return resolved


def init_moments(param, storage, *, shape=None, sharding=None):
    """Allocate either dense or projected moments on their logical axes."""
    if isinstance(storage, StateCodec):
        template = (
            param
            if shape is None
            else jax.ShapeDtypeStruct(shape, jnp.float32, sharding=sharding)
        )
        return storage.init_leaf(template, role="mu"), storage.init_leaf(
            template, role="nu"
        )
    mu = (
        jnp.zeros_like(param, dtype=storage)
        if shape is None
        else jnp.zeros(shape, dtype=storage, device=sharding)
    )
    return mu, jnp.zeros_like(mu)


def moment_pair_nbytes(
    shape: tuple[int, ...], storage: MomentStorage, *, caller: str
) -> int:
    resolved = resolve_storage(storage, caller=caller)
    numel = math.prod(shape)
    if isinstance(resolved, SplitCodec):
        itemsize = (
            3
            if numel >= resolved.min_size
            else resolved.resolved_fallback_dtype(jnp.float32).itemsize
        )
        return int(numel * itemsize * 2)
    if isinstance(resolved, StateCodec):
        template = jax.ShapeDtypeStruct(shape, jnp.float32)
        buffers = jax.eval_shape(lambda p: init_moments(p, resolved), template)
        return tree_state_nbytes(buffers)
    return int(numel * jnp.dtype(resolved).itemsize * 2)


def direction_and_moments(grad, mu, nu, b1, b2, eps, eps_root, storage, *, reset=None):
    """Normalize in FP32 before casting or encoding the persistent moments."""
    codec = storage if isinstance(storage, StateCodec) else None
    m, v = moments(grad, mu, nu, b1, b2, codec=codec, reset=reset)
    direction = m / (jnp.sqrt(v + eps_root) + eps)
    if codec is None:
        return direction, m.astype(storage), v.astype(storage)
    return (
        direction,
        codec.encode_leaf(m, mu, role="mu"),
        codec.encode_leaf(v, nu, role="nu"),
    )


def update_leaves(
    updates: Any,
    leaves: Any,
    params: Any,
    *,
    caller: str,
    step,
    learning_rate,
    weight_decay,
    weight_decay_mask,
    decay_requires_params: bool,
):
    """Apply one projected update and Hugging Face post-step decay per leaf."""
    args = ()
    if decay_requires_params:
        if params is None:
            raise ValueError(
                f"`params` must be provided to `{caller}` when weight_decay is nonzero or scheduled."
            )
        mask = _resolve_mask(weight_decay_mask, params)
        args = (params,) if mask is None else (params, mask)

    def apply(grad, leaf, param=None, mask=True):
        if _is_aux_leaf(grad) or _is_aux_leaf(leaf):
            return grad, leaf
        delta, next_leaf = step(grad, leaf)
        if not _is_aux_leaf(param) and not _is_aux_leaf(mask) and mask is not False:
            decayed = decay_after_step(delta, param, learning_rate, weight_decay)
            delta = decayed if mask is True else jnp.where(mask, decayed, delta)
        return delta.astype(jnp.result_type(grad, jnp.float32)), next_leaf

    pairs = jax.tree.map(apply, updates, leaves, *args, is_leaf=_is_aux_leaf)
    return _unzip_leaf_tuple_tree(pairs, 2, like=updates, is_leaf=_is_aux_leaf)
