"""SOAP with Adam moments in the eigenbasis of Shampoo statistics."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    _is_aux_leaf,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_scalar,
    _run_if,
    _safe_increment,
    _scaled_array_l2_norm,
)

from ._projected_adam import corrected_step_size, decay_after_step, moments
from ._tensor_factors import (
    auto_partition_matrix_update,
    axis_product,
    factor_sharding,
    flatten_parameters,
    gram_inputs,
    merged_shape,
    update_grams,
    validate_dimension,
)
from .cautious import _cautious_direction


class SOAPLeaf(NamedTuple):
    mu: jax.Array
    nu: jax.Array
    statistics: tuple
    bases: tuple


class SOAPState(NamedTuple):
    count: jax.Array
    leaves: tuple


def _rotate(tensor, bases, *, back=False):
    for axis, basis in enumerate(bases):
        if basis is not None:
            tensor = axis_product(tensor, basis if back else basis.T, axis)
    return tensor


def soap(
    learning_rate: optax.ScalarOrSchedule = 3e-3,
    *,
    b1: float = 0.95,
    b2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    precondition_frequency: int = 10,
    max_precond_dim: int = 10000,
    merge_dims: bool = False,
    precondition_1d: bool = False,
    shampoo_beta: float | None = None,
    normalize_grads: bool = False,
    correct_bias: bool = True,
    caution: bool = False,
) -> optax.GradientTransformation:
    """SOAP following Vyas et al. The first call initializes the basis with zero parameter delta.

    Set the dimension limit before allocating large square factors. Moments, QR,
    eigendecompositions and normalization use float32 with BF16/FP16 parameters.
    """
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("SOAP weight decay must be finite and nonnegative.")
    beta = b2 if shampoo_beta is None else shampoo_beta
    if (
        not all(0 <= b < 1 for b in (b1, b2, beta))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("SOAP requires betas in [0, 1) and positive epsilon.")
    validate_dimension("precondition_frequency", precondition_frequency)
    validate_dimension("max_precond_dim", max_precond_dim)

    def shape(p):
        if not p.size:
            raise ValueError("SOAP requires nonempty parameter dimensions.")
        return merged_shape(p.shape, max_precond_dim) if merge_dims else p.shape

    def init(params):
        _require_trainable_tree(params, caller="soap")
        _reject_complex_tree(params, "SOAP")
        leaves, _ = flatten_parameters(params)
        states = []
        for p in leaves:
            if _is_aux_leaf(p):
                states.append(p)
                continue
            zeros = jnp.zeros_like(p, dtype=jnp.float32).reshape(shape(p))
            bases = tuple(
                jnp.eye(d, dtype=jnp.float32, device=factor_sharding(zeros, axis, None))
                if d <= max_precond_dim and (p.ndim > 1 or precondition_1d)
                else None
                for axis, d in enumerate(zeros.shape)
            )
            states.append(
                SOAPLeaf(
                    zeros,
                    jnp.zeros_like(zeros),
                    jax.tree.map(jnp.zeros_like, bases),
                    bases,
                )
            )
        return SOAPState(jnp.zeros((), jnp.int32), tuple(states))

    def initial_basis(states):
        def initialize(s):
            bases = jax.tree.map(
                lambda m: jnp.linalg.eigh(m, symmetrize_input=False)[1][:, ::-1],
                s.statistics,
            )
            return s._replace(bases=bases)

        return tuple(initialize(s) if isinstance(s, SOAPLeaf) else s for s in states)

    def refresh(states):
        def rotate_state(s):
            physical_mu = _rotate(s.mu, s.bases, back=True)
            nu = s.nu
            bases = []
            for axis, (gram, basis) in enumerate(
                zip(s.statistics, s.bases, strict=True)
            ):
                if basis is not None:
                    power = jnp.matmul(gram, basis, precision="highest")
                    order = jnp.argsort(jnp.sum(basis * power, axis=0), descending=True)
                    nu = jnp.take(nu, order, axis=axis)
                    basis = jnp.linalg.qr(power[:, order])[0]
                bases.append(basis)
            return SOAPLeaf(_rotate(physical_mu, bases), nu, s.statistics, tuple(bases))

        return tuple(rotate_state(s) if isinstance(s, SOAPLeaf) else s for s in states)

    @auto_partition_matrix_update
    def update(updates, state, params=None):
        grads = updates
        if weight_decay and params is None:
            raise ValueError("SOAP requires params for weight decay.")
        leaves, tree = flatten_parameters(grads)
        values = [None] * len(leaves) if params is None else tree.flatten_up_to(params)
        first = state.count == 0
        lr = jnp.asarray(_resolve_scalar(learning_rate, state.count), dtype=jnp.float32)
        step_size = (
            corrected_step_size(lr, jnp.maximum(state.count, 1), b1, b2)
            if correct_bias
            else lr
        )
        updates, states = [], []
        for g, p, s in zip(leaves, values, state.leaves, strict=True):
            if _is_aux_leaf(g):
                updates.append(g)
                states.append(s)
                continue
            tensor = g.reshape(s.mu.shape)
            stats = s.statistics
            if any(gram is not None for gram in stats):
                # Share the FP32 tensor between the projection and all Grams.
                data, scale, weight = gram_inputs(tensor, beta)
                projected = _rotate(data, s.bases) / scale
                stats = update_grams(data, stats, beta, weight)
            else:
                projected = tensor.astype(jnp.float32)
            mu, nu = moments(projected, s.mu, s.nu, b1, b2)
            direction = _rotate(mu / (jnp.sqrt(nu) + eps), s.bases, back=True)
            if normalize_grads:
                norm, scale = _scaled_array_l2_norm(direction)
                direction = direction / (
                    (norm / math.sqrt(direction.size)) / scale + 1e-30
                )
            direction = direction.reshape(g.shape)
            if caution:
                direction = _cautious_direction(g, direction)
            delta = decay_after_step(-step_size * direction, p, lr, weight_decay)
            updates.append(
                jnp.where(first, 0.0, delta).astype(jnp.result_type(g, jnp.float32))
            )
            states.append(
                SOAPLeaf(
                    jnp.where(first, 0.0, mu), jnp.where(first, 0.0, nu), stats, s.bases
                )
            )
        result = _run_if(first, initial_basis, tuple(states))
        result = _run_if(
            (~first) & (state.count % precondition_frequency == 0), refresh, result
        )
        return tree.unflatten(updates), SOAPState(_safe_increment(state.count), result)

    return optax.GradientTransformation(init, update)
