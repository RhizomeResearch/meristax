"""Blocked tensor Shampoo with scalable and original-paper update profiles."""

import itertools
import math
from typing import Literal, NamedTuple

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

from ._tensor_factors import (
    auto_partition_matrix_update,
    axis_product,
    block_sharding,
    flatten_parameters,
    gram_inputs,
    merged_shape,
    update_grams,
    validate_dimension,
)


class ShampooLeaf(NamedTuple):
    statistics: tuple
    roots: tuple
    momentum: jax.Array | None
    graft_momentum: jax.Array | None
    diagonal: jax.Array | None


class ShampooState(NamedTuple):
    count: jax.Array
    leaves: tuple


class _BlockRegion(NamedTuple):
    slices: tuple[slice, ...]
    grid: tuple[int, ...]
    tile: tuple[int, ...]

    def split(self, tensor):
        # Interleave grid and within-block axes, then move the grid into one batch.
        rank = len(self.tile)
        interleaved = tuple(
            itertools.chain.from_iterable(zip(self.grid, self.tile, strict=True))
        )
        axes = (*range(0, 2 * rank, 2), *range(1, 2 * rank, 2))
        return (
            tensor[self.slices]
            .reshape(interleaved)
            .transpose(axes)
            .reshape((-1, *self.tile))
        )

    def join(self, blocks):
        rank = len(self.tile)
        axes = tuple(
            itertools.chain.from_iterable(
                zip(range(rank), range(rank, 2 * rank), strict=True)
            )
        )
        shape = tuple(n * d for n, d in zip(self.grid, self.tile, strict=True))
        return blocks.reshape((*self.grid, *self.tile)).transpose(axes).reshape(shape)


def _regions(shape, block_size):
    """Batch equal-shaped blocks, with separate batches for partial edges."""
    by_axis = []
    for dim in shape:
        width = dim if block_size is None else min(dim, block_size)
        full, tail = divmod(dim, width)
        segments = [(slice(0, full * width), full, width)]
        if tail:
            segments.append((slice(full * width, dim), 1, tail))
        by_axis.append(segments)
    return tuple(
        _BlockRegion(*zip(*segments, strict=True))
        for segments in itertools.product(*by_axis)
    )


def shampoo(
    learning_rate: optax.ScalarOrSchedule,
    *,
    profile: Literal["scalable", "paper"] = "scalable",
    block_size: int | None = None,
    matrix_epsilon: float = 1e-6,
    precondition_frequency: int = 1,
    start_preconditioning_step: int | None = None,
    momentum: float | None = None,
    beta2: float | None = None,
    grafting: Literal["sgd", "adagrad", "none"] | None = None,
    nesterov: bool | None = None,
    merge_dims: bool | None = None,
    merge_max_dim: int = 4096,
    max_precond_dim: int | None = None,
    min_precond_ndim: int | None = None,
    weight_decay: float = 0.0,
) -> optax.GradientTransformation:
    """Apply per-mode inverse roots with optional norm grafting and momentum.

    The scalable defaults use SGD grafting, Nesterov and relative damping.
    The paper profile uses cumulative statistics and an absolute diagonal prior.
    The scalable profile defaults to blocks of 128. The paper profile defaults
    to an unblocked tensor and accepts an explicit block size to bound memory.
    Scalable Shampoo uses the graft direction for scalars and leaves with any
    native dimension above 4096. The paper profile preconditions every leaf.
    Set max_precond_dim and min_precond_ndim to override these profile defaults.
    """
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Shampoo weight decay must be finite and nonnegative.")
    if profile not in ("scalable", "paper"):
        raise ValueError("unknown Shampoo profile")
    scalable = profile == "scalable"
    if scalable and block_size is None:
        block_size = 128
    beta1 = (0.9 if scalable else 0.0) if momentum is None else momentum
    stat_decay = (0.999 if scalable else 1.0) if beta2 is None else beta2
    graft = ("sgd" if scalable else "none") if grafting is None else grafting
    start = (
        (5 if scalable else 0)
        if start_preconditioning_step is None
        else start_preconditioning_step
    )
    lookahead = scalable if nesterov is None else nesterov
    merge = scalable if merge_dims is None else merge_dims
    max_dim = 4096 if scalable and max_precond_dim is None else max_precond_dim
    min_ndim = int(scalable) if min_precond_ndim is None else min_precond_ndim
    validate_dimension("merge_max_dim", merge_max_dim)
    if max_dim is not None:
        validate_dimension("max_precond_dim", max_dim)
    validate_dimension("min_precond_ndim", min_ndim, minimum=0)
    if block_size is not None:
        validate_dimension("block_size", block_size)
    validate_dimension("precondition_frequency", precondition_frequency)
    validate_dimension("start_preconditioning_step", start, minimum=0)
    if not math.isfinite(matrix_epsilon) or matrix_epsilon <= 0:
        raise ValueError("Shampoo matrix_epsilon must be finite and positive.")
    if (
        not 0 <= beta1 < 1
        or not 0 <= stat_decay <= 1
        or graft not in ("sgd", "adagrad", "none")
    ):
        raise ValueError("invalid Shampoo momentum, statistics decay or grafting")

    def shape(p):
        if not p.size:
            raise ValueError("Shampoo requires nonempty parameter dimensions.")
        return merged_shape(p.shape, merge_max_dim) if merge else (p.shape or (1,))

    def regions(p):
        layout = shape(p)
        if p.ndim < min_ndim or (
            max_dim is not None and any(d > max_dim for d in p.shape)
        ):
            return ()
        return _regions(layout, block_size)

    def init(params):
        _require_trainable_tree(params, caller="shampoo")
        _reject_complex_tree(params, "Shampoo")
        leaves, _ = flatten_parameters(params)
        states = []
        for p in leaves:
            if _is_aux_leaf(p):
                states.append(p)
                continue
            roots = tuple(
                tuple(
                    jnp.ones(
                        (math.prod(region.grid), 1, 1),
                        dtype=jnp.float32,
                        device=block_sharding(p, math.prod(region.grid)),
                    )
                    * jnp.eye(d, dtype=jnp.float32)
                    for d in region.tile
                )
                for region in regions(p)
            )
            stats = jax.tree.map(lambda eye: matrix_epsilon * eye, roots)
            states.append(
                ShampooLeaf(
                    stats,
                    roots,
                    jnp.zeros_like(p, dtype=jnp.float32) if beta1 else None,
                    jnp.zeros_like(p, dtype=jnp.float32)
                    if roots and start and beta1
                    else None,
                    jnp.zeros_like(p, dtype=jnp.float32)
                    if graft == "adagrad"
                    else None,
                )
            )
        return ShampooState(jnp.zeros((), jnp.int32), tuple(states))

    def compute_roots(statistics, prior):
        def inverse_root(matrix, exponent):
            eig, basis = jnp.linalg.eigh(matrix, symmetrize_input=False)
            ridge = (
                matrix_epsilon * jnp.maximum(eig[..., -1:], 1e-6) if scalable else 0.0
            )
            # A Gram plus its remaining diagonal prior has eigenvalues >= prior.
            # Roundoff in FP32 EIGH can otherwise turn a null mode into a huge update.
            info = jnp.finfo(eig.dtype)
            resolution = jnp.maximum(info.tiny, info.eps * eig[..., -1:])
            damped = jnp.maximum(eig, prior) + ridge
            powers = jnp.maximum(damped, resolution) ** exponent
            return jnp.matmul(
                basis * powers[..., None, :],
                jnp.swapaxes(basis, -1, -2),
                precision="highest",
            )

        return tuple(
            tuple(inverse_root(m, -0.5 / len(block)) for m in block)
            for block in statistics
        )

    @auto_partition_matrix_update
    def update(updates, state, params=None):
        grads = updates
        if weight_decay and params is None:
            raise ValueError("Shampoo requires params for weight decay.")
        leaves, tree = flatten_parameters(grads)
        values = [None] * len(leaves) if params is None else tree.flatten_up_to(params)
        stats, old_roots = [], []
        for g, s in zip(leaves, state.leaves, strict=True):
            if _is_aux_leaf(g):
                stats.append(None)
                old_roots.append(None)
                continue
            old_roots.append(s.roots)
            if not s.statistics:
                stats.append(())
                continue
            tensor, _, weight = gram_inputs(g.reshape(shape(g)), stat_decay)
            stats.append(
                tuple(
                    jax.vmap(update_grams, in_axes=(0, 0, None, None))(
                        region.split(tensor), factors, stat_decay, weight
                    )
                    for region, factors in zip(regions(g), s.statistics, strict=True)
                )
            )

        def refresh(_):
            prior = (
                matrix_epsilon
                if stat_decay == 1.0
                else matrix_epsilon * stat_decay ** _safe_increment(state.count)
            )
            return [
                None if factors is None else compute_roots(factors, prior)
                for factors in stats
            ]

        roots = _run_if(state.count % precondition_frequency == 0, refresh, old_roots)
        updates, states = [], []
        lr = jnp.asarray(_resolve_scalar(learning_rate, state.count), dtype=jnp.float32)
        for g, p, s, statistics, factors in zip(
            leaves, values, state.leaves, stats, roots, strict=True
        ):
            if _is_aux_leaf(g):
                updates.append(g)
                states.append(s)
                continue
            grad = g.astype(jnp.float32)
            diagonal = s.diagonal
            graft_update = grad
            if diagonal is not None:
                diagonal = diagonal + grad**2
                graft_update = grad / (jnp.sqrt(diagonal) + 1e-10)
            direction = graft_update
            if factors:
                tensor = grad.reshape(shape(g))
                result = jnp.zeros_like(tensor)
                for region, matrices in zip(regions(g), factors, strict=True):
                    x = region.split(tensor)
                    for i, m in enumerate(matrices):
                        x = jax.vmap(axis_product, in_axes=(0, 0, None))(x, m, i)
                    result = result.at[region.slices].set(region.join(x))
                direction = result.reshape(g.shape)
                if graft != "none":
                    graft_norm, graft_scale = _scaled_array_l2_norm(graft_update)
                    norm, scale = _scaled_array_l2_norm(direction)
                    direction = direction * (
                        (graft_norm / graft_scale) / (norm / scale + 1e-25)
                    )
            if weight_decay:
                assert p is not None
                direction = direction + weight_decay * p.astype(jnp.float32)
                graft_update = graft_update + weight_decay * p.astype(jnp.float32)
            mu = None if s.momentum is None else beta1 * s.momentum + direction
            warm_mu = s.graft_momentum
            applied_mu = direction if mu is None else mu
            if warm_mu is not None:
                warm_mu = beta1 * warm_mu + graft_update
            if start and factors:
                applied_mu = jnp.where(
                    state.count >= start,
                    applied_mu,
                    graft_update if warm_mu is None else warm_mu,
                )
                direction = jnp.where(state.count >= start, direction, graft_update)
            delta = direction + beta1 * applied_mu if lookahead else applied_mu
            updates.append((-lr * delta).astype(jnp.result_type(g, jnp.float32)))
            states.append(ShampooLeaf(statistics, factors, mu, warm_mu, diagonal))
        return tree.unflatten(updates), ShampooState(
            _safe_increment(state.count), tuple(states)
        )

    return optax.GradientTransformation(init, update)
