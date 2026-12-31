"""Low-rank and selected-submatrix Dion updates on logical matrix axes."""

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import (
    _add_decayed_weights,
    _fresh_prng_key,
    _max_component,
    _norm_prescale,
    _require_trainable_tree,
    _scaled_array_l2_norm,
)

from ._dion_polar import PolarDType, dion_polar
from ._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    normal_sketches,
    place_factor,
    validate_dimension,
)
from .adam import scale_by_adam
from .dimension_numbers import _map_default_matrix_leaf


class _LowRankState(NamedTuple):
    momentum: jax.Array
    basis: jax.Array


class _SelectedState(NamedTuple):
    momentum: jax.Array
    variance: jax.Array | None


def _average(x, axis):
    return x if axis is None else jax.lax.pmean(x, axis)


@jax.default_matmul_precision("highest")
def _low_rank(momentum, grad, basis, mu, eps, power_iters, replica_axis):
    rows, cols = grad.shape
    compressed = (rows + cols) * basis.shape[-1] * power_iters < rows * cols
    residual = momentum + (grad if compressed else _average(grad, replica_axis))
    axis = replica_axis if compressed else None
    matrix = residual.T if rows < cols else residual
    right = basis
    for i in range(power_iters):
        if i:
            # Positive scalar rescaling preserves QR's column space and keeps
            # repeated powers from overflowing before the next factorization.
            peak = _max_component(right)
            right = right / jnp.where(peak == 0, 1, peak)
        # Factor after replica averaging so the QR scale needs no collective.
        left = _average(matrix @ right, axis)
        left = jnp.linalg.qr(
            left * _norm_prescale(_max_component(left)), mode="reduced"
        )[0]
        right = _average(matrix.T @ left, axis)
    # An empty step must retain a nonzero seed for subsequent power iterations.
    zero = jnp.all(right == 0)
    left = jnp.where(zero, 0, left)
    right = jnp.where(zero, basis, right)
    feedback = left @ right.T
    norm, scale = _scaled_array_l2_norm(right, axis=0, keepdims=True)
    next_basis = (right * scale) / (norm + eps * scale)
    direction = left @ next_basis.T
    if rows < cols:
        direction, feedback = direction.T, feedback.T
    return direction, _LowRankState(residual - (1 - mu) * feedback, next_basis)


def _top_slices(matrix, fraction, shards):
    """Select a uniform quota from each contiguous shard of the selected axis."""
    size = matrix.shape[0]
    chunk = math.ceil(size / shards)
    k = math.ceil(chunk * fraction)
    if k == chunk:
        return slice(None)
    # A common power-of-two factor preserves L1 ordering without overflowing
    # the reduction on very large finite BF16 gradients.
    scale = 2.0 ** -(matrix.shape[1] - 1).bit_length()
    scores = jnp.sum(jnp.abs(matrix) * scale, axis=1)
    scores = jnp.pad(scores, (0, shards * chunk - size), constant_values=-jnp.inf)
    scores = scores.reshape(shards, chunk)
    mesh = jax.typeof(scores).sharding.mesh
    if mesh.size > 1 and (mesh.auto_axes or mesh.explicit_axes):
        # Each top-k ranks a whole quota. Splitting its reduction dimension can
        # crash the CUDA compiler. Different quotas may still live on different GPUs.
        layout = jax.sharding.PartitionSpec(
            jax.sharding.PartitionSpec.UNCONSTRAINED, None
        )
        scores = jax.lax.with_sharding_constraint(
            scores, jax.sharding.NamedSharding(mesh, layout)
        )
    local = jax.lax.top_k(scores, k)[1]
    return (local + chunk * jnp.arange(shards)[:, None]).reshape(-1)


def _selected(
    momentum, grad, variance, fraction, mu, beta2, polar, selection_axis, shards
):
    transpose = selection_axis == "columns" or (
        selection_axis == "shorter" and grad.shape[0] > grad.shape[1]
    )
    matrix = momentum + grad
    if transpose:
        matrix = matrix.T
    indices = _top_slices(matrix, fraction, shards)
    # A short last shard can contribute fewer real slices than its quota.
    selected = matrix.at[indices].get(mode="fill", fill_value=0)
    update = polar(selected)
    if variance is not None:
        v = beta2 * variance.at[indices].get(mode="fill", fill_value=0) + (
            1 - beta2
        ) * jnp.mean(jnp.square(update), axis=1)
        scaled = update / (jnp.sqrt(v)[:, None] + 1e-8)
        update = scaled * (
            jnp.linalg.norm(update) / jnp.maximum(jnp.linalg.norm(scaled), 1e-8)
        )
        variance = variance.at[indices].set(v)
    matrix = matrix.at[indices].set(mu * selected)
    direction = jnp.zeros_like(matrix).at[indices].set(update)
    if transpose:
        direction, matrix = direction.T, matrix.T
    return direction, _SelectedState(matrix, variance)


def _dion(
    learning_rate,
    *,
    variant,
    fraction,
    mu,
    beta2=0.0,
    power_iters=1,
    rank_multiple_of=1,
    eps,
    weight_decay,
    key=None,
    replica_axis_name,
    adjust_lr="spectral_norm",
    selection_axis="shorter",
    selection_shards=1,
    adam_b1,
    adam_b2,
    use_gram_newton_schulz=False,
    use_symmetric_kernels=False,
    polar_dtype: PolarDType = "float32",
):
    if not 0 < fraction <= 1 or not 0 <= mu <= 1 or not 0 <= beta2 < 1:
        raise ValueError(
            "fraction must be in (0, 1], mu in [0, 1], and beta2 in [0, 1)."
        )
    if not 0 < eps < math.inf or adjust_lr not in ("spectral_norm", "rms_norm", None):
        raise ValueError("Expected finite positive eps and a supported adjust_lr.")
    if selection_axis not in ("rows", "columns", "shorter"):
        raise ValueError("selection_axis must be rows, columns or shorter.")
    if not (0 <= adam_b1 < 1 and 0 <= adam_b2 < 1):
        raise ValueError("Adam fallback betas must be in [0, 1).")
    validate_dimension("selection_shards", selection_shards)
    validate_dimension("power_iters", power_iters)
    validate_dimension("rank_multiple_of", rank_multiple_of)

    if polar_dtype not in ("float32", "float16"):
        raise ValueError("polar_dtype must be float32 or float16.")

    def polar(x):
        return dion_polar(
            x,
            eps,
            use_gram=use_gram_newton_schulz,
            kernels=use_symmetric_kernels,
            dtype=polar_dtype,
        )

    def init(params):
        _require_trainable_tree(
            params, caller=f"dion{variant}" if variant > 1 else "dion"
        )
        leaves, tree = jax.tree.flatten(params)
        bases = []
        if variant == 1:
            shapes = []
            for p in leaves:
                dim = min(p.shape)
                rank = min(
                    dim, rank_multiple_of * math.ceil(fraction * dim / rank_multiple_of)
                )
                shapes.append((dim, rank))
            bases = normal_sketches(_fresh_prng_key(key), shapes)
        states = []
        for i, p in enumerate(leaves):
            if jnp.issubdtype(p.dtype, jnp.complexfloating) or min(p.shape[-2:]) == 0:
                raise ValueError("Dion requires nonempty real matrices.")
            momentum = jnp.zeros_like(p, dtype=jnp.float32)
            if variant == 1:
                basis = place_factor(
                    bases[i],
                    p,
                    0 if p.shape[0] < p.shape[1] else 1,
                    None,
                )
                states.append(_LowRankState(momentum, basis))
                continue
            variance = None
            if variant == 3:
                variance = jnp.zeros(
                    p.shape[:-1],
                    jnp.float32,
                    device=factor_sharding(p, *range(p.ndim - 1)),
                )
            states.append(_SelectedState(momentum, variance))
        return tree.unflatten(states)

    @auto_partition_matrix_update
    def update(updates, state, params=None):
        leaves, tree = jax.tree.flatten(updates)
        out, states = [], []
        for g, (m, a) in zip(leaves, tree.flatten_up_to(state), strict=True):
            grad = g.astype(jnp.float32)
            if variant == 1:
                u, new = _low_rank(m, grad, a, mu, eps, power_iters, replica_axis_name)
            else:

                def step(m, g, v):
                    return _selected(
                        m,
                        g,
                        v,
                        fraction,
                        mu,
                        beta2,
                        polar,
                        selection_axis,
                        selection_shards,
                    )

                for _ in grad.shape[:-2]:
                    step = jax.vmap(step, in_axes=(0, 0, None if a is None else 0))
                u, new = step(m, _average(grad, replica_axis_name), a)
            rows, cols = g.shape[-2:]
            scale = (
                math.sqrt(rows / cols)
                if adjust_lr == "spectral_norm"
                else (
                    0.2 * math.sqrt(max(rows, cols)) if adjust_lr == "rms_norm" else 1.0
                )
            )
            out.append(u * scale)
            states.append(new)
        return tree.unflatten(out), tree.unflatten(states)

    def labels(p):
        return _map_default_matrix_leaf(
            p,
            lambda x: (
                "matrix" if (x.ndim == 2 or (variant != 1 and x.ndim > 2)) else "adam"
            ),
            excluded_value="adam",
        )

    adam = scale_by_adam(b1=adam_b1, b2=adam_b2, eps=eps, mu_dtype=jnp.float32)
    if replica_axis_name is not None:
        adam = optax.chain(
            optax.stateless(lambda g, p: jax.lax.pmean(g, replica_axis_name)), adam
        )
    directions = optax.partition(
        {"matrix": optax.GradientTransformation(init, update), "adam": adam}, labels
    )
    transforms = [directions]
    if weight_decay:
        transforms.append(_add_decayed_weights(weight_decay))
    return optax.chain(*transforms, optax.scale_by_learning_rate(learning_rate))


def dion(
    learning_rate: optax.ScalarOrSchedule = 0.01,
    *,
    rank_fraction: float = 0.25,
    mu: float = 0.95,
    power_iters: int = 1,
    rank_multiple_of: int = 1,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    key: jax.Array | None = None,
    replica_axis_name: str | tuple[str, ...] | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
) -> optax.GradientTransformation:
    """Apply Dion with FP32 error feedback and reduced Householder QR.

    The shorter matrix axis determines the rank. Each power iteration averages
    two thin factors over a bound data replica axis when that costs less than
    averaging the gradient. Pass local gradients on that axis, or leave it
    unset for ordinary global JAX arrays. Other leaves use AdamW.
    """
    return _dion(
        learning_rate,
        variant=1,
        fraction=rank_fraction,
        mu=mu,
        power_iters=power_iters,
        rank_multiple_of=rank_multiple_of,
        eps=eps,
        weight_decay=weight_decay,
        key=key,
        replica_axis_name=replica_axis_name,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
    )


def dion2(
    learning_rate: optax.ScalarOrSchedule = 0.01,
    *,
    fraction: float = 0.25,
    ef_decay: float = 0.95,
    selection_axis: Literal["rows", "columns", "shorter"] = "shorter",
    selection_shards: int = 1,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm",
    replica_axis_name: str | tuple[str, ...] | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
) -> optax.GradientTransformation:
    """Apply FP32 Polar Express to the largest L1 slices on the shorter axis.

    Leading dimensions batch independent matrices. Each selected slice retains
    an ef_decay fraction of its accumulated gradient. Set selection_axis to the
    sharded axis and selection_shards to its partition count for shard-local
    selection. A single selection shard gives exact global top-k. Vectors use AdamW.
    """
    return _dion(
        learning_rate,
        variant=2,
        fraction=fraction,
        mu=ef_decay,
        selection_axis=selection_axis,
        selection_shards=selection_shards,
        eps=eps,
        weight_decay=weight_decay,
        replica_axis_name=replica_axis_name,
        adjust_lr=adjust_lr,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
    )


def dion3(
    learning_rate: optax.ScalarOrSchedule = 0.01,
    *,
    fraction: float = 0.25,
    mu: float = 0.95,
    muon_beta2: float = 0.95,
    selection_shards: int = 1,
    use_gram_newton_schulz: bool = True,
    use_symmetric_kernels: bool = True,
    polar_dtype: PolarDType = "float32",
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm",
    replica_axis_name: str | tuple[str, ...] | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
) -> optax.GradientTransformation:
    """Apply Dion3 (NorDion2) with global L1 row selection.

    mu damps the selected momentum rows. muon_beta2 controls their per-neuron
    variance. The update preserves its Frobenius norm after normalization.
    Set selection_shards to the number of row partitions for shard-local top-k.
    Rectangular selections use restarted Gram Newton–Schulz by default. Eligible
    CUDA matrices use triangular GEMMs. Set use_gram_newton_schulz=False for
    the standard Dion2 polar or use_symmetric_kernels=False for dense products.
    polar_dtype controls polynomial storage. Both precisions accumulate in FP32.
    """
    return _dion(
        learning_rate,
        variant=3,
        use_gram_newton_schulz=use_gram_newton_schulz,
        use_symmetric_kernels=use_symmetric_kernels,
        polar_dtype=polar_dtype,
        fraction=fraction,
        mu=mu,
        beta2=muon_beta2,
        selection_axis="rows",
        selection_shards=selection_shards,
        eps=eps,
        weight_decay=weight_decay,
        replica_axis_name=replica_axis_name,
        adjust_lr=adjust_lr,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
    )
