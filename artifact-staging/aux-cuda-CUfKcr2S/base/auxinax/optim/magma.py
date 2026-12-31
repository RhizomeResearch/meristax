import math
from functools import partial

import jax
import jax.numpy as jnp

from auxinax.utils import _is_aux_leaf, _map_with_keys, _shared_prng_key, dist_reduce


def validate_magma_args(p: float, tau: float) -> None:
    """Validate Magma constructor arguments before they enter JAX control flow."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"magma_p must be in [0, 1], got {p!r}.")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"magma_tau must be finite and positive, got {tau!r}.")


def _block_cosine(gradient, moment, axis_name):
    dtype = jnp.result_type(gradient.dtype, moment.dtype, jnp.float32)

    def magnitude(x):
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            return jnp.maximum(jnp.abs(x.real), jnp.abs(x.imag))
        return jnp.abs(x)

    # Rescaling each vector preserves the cosine. Its derivative is independent
    # of the scale, including at ties for the largest component.
    magnitudes = tuple(magnitude(jax.lax.stop_gradient(x)) for x in (gradient, moment))
    scales = jnp.stack([jnp.max(x, initial=0) for x in magnitudes])
    scales = dist_reduce(scales, axis_name, "max").astype(
        jnp.result_type(scales, jnp.float32)
    )
    # Keep reciprocals normal even when the largest input is near finfo.max.
    scales = jnp.minimum(
        jnp.where(scales > 0, scales, 1), 1.0 / jnp.finfo(scales.dtype).tiny
    )
    g, m = gradient.astype(dtype) / scales[0], moment.astype(dtype) / scales[1]
    products = ((g.conj() * m).real, (g.conj() * g).real, (m.conj() * m).real)
    sums = jnp.stack([jnp.sum(x) for x in products])
    dot, g_sq, m_sq = dist_reduce(sums, axis_name, "sum")
    norm = jnp.sqrt(g_sq) * jnp.sqrt(m_sq)
    return jnp.clip(dot / jnp.where(norm > 0, norm, 1), -1, 1)


@partial(jax.jit, static_argnames=("axis_name",))
def _mask_block(g, mu, delta, score, keep, tau, axis_name):
    cosine = _block_cosine(g, mu, axis_name).astype(jnp.float32)
    score = 0.9 * score + 0.1 * jax.nn.sigmoid(cosine / tau)
    return jnp.where(keep, score * delta, 0).astype(delta.dtype), score


def apply_magma_internal(
    raw_gradients,
    first_moments,
    base_updates,
    magma_s_prev,
    key,
    p=0.5,
    tau=2.0,
    axis_name=None,
):
    """
    Computes Momentum-aligned gradient masking (Magma) internally.
    Enforces strict structural preservation by processing flattened leaves.

    Args:
        raw_gradients: The raw gradients from the current step.
        first_moments: The first moments (e.g., from Adam/EMA).
        base_updates: The proposed base updates before masking.
        magma_s_prev: The previous Magma scores.
        key: A PRNG key for generating Bernoulli masks.
        p: Probability of retaining a block update (default: 0.5).
        tau: The temperature parameter for the sigmoid (default: 2.0).
        axis_name: Optional axis name for pmap/sharding.

    Returns:
        A tuple of (magma_updates, new_magma_s) where magma_updates are the
        masked base updates and new_magma_s are the updated EMA scores.

    Reference:
        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.
    """
    leaves_g, treedef = jax.tree.flatten(raw_gradients, is_leaf=_is_aux_leaf)

    def flatten_matching(tree, name):
        leaves, tree_treedef = jax.tree.flatten(tree, is_leaf=_is_aux_leaf)
        if tree_treedef != treedef:
            raise ValueError(
                "Magma input trees must have matching structures; "
                f"`{name}` does not match `raw_gradients`."
            )
        return leaves

    leaves_mu = flatten_matching(first_moments, "first_moments")
    leaves_delta = flatten_matching(base_updates, "base_updates")
    leaves_s = flatten_matching(magma_s_prev, "magma_s_prev")

    subkeys = jax.random.split(_shared_prng_key(key, axis_name), len(leaves_g))
    masks = _map_with_keys(lambda k: jax.random.bernoulli(k, p), subkeys)

    new_delta_leaves = []
    new_s_leaves = []

    for g, mu, delta, s_prev, keep in zip(
        leaves_g, leaves_mu, leaves_delta, leaves_s, masks
    ):
        if _is_aux_leaf(g) or _is_aux_leaf(mu) or _is_aux_leaf(delta):
            new_delta_leaves.append(delta)
            new_s_leaves.append(s_prev)
            continue

        delta_magma, s_new = _mask_block(g, mu, delta, s_prev, keep, tau, axis_name)
        new_delta_leaves.append(delta_magma)
        new_s_leaves.append(s_new)

    magma_updates = jax.tree.unflatten(treedef, new_delta_leaves)
    new_magma_s = jax.tree.unflatten(treedef, new_s_leaves)

    return magma_updates, new_magma_s
