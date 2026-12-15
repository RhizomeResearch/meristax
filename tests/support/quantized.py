"""Settings, forward passes and checks for tests of quantized models."""

from __future__ import annotations

from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np

from meristax.multimodal.models.embeddinggemma2.audio import (
    AudioAttention,
    AudioRelPositionalEncoding,
)
from meristax.quantize import WeightPTQConfig
from meristax.quantize._paths import node_at


def ptq_config(**kwargs: Any) -> WeightPTQConfig:
    """Return settings that also select layers as small as those of the test models."""
    return WeightPTQConfig(min_in_features=1, **kwargs)


class AudioAttentions(eqx.Module):
    """Stack of attention layers that also multiply their queries with a position table.

    Each token of the ``(tokens, 8)`` inputs attends to itself and the two before it.
    """

    blocks: tuple[AudioAttention, ...]

    def __init__(self, key: jax.Array):
        self.blocks = tuple(
            AudioAttention(8, 2, chunk_size=4, context_left=3, key=key)
            for _ in range(2)
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        first = self.blocks[0]
        table = AudioRelPositionalEncoding(8, first.context_size).table
        # Row ``t`` of a chunk ends at entry ``t + 2`` of its context.
        ends = jnp.arange(first.chunk_size)[:, None] + first.max_past_horizon
        distance = ends - jnp.arange(first.context_size)
        num_chunks = -(-len(x) // first.chunk_size)
        allowed = jnp.broadcast_to(
            (distance >= 0) & (distance < 3), (num_chunks, *distance.shape)
        )
        for block in self.blocks:
            x = block(x, table, allowed, inference=True)
        return x


@eqx.filter_jit
def forward_between(model: Any, x: jax.Array) -> jax.Array:
    """Replace the values that pass between blocks, so they cannot run one by one.

    The *model* applies its argument ``between`` to them.
    """
    return jax.vmap(lambda x: model(x, between=lambda x: x + 0))(x)


def assert_same_arrays(actual: Any, expected: Any, **tolerance: float) -> None:
    """Compare two pytrees, exactly unless ``rtol`` or ``atol`` is given."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    compare = np.testing.assert_array_equal
    if tolerance:
        compare = partial(np.testing.assert_allclose, **tolerance)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if eqx.is_array(a):
            compare(a, b)


def weight_formats(model: eqx.Module) -> dict[str, str]:
    """Return the format of each quantized weight by path."""
    leaves = lignax.quantizer_health(model, include_qarray=True)["per_leaf"]
    weights = {path: node_at(model, path) for path in leaves if path.endswith("weight")}
    return {path: weight.encoding.format.name for path, weight in weights.items()}
