"""Dynamic coordinate classification for selected people."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.random import split

from meristax.core.ops import softmax
from meristax.vision.layers.attention import SkeletonAttention
from meristax.vision.layers.batch_norm import (
    BatchNormCall,
    ChannelBatchNorm,
    FrozenBatchNorm,
)


class CoordinateClassifier(eqx.Module):
    _has_computed_tables = True
    pose_to_kpts_fc: eqx.nn.Linear
    pose_to_kpts_bn: FrozenBatchNorm | ChannelBatchNorm
    gau: SkeletonAttention
    x_fc: eqx.nn.Linear
    y_fc: eqx.nn.Linear
    sigma_fc: eqx.nn.Linear
    bins: tuple[int, int] = eqx.field(static=True)

    def __init__(self, in_features, dim, bins, *, key):
        a, b, c, d, e = split(key, 5)
        self.pose_to_kpts_fc = eqx.nn.Linear(in_features, 17 * dim, key=a)
        self.pose_to_kpts_bn = FrozenBatchNorm(17 * dim)
        self.gau = SkeletonAttention(dim, num_keypoints=17, key=b)
        self.x_fc = eqx.nn.Linear(128, dim, key=c)
        self.y_fc = eqx.nn.Linear(128, dim, key=d)
        self.sigma_fc = eqx.nn.Linear(in_features, 17, key=e)
        self.bins = bins

    @property
    def inv_dim_t(self):
        return 1 / (300.0 ** (jnp.arange(64, dtype=jnp.float32) / 64))

    def __call__(self, vectors, boxes, grids, call, *, training=False, valid=None):
        vectors = vectors.astype(jnp.float32)
        h = vectors @ self.pose_to_kpts_fc.weight.T + self.pose_to_kpts_fc.bias
        h = call.apply(self.pose_to_kpts_bn, h.T, token_valid=valid).T
        features = self.gau(h.reshape(len(vectors), 17, -1))
        center = (boxes[:, :2] + boxes[:, 2:]) * 0.5 - grids
        size = jnp.maximum(boxes[:, 2:] - boxes[:, :2], 16) * 1.25

        def axis(i, fc):
            bins = center[:, i, None] + size[:, i, None] * jnp.linspace(
                -0.5, 0.5, self.bins[i]
            )
            angles = bins[..., None] * self.inv_dim_t
            encoded = (
                jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), axis=-1)
                @ fc.weight.T
                + fc.bias
            )
            probs = softmax(
                jnp.clip(features @ encoded.swapaxes(1, 2), -50, 50), axis=-1
            )
            return (
                (probs * bins[:, None]).sum(-1) + grids[:, i, None],
                probs,
                bins + grids[:, i, None],
            )

        x, px, bx = axis(0, self.x_fc)
        y, py, by = axis(1, self.y_fc)
        xy = jnp.stack((x, y), axis=-1)
        if not training:
            return xy
        scales = jnp.maximum(
            0.001,
            0.1 * jax.nn.sigmoid(vectors @ self.sigma_fc.weight.T + self.sigma_fc.bias),
        )
        return xy, px, py, bx, by, scales

    def decode_selected(self, vectors, boxes, grids, valid):
        """Bound decoding memory and skip tiles containing only NMS padding."""
        count = len(valid)
        tile = min(16, count)

        def pack(array):
            padding = [(0, -count % tile)] + [(0, 0)] * (array.ndim - 1)
            return jnp.pad(array, padding).reshape(-1, tile, *array.shape[1:])

        def decode_tile(data):
            features, boxes, grids, valid = data
            return jax.lax.cond(
                valid.any(),
                lambda: self(features, boxes, grids, BatchNormCall()),
                lambda: jnp.zeros((tile, 17, 2), jnp.float32),
            )

        tiles = tuple(map(pack, (vectors, boxes, grids, valid)))
        return jax.lax.map(decode_tile, tiles).reshape(-1, 17, 2)[:count]
