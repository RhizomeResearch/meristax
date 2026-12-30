"""ViTDet trunk and tri-neck of SAM 3.1."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_optional_key
from meristax.core.layers.norm import layer_norm
from meristax.vision.layers.pyramid import FeaturePyramid
from meristax.vision.layers.transformer import ViTDetBlock
from meristax.vision.models.sam3._reference_init import trunc_normal


class ImageFeatures(eqx.Module):
    """Feature pyramids of one image, each ordered from high to low resolution."""

    detector: tuple[jax.Array, jax.Array, jax.Array]
    interactive: tuple[jax.Array, jax.Array, jax.Array]
    propagation: tuple[jax.Array, jax.Array, jax.Array]


class ViTDetTrunk(eqx.Module):
    """Vision transformer with windowed blocks and a few global blocks.

    The learned position table covers one window's worth of tokens and is tiled
    over the grid at run time, so fine-tuning updates a single copy of it.
    """

    patch_embed: eqx.nn.Conv2d
    pos_embed: Float[Array, "tokens embed_dim"]
    ln_pre: eqx.nn.LayerNorm
    blocks: tuple[ViTDetBlock, ...]
    patch_size: int = eqx.field(static=True)
    table_size: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        in_channels: int,
        img_size: int,
        patch_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_features: int,
        window_size: int,
        global_blocks: tuple[int, ...],
    ):
        grid = img_size // patch_size
        if img_size % patch_size != 0 or grid % window_size != 0:
            raise ValueError(
                f"img_size {img_size} must divide into patches of {patch_size} and "
                f"then into windows of {window_size} tokens."
            )
        key_patch, key_pos, *key_blocks = jr.split(key, depth + 2)
        self.patch_embed = eqx.nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            use_bias=False,
            key=key_patch,
        )
        self.pos_embed = trunc_normal(key_pos, (window_size**2, embed_dim))
        self.ln_pre = eqx.nn.LayerNorm(embed_dim)
        self.blocks = tuple(
            ViTDetBlock(
                embed_dim,
                num_heads,
                mlp_features,
                window_size=0 if index in global_blocks else window_size,
                rope_grid=window_size,
                key=block_key,
            )
            for index, block_key in enumerate(key_blocks)
        )
        self.patch_size = patch_size
        self.table_size = window_size

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
        checkpoint: bool = False,
    ) -> Float[Array, "embed_dim grid grid"]:
        """Run the trunk; ``checkpoint`` rematerializes each block under autodiff."""
        patches = self.patch_embed(x)
        dim, grid, _ = patches.shape
        table = self.pos_embed.astype(patches.dtype).reshape(
            self.table_size, self.table_size, dim
        )
        repeats = grid // self.table_size
        table = jnp.tile(table, (repeats, repeats, 1))
        tokens = rearrange(patches, "c h w -> (h w) c") + table.reshape(
            grid * grid, dim
        )
        tokens = layer_norm(self.ln_pre, tokens)
        out = jnp.moveaxis(tokens.reshape(grid, grid, dim), -1, 0)
        block_keys = split_optional_key(key, len(self.blocks), inference=inference)
        for block, block_key in zip(self.blocks, block_keys):
            run = eqx.filter_checkpoint(block) if checkpoint else block
            out = run(out, key=block_key, inference=inference)
        return out


class TriNeck(eqx.Module):
    """One feature pyramid each for the detector, interactive head and tracker."""

    detector: FeaturePyramid
    interactive: FeaturePyramid
    propagation: FeaturePyramid

    def __init__(self, in_channels: int, out_channels: int, *, key: PRNGKeyArray):
        # The reference deep-copies the detector pyramid into the other two
        # (necks.py lines 215-216) and redraws none, so all three start identical.
        self.detector = FeaturePyramid(in_channels, out_channels, key=key)
        self.interactive = FeaturePyramid(in_channels, out_channels, key=key)
        self.propagation = FeaturePyramid(in_channels, out_channels, key=key)

    def __call__(self, x: Float[Array, "channels grid grid"]) -> ImageFeatures:
        return ImageFeatures(
            detector=self.detector(x),
            interactive=self.interactive(x),
            propagation=self.propagation(x),
        )


__all__ = ["ImageFeatures"]
