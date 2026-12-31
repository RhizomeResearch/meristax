"""Transformer blocks for image grids and paired token sequences."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from meristax.core._prng import fold_in_for_mode, split_optional_key
from meristax.core.layers.attention import CrossAttention
from meristax.core.layers.ffn import Mlp
from meristax.core.layers.norm import layer_norm
from meristax.core.layers.rotary import RotaryFactors
from meristax.core.layers.weight_init import init_weights
from meristax.vision.layers.posemb import VisionRoPE


class ViTDetBlock(eqx.Module):
    """Pre-norm transformer block that attends globally or within square windows.

    The block partitions its own windows and computes its own RoPE grid, so that
    every block sits in one flat list and global and windowed blocks can use
    different grids.
    """

    norm1: eqx.nn.LayerNorm
    attn: CrossAttention
    norm2: eqx.nn.LayerNorm
    mlp: Mlp
    rope: VisionRoPE
    window_size: int = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_features: int,
        *,
        key: PRNGKeyArray,
        window_size: int,
        rope_grid: int,
    ):
        key_attn, key_mlp = jr.split(key)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.attn = init_weights(
            CrossAttention(dim, num_heads, key=key_attn), "timm", key=key_attn
        )
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.mlp = Mlp(
            dim,
            hidden_dim=mlp_features,
            act_layer="exactgelu",
            weight_init="timm",
            key=key_mlp,
        )
        self.rope = VisionRoPE(
            "mode",
            dim=dim,
            num_heads=num_heads,
            freqs_for="lang",
            theta=10000,
            pt_seq_len=rope_grid,
        )
        self.window_size = window_size

    def _forward(
        self,
        x: Float[Array, "tokens dim"],
        rotary: RotaryFactors,
        *,
        key: PRNGKeyArray | None,
        inference: bool,
    ) -> Float[Array, "tokens dim"]:
        key_attn, key_mlp = split_optional_key(key, 2, inference=inference)
        normed = layer_norm(self.norm1, x)
        x = x + self.attn(
            normed,
            normed,
            rotary=rotary,
            key_rotary=rotary,
            key=key_attn,
            inference=inference,
        )
        return x + self.mlp(layer_norm(self.norm2, x), key_mlp, inference=inference)

    def __call__(
        self,
        x: Float[Array, "dim grid grid"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
    ) -> Float[Array, "dim grid grid"]:
        dim, grid, width = x.shape
        if width != grid or (self.window_size and grid % self.window_size):
            raise ValueError(
                "ViTDetBlock requires a square grid tiled by whole windows."
            )
        if self.window_size == 0:
            rotary = self.rope.width_first_factors(grid)
            out = self._forward(
                rearrange(x, "c h w -> (h w) c"),
                rotary,
                key=key,
                inference=inference,
            )
            return jnp.moveaxis(out.reshape(grid, grid, dim), -1, 0)

        rotary = self.rope.width_first_factors(self.window_size)
        tokens = rearrange(
            x,
            "c (m h) (n w) -> (m n) (h w) c",
            h=self.window_size,
            w=self.window_size,
        )

        def one_window(window: jax.Array, index: jax.Array) -> jax.Array:
            # Each window draws its own dropout masks.
            window_key = fold_in_for_mode(key, index, inference=inference)
            return self._forward(window, rotary, key=window_key, inference=inference)

        out = jax.vmap(one_window)(tokens, jnp.arange(tokens.shape[0]))
        return rearrange(
            out,
            "(m n) (h w) c -> c (m h) (n w)",
            m=grid // self.window_size,
            n=grid // self.window_size,
            h=self.window_size,
            w=self.window_size,
        )


class TwoWayBlock(eqx.Module):
    """Post-norm block updating prompt tokens from the image and back.

    Position encodings go on the queries and the keys of each attention. The
    first block's self-attention takes no position encoding and adds no residual.
    """

    attn: CrossAttention
    norm1: eqx.nn.LayerNorm
    cross_attn: tuple[CrossAttention, CrossAttention]
    norm2: eqx.nn.LayerNorm
    mlp: Mlp
    norm3: eqx.nn.LayerNorm
    norm4: eqx.nn.LayerNorm
    use_token_position: bool = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_features: int,
        *,
        key: PRNGKeyArray,
        use_token_position: bool,
    ):
        key_attn, key_to_image, key_to_token, key_mlp = jr.split(key, 4)
        self.attn = CrossAttention(dim, num_heads, key=key_attn)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.cross_attn = (
            CrossAttention(dim, num_heads, internal_dim=dim // 2, key=key_to_image),
            CrossAttention(dim, num_heads, internal_dim=dim // 2, key=key_to_token),
        )
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.mlp = Mlp(dim, hidden_dim=ffn_features, act_layer="relu", key=key_mlp)
        self.norm3 = eqx.nn.LayerNorm(dim)
        self.norm4 = eqx.nn.LayerNorm(dim)
        self.use_token_position = use_token_position

    def __call__(
        self,
        tokens: Float[Array, "tokens dim"],
        image: Float[Array, "keys dim"],
        token_pos: Float[Array, "tokens dim"],
        image_pos: Float[Array, "keys dim"],
        valid: Bool[Array, " tokens"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
    ) -> tuple[Float[Array, "tokens dim"], Float[Array, "keys dim"]]:
        key_attn, key_to_image, key_to_token, key_mlp = split_optional_key(
            key, 4, inference=inference
        )
        if self.use_token_position:
            positioned = tokens + token_pos
            tokens = layer_norm(
                self.norm1,
                tokens
                + self.attn(
                    positioned,
                    positioned,
                    values=tokens,
                    key_mask=valid,
                    key=key_attn,
                    inference=inference,
                ),
            )
        else:
            tokens = layer_norm(
                self.norm1,
                self.attn(
                    tokens, tokens, key_mask=valid, key=key_attn, inference=inference
                ),
            )
        token_to_image, image_to_token = self.cross_attn
        tokens = layer_norm(
            self.norm2,
            tokens
            + token_to_image(
                tokens + token_pos,
                image + image_pos,
                values=image,
                key=key_to_image,
                inference=inference,
            ),
        )
        tokens = layer_norm(
            self.norm3, tokens + self.mlp(tokens, key_mlp, inference=inference)
        )
        attended = image_to_token(
            image + image_pos,
            tokens + token_pos,
            values=tokens,
            key_mask=valid,
            key=key_to_token,
            inference=inference,
        )
        return tokens, layer_norm(self.norm4, image + attended)


class TwoWayTransformer(eqx.Module):
    """Alternate token-to-image and image-to-token attention, ending with a token update."""

    blocks: tuple[TwoWayBlock, ...]
    cross_attn: CrossAttention
    norm: eqx.nn.LayerNorm

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_features: int,
        depth: int,
        *,
        key: PRNGKeyArray,
    ):
        key_blocks, key_final = jr.split(key)
        self.blocks = tuple(
            TwoWayBlock(
                dim,
                num_heads,
                ffn_features,
                use_token_position=index > 0,
                key=block_key,
            )
            for index, block_key in enumerate(jr.split(key_blocks, depth))
        )
        self.cross_attn = CrossAttention(
            dim, num_heads, internal_dim=dim // 2, key=key_final
        )
        self.norm = eqx.nn.LayerNorm(dim)

    def __call__(
        self,
        tokens: Float[Array, "tokens dim"],
        image: Float[Array, "keys dim"],
        image_pos: Float[Array, "keys dim"],
        valid: Bool[Array, " tokens"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
    ) -> tuple[Float[Array, "tokens dim"], Float[Array, "keys dim"]]:
        """Return the updated tokens and image; the input tokens are the positions."""
        key_final, *block_keys = split_optional_key(
            key, len(self.blocks) + 1, inference=inference
        )
        token_pos = tokens
        for block, block_key in zip(self.blocks, block_keys):
            tokens, image = block(
                tokens,
                image,
                token_pos,
                image_pos,
                valid,
                key=block_key,
                inference=inference,
            )
        attended = self.cross_attn(
            tokens + token_pos,
            image + image_pos,
            values=image,
            key=key_final,
            inference=inference,
        )
        return layer_norm(self.norm, tokens + attended), image
