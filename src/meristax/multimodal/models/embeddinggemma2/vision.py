"""Variable-aspect (NaFlex) Gemma 4 vision tower for EmbeddingGemma 2."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, UInt8

from meristax.core._prng import split_optional_key
from meristax.core.layers._apply import _apply_linear, _layer_compute_dtype
from meristax.core.layers._quantize import AttentionActQuant, QuantScaleBridges
from meristax.core.layers.attention import (
    AttentionImplementation,
    _check_cudnn_act_quant,
    _check_implementation,
    _fused_attention,
    chunked_attention,
)
from meristax.core.layers.norm import rms_norm
from meristax.core.layers.rotary import RotaryFactors, apply_rotary
from meristax.core.parameters import tagged
from meristax.core.paths import static_table
from meristax.registry import register_model

from .text import _check_checkpoint_flag, _check_inference_flag, _check_not_float16

if TYPE_CHECKING:
    from meristax.finetune.config import FeatureSpec

__all__ = ["EmbeddingGemma2VisionTower"]


class VisionAxialRotaryEmbedding(eqx.Module):
    """Leaf-free axial 2D RoPE frequency generator for Gemma 4 vision."""

    _has_computed_tables = True

    head_dim: int = eqx.field(static=True)
    theta: float = eqx.field(static=True)

    def __init__(self, head_dim: int, theta: float = 100.0) -> None:
        if head_dim <= 0 or head_dim % 4 != 0:
            raise ValueError(
                f"Vision RoPE head_dim must be a positive multiple of 4, got {head_dim}."
            )
        if theta <= 0:
            raise ValueError(f"Vision RoPE theta must be positive, got {theta}.")
        self.head_dim = head_dim
        self.theta = float(theta)

    @static_table
    def inv_freq(self) -> jax.Array:
        spatial_dim = self.head_dim // 2
        return 1.0 / (
            self.theta
            ** (jnp.arange(0, spatial_dim, 2, dtype=jnp.float32) / float(spatial_dim))
        )

    def factors(
        self, pixel_position_ids: Int[Array, "N 2"]
    ) -> tuple[RotaryFactors, RotaryFactors]:
        pos = pixel_position_ids.astype(jnp.float32)
        inv = self.inv_freq
        freqs_x = pos[:, 0:1] * inv[None, :]
        freqs_y = pos[:, 1:2] * inv[None, :]
        angles_x = jnp.concatenate((freqs_x, freqs_x), axis=-1)
        angles_y = jnp.concatenate((freqs_y, freqs_y), axis=-1)
        return (
            RotaryFactors(
                sin=jnp.sin(angles_x), cos=jnp.cos(angles_x), layout="split_half"
            ),
            RotaryFactors(
                sin=jnp.sin(angles_y), cos=jnp.cos(angles_y), layout="split_half"
            ),
        )

    def apply(
        self,
        x: jax.Array,
        factors: tuple[RotaryFactors, RotaryFactors],
    ) -> jax.Array:
        spatial_dim = self.head_dim // 2
        fx, fy = factors
        x0 = apply_rotary(x[..., :spatial_dim], fx, sequence_axis=-2)
        x1 = apply_rotary(x[..., spatial_dim:], fy, sequence_axis=-2)
        return jnp.concatenate((x0, x1), axis=-1)


class VisionMLP(eqx.Module):
    """GeGLU feed-forward network (approximate GeLU)."""

    gate: eqx.nn.Linear
    up: eqx.nn.Linear
    down: eqx.nn.Linear

    def __init__(
        self,
        dim: int,
        intermediate_size: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3 = jr.split(key, 3)
        self.gate = eqx.nn.Linear(dim, intermediate_size, use_bias=False, key=k1)
        self.up = eqx.nn.Linear(dim, intermediate_size, use_bias=False, key=k2)
        self.down = eqx.nn.Linear(intermediate_size, dim, use_bias=False, key=k3)

    def _quant_scale_bridges(self) -> QuantScaleBridges:
        return (("up", ("down",), None),)

    def __call__(
        self,
        x: Float[Array, "N D"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "N D"]:
        g = _apply_linear(
            self.gate, x, key=key, inference=inference, valid_mask=valid_mask, site=0
        )
        u = _apply_linear(
            self.up, x, key=key, inference=inference, valid_mask=valid_mask, site=1
        )
        h = jax.nn.gelu(g, approximate=True) * u
        return _apply_linear(
            self.down, h, key=key, inference=inference, valid_mask=valid_mask, site=2
        )


class VisionAttention(eqx.Module):
    """Bidirectional vision attention supporting XLA chunked and cuDNN fused paths."""

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    v: eqx.nn.Linear
    proj: eqx.nn.Linear
    q_norm: eqx.nn.RMSNorm
    k_norm: eqx.nn.RMSNorm
    v_norm: eqx.nn.RMSNorm
    act_quant: AttentionActQuant | None
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    attention_chunk_size: int = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        attention_chunk_size: int = 630,
        implementation: AttentionImplementation = "xla",
        key: PRNGKeyArray,
    ) -> None:
        _check_implementation(implementation)
        kq, kk, kv, kp = jr.split(key, 4)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attention_chunk_size = attention_chunk_size
        self.implementation = implementation

        self.q = eqx.nn.Linear(dim, num_heads * head_dim, use_bias=False, key=kq)
        self.k = eqx.nn.Linear(dim, num_heads * head_dim, use_bias=False, key=kk)
        self.v = eqx.nn.Linear(dim, num_heads * head_dim, use_bias=False, key=kv)
        self.proj = eqx.nn.Linear(num_heads * head_dim, dim, use_bias=False, key=kp)

        self.q_norm = eqx.nn.RMSNorm(
            head_dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.k_norm = eqx.nn.RMSNorm(
            head_dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.v_norm = eqx.nn.RMSNorm(
            head_dim, eps=rms_norm_eps, use_weight=False, use_bias=False
        )
        self.act_quant = None

    def __call__(
        self,
        x: Float[Array, "N D"],
        valid: Bool[Array, " N"],
        rope: VisionAxialRotaryEmbedding,
        rotary_factors: tuple[RotaryFactors, RotaryFactors],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "N D"]:
        seq_len = x.shape[0]
        q = _apply_linear(
            self.q, x, key=key, inference=inference, valid_mask=valid[:, None], site=0
        )
        k = _apply_linear(
            self.k, x, key=key, inference=inference, valid_mask=valid[:, None], site=1
        )
        v = _apply_linear(
            self.v, x, key=key, inference=inference, valid_mask=valid[:, None], site=2
        )

        q = jnp.swapaxes(q.reshape(seq_len, self.num_heads, self.head_dim), 0, 1)
        k = jnp.swapaxes(k.reshape(seq_len, self.num_heads, self.head_dim), 0, 1)
        v = jnp.swapaxes(v.reshape(seq_len, self.num_heads, self.head_dim), 0, 1)

        q = rope.apply(rms_norm(self.q_norm, q), rotary_factors)
        k = rope.apply(rms_norm(self.k_norm, k), rotary_factors)
        v = rms_norm(self.v_norm, v)

        if self.implementation == "cudnn":
            _check_cudnn_act_quant(self.act_quant)
            # cuDNN uses 4-byte contiguous-prefix sequence lengths (matching NaFlex
            # tail padding) instead of materializing an (H, N, N) dense mask.
            valid_len = jnp.sum(valid.astype(jnp.int32))
            attn_out = _fused_attention(
                q,
                k,
                v,
                scale=1.0,
                key_value_seq_lengths=valid_len,
                implementation="cudnn",
            )
        else:
            attn_out = chunked_attention(
                q,
                k,
                v,
                query_valid=valid[None, :, None],
                key_valid=valid[None, :, None],
                allowed=valid[None, None, :],
                chunk_size=self.attention_chunk_size,
                scale=1.0,
                inference=inference,
                act_quant=self.act_quant,
            )

        merged = jnp.swapaxes(attn_out, 0, 1).reshape(seq_len, -1)
        return _apply_linear(
            self.proj,
            merged,
            key=key,
            inference=inference,
            valid_mask=valid[:, None],
            site=3,
        )


class VisionBlock(eqx.Module):
    """Single Gemma 4 vision encoder layer with per-block padded-token zeroing."""

    norm1: eqx.nn.RMSNorm
    post_attn_norm: eqx.nn.RMSNorm
    norm2: eqx.nn.RMSNorm
    post_mlp_norm: eqx.nn.RMSNorm
    attn: VisionAttention
    mlp: VisionMLP

    def __init__(
        self,
        dim: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        attention_chunk_size: int = 630,
        implementation: AttentionImplementation = "xla",
        key: PRNGKeyArray,
    ) -> None:
        ka, km = jr.split(key, 2)
        self.norm1 = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.post_attn_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.norm2 = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.post_mlp_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.attn = VisionAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            attention_chunk_size=attention_chunk_size,
            implementation=implementation,
            key=ka,
        )
        self.mlp = VisionMLP(dim=dim, intermediate_size=intermediate_size, key=km)

    @staticmethod
    def _quant_output_mask(x: Array, valid: Array, *args: Any, **kwargs: Any) -> Array:
        return valid[..., None]

    def __call__(
        self,
        x: Float[Array, "N D"],
        valid: Bool[Array, " N"],
        rope: VisionAxialRotaryEmbedding,
        rotary_factors: tuple[RotaryFactors, RotaryFactors],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "N D"]:
        k_attn, k_mlp = split_optional_key(key, 2, inference=inference)
        h = self.attn(
            rms_norm(self.norm1, x),
            valid,
            rope,
            rotary_factors,
            key=k_attn,
            inference=inference,
        )
        x = x + rms_norm(self.post_attn_norm, h)

        h = self.mlp(
            rms_norm(self.norm2, x),
            key=k_mlp,
            inference=inference,
            valid_mask=valid[:, None],
        )
        x = x + rms_norm(self.post_mlp_norm, h)
        return jnp.where(valid[:, None], x, jnp.zeros_like(x))


class MultimodalProjector(eqx.Module):
    """Unscaled RMSNorm followed by a bias-free linear projection into text space."""

    norm: eqx.nn.RMSNorm
    proj: eqx.nn.Linear

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        self.norm = eqx.nn.RMSNorm(
            in_dim, eps=rms_norm_eps, use_weight=False, use_bias=False
        )
        self.proj = eqx.nn.Linear(in_dim, out_dim, use_bias=False, key=key)

    def __call__(
        self,
        x: Float[Array, "S in_dim"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "S out_dim"]:
        return _apply_linear(
            self.proj,
            rms_norm(self.norm, x),
            key=key,
            inference=inference,
            site=0,
            valid_mask=valid_mask,
        )


@register_model("embeddinggemma2_vision_tower", modality="multimodal")
class EmbeddingGemma2VisionTower(eqx.Module):
    """16-layer variable-aspect vision encoder + 3x3 spatial pooler + projector."""

    patch_embed: eqx.nn.Linear
    pos_embed: jax.Array
    rope: VisionAxialRotaryEmbedding
    blocks: tuple[VisionBlock, ...]
    projector: MultimodalProjector = tagged("multimodal.projector")

    dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    intermediate_size: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    pooling_kernel_size: int = eqx.field(static=True)
    position_embedding_size: int = eqx.field(static=True)
    rope_theta: float = eqx.field(static=True)
    rms_norm_eps: float = eqx.field(static=True)
    attention_chunk_size: int = eqx.field(static=True)

    def __init__(
        self,
        dim: int = 768,
        out_dim: int = 512,
        depth: int = 16,
        intermediate_size: int = 3072,
        num_heads: int = 12,
        head_dim: int = 64,
        patch_size: int = 16,
        pooling_kernel_size: int = 3,
        position_embedding_size: int = 10240,
        rope_theta: float = 100.0,
        rms_norm_eps: float = 1e-6,
        attention_chunk_size: int = 630,
        implementation: AttentionImplementation = "xla",
        *,
        key: PRNGKeyArray,
    ) -> None:
        _check_implementation(implementation)
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}.")
        if pooling_kernel_size <= 0:
            raise ValueError(
                f"pooling_kernel_size must be positive, got {pooling_kernel_size}."
            )
        if attention_chunk_size <= 0:
            raise ValueError(
                f"attention_chunk_size must be positive, got {attention_chunk_size}."
            )

        self.dim = dim
        self.out_dim = out_dim
        self.depth = depth
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.patch_size = patch_size
        self.pooling_kernel_size = pooling_kernel_size
        self.position_embedding_size = position_embedding_size
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.attention_chunk_size = attention_chunk_size

        k_patch, k_proj, *block_keys = jr.split(key, 2 + depth)
        self.patch_embed = eqx.nn.Linear(
            3 * patch_size * patch_size, dim, use_bias=False, key=k_patch
        )
        self.pos_embed = jnp.ones((2, position_embedding_size, dim), dtype=jnp.float32)
        self.rope = VisionAxialRotaryEmbedding(head_dim=head_dim, theta=self.rope_theta)
        self.blocks = tuple(
            VisionBlock(
                dim=dim,
                intermediate_size=intermediate_size,
                num_heads=num_heads,
                head_dim=head_dim,
                rms_norm_eps=self.rms_norm_eps,
                attention_chunk_size=attention_chunk_size,
                implementation=implementation,
                key=block_keys[i],
            )
            for i in range(depth)
        )
        self.projector = MultimodalProjector(
            in_dim=dim, out_dim=out_dim, rms_norm_eps=self.rms_norm_eps, key=k_proj
        )

    @property
    def model_config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "out_dim": self.out_dim,
            "depth": self.depth,
            "intermediate_size": self.intermediate_size,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "patch_size": self.patch_size,
            "pooling_kernel_size": self.pooling_kernel_size,
            "position_embedding_size": self.position_embedding_size,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "attention_chunk_size": self.attention_chunk_size,
            "implementation": self.blocks[0].attn.implementation,
        }

    def default_feature_spec(self) -> FeatureSpec:
        from meristax.finetune.config import FeatureSpec

        return FeatureSpec("__call__", "BTC", "all", None)

    def _pool_indices(
        self, pixel_position_ids: Int[Array, "N 2"]
    ) -> tuple[jax.Array, jax.Array]:
        n_patches = pixel_position_ids.shape[0]
        k = self.pooling_kernel_size
        k2 = k * k
        if n_patches % k2 != 0:
            raise ValueError(
                f"Number of patches ({n_patches}) must be divisible by "
                f"pooling_kernel_size**2 ({k2})."
            )
        s_max = n_patches // k2
        valid = ~jnp.all(pixel_position_ids == -1, axis=-1)
        clamped = jnp.maximum(pixel_position_ids.astype(jnp.int32), 0)
        max_valid_x = jnp.max(jnp.where(valid, clamped[:, 0], 0))
        width_bins = jnp.maximum(jax.lax.div(max_valid_x + 1, k), 1)
        cells = jax.lax.div(clamped, k)
        kidx = cells[:, 0] + width_bins * cells[:, 1]
        # Place indices in spatial order before reducing. Float scatter-adds
        # to a shared cell otherwise race on GPU and perturb rematerialized gradients.
        local = clamped - cells * k
        slot = kidx * k2 + local[:, 0] + k * local[:, 1]
        # One-based indices reserve zero for missing patches. Padding adds
        # zero so it cannot overwrite the patch at the origin.
        index = jnp.arange(1, n_patches + 1, dtype=jnp.int32)
        indices = (
            jnp.zeros((n_patches,), dtype=jnp.int32)
            .at[slot]
            .add(jnp.where(valid, index, 0))
        )
        return indices.reshape(s_max, k2) - 1, valid

    def _pool(self, hidden: jax.Array, indices: jax.Array) -> jax.Array:
        patches = jnp.where((indices >= 0)[..., None], hidden[indices], 0)
        scale = jnp.float32(self.dim**0.5) / jnp.float32(self.pooling_kernel_size**2)
        return (jnp.sum(patches, axis=1, dtype=jnp.float32) * scale).astype(
            hidden.dtype
        )

    def soft_token_mask(
        self, pixel_position_ids: Int[Array, "N 2"]
    ) -> Bool[Array, " S_max"]:
        """Weight-free O(N) mask of valid pooled vision soft tokens."""
        indices, _ = self._pool_indices(pixel_position_ids)
        return jnp.any(indices >= 0, axis=1)

    def __call__(
        self,
        pixel_values: UInt8[Array, "N P"] | Float[Array, "N P"],
        pixel_position_ids: Int[Array, "N 2"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "S_max out_dim"]:
        _check_checkpoint_flag(checkpoint)
        _check_inference_flag(inference)
        expected_patch_dim = 3 * self.patch_size * self.patch_size
        if pixel_values.ndim != 2 or pixel_values.shape[-1] != expected_patch_dim:
            raise ValueError(
                f"pixel_values must have shape (N_patches, {expected_patch_dim}), "
                f"got {pixel_values.shape}."
            )
        if pixel_position_ids.shape != (pixel_values.shape[0], 2):
            raise ValueError(
                f"pixel_position_ids must have shape ({pixel_values.shape[0]}, 2), "
                f"got {pixel_position_ids.shape}."
            )

        compute_dtype = _layer_compute_dtype(self.patch_embed)
        _check_not_float16(compute_dtype, label="vision_tower.patch_embed")
        if pixel_values.dtype != jnp.uint8:
            _check_not_float16(pixel_values.dtype, label="pixel_values")

        indices, valid = self._pool_indices(pixel_position_ids)

        if pixel_values.dtype == jnp.uint8:
            pixels = (
                pixel_values.astype(jnp.float32) * jnp.float32(2.0 / 255.0)
                - jnp.float32(1.0)
            ).astype(compute_dtype)
        else:
            pixels = (
                jnp.float32(2.0) * (pixel_values.astype(jnp.float32) - jnp.float32(0.5))
            ).astype(compute_dtype)

        k_patch, k_proj, *block_keys = split_optional_key(
            key, 2 + self.depth, inference=inference
        )
        hidden = _apply_linear(
            self.patch_embed,
            pixels,
            key=k_patch,
            inference=inference,
            site=0,
            valid_mask=valid[:, None],
        )

        clamped = jnp.maximum(pixel_position_ids.astype(jnp.int32), 0)
        pos = self.pos_embed[0, clamped[:, 0]] + self.pos_embed[1, clamped[:, 1]]
        pos = jnp.where(
            valid[:, None], pos.astype(hidden.dtype), jnp.zeros_like(hidden)
        )
        hidden = hidden + pos

        rotary_factors = self.rope.factors(pixel_position_ids)
        for block, block_key in zip(self.blocks, block_keys, strict=True):
            if checkpoint:
                hidden = jax.checkpoint(
                    lambda h, b=block, bk=block_key: b(
                        h,
                        valid,
                        self.rope,
                        rotary_factors,
                        key=bk,
                        inference=inference,
                    )
                )(hidden)
            else:
                hidden = block(
                    hidden,
                    valid,
                    self.rope,
                    rotary_factors,
                    key=block_key,
                    inference=inference,
                )

        pooled = self._pool(hidden, indices)
        out_valid = jnp.any(indices >= 0, axis=1)
        projected = self.projector(
            pooled, key=k_proj, inference=inference, valid_mask=out_valid[:, None]
        )
        return jnp.where(out_valid[:, None], projected, jnp.zeros_like(projected))
