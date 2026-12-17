"""Bidirectional Gemma 4 text backbone for EmbeddingGemma 2."""

from __future__ import annotations

import math
from collections.abc import Container, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from meristax.core._prng import split_optional_key
from meristax.core.layers._apply import _apply_linear, _layer_compute_dtype
from meristax.core.layers._quantize import (
    AttentionActQuant,
    QuantScaleBridges,
    _apply_act_quant,
    _quantize_attention_operands,
)
from meristax.core.layers.attention import (
    _validate_chunked_probs_quantizer,
    chunked_attention,
)
from meristax.core.layers.norm import rms_norm
from meristax.core.layers.rotary import (
    RotaryFactors,
    apply_rotary,
    make_1d_rotary_factors,
)
from meristax.core.ops._norm import l2_norm
from meristax.core.parameters import buffer, tagged

__all__ = [
    "EmbeddingGemma2TextModel",
    "truncate_embeddings",
]


def _check_not_float16(dtype: Any, *, label: str) -> None:
    if jnp.dtype(dtype) == jnp.float16:
        raise ValueError(
            f"{label} uses float16, which overflows to NaN in EmbeddingGemma 2; "
            "use float32 or bfloat16."
        )


def _check_checkpoint_flag(checkpoint: bool) -> None:
    if not isinstance(checkpoint, bool):
        raise TypeError(
            f"checkpoint must be a Python bool, got {type(checkpoint).__name__}."
        )


def _check_inference_flag(inference: bool | None) -> None:
    if inference is not None and not isinstance(inference, bool):
        raise TypeError(
            f"inference must be a Python bool or None, got {type(inference).__name__}."
        )


def _l2_normalize_fp32(x: jax.Array) -> jax.Array:
    """L2-normalize along the last axis in float32 with finite gradients at zero."""
    out_dtype = x.dtype
    working = x.astype(jnp.float32)
    norm = l2_norm(working, axis=-1, keepdims=True)
    safe_norm = jnp.where(norm == 0, jnp.asarray(1.0, dtype=norm.dtype), norm)
    return (working / safe_norm).astype(out_dtype)


def truncate_embeddings(
    embeddings: Float[Array, "... D"],
    dim: int,
    *,
    allowed_dims: Container[int] = (128, 256, 512, 768),
) -> Float[Array, "... dim"]:
    """Matryoshka-truncate embeddings along the last axis and L2-normalize in float32."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"truncate dim must be a positive integer, got {dim!r}.")
    if dim not in allowed_dims:
        raise ValueError(
            f"Unsupported Matryoshka dimension {dim!r}; expected one of {allowed_dims}."
        )
    if embeddings.ndim < 1:
        raise ValueError(
            f"embeddings must have at least 1 dimension, got shape {embeddings.shape}."
        )
    if dim > embeddings.shape[-1]:
        raise ValueError(f"Cannot truncate width {embeddings.shape[-1]} to {dim}.")
    _check_not_float16(embeddings.dtype, label="embeddings")
    return _l2_normalize_fp32(embeddings[..., :dim])


class TextPLE(eqx.Module):
    """Projection-only Per-Layer Embeddings (PLE) generator."""

    proj: eqx.nn.Linear
    norm: eqx.nn.RMSNorm
    dim: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    ple_dim: int = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        depth: int,
        ple_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        self.dim = dim
        self.depth = depth
        self.ple_dim = ple_dim
        self.proj = eqx.nn.Linear(dim, depth * ple_dim, use_bias=False, key=key)
        self.norm = eqx.nn.RMSNorm(
            ple_dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )

    def __call__(
        self,
        inputs_embeds: Float[Array, "L D"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L depth ple_dim"]:
        projected = _apply_linear(
            self.proj,
            inputs_embeds,
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=0,
        )
        projected = projected * jnp.asarray(self.dim**-0.5, dtype=projected.dtype)
        projected = projected.reshape(inputs_embeds.shape[0], self.depth, self.ple_dim)
        return rms_norm(self.norm, projected)


class TextPLEBlock(eqx.Module):
    """Per-layer residual gate mixing one layer's PLE slice into the hidden stream."""

    input_gate: eqx.nn.Linear
    projection: eqx.nn.Linear
    post_norm: eqx.nn.RMSNorm

    def __init__(
        self,
        dim: int,
        ple_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2 = jr.split(key, 2)
        self.input_gate = eqx.nn.Linear(dim, ple_dim, use_bias=False, key=k1)
        self.projection = eqx.nn.Linear(ple_dim, dim, use_bias=False, key=k2)
        self.post_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )

    def __call__(
        self,
        hidden_states: Float[Array, "L D"],
        per_layer_input: Float[Array, "L ple_dim"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L D"]:
        gated = _apply_linear(
            self.input_gate,
            hidden_states,
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=0,
        )
        gated = jax.nn.gelu(gated, approximate=True) * per_layer_input
        projected = _apply_linear(
            self.projection,
            gated,
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=1,
        )
        return hidden_states + rms_norm(self.post_norm, projected)


class TextMLP(eqx.Module):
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
        x: Float[Array, "L D"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L D"]:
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


def _block_local_sliding_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    key_valid: jax.Array,
    *,
    sliding_window: int,
    block_size: int,
    inference: bool | None,
    act_quant: AttentionActQuant | None = None,
) -> jax.Array:
    """Bidirectional inclusive sliding-window attention in ``O(L * (Bq + 2W))`` memory."""
    _check_inference_flag(inference)
    q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[0]
    groups = q_heads // kv_heads
    win_len = block_size + 2 * sliding_window
    num_blocks = (seq_len + block_size - 1) // block_size
    padded_len = num_blocks * block_size
    pad_right = padded_len - seq_len

    probs_n_group: int | None = None
    if act_quant is not None:
        concrete_dims = all(type(d) is int for d in (q_heads, seq_len, win_len))
        total_elements = q_heads * seq_len * win_len if concrete_dims else None
        probs_n_group = _validate_chunked_probs_quantizer(
            act_quant.probs, total_elements=total_elements
        )
        rows = key_valid[None, :, None]
        q, k, v = _quantize_attention_operands(
            act_quant, q, k, v, query_valid=rows, key_valid=rows
        )

    if pad_right > 0:
        q_pad = jnp.pad(q, ((0, 0), (0, pad_right), (0, 0)))
    else:
        q_pad = q
    q_blocks = jnp.moveaxis(
        q_pad.reshape(kv_heads, groups, num_blocks, block_size, head_dim), 2, 0
    )

    k_pad = jnp.pad(k, ((0, 0), (sliding_window, pad_right + sliding_window), (0, 0)))
    v_pad = jnp.pad(v, ((0, 0), (sliding_window, pad_right + sliding_window), (0, 0)))
    valid_pad = jnp.pad(
        key_valid,
        (sliding_window, pad_right + sliding_window),
        constant_values=False,
    )

    q_offsets = jnp.arange(block_size, dtype=jnp.int32)[:, None]
    kv_offsets = jnp.arange(win_len, dtype=jnp.int32)[None, :] - sliding_window
    local_band = jnp.abs(q_offsets - kv_offsets) <= sliding_window
    win_rel = jnp.arange(win_len, dtype=jnp.int32)
    block_starts = jnp.arange(num_blocks, dtype=jnp.int32) * block_size

    def attend_block(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        q_block, start = pair
        idx = start + win_rel
        k_win = k_pad[:, idx, :]
        v_win = v_pad[:, idx, :]
        valid_win = valid_pad[idx]
        allowed = (local_band & valid_win[None, :])[None, None, :, :]
        logits = jnp.einsum(
            "hgqd,hkd->hgqk", q_block, k_win, preferred_element_type=jnp.float32
        )
        weights = jax.nn.softmax(logits, axis=-1, where=allowed).astype(v_win.dtype)
        if act_quant is not None and act_quant.probs is not None:
            weights_3d = weights.reshape(q_heads, block_size, win_len)
            valid_mask = allowed.reshape(1, block_size, win_len)
            q_valid = valid_pad[start + q_offsets[:, 0] + sliding_window]
            valid_mask = valid_mask & q_valid[None, :, None]
            weights_3d = _apply_act_quant(
                act_quant.probs,
                weights_3d,
                n_group=probs_n_group,
                valid_mask=valid_mask,
            )
            weights = weights_3d.reshape(kv_heads, groups, block_size, win_len)
        return jnp.einsum("hgqk,hkd->hgqd", weights, v_win)

    body = jax.checkpoint(attend_block) if inference is False else attend_block
    out_blocks = jax.lax.map(body, (q_blocks, block_starts))
    out = jnp.moveaxis(out_blocks, 0, 2).reshape(q_heads, padded_len, head_dim)
    return out[:, :seq_len, :] if pad_right > 0 else out


class TextAttention(eqx.Module):
    """Bidirectional GQA/MQA attention with affine Q/K norms and unscaled V norm."""

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    v: eqx.nn.Linear
    proj: eqx.nn.Linear
    q_norm: eqx.nn.RMSNorm
    k_norm: eqx.nn.RMSNorm
    v_norm: eqx.nn.RMSNorm
    act_quant: AttentionActQuant | None
    num_heads: int = eqx.field(static=True)
    num_kv_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    is_sliding: bool = eqx.field(static=True)
    sliding_window: int = eqx.field(static=True)
    sliding_window_block_size: int = eqx.field(static=True)
    full_attention_chunk_size: int = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        is_sliding: bool,
        sliding_window: int,
        sliding_window_block_size: int,
        full_attention_chunk_size: int,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
            )
        kq, kk, kv, kp = jr.split(key, 4)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.is_sliding = is_sliding
        self.sliding_window = sliding_window
        self.sliding_window_block_size = sliding_window_block_size
        self.full_attention_chunk_size = full_attention_chunk_size

        self.q = eqx.nn.Linear(dim, num_heads * head_dim, use_bias=False, key=kq)
        self.k = eqx.nn.Linear(dim, num_kv_heads * head_dim, use_bias=False, key=kk)
        self.v = eqx.nn.Linear(dim, num_kv_heads * head_dim, use_bias=False, key=kv)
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
        x: Float[Array, "L D"],
        key_valid: Bool[Array, " L"],
        rotary: RotaryFactors,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L D"]:
        seq_len = x.shape[0]
        q = _apply_linear(
            self.q,
            x,
            key=key,
            inference=inference,
            valid_mask=key_valid[:, None],
            site=0,
        )
        k = _apply_linear(
            self.k,
            x,
            key=key,
            inference=inference,
            valid_mask=key_valid[:, None],
            site=1,
        )
        v = _apply_linear(
            self.v,
            x,
            key=key,
            inference=inference,
            valid_mask=key_valid[:, None],
            site=2,
        )

        q = jnp.swapaxes(q.reshape(seq_len, self.num_heads, self.head_dim), 0, 1)
        k = jnp.swapaxes(k.reshape(seq_len, self.num_kv_heads, self.head_dim), 0, 1)
        v = jnp.swapaxes(v.reshape(seq_len, self.num_kv_heads, self.head_dim), 0, 1)

        q = apply_rotary(rms_norm(self.q_norm, q), rotary, sequence_axis=-2)
        k = apply_rotary(rms_norm(self.k_norm, k), rotary, sequence_axis=-2)
        v = rms_norm(self.v_norm, v)

        if self.is_sliding:
            bq = self.sliding_window_block_size
            w = self.sliding_window
            num_blocks = math.ceil(seq_len / bq)
            if seq_len * seq_len <= num_blocks * bq * (bq + 2 * w):
                positions = jnp.arange(seq_len, dtype=jnp.int32)
                band = jnp.abs(positions[:, None] - positions[None, :]) <= w
                allowed = (band & key_valid[None, :])[None, :, :]
                attn_out = chunked_attention(
                    q,
                    k,
                    v,
                    query_valid=key_valid[None, :, None],
                    key_valid=key_valid[None, :, None],
                    allowed=allowed,
                    chunk_size=seq_len,
                    scale=1.0,
                    inference=inference,
                    act_quant=self.act_quant,
                )
            else:
                attn_out = _block_local_sliding_attention(
                    q,
                    k,
                    v,
                    key_valid,
                    sliding_window=w,
                    block_size=bq,
                    inference=inference,
                    act_quant=self.act_quant,
                )
        else:
            attn_out = chunked_attention(
                q,
                k,
                v,
                query_valid=key_valid[None, :, None],
                key_valid=key_valid[None, :, None],
                allowed=key_valid[None, None, :],
                chunk_size=self.full_attention_chunk_size,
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
            valid_mask=key_valid[:, None],
            site=3,
        )


class TextBlock(eqx.Module):
    """Single EmbeddingGemma 2 bidirectional encoder layer."""

    norm1: eqx.nn.RMSNorm
    post_attn_norm: eqx.nn.RMSNorm
    norm2: eqx.nn.RMSNorm
    post_mlp_norm: eqx.nn.RMSNorm
    attn: TextAttention
    mlp: TextMLP
    ple_block: TextPLEBlock
    layer_scalar: jax.Array = buffer()

    def __init__(
        self,
        dim: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ple_dim: int,
        *,
        is_sliding: bool,
        sliding_window: int,
        sliding_window_block_size: int,
        full_attention_chunk_size: int,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        ka, km, kp = jr.split(key, 3)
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
        self.attn = TextAttention(
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            is_sliding=is_sliding,
            sliding_window=sliding_window,
            sliding_window_block_size=sliding_window_block_size,
            full_attention_chunk_size=full_attention_chunk_size,
            rms_norm_eps=rms_norm_eps,
            key=ka,
        )
        self.mlp = TextMLP(dim=dim, intermediate_size=intermediate_size, key=km)
        self.ple_block = TextPLEBlock(
            dim=dim, ple_dim=ple_dim, rms_norm_eps=rms_norm_eps, key=kp
        )
        self.layer_scalar = jnp.ones((1,), dtype=jnp.float32)

    @staticmethod
    def _quant_output_mask(
        x: Array, per_layer_input: Array, key_valid: Array, *args: Any, **kwargs: Any
    ) -> Array:
        return key_valid[..., None]

    def __call__(
        self,
        x: Float[Array, "L D"],
        per_layer_input: Float[Array, "L ple_dim"],
        key_valid: Bool[Array, " L"],
        rotary: RotaryFactors,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L D"]:
        k_attn, k_mlp, k_ple = split_optional_key(key, 3, inference=inference)
        h = self.attn(
            rms_norm(self.norm1, x),
            key_valid,
            rotary,
            key=k_attn,
            inference=inference,
        )
        x = x + rms_norm(self.post_attn_norm, h)

        h = self.mlp(
            rms_norm(self.norm2, x),
            key=k_mlp,
            inference=inference,
            valid_mask=key_valid[:, None],
        )
        x = x + rms_norm(self.post_mlp_norm, h)

        x = self.ple_block(
            x,
            per_layer_input,
            key=k_ple,
            inference=inference,
            valid_mask=key_valid[:, None],
        )
        return x * jax.lax.stop_gradient(self.layer_scalar).astype(x.dtype)


class EmbeddingGemma2TextModel(eqx.Module):
    """24-layer bidirectional Gemma 4 text backbone with projection-only PLE."""

    token_embedding: eqx.nn.Embedding
    ple: TextPLE = tagged("embedding", "embedding.token")
    blocks: tuple[TextBlock, ...]
    norm: eqx.nn.RMSNorm
    embedding_projection: eqx.nn.Linear

    vocab_size: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    embedding_dim: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    intermediate_size: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    sliding_head_dim: int = eqx.field(static=True)
    sliding_num_kv_heads: int = eqx.field(static=True)
    full_head_dim: int = eqx.field(static=True)
    full_num_kv_heads: int = eqx.field(static=True)
    full_attention_interval: int = eqx.field(static=True)
    sliding_window: int = eqx.field(static=True)
    sliding_rope_theta: float = eqx.field(static=True)
    full_rope_theta: float = eqx.field(static=True)
    ple_dim: int = eqx.field(static=True)
    rms_norm_eps: float = eqx.field(static=True)
    pad_token_id: int = eqx.field(static=True)
    mrl_dims: tuple[int, ...] = eqx.field(static=True)
    sliding_window_block_size: int = eqx.field(static=True)
    full_attention_chunk_size: int = eqx.field(static=True)

    def __init__(
        self,
        vocab_size: int = 262144,
        dim: int = 512,
        embedding_dim: int = 768,
        depth: int = 24,
        intermediate_size: int = 2048,
        num_heads: int = 4,
        sliding_head_dim: int = 256,
        sliding_num_kv_heads: int = 2,
        full_head_dim: int = 512,
        full_num_kv_heads: int = 1,
        full_attention_interval: int = 6,
        sliding_window: int = 512,
        sliding_rope_theta: float = 10_000.0,
        full_rope_theta: float = 1_000_000.0,
        ple_dim: int = 512,
        rms_norm_eps: float = 1e-6,
        pad_token_id: int = 0,
        mrl_dims: Sequence[int] = (128, 256, 512, 768),
        sliding_window_block_size: int = 256,
        full_attention_chunk_size: int = 512,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        if full_attention_interval <= 0:
            raise ValueError(
                f"full_attention_interval must be positive, got {full_attention_interval}."
            )
        if sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {sliding_window}.")
        if sliding_window_block_size <= 0:
            raise ValueError(
                f"sliding_window_block_size must be positive, got {sliding_window_block_size}."
            )
        if full_attention_chunk_size <= 0:
            raise ValueError(
                f"full_attention_chunk_size must be positive, got {full_attention_chunk_size}."
            )
        resolved_mrl = tuple(int(d) for d in mrl_dims)
        if not resolved_mrl or any(d <= 0 or d > embedding_dim for d in resolved_mrl):
            raise ValueError(
                f"mrl_dims entries must lie in (0, {embedding_dim}], got {resolved_mrl}."
            )

        self.vocab_size = vocab_size
        self.dim = dim
        self.embedding_dim = embedding_dim
        self.depth = depth
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.sliding_head_dim = sliding_head_dim
        self.sliding_num_kv_heads = sliding_num_kv_heads
        self.full_head_dim = full_head_dim
        self.full_num_kv_heads = full_num_kv_heads
        self.full_attention_interval = full_attention_interval
        self.sliding_window = sliding_window
        self.sliding_rope_theta = float(sliding_rope_theta)
        self.full_rope_theta = float(full_rope_theta)
        self.ple_dim = ple_dim
        self.rms_norm_eps = float(rms_norm_eps)
        self.pad_token_id = pad_token_id
        self.mrl_dims = resolved_mrl
        self.sliding_window_block_size = sliding_window_block_size
        self.full_attention_chunk_size = full_attention_chunk_size

        k_emb, k_ple, k_proj, *block_keys = jr.split(key, 3 + depth)
        self.token_embedding = eqx.nn.Embedding(vocab_size, dim, key=k_emb)
        self.ple = TextPLE(
            dim=dim,
            depth=depth,
            ple_dim=ple_dim,
            rms_norm_eps=self.rms_norm_eps,
            key=k_ple,
        )
        self.blocks = tuple(
            TextBlock(
                dim=dim,
                intermediate_size=intermediate_size,
                num_heads=num_heads,
                num_kv_heads=(
                    full_num_kv_heads
                    if (i + 1) % full_attention_interval == 0
                    else sliding_num_kv_heads
                ),
                head_dim=(
                    full_head_dim
                    if (i + 1) % full_attention_interval == 0
                    else sliding_head_dim
                ),
                ple_dim=ple_dim,
                is_sliding=(i + 1) % full_attention_interval != 0,
                sliding_window=sliding_window,
                sliding_window_block_size=sliding_window_block_size,
                full_attention_chunk_size=full_attention_chunk_size,
                rms_norm_eps=self.rms_norm_eps,
                key=block_keys[i],
            )
            for i in range(depth)
        )
        self.norm = eqx.nn.RMSNorm(
            dim, eps=self.rms_norm_eps, use_weight=True, use_bias=False
        )
        self.embedding_projection = eqx.nn.Linear(
            dim, embedding_dim, use_bias=False, key=k_proj
        )

    @property
    def model_config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "dim": self.dim,
            "embedding_dim": self.embedding_dim,
            "depth": self.depth,
            "intermediate_size": self.intermediate_size,
            "num_heads": self.num_heads,
            "sliding_head_dim": self.sliding_head_dim,
            "sliding_num_kv_heads": self.sliding_num_kv_heads,
            "full_head_dim": self.full_head_dim,
            "full_num_kv_heads": self.full_num_kv_heads,
            "full_attention_interval": self.full_attention_interval,
            "sliding_window": self.sliding_window,
            "sliding_rope_theta": self.sliding_rope_theta,
            "full_rope_theta": self.full_rope_theta,
            "ple_dim": self.ple_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "pad_token_id": self.pad_token_id,
            "mrl_dims": list(self.mrl_dims),
            "sliding_window_block_size": self.sliding_window_block_size,
            "full_attention_chunk_size": self.full_attention_chunk_size,
        }

    def embed_tokens(self, input_ids: Int[Array, " L"]) -> Float[Array, "L D"]:
        _check_not_float16(
            _layer_compute_dtype(self.token_embedding),
            label="text_model.token_embedding",
        )
        embeds = jax.vmap(self.token_embedding)(input_ids)
        return embeds * jnp.asarray(self.dim**0.5, dtype=embeds.dtype)

    def features(
        self,
        inputs_embeds: Float[Array, "L D"],
        attention_mask: Bool[Array, " L"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "L embedding_dim"]:
        """Encode pre-embedded sequence tokens to projected ``(L, embedding_dim)`` states."""
        _check_checkpoint_flag(checkpoint)
        _check_inference_flag(inference)
        _check_not_float16(inputs_embeds.dtype, label="inputs_embeds")
        _check_not_float16(
            _layer_compute_dtype(self.embedding_projection),
            label="text_model.embedding_projection",
        )
        if inputs_embeds.ndim != 2 or inputs_embeds.shape[-1] != self.dim:
            raise ValueError(
                f"inputs_embeds must have shape (L, {self.dim}), got {inputs_embeds.shape}."
            )
        key_valid = jnp.asarray(attention_mask, dtype=jnp.bool_)
        if key_valid.shape != (inputs_embeds.shape[0],):
            raise ValueError(
                f"attention_mask must have shape ({inputs_embeds.shape[0]},), "
                f"got {key_valid.shape}."
            )

        k_ple, k_proj, *block_keys = split_optional_key(
            key, 2 + self.depth, inference=inference
        )
        per_layer_inputs = self.ple(
            inputs_embeds, key=k_ple, inference=inference, valid_mask=key_valid[:, None]
        )

        seq_len = inputs_embeds.shape[0]
        sliding_rotary = make_1d_rotary_factors(
            seq_len,
            self.sliding_head_dim,
            theta=self.sliding_rope_theta,
            layout="split_half",
            dtype=jnp.float32,
        )
        full_rotary = make_1d_rotary_factors(
            seq_len,
            self.full_head_dim,
            theta=self.full_rope_theta,
            layout="split_half",
            dtype=jnp.float32,
        )

        hidden = inputs_embeds
        for idx, (block, block_key) in enumerate(
            zip(self.blocks, block_keys, strict=True)
        ):
            rotary = sliding_rotary if block.attn.is_sliding else full_rotary
            ple_i = per_layer_inputs[:, idx, :]
            if checkpoint:
                hidden = jax.checkpoint(
                    lambda h, p, b=block, r=rotary, bk=block_key: b(
                        h, p, key_valid, r, key=bk, inference=inference
                    )
                )(hidden, ple_i)
            else:
                hidden = block(
                    hidden, ple_i, key_valid, rotary, key=block_key, inference=inference
                )

        hidden = rms_norm(self.norm, hidden)
        return _apply_linear(
            self.embedding_projection,
            hidden,
            key=k_proj,
            inference=inference,
            valid_mask=key_valid[:, None],
            site=0,
        )

    def pool_and_normalize(
        self,
        token_features: Float[Array, "L embedding_dim"],
        attention_mask: Bool[Array, " L"],
        *,
        truncate_dim: int | None = None,
    ) -> Float[Array, " D"]:
        """Float32 masked mean pool, optional MRL slice, and float32 L2 normalization."""
        valid = jnp.asarray(attention_mask, dtype=jnp.bool_)[:, None]
        denom = jnp.maximum(jnp.sum(valid, axis=0, dtype=jnp.float32), 1.0)
        # Drop nonfinite padding before the reduction. An explicit selection
        # also exports to ONNX with a dynamic batch dimension.
        tokens = jnp.where(valid, token_features.astype(jnp.float32), 0.0)
        pooled = jnp.sum(tokens, axis=0) / denom
        if truncate_dim is not None:
            if (
                isinstance(truncate_dim, bool)
                or not isinstance(truncate_dim, int)
                or truncate_dim not in self.mrl_dims
            ):
                raise ValueError(
                    f"truncate_dim must be one of {self.mrl_dims}, got {truncate_dim!r}."
                )
            pooled = pooled[:truncate_dim]
        return _l2_normalize_fp32(pooled).astype(token_features.dtype)

    def __call__(
        self,
        inputs_embeds: Float[Array, "L D"],
        attention_mask: Bool[Array, " L"],
        *,
        truncate_dim: int | None = None,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, " D"]:
        token_features = self.features(
            inputs_embeds,
            attention_mask,
            checkpoint=checkpoint,
            key=key,
            inference=inference,
        )
        return self.pool_and_normalize(
            token_features, attention_mask, truncate_dim=truncate_dim
        )
