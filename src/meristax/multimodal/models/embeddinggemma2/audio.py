"""Universal Speech Model (USM) Conformer audio tower for EmbeddingGemma 2."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from meristax.core._prng import split_optional_key
from meristax.core.layers._apply import (
    _apply_linear,
    _apply_vectors,
    _call_vector_module,
    _layer_compute_dtype,
    _needs_key,
)
from meristax.core.layers._quantize import (
    ActQuantized,
    AttentionActQuant,
    _quantize_attention_operands,
    _quantize_attention_probs,
)
from meristax.core.layers.norm import layer_norm, rms_norm
from meristax.core.parameters import buffer, tagged
from meristax.core.paths import static_table
from meristax.registry import register_model

from .text import _check_checkpoint_flag, _check_inference_flag, _check_not_float16
from .vision import MultimodalProjector

if TYPE_CHECKING:
    from meristax.training.config import FeatureSpec

__all__ = [
    "AudioSubsampleConvStem",
    "ClippableLinear",
    "EmbeddingGemma2AudioTower",
]


def _clip_for_norm(x: jax.Array, gradient_clipping: float) -> jax.Array:
    bound = min(float(gradient_clipping), float(jnp.finfo(x.dtype).max))
    limit = jnp.asarray(bound, dtype=x.dtype)
    return jnp.clip(x, -limit, limit)


class ClippableLinear(eqx.Module):
    """Bias-free linear layer with non-trained scalar input/output clamp bounds."""

    _act_quant_target_attr: ClassVar[str] = "linear"
    linear: Any
    input_min: jax.Array = buffer()
    input_max: jax.Array = buffer()
    output_min: jax.Array = buffer()
    output_max: jax.Array = buffer()

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.linear = eqx.nn.Linear(in_features, out_features, use_bias=False, key=key)
        self.input_min = jnp.asarray(-jnp.inf, dtype=jnp.float32)
        self.input_max = jnp.asarray(jnp.inf, dtype=jnp.float32)
        self.output_min = jnp.asarray(-jnp.inf, dtype=jnp.float32)
        self.output_max = jnp.asarray(jnp.inf, dtype=jnp.float32)

    @property
    def _needs_key(self) -> bool:
        return _needs_key(self.linear)

    _accepts_valid_mask: ClassVar[bool] = True

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        site: int = 0,
        flatten_leading: bool = False,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        x = jnp.clip(
            x,
            jax.lax.stop_gradient(self.input_min).astype(x.dtype),
            jax.lax.stop_gradient(self.input_max).astype(x.dtype),
        )
        x = _apply_vectors(
            self.linear,
            x,
            key=key,
            inference=inference,
            site=site,
            flatten_leading=flatten_leading,
            valid_mask=valid_mask,
        )
        return jnp.clip(
            x,
            jax.lax.stop_gradient(self.output_min).astype(x.dtype),
            jax.lax.stop_gradient(self.output_max).astype(x.dtype),
        )

    def __call__(
        self,
        x: Float[Array, " in_features"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, " out_features"]:
        x = jnp.clip(
            x,
            jax.lax.stop_gradient(self.input_min).astype(x.dtype),
            jax.lax.stop_gradient(self.input_max).astype(x.dtype),
        )
        x = _call_vector_module(self.linear, x, key=key, inference=inference)
        return jnp.clip(
            x,
            jax.lax.stop_gradient(self.output_min).astype(x.dtype),
            jax.lax.stop_gradient(self.output_max).astype(x.dtype),
        )


class AudioSubsampleConvLayer(eqx.Module):
    """One stride-(2, 2) bias-free Conv2d + bias-free LayerNorm + ReLU stage."""

    conv: eqx.nn.Conv2d
    norm: eqx.nn.LayerNorm

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        self.conv = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            use_bias=False,
            key=key,
        )
        self.norm = eqx.nn.LayerNorm(
            out_channels, eps=norm_eps, use_weight=True, use_bias=False
        )

    def __call__(
        self,
        x: Float[Array, "C T F"],
        mask: Bool[Array, " T"],
    ) -> Float[Array, "C_out T_out F_out"]:
        x = jnp.where(mask[None, :, None], x, jnp.zeros_like(x))
        if isinstance(self.conv, ActQuantized):
            h = self.conv(
                x,
                valid_mask=mask[None, :, None],
                output_valid_mask=mask[None, ::2, None],
            )
        else:
            h = self.conv(x)
        h_tfc = jnp.transpose(h, (1, 2, 0))
        h_tfc = jax.nn.relu(layer_norm(self.norm, h_tfc))
        return jnp.transpose(h_tfc, (2, 0, 1))


def _subsample_mask(audio_mask: jax.Array) -> jax.Array:
    # A single stride avoids a Triton GEMM fusion failure in the backward
    # pass when two successive stride-2 slices mask the final projection.
    return jnp.asarray(audio_mask, dtype=jnp.bool_)[::4]


class AudioSubsampleConvStem(eqx.Module):
    """Two-stage 4x time/frequency Conv2d subsampling stem + bias-free projection."""

    layer0: AudioSubsampleConvLayer
    layer1: AudioSubsampleConvLayer
    input_proj: eqx.nn.Linear

    def __init__(
        self,
        num_mel_bins: int,
        subsampling_conv_channels: tuple[int, int],
        dim: int,
        *,
        norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        k0, k1, kp = jr.split(key, 3)
        c0, c1 = subsampling_conv_channels
        self.layer0 = AudioSubsampleConvLayer(1, c0, norm_eps=norm_eps, key=k0)
        self.layer1 = AudioSubsampleConvLayer(c0, c1, norm_eps=norm_eps, key=k1)
        freq_out = ((num_mel_bins + 1) // 2 + 1) // 2
        self.input_proj = eqx.nn.Linear(freq_out * c1, dim, use_bias=False, key=kp)

    def _one_sided_input_children(self) -> tuple[str, ...]:
        # `input_proj` reads the ReLU that ends the last conv stage.
        return ("input_proj",)

    def __call__(
        self,
        audio_features: Float[Array, "T F"],
        audio_mask: Bool[Array, " T"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> tuple[Float[Array, "A_out D"], Bool[Array, " A_out"]]:
        compute_dtype = _layer_compute_dtype(self.layer0.conv)
        _check_not_float16(compute_dtype, label="audio_tower.stem.layer0.conv")
        _check_not_float16(audio_features.dtype, label="audio_features")

        x = audio_features.astype(compute_dtype)[None, :, :]
        mask = jnp.asarray(audio_mask, dtype=jnp.bool_)
        x = self.layer0(x, mask)
        x = self.layer1(x, mask[::2])
        # (C, T'', F'') -> (T'', F'', C) -> (T'', F'' * C)
        t_out = x.shape[1]
        flat = jnp.transpose(x, (1, 2, 0)).reshape(t_out, -1)
        projected = _apply_linear(
            self.input_proj,
            flat,
            key=key,
            inference=inference,
            site=0,
            valid_mask=_subsample_mask(mask)[:, None],
        )
        return projected, _subsample_mask(mask)


class AudioRelPositionalEncoding(eqx.Module):
    """Leaf-free sinusoidal relative-position table for USM Conformer attention."""

    _has_computed_tables = True

    dim: int = eqx.field(static=True)
    context_size: int = eqx.field(static=True)

    def __init__(self, dim: int, context_size: int) -> None:
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"Audio dim must be positive and even, got {dim}.")
        if context_size <= 0:
            raise ValueError(f"context_size must be positive, got {context_size}.")
        self.dim = dim
        self.context_size = context_size

    @static_table
    def table(self) -> jax.Array:
        num_t = self.dim // 2
        inv_timescales = jnp.exp(
            jnp.arange(num_t, dtype=jnp.float32)
            * (-math.log(10000.0) / max(num_t - 1, 1))
        )
        positions = jnp.arange(self.context_size // 2, -1, -1, dtype=jnp.float32)[
            :, None
        ]
        scaled_time = positions * inv_timescales[None, :]
        return jnp.concatenate((jnp.sin(scaled_time), jnp.cos(scaled_time)), axis=-1)


class AudioFeedForward(eqx.Module):
    """Macaron Conformer feed-forward half-step with ClippableLinears."""

    fc1: ClippableLinear
    fc2: ClippableLinear
    pre_norm: eqx.nn.RMSNorm
    post_norm: eqx.nn.RMSNorm
    residual_weight: float = eqx.field(static=True)
    gradient_clipping: float = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        ffn_mult: int = 4,
        *,
        residual_weight: float = 0.5,
        gradient_clipping: float = 1e10,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2 = jr.split(key, 2)
        self.fc1 = ClippableLinear(dim, dim * ffn_mult, key=k1)
        self.fc2 = ClippableLinear(dim * ffn_mult, dim, key=k2)
        self.pre_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.post_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.residual_weight = float(residual_weight)
        self.gradient_clipping = float(gradient_clipping)

    def _one_sided_input_children(self) -> tuple[str, ...]:
        return ("fc2",)

    def __call__(
        self,
        x: Float[Array, "T D"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "T D"]:
        h = rms_norm(self.pre_norm, _clip_for_norm(x, self.gradient_clipping))
        h = _apply_linear(
            self.fc1, h, key=key, inference=inference, valid_mask=valid_mask, site=0
        )
        h = jax.nn.silu(h)
        h = _apply_linear(
            self.fc2, h, key=key, inference=inference, valid_mask=valid_mask, site=1
        )
        h = rms_norm(self.post_norm, _clip_for_norm(h, self.gradient_clipping))
        return x + h * jnp.asarray(self.residual_weight, dtype=h.dtype)


class AudioAttention(eqx.Module):
    """Chunked local relative-position attention for USM Conformer blocks."""

    q: ClippableLinear
    k: ClippableLinear
    v: ClippableLinear
    proj: ClippableLinear
    relative_k_proj: eqx.nn.Linear
    per_dim_scale: jax.Array
    act_quant: AttentionActQuant | None

    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)
    max_past_horizon: int = eqx.field(static=True)
    max_future_horizon: int = eqx.field(static=True)
    context_size: int = eqx.field(static=True)
    attention_logit_cap: float = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        chunk_size: int = 12,
        context_left: int = 13,
        context_right: int = 0,
        attention_logit_cap: float = 50.0,
        key: PRNGKeyArray,
    ) -> None:
        if dim % num_heads != 0:
            raise ValueError(
                f"Audio dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        head_dim = dim // num_heads
        kq, kk, kv, kp, kr = jr.split(key, 5)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.max_past_horizon = context_left - 1
        self.max_future_horizon = context_right
        self.context_size = chunk_size + self.max_past_horizon + self.max_future_horizon
        self.attention_logit_cap = float(attention_logit_cap)

        self.q = ClippableLinear(dim, dim, key=kq)
        self.k = ClippableLinear(dim, dim, key=kk)
        self.v = ClippableLinear(dim, dim, key=kv)
        self.proj = ClippableLinear(dim, dim, key=kp)
        self.relative_k_proj = eqx.nn.Linear(dim, dim, use_bias=False, key=kr)
        self.per_dim_scale = jnp.zeros((head_dim,), dtype=jnp.float32)
        self.act_quant = None

    def _product_operand_children(self) -> tuple[str, ...]:
        # The projected position table multiplies the queries.
        return ("relative_k_proj",)

    def _rel_shift(self, x: jax.Array) -> jax.Array:
        h, num_blocks, block_size, pos_len = x.shape
        ctx = self.context_size
        pad_amt = ctx + 1 - pos_len
        padded = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, pad_amt)))
        flat = padded.reshape(h, num_blocks, block_size * (ctx + 1))
        return flat[..., : block_size * ctx].reshape(h, num_blocks, block_size, ctx)

    def __call__(
        self,
        x: Float[Array, "T D"],
        pos_emb: Float[Array, "P D"],
        blocked_allowed: Bool[Array, "N C K"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "T D"]:
        seq_len = x.shape[0]
        h = self.num_heads
        d = self.head_dim
        chunk = self.chunk_size
        num_blocks = (seq_len + chunk - 1) // chunk
        padded_len = num_blocks * chunk
        pad_right = padded_len - seq_len

        q = _apply_linear(
            self.q, x, key=key, inference=inference, valid_mask=valid_mask, site=0
        ).astype(jnp.float32)
        k = _apply_linear(
            self.k, x, key=key, inference=inference, valid_mask=valid_mask, site=1
        ).astype(jnp.float32)
        v = _apply_linear(
            self.v, x, key=key, inference=inference, valid_mask=valid_mask, site=2
        ).astype(jnp.float32)
        q = q.reshape(seq_len, h, d)
        k = k.reshape(seq_len, h, d)
        v = v.reshape(seq_len, h, d)

        q_scale = (d**-0.5) / math.log(2.0)
        k_scale = math.log(1.0 + math.e) / math.log(2.0)
        q = q * (
            jnp.float32(q_scale)
            * jax.nn.softplus(self.per_dim_scale.astype(jnp.float32))
        )
        k = k * jnp.float32(k_scale)

        if pad_right > 0:
            q_pad = jnp.pad(q, ((0, pad_right), (0, 0), (0, 0)))
        else:
            q_pad = q
        q_blocks = jnp.transpose(q_pad.reshape(num_blocks, chunk, h, d), (2, 0, 1, 3))

        k_pad = jnp.pad(
            k,
            (
                (self.max_past_horizon, self.max_future_horizon + pad_right),
                (0, 0),
                (0, 0),
            ),
        )
        v_pad = jnp.pad(
            v,
            (
                (self.max_past_horizon, self.max_future_horizon + pad_right),
                (0, 0),
                (0, 0),
            ),
        )
        ctx_idx = (
            jnp.arange(num_blocks, dtype=jnp.int32)[:, None] * chunk
            + jnp.arange(self.context_size, dtype=jnp.int32)[None, :]
        )
        k_ctx = jnp.transpose(k_pad[ctx_idx], (2, 0, 1, 3))
        v_ctx = jnp.transpose(v_pad[ctx_idx], (2, 0, 1, 3))

        rel_k = (
            _apply_linear(
                self.relative_k_proj,
                pos_emb.astype(x.dtype),
                key=key,
                inference=inference,
                site=3,
            )
            .astype(jnp.float32)
            .reshape(-1, h, d)
        )

        queries = None
        keys = None
        if self.act_quant is not None and valid_mask is not None:
            queries = jnp.pad(valid_mask[:, 0], (0, pad_right)).reshape(
                1, num_blocks, chunk, 1
            )
            keys = jnp.pad(
                valid_mask[:, 0],
                (self.max_past_horizon, self.max_future_horizon + pad_right),
            )[ctx_idx][None, :, :, None]
        q_blocks, k_ctx, v_ctx = _quantize_attention_operands(
            self.act_quant, q_blocks, k_ctx, v_ctx, query_valid=queries, key_valid=keys
        )
        matrix_ac = jnp.einsum("hncd,hnkd->hnck", q_blocks, k_ctx)
        matrix_bd = jnp.einsum("hncd,phd->hncp", q_blocks, rel_k)
        matrix_bd = self._rel_shift(matrix_bd)

        logits = matrix_ac + matrix_bd
        softcap = jnp.float32(self.attention_logit_cap)
        logits = jnp.tanh(logits / softcap) * softcap

        allowed = blocked_allowed[None, :, :, :]
        weights = jax.nn.softmax(logits, axis=-1, where=allowed)
        weights = _quantize_attention_probs(
            self.act_quant,
            weights,
            valid_mask=allowed if queries is None else allowed & queries,
        )
        out = jnp.einsum("hnck,hnkd->hncd", weights, v_ctx)
        out = jnp.transpose(out, (1, 2, 0, 3)).reshape(padded_len, h * d)
        if pad_right > 0:
            out = out[:seq_len]
        return _apply_linear(
            self.proj,
            out.astype(x.dtype),
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=4,
        )


class AudioLightConv1d(eqx.Module):
    """Conformer GLU + causal depthwise Conv1d + RMSNorm + SiLU block."""

    pre_norm: eqx.nn.RMSNorm
    linear_start: ClippableLinear
    depthwise_conv: eqx.nn.Conv1d
    conv_norm: eqx.nn.RMSNorm
    linear_end: ClippableLinear
    gradient_clipping: float = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        conv_kernel_size: int = 5,
        *,
        gradient_clipping: float = 1e10,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        ks, kc, ke = jr.split(key, 3)
        self.pre_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.linear_start = ClippableLinear(dim, 2 * dim, key=ks)
        self.depthwise_conv = eqx.nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=conv_kernel_size,
            padding=((conv_kernel_size - 1, 0),),
            groups=dim,
            use_bias=False,
            key=kc,
        )
        self.conv_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.linear_end = ClippableLinear(dim, dim, key=ke)
        self.gradient_clipping = float(gradient_clipping)

    def _one_sided_input_children(self) -> tuple[str, ...]:
        return ("linear_end",)

    def __call__(
        self,
        x: Float[Array, "T D"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "T D"]:
        h = rms_norm(self.pre_norm, x)
        h = _apply_linear(
            self.linear_start,
            h,
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=0,
        )
        a, b = jnp.split(h, 2, axis=-1)
        h = a * jax.nn.sigmoid(b)
        channels = jnp.swapaxes(h, 0, 1)
        if isinstance(self.depthwise_conv, ActQuantized) and valid_mask is not None:
            rows = valid_mask.T
            channels = self.depthwise_conv(
                channels, valid_mask=rows, output_valid_mask=rows
            )
        else:
            channels = self.depthwise_conv(channels)
        h = jnp.swapaxes(channels, 0, 1)
        h = rms_norm(self.conv_norm, _clip_for_norm(h, self.gradient_clipping))
        h = jax.nn.silu(h)
        h = _apply_linear(
            self.linear_end,
            h,
            key=key,
            inference=inference,
            valid_mask=valid_mask,
            site=1,
        )
        return x + h


class AudioBlock(eqx.Module):
    """Single USM Conformer encoder layer."""

    ffn1: AudioFeedForward
    pre_attn_norm: eqx.nn.RMSNorm
    attn: AudioAttention
    post_attn_norm: eqx.nn.RMSNorm
    lconv: AudioLightConv1d
    ffn2: AudioFeedForward
    out_norm: eqx.nn.RMSNorm
    gradient_clipping: float = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        ffn_mult: int = 4,
        residual_weight: float = 0.5,
        conv_kernel_size: int = 5,
        attention_chunk_size: int = 12,
        attention_context_left: int = 13,
        attention_context_right: int = 0,
        attention_logit_cap: float = 50.0,
        gradient_clipping: float = 1e10,
        rms_norm_eps: float = 1e-6,
        key: PRNGKeyArray,
    ) -> None:
        k1, ka, kc, k2 = jr.split(key, 4)
        self.ffn1 = AudioFeedForward(
            dim=dim,
            ffn_mult=ffn_mult,
            residual_weight=residual_weight,
            gradient_clipping=gradient_clipping,
            rms_norm_eps=rms_norm_eps,
            key=k1,
        )
        self.pre_attn_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.attn = AudioAttention(
            dim=dim,
            num_heads=num_heads,
            chunk_size=attention_chunk_size,
            context_left=attention_context_left,
            context_right=attention_context_right,
            attention_logit_cap=attention_logit_cap,
            key=ka,
        )
        self.post_attn_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.lconv = AudioLightConv1d(
            dim=dim,
            conv_kernel_size=conv_kernel_size,
            gradient_clipping=gradient_clipping,
            rms_norm_eps=rms_norm_eps,
            key=kc,
        )
        self.ffn2 = AudioFeedForward(
            dim=dim,
            ffn_mult=ffn_mult,
            residual_weight=residual_weight,
            gradient_clipping=gradient_clipping,
            rms_norm_eps=rms_norm_eps,
            key=k2,
        )
        self.out_norm = eqx.nn.RMSNorm(
            dim, eps=rms_norm_eps, use_weight=True, use_bias=False
        )
        self.gradient_clipping = float(gradient_clipping)

    def __call__(
        self,
        x: Float[Array, "T D"],
        pos_emb: Float[Array, "P D"],
        blocked_allowed: Bool[Array, "N C K"],
        *,
        valid_mask: jax.Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "T D"]:
        k_f1, k_attn, k_lconv, k_f2 = split_optional_key(key, 4, inference=inference)
        x = self.ffn1(x, key=k_f1, inference=inference, valid_mask=valid_mask)

        h = rms_norm(self.pre_attn_norm, _clip_for_norm(x, self.gradient_clipping))
        h = self.attn(
            h,
            pos_emb,
            blocked_allowed,
            key=k_attn,
            inference=inference,
            valid_mask=valid_mask,
        )
        h = rms_norm(self.post_attn_norm, _clip_for_norm(h, self.gradient_clipping))
        x = x + h

        x = self.lconv(x, key=k_lconv, inference=inference, valid_mask=valid_mask)
        x = self.ffn2(x, key=k_f2, inference=inference, valid_mask=valid_mask)
        return rms_norm(self.out_norm, _clip_for_norm(x, self.gradient_clipping))


@register_model("embeddinggemma2_audio_tower", modality="multimodal")
class EmbeddingGemma2AudioTower(eqx.Module):
    """12-layer USM Conformer audio encoder + biased output projection + projector."""

    stem: AudioSubsampleConvStem = tagged("embedding", "embedding.stem")
    rel_pos_enc: AudioRelPositionalEncoding
    blocks: tuple[AudioBlock, ...]
    output_proj: eqx.nn.Linear
    projector: MultimodalProjector = tagged("multimodal.projector")

    num_mel_bins: int = eqx.field(static=True)
    subsampling_conv_channels: tuple[int, int] = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    output_proj_dims: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    ffn_mult: int = eqx.field(static=True)
    residual_weight: float = eqx.field(static=True)
    conv_kernel_size: int = eqx.field(static=True)
    attention_chunk_size: int = eqx.field(static=True)
    attention_context_left: int = eqx.field(static=True)
    attention_context_right: int = eqx.field(static=True)
    attention_logit_cap: float = eqx.field(static=True)
    gradient_clipping: float = eqx.field(static=True)
    rms_norm_eps: float = eqx.field(static=True)

    def __init__(
        self,
        num_mel_bins: int = 128,
        subsampling_conv_channels: Sequence[int] = (128, 32),
        dim: int = 1024,
        output_proj_dims: int = 1536,
        out_dim: int = 512,
        depth: int = 12,
        num_heads: int = 8,
        ffn_mult: int = 4,
        residual_weight: float = 0.5,
        conv_kernel_size: int = 5,
        attention_chunk_size: int = 12,
        attention_context_left: int = 13,
        attention_context_right: int = 0,
        attention_logit_cap: float = 50.0,
        gradient_clipping: float = 1e10,
        rms_norm_eps: float = 1e-6,
        *,
        key: PRNGKeyArray,
    ) -> None:
        channels = tuple(int(c) for c in subsampling_conv_channels)
        if len(channels) != 2 or any(c <= 0 for c in channels):
            raise ValueError(
                "subsampling_conv_channels must contain 2 positive integers, got "
                f"{subsampling_conv_channels!r}."
            )
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}.")
        if attention_chunk_size <= 0:
            raise ValueError(
                f"attention_chunk_size must be positive, got {attention_chunk_size}."
            )
        if attention_context_left < 2:
            raise ValueError(
                f"attention_context_left must be >= 2, got {attention_context_left}."
            )
        if attention_context_right < 0:
            raise ValueError(
                f"attention_context_right must be >= 0, got {attention_context_right}."
            )

        self.num_mel_bins = num_mel_bins
        self.subsampling_conv_channels = (channels[0], channels[1])
        self.dim = dim
        self.output_proj_dims = output_proj_dims
        self.out_dim = out_dim
        self.depth = depth
        self.num_heads = num_heads
        self.ffn_mult = ffn_mult
        self.residual_weight = float(residual_weight)
        self.conv_kernel_size = conv_kernel_size
        self.attention_chunk_size = attention_chunk_size
        self.attention_context_left = attention_context_left
        self.attention_context_right = attention_context_right
        self.attention_logit_cap = float(attention_logit_cap)
        self.gradient_clipping = float(gradient_clipping)
        self.rms_norm_eps = float(rms_norm_eps)

        context_size = (
            attention_chunk_size
            + (attention_context_left - 1)
            + attention_context_right
        )
        k_stem, k_out, k_proj, *block_keys = jr.split(key, 3 + depth)
        self.stem = AudioSubsampleConvStem(
            num_mel_bins=num_mel_bins,
            subsampling_conv_channels=self.subsampling_conv_channels,
            dim=dim,
            norm_eps=self.rms_norm_eps,
            key=k_stem,
        )
        self.rel_pos_enc = AudioRelPositionalEncoding(
            dim=dim, context_size=context_size
        )
        self.blocks = tuple(
            AudioBlock(
                dim=dim,
                num_heads=num_heads,
                ffn_mult=ffn_mult,
                residual_weight=self.residual_weight,
                conv_kernel_size=conv_kernel_size,
                attention_chunk_size=attention_chunk_size,
                attention_context_left=attention_context_left,
                attention_context_right=attention_context_right,
                attention_logit_cap=self.attention_logit_cap,
                gradient_clipping=self.gradient_clipping,
                rms_norm_eps=self.rms_norm_eps,
                key=block_keys[i],
            )
            for i in range(depth)
        )
        self.output_proj = eqx.nn.Linear(
            dim, output_proj_dims, use_bias=True, key=k_out
        )
        self.projector = MultimodalProjector(
            in_dim=output_proj_dims,
            out_dim=out_dim,
            rms_norm_eps=self.rms_norm_eps,
            key=k_proj,
        )

    @property
    def model_config(self) -> dict[str, Any]:
        return {
            "num_mel_bins": self.num_mel_bins,
            "subsampling_conv_channels": list(self.subsampling_conv_channels),
            "dim": self.dim,
            "output_proj_dims": self.output_proj_dims,
            "out_dim": self.out_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "ffn_mult": self.ffn_mult,
            "residual_weight": self.residual_weight,
            "conv_kernel_size": self.conv_kernel_size,
            "attention_chunk_size": self.attention_chunk_size,
            "attention_context_left": self.attention_context_left,
            "attention_context_right": self.attention_context_right,
            "attention_logit_cap": self.attention_logit_cap,
            "gradient_clipping": self.gradient_clipping,
            "rms_norm_eps": self.rms_norm_eps,
        }

    def default_feature_spec(self) -> FeatureSpec:
        from meristax.training.config import FeatureSpec

        return FeatureSpec("__call__", "BTC", "all", None)

    @staticmethod
    def soft_token_mask(audio_mask: Bool[Array, " T"]) -> Bool[Array, " A_out"]:
        """Weight-free 4x stride-2 decimation mask matching the conv stem."""
        return _subsample_mask(audio_mask)

    def _blocked_allowed_mask(self, out_mask: Bool[Array, " A_out"]) -> jax.Array:
        seq_len = out_mask.shape[0]
        chunk = self.attention_chunk_size
        max_past = self.attention_context_left - 1
        max_future = self.attention_context_right
        context_size = chunk + max_past + max_future
        num_blocks = (seq_len + chunk - 1) // chunk

        block_starts = jnp.arange(num_blocks, dtype=jnp.int32) * chunk
        q_idx = (
            block_starts[:, None, None]
            + jnp.arange(chunk, dtype=jnp.int32)[None, :, None]
        )
        kv_idx = (
            block_starts[:, None, None]
            + jnp.arange(context_size, dtype=jnp.int32)[None, None, :]
            - max_past
        )
        in_bounds_q = q_idx < seq_len
        in_bounds_kv = (kv_idx >= 0) & (kv_idx < seq_len)
        safe_kv = jnp.clip(kv_idx, 0, max(seq_len - 1, 0))
        kv_valid = in_bounds_kv & out_mask[safe_kv]

        dist = q_idx - kv_idx
        left_ok = (dist >= 0) & (dist < max_past)
        right_ok = (dist < 0) & (-dist < max_future)
        return in_bounds_q & kv_valid & (left_ok | right_ok)

    def __call__(
        self,
        audio_features: Float[Array, "T F"],
        audio_mask: Bool[Array, " T"],
        *,
        checkpoint: bool = False,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "A_out out_dim"]:
        _check_checkpoint_flag(checkpoint)
        _check_inference_flag(inference)
        if audio_features.ndim != 2 or audio_features.shape[-1] != self.num_mel_bins:
            raise ValueError(
                f"audio_features must have shape (T, {self.num_mel_bins}), "
                f"got {audio_features.shape}."
            )
        mask_bool = jnp.asarray(audio_mask, dtype=jnp.bool_)
        if mask_bool.shape != (audio_features.shape[0],):
            raise ValueError(
                f"audio_mask must have shape ({audio_features.shape[0]},), "
                f"got {mask_bool.shape}."
            )

        k_stem, k_out, k_proj, *block_keys = split_optional_key(
            key, 3 + self.depth, inference=inference
        )
        hidden, out_mask = self.stem(
            audio_features, mask_bool, key=k_stem, inference=inference
        )
        pos_emb = self.rel_pos_enc.table
        blocked_allowed = self._blocked_allowed_mask(out_mask)

        for block, block_key in zip(self.blocks, block_keys, strict=True):
            if checkpoint:
                hidden = jax.checkpoint(
                    lambda h, b=block, bk=block_key: b(
                        h,
                        pos_emb,
                        blocked_allowed,
                        valid_mask=out_mask[:, None],
                        key=bk,
                        inference=inference,
                    )
                )(hidden)
            else:
                hidden = block(
                    hidden,
                    pos_emb,
                    blocked_allowed,
                    valid_mask=out_mask[:, None],
                    key=block_key,
                    inference=inference,
                )

        hidden = _apply_linear(
            self.output_proj,
            hidden,
            key=k_out,
            inference=inference,
            site=0,
            valid_mask=out_mask[:, None],
        )
        projected = self.projector(
            hidden, key=k_proj, inference=inference, valid_mask=out_mask[:, None]
        )
        return jnp.where(out_mask[:, None], projected, jnp.zeros_like(projected))
