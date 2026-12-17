"""Tests for activation quantization containers, attention sites, and activation_plan."""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import pytest

import meristax.quantize as mxq
from meristax.core.layers import (
    ActQuantized,
    Attention,
    AttentionActQuant,
    CrossAttention,
    Mlp,
    SwiGlu,
    with_attention_implementation,
)
from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim
from meristax.core.layers.activation import (
    _ACT_REGISTRY,
    _ONE_SIDED_ACTS,
    is_one_sided_activation,
    register_act,
)
from meristax.core.layers.attention import chunked_attention
from meristax.core.layers.ffn import WeightNormLinear
from meristax.core.layers.rotary import make_1d_rotary_factors
from meristax.core.ops import softmax
from meristax.finetune.config import TargetSpec
from meristax.finetune.peft.prefix import PrefixAttention
from meristax.multimodal.models.embeddinggemma2.audio import (
    AudioAttention,
    AudioFeedForward,
    AudioLightConv1d,
    AudioRelPositionalEncoding,
    AudioSubsampleConvStem,
    ClippableLinear,
)
from meristax.multimodal.models.embeddinggemma2.text import (
    TextAttention,
    TextMLP,
    _block_local_sliding_attention,
)
from meristax.multimodal.models.embeddinggemma2.vision import (
    VisionAttention,
    VisionAxialRotaryEmbedding,
    VisionMLP,
)
from meristax.tabular.layers.attention import Attention as TabularAttention
from meristax.tabular.layers.attention import CrossAttention as TabularCrossAttention
from meristax.tabular.layers.attention import (
    InContextAttention,
    _scaled_dot_product_attention,
)
from meristax.tabular.layers.decoder import AttentionDecoder
from meristax.vision.layers.attention import (
    MMSA,
    SHMA,
    SHSA,
    SQA,
    ConvAttention,
    LinearAttention,
    WindowedAttention,
)
from meristax.vision.layers.convolution import (
    ATConv,
    ConvNeXtBlock,
    FasterNetBlock,
    ShiftFFN,
    ShiftNeck,
)
from meristax.vision.layers.downsample import ConvNeXtOverlapStem
from meristax.vision.layers.patch import ConvPatchEmbed, SEPatchMerging
from meristax.vision.layers.squeeze_excite import SEModule
from meristax.vision.models import VisionTransformer
from meristax.vision.models.sam3.detector import SegmentationHead
from meristax.vision.models.sam3.tracker import _attend_packed_memory


def _dyn_q() -> lignax.DynamicQuantizer:
    return lignax.DynamicQuantizer(spec=lignax.presets.a8_dynamic_per_token)


def _static_q(*, scale: float = 0.05, symmetric: bool = True) -> lignax.StaticQuantizer:
    spec = (
        lignax.presets.a8_static_per_tensor
        if symmetric
        else lignax.QSpec(
            encoding=lignax.Encoding(
                format=lignax.IntFormat(bits=8, signed=False),
                scales=(lignax.ScaleLevel(lignax.Tensor(), "float32", False),),
            ),
            range=lignax.fixed,
        )
    )
    return lignax.StaticQuantizer.from_range(
        jnp.float32(-scale * 127.0 if symmetric else 0.0),
        jnp.float32(scale * 127.0 if symmetric else scale * 255.0),
        spec,
    )


def test_containers_validation_static_delegation_and_batched_dispatch():
    lin = eqx.nn.Linear(16, 8, key=jr.PRNGKey(0))
    dq = _dyn_q()
    stoch_q = lignax.DynamicQuantizer(
        spec=dataclasses.replace(
            lignax.presets.a8_dynamic_per_token, rounding="stochastic"
        )
    )

    with pytest.raises(ValueError, match="non-None"):
        ActQuantized(lin, None)
    with pytest.raises(ValueError, match="Stochastic"):
        ActQuantized(lin, stoch_q)

    wrapped = ActQuantized(lin, dq)
    with pytest.raises(ValueError, match="cannot wrap another ActQuantized"):
        ActQuantized(wrapped, dq)

    # Static Equinox dataclass fields delegate, while dynamic arrays (.weight/.bias) do not.
    assert wrapped.in_features == 16
    assert wrapped.out_features == 8
    assert not hasattr(wrapped, "weight")
    assert not hasattr(wrapped, "bias")
    assert wrapped._needs_key is False

    # AttentionActQuant rejects all-None and stochastic rounding.
    with pytest.raises(ValueError, match="at least one"):
        AttentionActQuant()
    with pytest.raises(ValueError, match="Stochastic"):
        AttentionActQuant(probs=stoch_q)

    # _call_batched handles both flatten_leading=False (_apply_linear) and True (_apply_module_last_dim).
    x3 = jr.normal(jr.PRNGKey(1), (2, 4, 16))
    y_lin = _apply_linear(wrapped, x3)
    y_flat = _apply_module_last_dim(wrapped, x3)
    assert y_lin.shape == (2, 4, 8)
    assert jnp.allclose(y_lin, y_flat, atol=1e-6)

    # Direct 1D vector invocation also quantizes input.
    x1 = jr.normal(jr.PRNGKey(2), (16,))
    assert jnp.allclose(wrapped(x1), lin(dq(x1)), atol=1e-6)

    # An output quantizer is applied to the layer result, with or without an input quantizer.
    out_q = lignax.StaticQuantizer.from_range(
        jnp.float32(-0.5), jnp.float32(0.5), lignax.presets.a8_static_per_tensor
    )
    assert jnp.allclose(ActQuantized(lin, dq, out_q)(x1), out_q(lin(dq(x1))), atol=1e-6)
    out_only = ActQuantized(lin, None, out_q)
    y_out = out_only(x1)
    assert jnp.allclose(y_out, out_q(lin(x1)), atol=1e-6)
    # The float result leaves the calibrated range; the quantized one sits on its grid.
    assert jnp.abs(lin(x1)).max() > 0.5
    codes = y_out / out_q.scale
    assert jnp.allclose(codes, jnp.rint(codes), atol=1e-4)
    assert codes.min() >= -128 and codes.max() <= 127
    y_ref3 = jax.vmap(jax.vmap(lambda v: out_q(lin(v))))(x3)
    assert jnp.allclose(_apply_linear(out_only, x3), y_ref3, atol=1e-6)
    assert jnp.allclose(_apply_module_last_dim(out_only, x3), y_ref3, atol=1e-6)
    with pytest.raises(ValueError, match="Stochastic"):
        ActQuantized(lin, None, stoch_q)

    # ClippableLinear._call_batched preserves input/output clamping around ActQuantized.linear.
    clip_lin = ClippableLinear(16, 8, key=jr.PRNGKey(3))
    clip_lin = eqx.tree_at(
        lambda m: (m.input_min, m.input_max, m.output_min, m.output_max),
        clip_lin,
        (
            jnp.float32(-0.5),
            jnp.float32(0.5),
            jnp.float32(-0.25),
            jnp.float32(0.25),
        ),
    )
    clip_wrapped = eqx.tree_at(
        lambda m: m.linear, clip_lin, ActQuantized(clip_lin.linear, dq)
    )
    x2 = jr.normal(jr.PRNGKey(4), (5, 16)) * 3.0
    out_batched = _apply_linear(clip_wrapped, x2)
    out_flat = _apply_module_last_dim(clip_wrapped, x2)
    out_ref = jnp.clip(
        jax.vmap(clip_lin.linear)(dq(jnp.clip(x2, -0.5, 0.5))), -0.25, 0.25
    )
    assert jnp.allclose(out_batched, out_ref, atol=1e-6)
    assert jnp.allclose(out_flat, out_ref, atol=1e-6)


def test_inactive_attention_act_quant_produces_identical_stablehlo_and_cudnn_guards():
    from meristax.core.layers.attention import _unfused_dot_product_attention

    key = jr.PRNGKey(10)
    x = jr.normal(jr.PRNGKey(11), (8, 16))
    ctx = jr.normal(jr.PRNGKey(12), (6, 16))
    q_sdpa = jr.normal(jr.PRNGKey(20), (4, 8, 4))
    k_sdpa = jr.normal(jr.PRNGKey(21), (4, 6, 4))
    v_sdpa = jr.normal(jr.PRNGKey(22), (4, 6, 4))

    def _strip_fn_name(hlo: str) -> str:
        return "\n".join(
            line for line in hlo.splitlines() if not line.startswith("module @")
        )

    # 1. _unfused_dot_product_attention(..., act_quant=None) emits string-identical
    # StableHLO to the inline pre-refactor SDPA expression (both ellipsis and rank-3 modes).
    def baseline_sdpa_ellipsis(q, k, v):
        attn = jnp.einsum(
            "...hqd,...hkd->...hqk", q, k, preferred_element_type=jnp.float32
        ) / jnp.sqrt(4)
        attn = jax.nn.softmax(attn, axis=-1, where=None).astype(q.dtype)
        return jnp.einsum("...hqk,...hkd->...hqd", attn, v)

    def baseline_sdpa_rank3(q, k, v):
        attn = jnp.einsum(
            "hqd,hkd->hqk", q, k, preferred_element_type=jnp.float32
        ) / jnp.sqrt(4)
        attn = jax.nn.softmax(attn, axis=-1, where=None).astype(q.dtype)
        return jnp.einsum("hqk,hkd->hqd", attn, v)

    hlo_ref_e = _strip_fn_name(
        jax.jit(baseline_sdpa_ellipsis)
        .lower(q_sdpa, k_sdpa, v_sdpa)
        .as_text("stablehlo")
    )
    hlo_act_e = _strip_fn_name(
        jax.jit(
            lambda q, k, v: _unfused_dot_product_attention(
                q,
                k,
                v,
                head_dim=4,
                out_dtype=q.dtype,
                use_ellipsis=True,
                act_quant=None,
            )
        )
        .lower(q_sdpa, k_sdpa, v_sdpa)
        .as_text("stablehlo")
    )
    assert hlo_act_e == hlo_ref_e

    hlo_ref_r3 = _strip_fn_name(
        jax.jit(baseline_sdpa_rank3).lower(q_sdpa, k_sdpa, v_sdpa).as_text("stablehlo")
    )
    hlo_act_r3 = _strip_fn_name(
        jax.jit(
            lambda q, k, v: _unfused_dot_product_attention(
                q,
                k,
                v,
                head_dim=4,
                out_dtype=q.dtype,
                use_ellipsis=False,
                act_quant=None,
            )
        )
        .lower(q_sdpa, k_sdpa, v_sdpa)
        .as_text("stablehlo")
    )
    assert hlo_act_r3 == hlo_ref_r3

    # 2. Attention, CrossAttention, PrefixAttention emit zero quant ops when act_quant=None
    attn = Attention(dim=16, num_heads=4, key=key)
    cross = CrossAttention(dim=16, num_heads=4, key=key)
    pref_state = jnp.zeros((2, 4, 3, 4), dtype=jnp.float32)
    pref = PrefixAttention(attn, pref_state)
    assert attn.act_quant is None and cross.act_quant is None
    for hlo in (
        jax.jit(lambda m, inp: m(inp, inference=True))
        .lower(attn, x)
        .as_text("stablehlo"),
        jax.jit(lambda m, qx, kv: m(qx, kv, inference=True))
        .lower(cross, x, ctx)
        .as_text("stablehlo"),
        jax.jit(lambda m, inp: m(inp, inference=True))
        .lower(pref, x)
        .as_text("stablehlo"),
    ):
        assert "stablehlo.dot" in hlo
        assert "stablehlo.round_nearest" not in hlo

    # 3. chunked_attention with pad_q > 0 must NOT emit tail-mask ops when act_quant is None,
    # whereas active probs quantization emits the tail-row validity comparison.
    q = jr.normal(jr.PRNGKey(13), (4, 7, 4))
    k = jr.normal(jr.PRNGKey(14), (2, 7, 4))
    v = jr.normal(jr.PRNGKey(15), (2, 7, 4))
    hlo_chunk_none = (
        jax.jit(
            lambda a, b, c: chunked_attention(a, b, c, chunk_size=4, inference=True)
        )
        .lower(q, k, v)
        .as_text("stablehlo")
    )
    hlo_chunk_active = (
        jax.jit(
            lambda a, b, c: chunked_attention(
                a,
                b,
                c,
                chunk_size=4,
                inference=True,
                act_quant=AttentionActQuant(probs=_static_q(symmetric=False)),
            )
        )
        .lower(q, k, v)
        .as_text("stablehlo")
    )
    assert "stablehlo.select" not in hlo_chunk_none
    assert hlo_chunk_none.count("stablehlo.compare") == 1
    assert "stablehlo.select" in hlo_chunk_active
    assert "stablehlo.round_nearest_even" in hlo_chunk_active

    # 5. TextAttention & VisionAttention default act_quant is None
    t_attn = TextAttention(
        dim=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        is_sliding=True,
        sliding_window=2,
        sliding_window_block_size=4,
        full_attention_chunk_size=4,
        key=key,
    )
    v_attn = VisionAttention(
        dim=16, num_heads=4, head_dim=4, attention_chunk_size=4, key=key
    )
    assert t_attn.act_quant is None
    assert v_attn.act_quant is None

    # cuDNN rejection across Attention, CrossAttention, PrefixAttention, VisionAttention,
    # and with_attention_implementation(..., "cudnn").
    aq = AttentionActQuant(probs=_static_q(symmetric=False))
    attn_q = eqx.tree_at(lambda m: m.act_quant, attn, aq, is_leaf=lambda v: v is None)
    cross_q = eqx.tree_at(lambda m: m.act_quant, cross, aq, is_leaf=lambda v: v is None)
    v_attn_q = eqx.tree_at(
        lambda m: m.act_quant, v_attn, aq, is_leaf=lambda v: v is None
    )
    pref_q = PrefixAttention(attn_q, pref_state)

    for mod in (attn_q, cross_q, v_attn_q, pref_q):
        with pytest.raises(ValueError, match="with_attention_implementation"):
            with_attention_implementation(mod, "cudnn")

    # Direct forward-time cuDNN guard when implementation="cudnn" and act_quant is set
    attn_cudnn = eqx.tree_at(
        lambda m: m.act_quant,
        with_attention_implementation(attn, "cudnn"),
        aq,
        is_leaf=lambda v: v is None,
    )
    with pytest.raises(ValueError, match="cudnn"):
        attn_cudnn(x, inference=True)
    v_cudnn = eqx.tree_at(
        lambda m: m.act_quant,
        with_attention_implementation(v_attn, "cudnn"),
        aq,
        is_leaf=lambda v: v is None,
    )
    rope = VisionAxialRotaryEmbedding(head_dim=4)
    pos = jnp.zeros((8, 2), dtype=jnp.int32)
    with pytest.raises(ValueError, match="cudnn"):
        v_cudnn(
            x, jnp.ones((8,), dtype=jnp.bool_), rope, rope.factors(pos), inference=True
        )
    pref_cudnn = PrefixAttention(attn_cudnn, pref_state)
    with pytest.raises(ValueError, match="cudnn"):
        pref_cudnn(x, inference=True)


def test_chunked_and_sliding_attention_gqa_mqa_validation_and_lsq_gradient_parity():
    key = jr.PRNGKey(20)
    # 5D GQA & MQA (kv_heads=1, q_heads=4) with head-indexed mask and pad_q > 0
    q = jr.normal(key, (4, 7, 8))
    k = jr.normal(jr.PRNGKey(21), (1, 7, 8))
    v = jr.normal(jr.PRNGKey(22), (1, 7, 8))
    head_mask = jnp.ones((4, 7, 7), dtype=jnp.bool_).at[:, :, -1].set(False)
    aq = AttentionActQuant(
        q=_static_q(), k=_static_q(), v=_static_q(), probs=_static_q(symmetric=False)
    )
    out_unchunked = chunked_attention(
        q, k, v, allowed=head_mask, chunk_size=7, inference=True, act_quant=aq
    )
    out_chunked = chunked_attention(
        q, k, v, allowed=head_mask, chunk_size=3, inference=True, act_quant=aq
    )
    assert jnp.allclose(out_unchunked, out_chunked, atol=1e-5, rtol=1e-5)

    # Reject DynamicQuantizer(Tensor()) and query-axis-varying static/learned scales on probs
    dyn_tensor_aq = AttentionActQuant(
        probs=lignax.DynamicQuantizer(spec=lignax.presets.a8_per_tensor)
    )
    with pytest.raises(ValueError, match="DynamicQuantizer"):
        chunked_attention(
            q, k, v, chunk_size=3, inference=True, act_quant=dyn_tensor_aq
        )

    q_varying_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=False),
            scales=(
                lignax.ScaleLevel(
                    lignax.Channel(reduce_axes=(-3, -1)), "float32", False
                ),
            ),
        ),
        range=lignax.fixed,
    )
    q_varying_sq = lignax.StaticQuantizer.from_range(
        jnp.zeros((1, 7, 1), dtype=jnp.float32),
        jnp.ones((1, 7, 1), dtype=jnp.float32),
        q_varying_spec,
    )
    with pytest.raises(ValueError, match="query-axis-varying"):
        chunked_attention(
            q,
            k,
            v,
            chunk_size=3,
            inference=True,
            act_quant=AttentionActQuant(probs=q_varying_sq),
        )

    # Analytical LSQ gradient parity: chunked_attention vs unchunked LearnedQuantizer(grad_scale="lsq")
    lsq_probs_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=False),
            scales=(lignax.ScaleLevel(lignax.Tensor(), "float32", False),),
        ),
        range=lignax.Learned(init="minmax", grad_scale="lsq"),
    )
    lsq_q = lignax.LearnedQuantizer.from_range(
        jnp.float32(0.0), jnp.float32(1.0), lsq_probs_spec
    )
    q2 = jr.normal(jr.PRNGKey(23), (2, 7, 8))
    k2 = jr.normal(jr.PRNGKey(24), (2, 7, 8))
    v2 = jr.normal(jr.PRNGKey(25), (2, 7, 8))
    valid_keys = jnp.array([True, True, True, True, True, True, False])

    def loss_chunked(lq: lignax.LearnedQuantizer, chunk_sz: int) -> jax.Array:
        out = chunked_attention(
            q2,
            k2,
            v2,
            allowed=valid_keys[None, None, :],
            chunk_size=chunk_sz,
            inference=True,
            act_quant=AttentionActQuant(probs=lq),
        )
        return jnp.sum(out**2)

    g_unchunked = jax.grad(loss_chunked)(lsq_q, 7)
    g_chunked = jax.grad(loss_chunked)(lsq_q, 3)
    assert jnp.allclose(
        g_chunked.raw_scale, g_unchunked.raw_scale, rtol=1e-5, atol=1e-5
    )
    assert jnp.allclose(
        g_chunked.raw_zero_point, g_unchunked.raw_zero_point, rtol=1e-5, atol=1e-5
    )

    # Verify exact closed-form LSQ 1 / sqrt(N * qmax) scaling against grad_scale=None
    noscale_q = lignax.LearnedQuantizer.from_range(
        jnp.float32(0.0),
        jnp.float32(1.0),
        dataclasses.replace(
            lsq_probs_spec, range=lignax.Learned(init="minmax", grad_scale=None)
        ),
    )
    g_noscale = jax.grad(loss_chunked)(noscale_q, 3)
    expected_factor = 1.0 / (float(2 * 7 * 7) * 255.0) ** 0.5
    assert jnp.allclose(
        g_chunked.raw_scale, g_noscale.raw_scale * expected_factor, rtol=1e-5, atol=1e-5
    )

    # Block-local sliding attention: verify long sequence (num_blocks > 1, pad_right > 0)
    # matches dense sliding attention and has matching LSQ gradients.
    seq_len = 11
    q_s = jr.normal(jr.PRNGKey(26), (4, seq_len, 8))
    k_s = jr.normal(jr.PRNGKey(27), (2, seq_len, 8))
    v_s = jr.normal(jr.PRNGKey(28), (2, seq_len, 8))
    key_valid = jnp.ones((seq_len,), dtype=jnp.bool_).at[-1].set(False)
    pos = jnp.arange(seq_len, dtype=jnp.int32)
    band = jnp.abs(pos[:, None] - pos[None, :]) <= 2
    dense_allowed = (band & key_valid[None, :])[None, :, :]
    out_dense_s = chunked_attention(
        q_s,
        k_s,
        v_s,
        allowed=dense_allowed,
        chunk_size=seq_len,
        scale=1.0,
        inference=True,
        act_quant=aq,
    )
    out_block_s = _block_local_sliding_attention(
        q_s,
        k_s,
        v_s,
        key_valid,
        sliding_window=2,
        block_size=4,
        inference=True,
        act_quant=aq,
    )
    assert jnp.allclose(out_dense_s, out_block_s, atol=1e-5, rtol=1e-5)

    # Analytical LSQ scaling factor in _block_local_sliding_attention uses (q_heads * seq_len * win_len)
    win_len = 4 + 2 * 2
    g_slide_lsq = jax.grad(
        lambda lq: jnp.sum(
            _block_local_sliding_attention(
                q_s,
                k_s,
                v_s,
                key_valid,
                sliding_window=2,
                block_size=4,
                inference=True,
                act_quant=AttentionActQuant(probs=lq),
            )
            ** 2
        )
    )(lsq_q)
    g_slide_plain = jax.grad(
        lambda lq: jnp.sum(
            _block_local_sliding_attention(
                q_s,
                k_s,
                v_s,
                key_valid,
                sliding_window=2,
                block_size=4,
                inference=True,
                act_quant=AttentionActQuant(probs=lq),
            )
            ** 2
        )
    )(noscale_q)
    slide_factor = 1.0 / (float(4 * seq_len * win_len) * 255.0) ** 0.5
    assert jnp.allclose(
        g_slide_lsq.raw_scale,
        g_slide_plain.raw_scale * slide_factor,
        rtol=1e-5,
        atol=1e-5,
    )

    # Full TextAttention forward with rotary and act_quant on sliding path
    t_attn = TextAttention(
        dim=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        is_sliding=True,
        sliding_window=2,
        sliding_window_block_size=4,
        full_attention_chunk_size=4,
        key=jr.PRNGKey(29),
    )
    t_attn_q = eqx.tree_at(
        lambda m: m.act_quant, t_attn, aq, is_leaf=lambda v: v is None
    )
    rotary = make_1d_rotary_factors(seq_len, 4, theta=10000.0)
    t_out = t_attn_q(
        jr.normal(jr.PRNGKey(30), (seq_len, 16)), key_valid, rotary, inference=True
    )
    assert t_out.shape == (seq_len, 16)
    assert jnp.all(jnp.isfinite(t_out))


def test_one_sided_activation_and_children_truth_table():
    # Built-in one-sided functions & wrappers
    for fn in (
        jax.nn.relu,
        jax.nn.relu6,
        jax.nn.gelu,
        jax.nn.silu,
        jax.nn.swish,
        jax.nn.elu,
        jax.nn.celu,
        jax.nn.selu,
        jax.nn.softplus,
        jax.nn.hard_swish,
        jax.nn.sigmoid,
        jax.nn.hard_sigmoid,
        softmax,
        eqx.nn.Lambda(jax.nn.gelu),
        functools.partial(jax.nn.gelu, approximate=True),
        functools.partial(jax.nn.elu, alpha=1.0),
        functools.partial(jax.nn.celu, alpha=0.5),
    ):
        assert is_one_sided_activation(fn), f"Expected one-sided: {fn!r}"

    # Two-sided & elu/celu alpha > 1.0
    for fn in (
        jnp.tanh,
        jax.nn.tanh,
        functools.partial(jax.nn.elu, alpha=1.5),
        functools.partial(jax.nn.celu, alpha=2.0),
        lambda x: x,
    ):
        assert not is_one_sided_activation(fn), f"Expected two-sided: {fn!r}"

    # Custom register_act(..., one_sided=True)
    def _custom_one_sided(x):
        return jnp.maximum(x, 0.0)

    try:
        register_act(name="_test_one_sided_tmp", one_sided=True)(_custom_one_sided)
        assert is_one_sided_activation(_custom_one_sided)
    finally:
        _ACT_REGISTRY.pop("_test_one_sided_tmp", None)
        _ONE_SIDED_ACTS.discard(_custom_one_sided)

    # Module _one_sided_input_children truth table
    k = jr.PRNGKey(31)
    assert Mlp(
        16, hidden_dim=32, act_layer="gelu", key=k
    )._one_sided_input_children() == ("fc2",)
    assert (
        Mlp(
            16, hidden_dim=32, act_layer="gelu", norm_layer="layernorm", key=k
        )._one_sided_input_children()
        == ()
    )
    assert (
        Mlp(16, hidden_dim=32, act_layer=jax.nn.tanh, key=k)._one_sided_input_children()
        == ()
    )
    assert ConvNeXtBlock(16, use_grn=False, key=k)._one_sided_input_children() == (
        "pwconv2",
    )
    assert ConvNeXtBlock(16, use_grn=True, key=k)._one_sided_input_children() == ()
    assert AudioFeedForward(16, ffn_mult=2, key=k)._one_sided_input_children() == (
        "fc2",
    )
    assert AudioLightConv1d(
        16, conv_kernel_size=3, key=k
    )._one_sided_input_children() == ("linear_end",)
    assert not hasattr(SwiGlu(16, hidden_dim=32, key=k), "_one_sided_input_children")
    assert not hasattr(TextMLP(16, 32, key=k), "_one_sided_input_children")
    assert not hasattr(VisionMLP(16, 32, key=k), "_one_sided_input_children")


def _segmentation_head_pixels(head: SegmentationHead, low: jax.Array) -> jax.Array:
    k_mid, k_high, k_mem, k_query, k_prompt = jr.split(jr.PRNGKey(71), 5)
    return head(
        (jr.normal(k_high, (16, 16, 16)), jr.normal(k_mid, (16, 8, 8)), low),
        jr.normal(k_mem, (16, 16)),
        jr.normal(k_query, (3, 16)),
        jr.normal(k_prompt, (2, 16)),
        jnp.ones(2, dtype=bool),
    )


# (module factory taking the activation, forward, input shape, children read after it)
_ONE_SIDED_CHILD_CASES = {
    "se_module": (
        lambda act: SEModule(8, key=jr.PRNGKey(72)),
        lambda m, x: m(x),
        (8, 6, 6),
        ("fc2",),
    ),
    "sqa": (
        lambda act: SQA(16, 2, key=jr.PRNGKey(72)),
        lambda m, x: m(x[1:], x[:1], inference=True),
        (6, 16),
        ("proj2",),
    ),
    "mmsa": (
        lambda act: MMSA(16, 2, key=jr.PRNGKey(72)),
        lambda m, x: m(x, inference=True),
        (5, 16),
        ("attn_proj2",),
    ),
    "audio_conv_stem": (
        lambda act: AudioSubsampleConvStem(8, (4, 4), 16, key=jr.PRNGKey(72)),
        lambda m, x: m(x, jnp.ones(x.shape[0], dtype=bool), inference=True)[0],
        (16, 8),
        ("input_proj",),
    ),
    "sam3_segmentation_head": (
        lambda act: SegmentationHead(16, 2, key=jr.PRNGKey(72)),
        _segmentation_head_pixels,
        (16, 4, 4),
        ("instance_proj",),
    ),
    "fasternet_block": (
        lambda act: FasterNetBlock(8, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x, inference=True),
        (8, 6, 6),
        ("pw_conv2",),
    ),
    "atconv": (
        lambda act: ATConv(8, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x, inference=True),
        (8, 6, 6),
        ("kernel_gen",),
    ),
    "shift_neck": (
        lambda act: ShiftNeck(16, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x, inference=True),
        (16, 6, 6),
        ("expand",),
    ),
    "shift_ffn": (
        lambda act: ShiftFFN(8, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x, inference=True),
        (8, 6, 6),
        ("conv2",),
    ),
    "convnext_overlap_stem": (
        lambda act: ConvNeXtOverlapStem(
            3, out_channels=8, act_layer=act, key=jr.PRNGKey(72)
        ),
        lambda m, x: m(x),
        (3, 16, 16),
        ("conv2",),
    ),
    "conv_patch_embed": (
        lambda act: ConvPatchEmbed(3, 8, 16, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x),
        (3, 16, 16),
        ("conv2",),
    ),
    "se_patch_merging": (
        lambda act: SEPatchMerging(8, 16, act_layer=act, key=jr.PRNGKey(72)),
        lambda m, x: m(x),
        (8, 8, 8),
        ("conv2", "conv3"),
    ),
}
# These read a fixed ReLU or softmax; the others follow their configured activation.
_FIXED_ONE_SIDED = {
    "se_module",
    "sqa",
    "mmsa",
    "audio_conv_stem",
    "sam3_segmentation_head",
}


@pytest.mark.parametrize("case", sorted(_ONE_SIDED_CHILD_CASES))
def test_declared_one_sided_children_read_non_negative_inputs(case: str):
    factory, forward, shape, children = _ONE_SIDED_CHILD_CASES[case]
    everywhere = {"include_head": True, "include_embeddings": True}
    spec = lignax.presets.a8_static_per_tensor

    module = factory(jax.nn.relu)
    assert module._one_sided_input_children() == children
    plan = mxq.activation_plan(module, spec, **everywhere)
    _, report = mxq.calibrate_activations(
        module, plan, forward, [jr.normal(jr.PRNGKey(73), shape)], mode="static"
    )
    sites = {site.path: site for site in plan.sites}
    stats = {site.path: site for site in report.sites}
    declared = {f"{child}.quantizer" for child in children}
    for path in declared:
        assert sites[path].asymmetry_reason == "one_sided_activation"
        assert not sites[path].spec.encoding.format.signed
        # After a ReLU or a softmax nothing is negative, on noise that is.
        assert stats[path].observed and stats[path].min_val >= 0.0
        assert stats[path].max_val > 0.0
    if case == "mmsa":
        assert stats["attn_proj2.quantizer"].max_val <= 1.0
    # The module's own first projection reads the signed noise and stays two-sided.
    signed = [
        path
        for path, site in sites.items()
        if site.kind == "input" and stats[path].min_val < 0.0
    ]
    assert signed and declared.isdisjoint(signed)
    assert all(sites[path].asymmetry_reason == "two_sided" for path in signed)

    if case not in _FIXED_ONE_SIDED:
        two_sided = factory(jnp.tanh)
        assert two_sided._one_sided_input_children() == ()
        tanh_plan = mxq.activation_plan(two_sided, spec, **everywhere)
        assert {
            site.asymmetry_reason for site in tanh_plan.sites if site.path in declared
        } == {"two_sided"}


def _audio_attention_forward(attn: AudioAttention, x: jax.Array) -> jax.Array:
    blocks = -(-x.shape[0] // attn.chunk_size)
    return attn(
        x,
        AudioRelPositionalEncoding(16, attn.context_size).table,
        jnp.ones((blocks, attn.chunk_size, attn.context_size), dtype=bool),
        inference=True,
    )


# (attention factory, forward, input shape, probabilities stay within [0, 1])
_ATTENTION_SLOT_CASES = {
    "windowed": (
        lambda key: WindowedAttention(16, 2, resolution=4, seq_len=16, key=key),
        lambda m, x: m(x, inference=True),
        (16, 16),
        True,
    ),
    "shsa": (lambda key: SHSA(16, 4, 8, key=key), lambda m, x: m(x), (16, 4, 4), True),
    "shma": (
        lambda key: SHMA(16, num_heads=2, key=key),
        lambda m, x: m(x, inference=True),
        (16, 4, 4),
        True,
    ),
    "shma_windowed": (
        lambda key: SHMA(16, num_heads=2, window_size=2, key=key),
        lambda m, x: m(x, inference=True),
        (16, 4, 4),
        True,
    ),
    # The probs slot of MMSA holds the head-mixed weights, which a linear layer produces.
    "mmsa": (
        lambda key: MMSA(16, 2, key=key),
        lambda m, x: m(x, inference=True),
        (5, 16),
        False,
    ),
    "sqa": (
        lambda key: SQA(16, 2, key=key),
        lambda m, x: m(x[1:], x[:1], inference=True),
        (6, 16),
        True,
    ),
    "conv_attention_softmax": (
        lambda key: ConvAttention(16, att_kernel=3, att_stride=2, key=key),
        lambda m, x: m(x, inference=True),
        (16, 8, 8),
        True,
    ),
    "conv_attention_sigmoid": (
        lambda key: ConvAttention(
            16, att_kernel=3, att_stride=2, attention_type="sigmoid", key=key
        ),
        lambda m, x: m(x, inference=True),
        (16, 8, 8),
        True,
    ),
    "tabular_attention": (
        lambda key: TabularAttention(16, 2, key=key),
        lambda m, x: m(x, inference=True),
        (6, 16),
        True,
    ),
    "tabular_cross_attention": (
        lambda key: TabularCrossAttention(16, 2, key=key),
        lambda m, x: m(x[:2], x[2:], inference=True),
        (6, 16),
        True,
    ),
    "tabular_in_context_attention": (
        lambda key: InContextAttention(16, 4, key=key),
        lambda m, x: m(x, 4, inference=True),
        (6, 16),
        True,
    ),
    "tabular_in_context_attention_fewer_test_heads": (
        lambda key: InContextAttention(16, 4, num_kv_heads_test=2, key=key),
        lambda m, x: m(x, 4, inference=True),
        (6, 16),
        True,
    ),
    "tabular_attention_decoder": (
        lambda key: AttentionDecoder(3, 16, head_dim=8, num_heads=2, key=key),
        lambda m, x: m(x[:4], x[4:], jnp.array([0, 1, 2, 1]), 4, inference=True),
        (6, 16),
        True,
    ),
    "audio": (
        lambda key: AudioAttention(16, 2, chunk_size=4, context_left=3, key=key),
        _audio_attention_forward,
        (8, 16),
        True,
    ),
}


@pytest.mark.parametrize("case", sorted(_ATTENTION_SLOT_CASES))
def test_softmax_attention_layers_expose_and_calibrate_all_four_sites(case: str):
    factory, forward, shape, bounded_probs = _ATTENTION_SLOT_CASES[case]
    attention = factory(jr.PRNGKey(80))
    assert attention.act_quant is None
    plan = mxq.activation_plan(
        attention, lignax.presets.a8_static_per_tensor, include_qkv_inputs=True
    )
    sites = {site.path: site for site in plan.sites}
    slots = {f"act_quant.{slot}" for slot in ("q", "k", "v", "probs")}
    assert slots <= set(sites)
    skipped = dict(mxq.explain_activations(attention, plan).skipped)
    assert "unsupported_attention" not in skipped.values()

    x = jr.normal(jr.PRNGKey(81), shape)
    # Every slot must lie on the forward path: an unobserved site is an error here.
    calibrated, report = mxq.calibrate_activations(
        attention, plan, forward, [x], mode="static", allow_unobserved=False
    )
    stats = {site.path: site for site in report.sites}
    assert all(stats[path].observed for path in slots)
    for operand in ("q", "k"):
        assert stats[f"act_quant.{operand}"].min_val < 0.0
        assert stats[f"act_quant.{operand}"].max_val > 0.0
    if bounded_probs:
        assert stats["act_quant.probs"].min_val >= 0.0
        assert stats["act_quant.probs"].max_val <= 1.0
    for slot in ("q", "k", "v", "probs"):
        assert isinstance(getattr(calibrated.act_quant, slot), lignax.StaticQuantizer)

    float_out = forward(attention, x)
    quantized_out = forward(calibrated, x)
    assert quantized_out.shape == float_out.shape
    assert jnp.all(jnp.isfinite(quantized_out))
    assert jnp.array_equal(forward(mxq.strip_activations(calibrated), x), float_out)
    if hasattr(attention, "implementation"):
        with pytest.raises(ValueError, match="act_quant"):
            with_attention_implementation(calibrated, "cudnn")


def _coarse_attention_quantizers(attention: eqx.Module) -> AttentionActQuant:
    """Static quantizers narrow enough to saturate, each slot on its own grid."""
    plan = mxq.activation_plan(
        attention, lignax.presets.a8_static_per_tensor, include_qkv_inputs=True
    )
    specs = {site.kind: site.spec for site in plan.sites}
    ranges = {"q": (-0.75, 0.75), "k": (-0.5, 0.5), "v": (-0.25, 0.25)}
    return AttentionActQuant(
        probs=lignax.StaticQuantizer.from_range(
            jnp.float32(0.0), jnp.float32(0.5), specs["probs"]
        ),
        **{
            slot: lignax.StaticQuantizer.from_range(
                jnp.float32(lo), jnp.float32(hi), specs[slot]
            )
            for slot, (lo, hi) in ranges.items()
        },
    )


def _with_act_quant(attention: Any, act_quant: AttentionActQuant) -> Any:
    return eqx.tree_at(
        lambda m: m.act_quant, attention, act_quant, is_leaf=lambda v: v is None
    )


def test_attention_slots_quantize_product_operands_and_post_softmax_weights():
    # Token-major layout: (heads, tokens, head_dim).
    win = WindowedAttention(16, 2, resolution=4, seq_len=16, key=jr.PRNGKey(82))
    aq = _coarse_attention_quantizers(win)
    tokens = jr.normal(jr.PRNGKey(83), (16, 16))
    q, k, v = jax.vmap(win.qkv)(tokens).reshape(16, 3, 2, 8).transpose(1, 2, 0, 3)
    logits = aq.q(q) @ jnp.swapaxes(aq.k(k), -1, -2) / jnp.sqrt(8.0)
    logits = win.pos_emb_funct(logits, 16, inference=True)
    probs = aq.probs(jax.nn.softmax(logits, axis=-1))
    mixed = (probs @ aq.v(v)).transpose(1, 0, 2).reshape(16, 16)
    quantized_out = _with_act_quant(win, aq)(tokens, inference=True)
    assert jnp.allclose(quantized_out, jax.vmap(win.proj)(mixed), atol=1e-5)
    assert not jnp.allclose(quantized_out, win(tokens, inference=True), atol=1e-3)

    # Channels-first layout: (channels, tokens), with a single head.
    shsa = SHSA(16, 4, 8, key=jr.PRNGKey(84))
    # The reference zero-initialises the last norm, which would hide the attention.
    shsa = eqx.tree_at(
        lambda m: m.proj.layers[2].weight, shsa, replace_fn=jnp.ones_like
    )
    aq = _coarse_attention_quantizers(shsa)
    image = jr.normal(jr.PRNGKey(85), (16, 4, 4))
    attended, untouched = image[:8], image[8:]
    qkv = shsa.qkv(shsa.pre_norm(attended)).reshape(16, 16)
    q, k, v = qkv[:4], qkv[4:8], qkv[8:]
    logits = aq.q(q).T @ aq.k(k) * 4**-0.5
    probs = aq.probs(jax.nn.softmax(logits, axis=-1))
    mixed = (probs @ aq.v(v).T).T.reshape(8, 4, 4)
    quantized_out = _with_act_quant(shsa, aq)(image)
    assert jnp.allclose(
        quantized_out, shsa.proj(jnp.concatenate([mixed, untouched])), atol=1e-5
    )
    assert not jnp.allclose(quantized_out, shsa(image), atol=1e-3)

    # Tabular helper: keys and values are repeated to the query heads first.
    tab = TabularAttention(32, 4, key=jr.PRNGKey(86))
    aq = _coarse_attention_quantizers(tab)
    kq, kk, kv = jr.split(jr.PRNGKey(87), 3)
    q, k, v = (
        jr.normal(kq, (4, 5, 8)),
        jr.normal(kk, (2, 3, 8)),
        jr.normal(kv, (2, 3, 8)),
    )
    k_rep, v_rep = jnp.repeat(k, 2, axis=0), jnp.repeat(v, 2, axis=0)
    logits = aq.q(q) @ jnp.swapaxes(aq.k(k_rep), -1, -2) / jnp.sqrt(8.0)
    expected = aq.probs(jax.nn.softmax(logits, axis=-1)) @ aq.v(v_rep)
    assert jnp.allclose(
        _scaled_dot_product_attention(q, k, v, 8, act_quant=aq), expected, atol=1e-5
    )
    assert not jnp.allclose(
        _scaled_dot_product_attention(q, k, v, 8), expected, atol=1e-3
    )
    with pytest.raises(ValueError, match="act_quant"):
        _scaled_dot_product_attention(q, k, v, 8, implementation="cudnn", act_quant=aq)

    # Decoder: the values are the one-hot labels, weighted by the head average.
    head = AttentionDecoder(
        3, 16, head_dim=8, num_heads=2, use_softmax_scaling=False, key=jr.PRNGKey(88)
    )
    aq = _coarse_attention_quantizers(head)
    train, test = jr.normal(jr.PRNGKey(89), (5, 16)), jr.normal(jr.PRNGKey(90), (4, 16))
    targets = jnp.array([0, 2, 1, 1, 0])
    q = jax.vmap(head.q_proj)(test).reshape(4, 2, 8).transpose(1, 0, 2)
    k = jax.vmap(head.k_proj)(train).reshape(5, 2, 8).transpose(1, 0, 2)
    logits = aq.q(q) @ jnp.swapaxes(aq.k(k), -1, -2) / jnp.sqrt(8.0)
    weights = aq.probs(jax.nn.softmax(logits, axis=-1).mean(axis=0))
    mass = weights @ aq.v(jax.nn.one_hot(targets, 3))
    quantized_out = _with_act_quant(head, aq)(train, test, targets, 5, inference=True)
    assert jnp.allclose(
        quantized_out, jnp.log(jnp.clip(mass, min=1e-5) + 3e-5), atol=1e-5
    )
    assert not jnp.allclose(
        quantized_out, head(train, test, targets, 5, inference=True), atol=1e-3
    )


class _Zero(eqx.Module):
    """Stands in for a quantizer and replaces its operand by zeros."""

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.zeros_like(x)


def _zero_projection(attention: Any, name: str) -> Any:
    linear = getattr(attention, name).linear
    leaves = [leaf for leaf in (linear.weight, linear.bias) if leaf is not None]
    return eqx.tree_at(
        lambda m: [
            leaf
            for leaf in (getattr(m, name).linear.weight, getattr(m, name).linear.bias)
            if leaf is not None
        ],
        attention,
        [jnp.zeros_like(leaf) for leaf in leaves],
    )


@pytest.mark.parametrize(
    ("slot", "zeroed_projection"),
    [("q", "q"), ("k", "k"), ("v", "v"), ("probs", "v")],
)
def test_audio_attention_slots_feed_every_product_they_belong_to(
    slot: str, zeroed_projection: str
):
    # Zeroing an operand through its slot must equal zeroing the projection that
    # produces it: `q` feeds the content and the relative-position logits, and
    # zero weights give the same result as zero values.
    attn = AudioAttention(16, 2, chunk_size=4, context_left=3, key=jr.PRNGKey(88))
    x = jr.normal(jr.PRNGKey(89), (8, 16))
    float_out = _audio_attention_forward(attn, x)
    slotted = _with_act_quant(attn, AttentionActQuant(**{slot: _Zero()}))
    expected = _audio_attention_forward(_zero_projection(attn, zeroed_projection), x)
    assert not jnp.allclose(expected, float_out, atol=1e-3)
    assert jnp.allclose(_audio_attention_forward(slotted, x), expected, atol=1e-6)


def test_audio_attention_position_table_is_a_quantized_product_operand():
    attn = AudioAttention(16, 2, chunk_size=4, context_left=3, key=jr.PRNGKey(92))
    table_site = "relative_k_proj.output_quantizer"
    spec = lignax.presets.a8_static_per_tensor
    default_plan = mxq.activation_plan(attn, spec)
    assert table_site not in {site.path for site in default_plan.sites}
    skipped = dict(mxq.explain_activations(attn, default_plan).skipped)
    assert skipped[table_site] == "qkv_inputs_excluded"

    plan = mxq.activation_plan(attn, spec, include_qkv_inputs=True)
    site = {site.path: site for site in plan.sites}[table_site]
    assert (site.kind, site.asymmetry_reason) == ("output", "two_sided")
    assert mxq.explain_activations(attn, plan).matched == plan.sites

    x = jr.normal(jr.PRNGKey(93), (8, 16))
    calibrated, report = mxq.calibrate_activations(
        attn, plan, _audio_attention_forward, [x], mode="static"
    )
    stats = {site.path: site for site in report.sites}[table_site]
    projected = jax.vmap(attn.relative_k_proj)(
        AudioRelPositionalEncoding(16, attn.context_size).table
    )
    # The input of the projection is quantized too, so the range is close, not equal.
    assert stats.min_val == pytest.approx(float(projected.min()), abs=0.05)
    assert stats.max_val == pytest.approx(float(projected.max()), abs=0.05)
    assert isinstance(
        calibrated.relative_k_proj.output_quantizer, lignax.StaticQuantizer
    )

    # The quantized table is what multiplies the queries.
    float_out = _audio_attention_forward(attn, x)
    zero_table = eqx.tree_at(
        lambda m: m.relative_k_proj,
        attn,
        ActQuantized(attn.relative_k_proj, None, _Zero()),
    )
    no_positions = eqx.tree_at(
        lambda m: m.relative_k_proj.weight, attn, replace_fn=jnp.zeros_like
    )
    expected = _audio_attention_forward(no_positions, x)
    assert not jnp.allclose(expected, float_out, atol=1e-3)
    assert jnp.allclose(_audio_attention_forward(zero_table, x), expected, atol=1e-6)
    assert jnp.array_equal(
        _audio_attention_forward(mxq.strip_activations(calibrated), x), float_out
    )


def test_sam3_packed_memory_attention_applies_the_attention_quantizers():
    attention = CrossAttention(16, 2, key=jr.PRNGKey(90))
    k_query, k_key, k_value = jr.split(jr.PRNGKey(91), 3)
    arguments = (
        jr.normal(k_query, (5, 16)),
        jr.normal(k_key, (7, 16)),
        jr.normal(k_value, (7, 16)),
        make_1d_rotary_factors(5, 8, theta=10000.0),
        make_1d_rotary_factors(7, 8, theta=10000.0),
        jnp.asarray(6),
    )
    float_out = _attend_packed_memory(attention, *arguments, key=None, inference=True)
    zero_values = _with_act_quant(attention, AttentionActQuant(v=_Zero()))
    out = _attend_packed_memory(zero_values, *arguments, key=None, inference=True)
    # With the values zeroed only the output projection of zeros is left.
    expected = jax.vmap(attention.proj)(jnp.zeros((5, attention.internal_dim)))
    assert not jnp.allclose(float_out, expected, atol=1e-3)
    assert jnp.allclose(out, expected, atol=1e-6)


def test_activation_plan_asymmetry_conv_adaptation_explain_prepare_and_strip():
    k = jr.PRNGKey(40)
    vit = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[4],
        depths=[1],
        num_classes=4,
        key=k,
    )

    # 1. asymmetry="auto" flips probs & Mlp.fc2 to unsigned uint8 MinMax, keeps qkv/proj/fc1 signed symmetric.
    plan_auto = mxq.activation_plan(
        vit, lignax.presets.a8_dynamic_per_token, asymmetry="auto"
    )
    by_path = {s.path: s for s in plan_auto.sites}
    fc2_site = next(s for p, s in by_path.items() if p.endswith("mlp.fc2.quantizer"))
    fc1_site = next(s for p, s in by_path.items() if p.endswith("mlp.fc1.quantizer"))
    probs_site = next(s for p, s in by_path.items() if p.endswith("act_quant.probs"))

    assert fc2_site.asymmetry_reason == "one_sided_activation"
    assert fc2_site.spec.encoding.format == lignax.IntFormat(bits=8, signed=False)
    assert fc2_site.spec.encoding.scales[0].symmetric is False
    assert isinstance(fc2_site.spec.range, lignax.MinMax)

    assert probs_site.asymmetry_reason == "attention_probs"
    assert probs_site.spec.encoding.format == lignax.IntFormat(bits=8, signed=False)
    assert probs_site.spec.encoding.scales[0].symmetric is False
    assert isinstance(probs_site.spec.range, lignax.MinMax)

    assert fc1_site.asymmetry_reason == "two_sided"
    assert fc1_site.spec.encoding.format.signed is True
    assert fc1_site.spec.encoding.scales[0].symmetric is True
    assert isinstance(fc1_site.spec.range, lignax.AbsMax)

    # Head and patch embedding excluded by default, reported by explain_activations.
    report = mxq.explain_activations(vit, plan_auto)
    assert report.matched == plan_auto.sites
    skipped_dict = dict(report.skipped)
    assert any("head" in p for p in skipped_dict)
    assert any("patch_embed" in p for p in skipped_dict)

    # 2. asymmetry="from_spec" keeps spec verbatim; "symmetric_only" forces signed AbsMax / Learned(init="absmax").
    asym_dyn = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=False),
            scales=(lignax.ScaleLevel(lignax.per_token(), "float32", False),),
        ),
        range=lignax.MinMax(),
    )
    plan_from = mxq.activation_plan(vit, asym_dyn, asymmetry="from_spec")
    assert all(
        s.spec == asym_dyn and s.asymmetry_reason == "from_spec"
        for s in plan_from.sites
    )

    plan_sym = mxq.activation_plan(vit, asym_dyn, asymmetry="symmetric_only")
    assert all(
        s.spec.encoding.format.signed is True
        and s.spec.encoding.scales[0].symmetric is True
        and isinstance(s.spec.range, lignax.AbsMax)
        for s in plan_sym.sites
    )

    # Learned init flips absmax <-> minmax deterministically; FloatFormat stays unchanged; CustomRangeEstimator fails.
    plan_learned = mxq.activation_plan(
        vit, lignax.presets.a8_learned_per_tensor, asymmetry="auto"
    )
    l_fc2 = next(s for s in plan_learned.sites if s.path.endswith("mlp.fc2.quantizer"))
    assert (
        isinstance(l_fc2.spec.range, lignax.Learned)
        and l_fc2.spec.range.init == "minmax"
    )

    fp8_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("fp8_e4m3fn"),
            scales=(lignax.ScaleLevel(lignax.Tensor(), "float32", True),),
        ),
        range=lignax.absmax,
    )
    plan_fp8 = mxq.activation_plan(vit, fp8_spec, asymmetry="auto")
    assert all(s.asymmetry_reason == "non_integer_format" for s in plan_fp8.sites)

    @dataclasses.dataclass(frozen=True)
    class _DummyCustomRange:
        def estimate(self, x_f32, encoding, eps):
            return jnp.ones((), dtype=jnp.float32), None, None

    custom_spec = lignax.QSpec(
        encoding=lignax.presets.a8_dynamic_per_token.encoding,
        range=_DummyCustomRange(),
    )
    with pytest.raises(ValueError, match="custom range estimator"):
        mxq.activation_plan(vit, custom_spec, asymmetry="auto")

    # 3. prepare_activations installs DynamicQuantizer & rejects static/learned plans; strip_activations round-trips.
    with pytest.raises(ValueError, match="calibrate_activations"):
        mxq.prepare_activations(vit, plan_learned)

    w_act = mxq.prepare_activations(vit, plan_auto)
    img = jr.normal(jr.PRNGKey(41), (3, 32, 32))
    out_dyn = w_act(img, inference=True)
    assert out_dyn.shape == (4,) and jnp.all(jnp.isfinite(out_dyn))

    stripped = mxq.strip_activations(w_act)
    assert jnp.allclose(
        stripped(img, inference=True), vit(img, inference=True), atol=1e-6
    )

    # 4. Conv granularity adaptation, grouped and transposed conv, WeightNormLinear/non-consolidated attn.
    class _MixedMod(eqx.Module):
        conv2d: eqx.nn.Conv2d
        dwconv: eqx.nn.Conv2d
        deconv: eqx.nn.ConvTranspose2d
        wn: WeightNormLinear
        win_attn: WindowedAttention
        lin_attn: LinearAttention
        cnext: ConvNeXtBlock
        audio_ffn: AudioFeedForward

    mixed = _MixedMod(
        conv2d=eqx.nn.Conv2d(8, 8, 3, padding=1, key=jr.PRNGKey(50)),
        dwconv=eqx.nn.Conv2d(8, 8, 3, padding=1, groups=8, key=jr.PRNGKey(51)),
        deconv=eqx.nn.ConvTranspose2d(8, 8, 2, key=jr.PRNGKey(52)),
        wn=WeightNormLinear(8, 8, key=jr.PRNGKey(53)),
        win_attn=WindowedAttention(
            dim=16, num_heads=2, resolution=4, seq_len=16, key=jr.PRNGKey(54)
        ),
        lin_attn=LinearAttention((4, 4), 16, 2, key=jr.PRNGKey(58)),
        cnext=ConvNeXtBlock(8, use_grn=False, key=jr.PRNGKey(55)),
        audio_ffn=AudioFeedForward(8, ffn_mult=2, key=jr.PRNGKey(56)),
    )
    mixed_plan = mxq.activation_plan(
        mixed, lignax.presets.a8_dynamic_per_token, asymmetry="auto"
    )
    m_by_path = {s.path: s for s in mixed_plan.sites}
    # Dynamic per_token (-1,) adapts to (-3,) on Conv2d (C, H, W)
    assert m_by_path["conv2d.quantizer"].spec.encoding.scales[
        0
    ].granularity == lignax.Channel((-3,))
    # A depthwise conv input is a site like any other conv input
    assert m_by_path["dwconv.quantizer"].spec.encoding.scales[
        0
    ].granularity == lignax.Channel((-3,))
    # ConvNeXt V1 pwconv2 and AudioFeedForward fc2.linear are one-sided unsigned!
    assert (
        m_by_path["cnext.pwconv2.quantizer"].asymmetry_reason == "one_sided_activation"
    )
    assert (
        m_by_path["audio_ffn.fc2.linear.quantizer"].asymmetry_reason
        == "one_sided_activation"
    )
    # Softmax attention exposes its probs site; kernel attention has no such product, so its
    # projections still get ActQuantized while its attention sites are reported skipped.
    assert "win_attn.qkv.quantizer" in m_by_path
    assert m_by_path["win_attn.act_quant.probs"].asymmetry_reason == "attention_probs"
    assert "lin_attn.qk.quantizer" in m_by_path
    m_report = mxq.explain_activations(mixed, mixed_plan)
    m_skipped = dict(m_report.skipped)
    assert "dwconv.quantizer" not in m_skipped
    assert "deconv.quantizer" in m_by_path and "deconv.quantizer" not in m_skipped

    # Convolution result sites are opt-in and exist exactly where the conv input is selected.
    assert all(site.kind != "output" for site in mixed_plan.sites)
    assert m_skipped["conv2d.output_quantizer"] == "conv_outputs_excluded"
    out_plan = mxq.activation_plan(
        mixed, lignax.presets.a8_dynamic_per_token, include_conv_outputs=True
    )
    o_by_path = {s.path: s for s in out_plan.sites}
    conv_inputs = {
        path.removesuffix("quantizer")
        for path, site in o_by_path.items()
        if site.kind == "input"
        and isinstance(
            functools.reduce(getattr, path.split(".")[:-1], mixed),
            (eqx.nn.Conv, eqx.nn.ConvTranspose),
        )
    }
    assert {"conv2d.", "dwconv.", "deconv."} <= conv_inputs
    assert {
        path.removesuffix("output_quantizer")
        for path, site in o_by_path.items()
        if site.kind == "output"
    } == conv_inputs
    # The result of a conv is two-sided even when its input follows a one-sided activation.
    out_site = o_by_path["conv2d.output_quantizer"]
    assert out_site.asymmetry_reason == "two_sided"
    assert out_site.spec == o_by_path["conv2d.quantizer"].spec
    # Filters that drop the conv input drop its result too.
    for dropped in ({"allow_conv": False}, {"min_in_features": 9}):
        dropped_plan = mxq.activation_plan(
            mixed,
            lignax.presets.a8_dynamic_per_token,
            include_conv_outputs=True,
            **dropped,
        )
        assert not any(s.path.startswith("conv2d.") for s in dropped_plan.sites)

    out_prepared = mxq.prepare_activations(mixed, out_plan)
    assert isinstance(out_prepared.conv2d.quantizer, lignax.DynamicQuantizer)
    assert isinstance(out_prepared.conv2d.output_quantizer, lignax.DynamicQuantizer)
    feat = jr.normal(jr.PRNGKey(57), (8, 5, 5))
    site_q = lignax.DynamicQuantizer(spec=out_site.spec)
    assert jnp.allclose(
        out_prepared.conv2d(feat), site_q(mixed.conv2d(site_q(feat))), atol=1e-6
    )
    deconv_q = lignax.DynamicQuantizer(spec=o_by_path["deconv.quantizer"].spec)
    assert o_by_path["deconv.output_quantizer"].spec == deconv_q.spec
    assert jnp.allclose(
        out_prepared.deconv(feat), deconv_q(mixed.deconv(deconv_q(feat))), atol=1e-6
    )
    out_report = mxq.explain_activations(out_prepared, out_plan)
    assert {s.path for s in out_report.matched} == set(o_by_path)
    # An input-only wrapper reports its missing result site as excluded, not as wrapped.
    in_only_report = mxq.explain_activations(
        mxq.prepare_activations(mixed, mixed_plan), mixed_plan
    )
    assert (
        dict(in_only_report.skipped)["conv2d.output_quantizer"]
        == "conv_outputs_excluded"
    )
    out_stripped = mxq.strip_activations(out_prepared)
    assert isinstance(out_stripped.conv2d, eqx.nn.Conv2d)
    assert jnp.array_equal(out_stripped.conv2d(feat), mixed.conv2d(feat))

    misplaced = dataclasses.replace(out_site, path="conv2d.quantizer")
    with pytest.raises(ValueError, match=r"expected trailing '\.output_quantizer'"):
        mxq.prepare_activations(
            mixed, mxq.ActivationPlan(sites=(misplaced,), asymmetry="auto")
        )
    assert m_skipped["wn.quantizer"] == "unsupported_module"
    assert m_skipped["lin_attn.act_quant.probs"] == "unsupported_attention"

    # A block that only holds an attention layer has no product of its own to report.
    class _AttentionStack(eqx.Module):
        inner: LinearAttention

    stack = _AttentionStack(mixed.lin_attn)
    stack_plan = mxq.activation_plan(
        stack, lignax.presets.a8_dynamic_per_token, asymmetry="auto"
    )
    assert [
        path
        for path, reason in mxq.explain_activations(stack, stack_plan).skipped
        if reason == "unsupported_attention"
    ] == ["inner.act_quant.probs"]

    # Conv skips Block granularity and static spatial-pixel Channel((-conv_ndim,))
    block_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Block(-1, 4), "float32", True),),
        ),
        range=lignax.absmax,
    )
    with pytest.raises(ValueError, match="incompatible_conv_granularity"):
        mxq.activation_plan(mixed.conv2d, block_spec)

    static_spatial_pixel_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-3,)), "float32", True),),
        ),
        range=lignax.fixed,
    )
    with pytest.raises(ValueError, match="incompatible_conv_granularity"):
        mxq.activation_plan(mixed.conv2d, static_spatial_pixel_spec)

    # Static per-channel Channel((-2, -1)) is accepted on Conv2d (C, H, W)
    static_per_ch_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-2, -1)), "float32", True),),
        ),
        range=lignax.fixed,
    )
    conv_ch_plan = mxq.activation_plan(
        mixed.conv2d, static_per_ch_spec, asymmetry="from_spec"
    )
    assert conv_ch_plan.sites[0].spec == static_per_ch_spec

    # Nested partial alpha precedence in is_one_sided_activation (outermost wins)
    assert (
        is_one_sided_activation(
            functools.partial(functools.partial(jax.nn.elu, alpha=2.0), alpha=0.5)
        )
        is True
    )
    assert (
        is_one_sided_activation(
            functools.partial(functools.partial(jax.nn.elu, alpha=0.5), alpha=2.0)
        )
        is False
    )

    # TargetSpec filtering on activation_plan
    t_plan = mxq.activation_plan(
        vit,
        lignax.presets.a8_dynamic_per_token,
        target=TargetSpec(tags_any=("attention.qkv",)),
    )
    assert all("attn" in s.path for s in t_plan.sites)
    assert any(s.kind == "probs" for s in t_plan.sites)


def test_activation_planners_reject_compute_layers():
    import lignax.compute as lc

    lin = eqx.nn.Linear(64, 64, key=jr.PRNGKey(0))
    plan = mxq.activation_plan(lin, lignax.presets.a8_dynamic_per_token)
    comp = mxq.prepare_compute(
        lin,
        mxq.compute_plan(
            lin, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
        ),
    )
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.activation_plan(comp, lignax.presets.a8_dynamic_per_token)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.explain_activations(comp, plan)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.prepare_activations(comp, plan)
