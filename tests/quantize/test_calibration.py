"""Tests for streaming O(1)-memory activation calibration (meristax.quantize.calibrate_activations)."""

from __future__ import annotations

import ast
import inspect
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
import meristax.quantize._calibrate as cal_mod
from meristax.core.implicit import DEQBlock, get_injector, get_stabilizer, get_strategy
from meristax.core.layers.attention import chunked_attention
from meristax.multimodal.models.embeddinggemma2.model import EmbeddingGemma2
from meristax.multimodal.models.embeddinggemma2.text import (
    _block_local_sliding_attention,
)
from meristax.vision.models import VisionTransformer


def test_calibrate_module_has_zero_jax_src_imports():
    tree = ast.parse(inspect.getsource(cal_mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("jax._src")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("jax._src")
        elif isinstance(node, ast.Attribute):
            assert node.attr != "_src"


def test_calibration_batch_reduction_jit_vmap_checkpoint_and_deqblock(
    monkeypatch: pytest.MonkeyPatch,
):
    # Track exact host callback invocation counts across batch_size=6 under jit(vmap(...)).
    call_counts: dict[int, int] = {}
    orig_update = cal_mod._SiteAccumulator.update

    def counting_update(self, r_min, r_max, sample_count, nonfinite_count):
        call_counts[id(self)] = call_counts.get(id(self), 0) + 1
        return orig_update(self, r_min, r_max, sample_count, nonfinite_count)

    monkeypatch.setattr(cal_mod._SiteAccumulator, "update", counting_update)

    vit = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[4],
        depths=[1],
        num_classes=4,
        key=jr.PRNGKey(0),
    )
    plan = mxq.activation_plan(
        vit, lignax.presets.a8_static_per_tensor, asymmetry="auto"
    )
    batches = [
        (jr.normal(jr.PRNGKey(1), (6, 3, 32, 32)),),
        (jr.normal(jr.PRNGKey(2), (6, 3, 32, 32)),),
    ]

    @eqx.filter_jit
    def batched_forward(m, imgs):
        return jax.vmap(lambda x: jax.checkpoint(lambda z: m(z, inference=True))(x))(
            imgs
        )

    cal_vit, report = mxq.calibrate_activations(
        vit, plan, batched_forward, batches, mode="static"
    )
    assert report.mode == "static"
    assert report.method == "minmax"
    assert report.batches_processed == 2
    assert len(report.sites) == len(plan.sites)
    assert all(s.observed and s.sample_count > 0 for s in report.sites)
    # Exactly 1 callback invocation per site per batch (2 batches -> 2 calls per site, NOT 6 * 2 = 12!)
    assert len(call_counts) == len(plan.sites)
    assert set(call_counts.values()) == {2}
    # Report serializes cleanly to JSON-compatible dict
    as_dict = report.to_dict()
    assert as_dict["batches_processed"] == 2 and len(as_dict["sites"]) == len(
        plan.sites
    )

    # Calibrated static model runs accurately without calibration probes
    out = cal_vit(batches[0][0][0], inference=True)
    assert out.shape == (4,) and jnp.all(jnp.isfinite(out))

    # Nested vmap (2 x 3) also collapses to strictly 1 callback per site per batch
    call_counts.clear()
    lin = eqx.nn.Linear(16, 8, key=jr.PRNGKey(3))
    lin_plan = mxq.activation_plan(lin, lignax.presets.a8_static_per_tensor)
    nested_batch = jr.normal(jr.PRNGKey(4), (2, 3, 16))
    cal_lin, lin_rep = mxq.calibrate_activations(
        lin,
        lin_plan,
        jax.jit(lambda m, x: jax.vmap(jax.vmap(m))(x)),
        [(nested_batch,)],
        mode="static",
    )
    assert list(call_counts.values()) == [1]
    assert lin_rep.sites[0].sample_count == 2 * 3 * 16
    assert isinstance(cal_lin.quantizer, lignax.StaticQuantizer)

    # DEQBlock compatibility under jax.jit(jax.vmap(...))
    call_counts.clear()

    class _TinyStepBlock(eqx.Module):
        proj: eqx.nn.Linear

        def __init__(self, dim: int, *, key):
            self.proj = eqx.nn.Linear(dim, dim, key=key)

        def __call__(self, h, *, key=None, inference=None):
            return 0.25 * jnp.tanh(self.proj(h))

    deq = DEQBlock(
        channels=16,
        depth=1,
        module=_TinyStepBlock,
        module_kwargs={"dim": 16},
        injector=get_injector("add")(),
        stabilizer=get_stabilizer("identity")(),
        strategy=get_strategy("entry")(),
        max_steps=4,
        tol=1e-6,
        key=jr.PRNGKey(5),
    )
    deq_plan = mxq.activation_plan(deq, lignax.presets.a8_static_per_tensor)
    deq_batch = jr.normal(jr.PRNGKey(6), (4, 16))

    @eqx.filter_jit
    def deq_fn(m, xs):
        return jax.vmap(lambda x: m(x, inference=True))(xs)

    cal_deq, deq_rep = mxq.calibrate_activations(
        deq, deq_plan, deq_fn, [(deq_batch,)], mode="static"
    )
    assert deq_rep.sites[0].observed
    assert deq_rep.sites[0].min_val is not None and np.isfinite(
        deq_rep.sites[0].min_val
    )
    # Picard runs <= 4 steps; batch_size=4 collapses to 1 callback per Picard step (never 4x!)
    assert 1 <= next(iter(call_counts.values())) <= 5
    z_star, _ = cal_deq(deq_batch[0], inference=True)
    assert jnp.all(jnp.isfinite(z_star))


def test_calibration_learned_mode_edge_cases_and_fail_closed():
    lin = eqx.nn.Linear(16, 8, key=jr.PRNGKey(10))
    plan = mxq.activation_plan(lin, lignax.presets.a8_learned_per_tensor)

    # 1. Learned mode builds LearnedQuantizer warm-started from observed bounds
    x = jnp.linspace(-2.0, 2.0, 32, dtype=jnp.float32).reshape(2, 16)
    cal_l, rep_l = mxq.calibrate_activations(
        lin, plan, lambda m, inp: jax.vmap(m)(inp), [(x,)], mode="learned"
    )
    assert isinstance(cal_l.quantizer, lignax.LearnedQuantizer)
    assert np.isclose(rep_l.sites[0].min_val, -2.0)
    assert np.isclose(rep_l.sites[0].max_val, 2.0)
    assert np.isclose(rep_l.sites[0].scale, 2.0 / 127.0, rtol=1e-5)
    assert rep_l.sites[0].eps_clamped is False

    # 2. Tiny nonzero activations trigger eps_clamped=True; exact zeros do not.
    tiny_x = jnp.full((2, 16), 1e-10, dtype=jnp.float32)
    _, rep_tiny = mxq.calibrate_activations(
        lin, plan, lambda m, inp: jax.vmap(m)(inp), [(tiny_x,)], mode="static"
    )
    assert rep_tiny.sites[0].eps_clamped is True

    zero_x = jnp.zeros((2, 16), dtype=jnp.float32)
    cal_z, rep_z = mxq.calibrate_activations(
        lin, plan, lambda m, inp: jax.vmap(m)(inp), [(zero_x,)], mode="static"
    )
    assert rep_z.sites[0].eps_clamped is False
    assert float(cal_z.quantizer.scale) == 1.0

    cal_zl, _ = mxq.calibrate_activations(
        lin, plan, lambda m, inp: jax.vmap(m)(inp), [(zero_x,)], mode="learned"
    )
    assert np.isclose(
        float(cal_zl.quantizer.base_scale),
        lignax.presets.a8_learned_per_tensor.range.zero_init_scale / 127.0,
    )

    # 3. NaN / Inf always fails closed listing offending site paths
    nan_x = x.at[0, 0].set(jnp.nan)
    with pytest.raises(ValueError, match="non-finite.*quantizer"):
        mxq.calibrate_activations(
            lin, plan, lambda m, inp: jax.vmap(m)(inp), [(nan_x,)], mode="static"
        )

    # 4. Unknown method fails closed
    with pytest.raises(ValueError, match="Unsupported calibration method"):
        mxq.calibrate_activations(
            lin,
            plan,
            lambda m, inp: jax.vmap(m)(inp),
            [(x,)],
            method="histogram",  # type: ignore[arg-type]
        )

    # 5. Missing PRNG key error appends inference=True hint
    class _DropMod(eqx.Module):
        lin: eqx.nn.Linear
        drop: eqx.nn.Dropout

        def __call__(self, v, *, inference=None):
            return self.drop(self.lin(v), inference=inference)

    dm = _DropMod(lin=lin, drop=eqx.nn.Dropout(0.5))
    dm_plan = mxq.activation_plan(dm, lignax.presets.a8_static_per_tensor)
    with pytest.raises((TypeError, ValueError, RuntimeError), match="inference=True"):
        mxq.calibrate_activations(
            dm, dm_plan, lambda m, inp: m(inp, inference=False), [x[0]], mode="static"
        )


def test_calibration_per_channel_conv_and_padded_attention_probs_masking():
    # Per-channel Conv2d activation calibration
    conv = eqx.nn.Conv2d(4, 6, 3, padding=1, key=jr.PRNGKey(20))
    ch_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-2, -1)), "float32", True),),
        ),
        range=lignax.fixed,
    )
    conv_plan = mxq.activation_plan(conv, ch_spec, asymmetry="from_spec")
    img = jnp.stack(
        [jnp.full((4, 4), float(c + 1), dtype=jnp.float32) for c in range(4)], axis=0
    )
    cal_conv, rep_conv = mxq.calibrate_activations(
        conv, conv_plan, lambda m, x: m(x), [img], mode="static"
    )
    assert cal_conv.quantizer.scale.shape == (4, 1, 1)
    assert np.allclose(rep_conv.sites[0].max_val, [1.0, 2.0, 3.0, 4.0])

    # A conv result site is calibrated on the range of the float conv result.
    out_plan = mxq.activation_plan(
        conv, lignax.presets.a8_static_per_tensor, include_conv_outputs=True
    )
    noise = jr.normal(jr.PRNGKey(24), (2, 4, 4, 4))
    cal_out, rep_out = mxq.calibrate_activations(
        conv, out_plan, lambda m, x: m(x), list(noise), mode="static"
    )
    stats = {site.path: site for site in rep_out.sites}
    assert set(stats) == {"quantizer", "output_quantizer"}
    float_result = jax.vmap(conv)(noise)
    assert np.isclose(stats["output_quantizer"].min_val, float_result.min())
    assert np.isclose(stats["output_quantizer"].max_val, float_result.max())
    assert stats["output_quantizer"].sample_count == float_result.size
    # Signed symmetric 8-bit: the largest magnitude maps to code 127.
    assert np.isclose(
        cal_out.output_quantizer.scale, np.abs(float_result).max() / 127.0, rtol=1e-6
    )
    assert jnp.allclose(
        cal_out(noise[0]),
        cal_out.output_quantizer(conv(cal_out.quantizer(noise[0]))),
        atol=1e-6,
    )

    # Tail-padded chunked_attention & _block_local_sliding_attention probs masking:
    # padded query rows (q_idx >= query_len) must NOT contribute to sample_count or range.
    q = jr.normal(jr.PRNGKey(21), (2, 5, 4))
    k = jr.normal(jr.PRNGKey(22), (2, 5, 4))
    v = jr.normal(jr.PRNGKey(23), (2, 5, 4))
    key_valid = jnp.array([True, True, True, False, False])

    acc_unchunked = cal_mod._SiteAccumulator()
    probe_u = cal_mod._CalibrationProbe(
        reduce_axes=None, keepdims=False, callback=acc_unchunked.update
    )
    acc_chunked = cal_mod._SiteAccumulator()
    probe_c = cal_mod._CalibrationProbe(
        reduce_axes=None, keepdims=False, callback=acc_chunked.update
    )

    from meristax.core.layers import AttentionActQuant

    out_u = chunked_attention(
        q,
        k,
        v,
        allowed=key_valid[None, None, :],
        chunk_size=5,
        inference=True,
        act_quant=AttentionActQuant(probs=probe_u),
    )
    out_c = chunked_attention(
        q,
        k,
        v,
        allowed=key_valid[None, None, :],
        chunk_size=3,
        inference=True,
        act_quant=AttentionActQuant(probs=probe_c),
    )
    jax.block_until_ready((out_u, out_c))
    jax.effects_barrier()
    assert int(acc_unchunked.sample_count) == int(acc_chunked.sample_count) == 2 * 5 * 3
    assert np.isclose(acc_unchunked.r_min, acc_chunked.r_min, atol=1e-6)
    assert np.isclose(acc_unchunked.r_max, acc_chunked.r_max, atol=1e-6)

    # Same check on _block_local_sliding_attention with pad_right > 0 (seq_len=5, block_size=3)
    acc_slide = cal_mod._SiteAccumulator()
    probe_s = cal_mod._CalibrationProbe(
        reduce_axes=None, keepdims=False, callback=acc_slide.update
    )
    out_s = _block_local_sliding_attention(
        q,
        k,
        v,
        key_valid,
        sliding_window=1,
        block_size=3,
        inference=True,
        act_quant=AttentionActQuant(probs=probe_s),
    )
    jax.block_until_ready(out_s)
    jax.effects_barrier()
    # Valid (q, k) pairs for seq_len=5, key_valid=[T,T,T,F,F], window=1:
    # q=0 -> {0,1}(2), q=1 -> {0,1,2}(3), q=2 -> {1,2}(2), q=3 -> {2}(1), q=4 -> {}(0) => 8 per head * 2 heads = 16
    assert int(acc_slide.sample_count) == 16


def test_calibration_allow_unobserved_and_multihost_sync(
    monkeypatch: pytest.MonkeyPatch,
):
    # EmbeddingGemma2 with both text and vision towers; calibrate text tower only.
    eg2 = EmbeddingGemma2(
        text_config={
            "vocab_size": 32,
            "dim": 16,
            "embedding_dim": 16,
            "intermediate_size": 32,
            "depth": 1,
            "num_heads": 2,
            "sliding_num_kv_heads": 1,
            "sliding_head_dim": 8,
            "full_num_kv_heads": 1,
            "full_head_dim": 8,
            "sliding_window": 4,
            "ple_dim": 8,
            "mrl_dims": (16,),
            "sliding_window_block_size": 4,
            "full_attention_chunk_size": 4,
        },
        vision_config={
            "dim": 16,
            "out_dim": 16,
            "depth": 1,
            "intermediate_size": 32,
            "num_heads": 2,
            "head_dim": 8,
            "patch_size": 2,
            "pooling_kernel_size": 2,
            "position_embedding_size": 8,
            "attention_chunk_size": 8,
        },
        audio_config=None,
        key=jr.PRNGKey(30),
    )
    plan = mxq.activation_plan(eg2, lignax.presets.a8_static_per_tensor)
    ids = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    mask = jnp.ones((4,), dtype=jnp.bool_)

    def text_only(m, tok, msk):
        return m.encode_text(tok, msk, inference=True)

    with pytest.raises(ValueError, match="did not observe.*vision_tower"):
        mxq.calibrate_activations(
            eg2, plan, text_only, [(ids, mask)], allow_unobserved=False
        )

    cal_eg2, rep_eg2 = mxq.calibrate_activations(
        eg2, plan, text_only, [(ids, mask)], allow_unobserved=True
    )
    unobs = [s for s in rep_eg2.sites if not s.observed]
    obs = [s for s in rep_eg2.sites if s.observed]
    assert unobs and all("vision_tower" in s.path for s in unobs)
    assert obs and all("text_model" in s.path for s in obs)
    # Unobserved vision tower remains unwrapped
    assert isinstance(cal_eg2.vision_tower.blocks[0].attn.q, eqx.nn.Linear)
    # Observed text tower is wrapped
    assert hasattr(cal_eg2.text_model.blocks[0].attn.q, "_is_act_quant_wrapper")

    # Multi-host reduction helper simulation (2 simulated hosts, one host missing site 1,
    # and counts > 2**31 to confirm exact 64-bit accumulation without int32 overflow)
    acc0 = cal_mod._SiteAccumulator()
    big_cnt_h0 = 3_000_000_000
    big_cnt_h1 = 2_500_000_000
    acc0.update(np.float32(-1.0), np.float32(2.0), np.uint32(10), np.uint32(0))
    acc0.sample_count = np.asarray(big_cnt_h0, dtype=np.int64)
    acc1 = cal_mod._SiteAccumulator()  # unobserved on host 0

    def _u64_pair(vals: list[int]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.uint64)
        return np.stack(
            [
                (arr & np.uint64(0xFFFFFFFF)).astype(np.uint32),
                (arr >> np.uint64(32)).astype(np.uint32),
            ],
            axis=-1,
        )

    host_payloads = [
        # local_observed across 2 hosts: host0=[T, F], host1=[T, T]
        np.array([[True, False], [True, True]]),
        # site 0 shape_meta: both 0D
        np.array([[0] + [0] * 8, [0] + [0] * 8], dtype=np.int32),
        # site 0 min/max/cnt(u32x2)/nf(u32x2) across 2 hosts
        np.array([-1.0, -3.5], dtype=np.float32),
        np.array([2.0, 1.5], dtype=np.float32),
        _u64_pair([big_cnt_h0, big_cnt_h1]),
        _u64_pair([0, 0]),
        # site 1 shape_meta: host0=-1 (unobserved), host1=0D
        np.array([[-1] + [0] * 8, [0] + [0] * 8], dtype=np.int32),
        # site 1 min/max/cnt(u32x2)/nf(u32x2): host0=(+inf, -inf, 0, 0), host1=(-0.5, 4.0, 8, 1)
        np.array([np.inf, -0.5], dtype=np.float32),
        np.array([-np.inf, 4.0], dtype=np.float32),
        _u64_pair([0, 8]),
        _u64_pair([0, 1]),
    ]
    call_idx = [0]

    def fake_allgather(arr):
        del arr
        val = host_payloads[call_idx[0]]
        call_idx[0] += 1
        return val

    with monkeypatch.context() as mp:
        mp.setattr(jax, "process_count", lambda: 2)
        mp.setattr("jax.experimental.multihost_utils.process_allgather", fake_allgather)
        cal_mod._sync_accumulators_multihost([acc0, acc1])

    assert np.isclose(acc0.r_min, -3.5)
    assert np.isclose(acc0.r_max, 2.0)
    assert int(acc0.sample_count) == big_cnt_h0 + big_cnt_h1
    assert acc0.nonfinite_count == 0
    assert np.isclose(acc1.r_min, -0.5)
    assert np.isclose(acc1.r_max, 4.0)
    assert int(acc1.sample_count) == 8
    assert acc1.nonfinite_count == 1

    # Saturating uint32 batch counts never wrap negative or to zero on huge counts
    huge = jnp.asarray([3_000_000_000, 3_000_000_000], dtype=jnp.uint32)
    assert int(cal_mod._saturating_u32_sum(huge, axis=0)) == 0xFFFFFFFF
    assert int(cal_mod._saturating_u32_mul(huge[0], 2)) == 0xFFFFFFFF
    assert int(cal_mod._saturating_u32_mul(huge[0], 0)) == 0

    # Empty batch under jax.vmap + varying unjitted batch sizes + lax.cond branch observation
    class _CondNet(eqx.Module):
        branch_a: eqx.nn.Linear
        branch_b: eqx.nn.Linear

        def __init__(self, key: jax.Array):
            k1, k2 = jr.split(key)
            self.branch_a = eqx.nn.Linear(8, 8, key=k1)
            self.branch_b = eqx.nn.Linear(8, 8, key=k2)

        def __call__(self, x: jax.Array, flag: jax.Array) -> jax.Array:
            return jax.lax.cond(
                flag, lambda y: self.branch_a(y), lambda y: self.branch_b(y), x
            )

    cnet = _CondNet(jr.PRNGKey(80))
    cplan = mxq.activation_plan(
        cnet, lignax.presets.a8_static_per_tensor, asymmetry="from_spec"
    )
    cx = jr.normal(jr.PRNGKey(81), (8,))
    with pytest.raises(ValueError, match="branch_b.quantizer"):
        mxq.calibrate_activations(
            cnet, cplan, lambda m, x, f: m(x, f), [(cx, jnp.array(True))]
        )
    c_partial, r_partial = mxq.calibrate_activations(
        cnet,
        cplan,
        lambda m, x, f: m(x, f),
        [(cx, jnp.array(True))],
        allow_unobserved=True,
    )
    assert hasattr(c_partial.branch_a, "_is_act_quant_wrapper")
    assert isinstance(c_partial.branch_b, eqx.nn.Linear)
    assert [s.observed for s in r_partial.sites] == [True, False]

    c_both, r_both = mxq.calibrate_activations(
        cnet,
        cplan,
        lambda m, x, f: m(x, f),
        [(cx, jnp.array(True)), (cx, jnp.array(False))],
    )
    assert all(s.observed for s in r_both.sites)
    assert hasattr(c_both.branch_b, "_is_act_quant_wrapper")

    lin8 = eqx.nn.Linear(8, 8, key=jr.PRNGKey(82))
    lplan = mxq.activation_plan(
        lin8, lignax.presets.a8_static_per_tensor, asymmetry="from_spec"
    )
    _, rep_var = mxq.calibrate_activations(
        lin8,
        lplan,
        lambda m, b: jax.vmap(m)(b),
        [
            (jnp.zeros((0, 8), dtype=jnp.float32),),
            (jr.normal(jr.PRNGKey(83), (2, 8)),),
            (jr.normal(jr.PRNGKey(84), (5, 8)),),
        ],
    )
    assert rep_var.sites[0].observed and rep_var.sites[0].sample_count == 56


class _BiasedStack(eqx.Module):
    conv: eqx.nn.Conv2d
    up: eqx.nn.ConvTranspose2d
    plain: eqx.nn.Conv2d
    fc: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        ks = jr.split(key, 4)
        self.conv = eqx.nn.Conv2d(3, 8, 3, padding=1, key=ks[0])
        self.up = eqx.nn.ConvTranspose2d(8, 8, 2, stride=2, key=ks[1])
        self.plain = eqx.nn.Conv2d(8, 8, 1, use_bias=False, key=ks[2])
        self.fc = eqx.nn.Linear(8, 5, key=ks[3])

    def __call__(self, x: jax.Array) -> jax.Array:
        y = self.plain(jax.nn.relu(self.up(jax.nn.relu(self.conv(x)))))
        return jax.vmap(self.fc)(y.reshape(8, -1).T)


def _biased_stack_forward(m: _BiasedStack, x: jax.Array) -> jax.Array:
    return jax.vmap(m)(x)


def _accumulator_steps(wrapped: Any) -> np.ndarray:
    """Return ``bias / (input scale * weight scale)`` of an ``ActQuantized`` layer."""
    bias = np.asarray(wrapped.layer.bias, dtype=np.float64)
    weight_scale = np.asarray(wrapped.layer.weight.scale, dtype=np.float64)
    step = float(np.asarray(wrapped.quantizer.scale)) * weight_scale.reshape(bias.shape)
    return bias / step


def test_align_biases_rounds_biases_to_the_accumulator_grid():
    model = _BiasedStack(jr.PRNGKey(70))
    w8 = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model, lignax.presets.w8_per_channel, min_in_features=1, allow_conv=True
            ),
        )
    )
    plan = mxq.activation_plan(w8, lignax.presets.a8_static_per_tensor)
    batches = [(jr.normal(jr.PRNGKey(71), (4, 3, 6, 6)),)]
    as_calibrated, _ = mxq.calibrate_activations(
        w8, plan, _biased_stack_forward, batches, mode="static", align_biases=False
    )
    aligned = mxq.align_biases(as_calibrated)

    for name in ("conv", "up", "fc"):
        float_bias = np.asarray(getattr(model, name).bias)
        before, after = getattr(as_calibrated, name), getattr(aligned, name)
        assert np.array_equal(np.asarray(before.layer.bias), float_bias)
        # Random biases are nowhere near the grid.
        off_grid = _accumulator_steps(before)
        assert np.abs(off_grid - np.rint(off_grid)).max() > 0.05
        on_grid = _accumulator_steps(after)
        assert np.all(np.abs(on_grid - np.rint(on_grid)) <= 1e-6 * np.abs(on_grid))
        # Each bias moves to the nearest multiple, half a step away at most.
        assert np.array_equal(np.rint(on_grid), np.rint(off_grid))
        assert after.layer.bias.dtype == before.layer.bias.dtype
        assert after.layer.bias.shape == before.layer.bias.shape
    assert aligned.plain.layer.bias is None

    again = mxq.align_biases(aligned)
    by_default, _ = mxq.calibrate_activations(
        w8, plan, _biased_stack_forward, batches, mode="static"
    )
    for name in ("conv", "up", "fc"):
        expected = np.asarray(getattr(aligned, name).layer.bias)
        assert np.array_equal(np.asarray(getattr(again, name).layer.bias), expected)
        assert np.array_equal(
            np.asarray(getattr(by_default, name).layer.bias), expected
        )


def test_align_biases_keeps_layers_without_a_fixed_accumulator_grid():
    model = _BiasedStack(jr.PRNGKey(72))
    w8 = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model, lignax.presets.w8_per_channel, min_in_features=1, allow_conv=True
            ),
        )
    )
    batches = [(jr.normal(jr.PRNGKey(73), (4, 3, 6, 6)),)]
    static_plan = mxq.activation_plan(model, lignax.presets.a8_static_per_tensor)

    def biases(tree: Any) -> list[np.ndarray]:
        return [np.asarray(getattr(tree, n).layer.bias) for n in ("conv", "up", "fc")]

    float_biases = [np.asarray(getattr(model, n).bias) for n in ("conv", "up", "fc")]
    # Float kernels: the weights were not converted.
    float_weights, _ = mxq.calibrate_activations(
        model, static_plan, _biased_stack_forward, batches, mode="static"
    )
    # Input scales that follow each input.
    dynamic = mxq.prepare_activations(
        w8, mxq.activation_plan(w8, lignax.presets.a8_dynamic_per_token)
    )
    # Scales that training still moves.
    learned, _ = mxq.calibrate_activations(
        w8,
        mxq.activation_plan(w8, lignax.presets.a8_static_per_tensor),
        _biased_stack_forward,
        batches,
        mode="learned",
    )
    for kept in (float_weights, dynamic, learned):
        for bias, expected in zip(biases(kept), float_biases, strict=True):
            assert np.array_equal(bias, expected)
        for bias, expected in zip(
            biases(mxq.align_biases(kept)), float_biases, strict=True
        ):
            assert np.array_equal(bias, expected)
    assert eqx.tree_equal(mxq.align_biases(model), model)
