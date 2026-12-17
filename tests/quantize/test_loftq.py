"""Tests for ``meristax.quantize.apply_loftq``."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
from meristax.core.layers import ActQuantized
from meristax.finetune.config import TargetSpec
from meristax.finetune.peft.lora import (
    AdaLoRAConfig,
    LoRAConfig,
    LoRAFAConfig,
    LoRALinear,
    LoRAMergedLinear,
    PiSSAConfig,
    RandLoRAConfig,
    RsLoRAConfig,
    StaticRankMaskedLoRAConfig,
    apply_lora,
)
from support.subprocesses import assert_succeeds, start_python

_FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "loftq_peft_reference.json"
)


class _FanInFanOutLinear(eqx.Module):
    """Linear storing weights in transposed (in_features, out_features) layout."""

    weight: jax.Array
    bias: jax.Array | None = None

    def __call__(self, x: jax.Array) -> jax.Array:
        y = x @ self.weight
        return y if self.bias is None else y + self.bias


class _PartialModel(eqx.Module):
    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    small: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear

    def __init__(self, *, dtype: jnp.dtype = jnp.float32, key: jax.Array):
        ks = jr.split(key, 4)

        def _lin(in_f: int, out_f: int, subk: jax.Array) -> eqx.nn.Linear:
            layer = eqx.nn.Linear(in_f, out_f, key=subk)
            return jtu.tree_map(
                lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, layer
            )

        self.qkv = _lin(64, 192, ks[0])
        self.proj = _lin(64, 64, ks[1])
        self.small = _lin(16, 16, ks[2])
        self.norm = eqx.nn.LayerNorm(64)
        self.head = _lin(64, 4, ks[3])


@jax.default_matmul_precision("highest")
def test_loftq_full_svd_matches_huggingface_peft_reference():
    ref = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    meta = ref["metadata"]
    assert meta["format"] == "nf4"
    assert meta["rank"] == 4
    nf4_spec = lignax.presets.make_nf4(block_size=meta["block_size"])

    for case in ref["cases"].values():
        weight = jnp.asarray(case["weight"], dtype=jnp.float32)
        ref_dq = jnp.asarray(case["q_dequant"], dtype=jnp.float32)
        ref_A = jnp.asarray(case["lora_A"], dtype=jnp.float32)
        ref_B = jnp.asarray(case["lora_B"], dtype=jnp.float32)
        ref_recon = ref_dq + ref_B @ ref_A
        num_iters = int(case["num_iters"])

        lin = eqx.nn.Linear(
            weight.shape[1], weight.shape[0], use_bias=False, key=jr.PRNGKey(0)
        )
        lin = eqx.tree_at(lambda m: m.weight, lin, weight)
        plan = mxq.weight_plan(lin, nf4_spec, min_in_features=1)

        # 1. Exact alpha == rank (s == 1.0): both reconstruction and sign-aligned (A, B) match PEFT
        cfg_unit = LoRAConfig(rank=4, alpha=4.0, target=TargetSpec(include=("weight",)))
        wrapped = mxq.apply_loftq(lin, plan, cfg_unit, num_iters=num_iters, svd="full")
        assert isinstance(wrapped, LoRALinear)
        assert dict(wrapped.metadata) == {
            "method": "loftq",
            "num_iters": str(num_iters),
            "svd": "full",
        }
        q_dq = wrapped.base.weight.dequantize(jnp.float32)
        recon = q_dq + wrapped.scaling * (wrapped.lora_B @ wrapped.lora_A)
        assert jnp.allclose(q_dq, ref_dq, atol=1e-4)
        assert jnp.allclose(recon, ref_recon, atol=1e-4)
        assert float(jnp.mean((weight - recon) ** 2)) == pytest.approx(
            float(case["reconstruction_mse"]), abs=1e-4
        )
        signs = jnp.where(jnp.sum(wrapped.lora_A * ref_A, axis=1) >= 0, 1.0, -1.0)
        assert jnp.allclose(wrapped.lora_A * signs[:, None], ref_A, atol=1e-4)
        assert jnp.allclose(wrapped.lora_B * signs[None, :], ref_B, atol=1e-4)

        # 2. Arbitrary alpha > 0 for both LoRAConfig and RsLoRAConfig matches reconstruction
        for cfg in (
            LoRAConfig(rank=4, alpha=16.0, target=TargetSpec(include=("weight",))),
            RsLoRAConfig(rank=4, alpha=12.0, target=TargetSpec(include=("weight",))),
        ):
            w_scaled = mxq.apply_loftq(lin, plan, cfg, num_iters=num_iters, svd="full")
            recon_scaled = w_scaled.base.weight.dequantize(
                jnp.float32
            ) + w_scaled.scaling * (w_scaled.lora_B @ w_scaled.lora_A)
            assert jnp.allclose(recon_scaled, ref_recon, atol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_loftq_fits_the_deployed_base_before_narrowing_the_factors(dtype):
    linear = eqx.nn.Linear(32, 24, use_bias=False, key=jr.key(9))
    plan = mxq.weight_plan(linear, lignax.presets.w8_per_channel, min_in_features=1)
    config = LoRAConfig(rank=4, alpha=4, target=TargetSpec(include=("weight",)))
    result = mxq.apply_loftq(linear, plan, config, svd="full", compute_dtype=dtype)

    # FP32 reconstruction can round to a different half than the FP64 product.
    weight = np.asarray(linear.weight, dtype=np.float32)
    scale = np.max(np.abs(weight), axis=1, keepdims=True) / 127
    base = (np.rint(weight / scale) * scale).astype(dtype)
    np.testing.assert_array_equal(result.base.weight.dequantize(), base)
    u, s, vh = np.linalg.svd(weight.astype(np.float64) - base, full_matrices=False)
    expected = (u[:, :4] * s[:4]) @ vh[:4]
    actual = np.asarray(result.lora_B, np.float64) @ np.asarray(
        result.lora_A, np.float64
    )
    assert np.linalg.norm(actual - expected) < np.linalg.norm(expected) * float(
        jnp.finfo(dtype).eps
    )


def test_loftq_with_2_bit_codes_leaves_only_the_smallest_singular_values():
    """CUDA cannot compile a program that reads codes of this shape and runs an SVD."""
    w8 = lignax.presets.w8_per_channel
    encoding = dataclasses.replace(w8.encoding, format=lignax.IntFormat(bits=2))
    w2 = dataclasses.replace(w8, encoding=encoding)
    lin = eqx.nn.Linear(384, 384, use_bias=False, key=jr.PRNGKey(0))
    plan = mxq.weight_plan(lin, w2)
    config = LoRAConfig(rank=8, target=TargetSpec(include=("weight",)))
    wrapped = mxq.apply_loftq(lin, plan, config, svd="full")

    weight = np.asarray(lin.weight)
    scale = np.max(np.abs(weight), axis=1, keepdims=True)
    codes = np.clip(np.rint(weight / scale), -1, 1)
    np.testing.assert_array_equal(wrapped.base.weight.values.astype(jnp.int8), codes)
    error = weight - codes * scale
    residual = error - np.asarray(wrapped.delta_weight())
    dropped = np.linalg.svd(error, compute_uv=False)[8:]
    assert np.linalg.norm(residual) == pytest.approx(np.linalg.norm(dropped), rel=1e-5)


@jax.default_matmul_precision("highest")
def test_loftq_lowrank_svd_mse_projection_segments_and_fan_in_fan_out():
    k = jr.PRNGKey(10)
    nf4 = lignax.presets.make_nf4(block_size=64)

    # Large enough (128x128, rank=8, oversampling=8 -> 16 < 128) to exercise randomized subspace iter
    lin = eqx.nn.Linear(128, 128, use_bias=False, key=k)
    plan = mxq.weight_plan(lin, nf4, min_in_features=64)
    cfg = LoRAConfig(rank=8, alpha=16.0, target=TargetSpec(include=("weight",)))

    w_full = mxq.apply_loftq(lin, plan, cfg, num_iters=3, svd="full")
    w_low = mxq.apply_loftq(
        lin, plan, cfg, num_iters=3, svd="lowrank", key=jr.PRNGKey(11)
    )

    def _mse(w_mod: LoRALinear, orig: jax.Array) -> float:
        recon = w_mod.base.weight.dequantize(jnp.float32) + w_mod.scaling * (
            w_mod.lora_B @ w_mod.lora_A
        )
        return float(jnp.mean((orig - recon) ** 2))

    mse_full = _mse(w_full, lin.weight)
    mse_low = _mse(w_low, lin.weight)
    assert mse_low <= 1.05 * mse_full

    # projection_segments row masking on fused QKV
    model = _PartialModel(key=k)

    # Build explicit model with attn.qkv path so fused_qkv triggers cleanly
    class _AttnHost(eqx.Module):
        attn: eqx.Module

    class _Attn(eqx.Module):
        qkv: eqx.nn.Linear

    host = _AttnHost(attn=_Attn(qkv=model.qkv))
    host_plan = mxq.weight_plan(host, nf4, min_in_features=64)
    host_seg_cfg = LoRAConfig(
        rank=4,
        alpha=8.0,
        target=TargetSpec(
            tags_any=("attention.q", "attention.v"), target_kind="projection_segment"
        ),
    )
    seg_wrapped = mxq.apply_loftq(
        host, host_plan, host_seg_cfg, num_iters=2, svd="full"
    )
    qkv_mod = seg_wrapped.attn.qkv
    assert isinstance(qkv_mod, LoRAMergedLinear)
    assert {seg.name for seg in qkv_mod.projection_segments} == {"q", "v"}
    # Middle segment (k: rows 64..128) must stay exact zero
    assert jnp.all(qkv_mod.lora_B[64:128, :] == 0.0)
    assert float(jnp.linalg.norm(qkv_mod.lora_B[:64, :])) > 0.0
    assert float(jnp.linalg.norm(qkv_mod.lora_B[128:, :])) > 0.0

    # Physical-layout fan_in_fan_out=True
    fifo = _FanInFanOutLinear(
        weight=jr.normal(jr.PRNGKey(12), (64, 128), dtype=jnp.float32)
    )
    fifo_plan = lignax.QuantPlan(rules=(lignax.Rule(pattern="weight", spec=nf4),))
    fifo_cfg = LoRAConfig(
        rank=4, alpha=8.0, fan_in_fan_out=True, target=TargetSpec(include=("weight",))
    )
    fifo_wrapped = mxq.apply_loftq(fifo, fifo_plan, fifo_cfg, num_iters=2, svd="full")
    assert fifo_wrapped.base.weight.logical_shape == (64, 128)
    assert fifo_wrapped.lora_A.shape == (4, 64)
    assert fifo_wrapped.lora_B.shape == (128, 4)
    recon_fifo = (
        fifo_wrapped.base.weight.dequantize(jnp.float32) + fifo_wrapped.delta_weight()
    )
    ptq_fifo = lignax.quantize(fifo.weight, nf4).dequantize(jnp.float32)
    assert float(jnp.mean((fifo.weight - recon_fifo) ** 2)) < float(
        jnp.mean((fifo.weight - ptq_fifo) ** 2)
    )

    # Combined fan_in_fan_out=True + projection_segments + RsLoRAConfig + device placement
    class _FifoAttn(eqx.Module):
        qkv: _FanInFanOutLinear

    class _FifoHost(eqx.Module):
        attn: _FifoAttn

    fifo_qkv = _FifoHost(
        attn=_FifoAttn(
            qkv=_FanInFanOutLinear(
                weight=jr.normal(jr.PRNGKey(13), (64, 192), dtype=jnp.float32)
            )
        )
    )
    fifo_qkv_plan = lignax.QuantPlan(
        rules=(lignax.Rule(pattern="attn.qkv.weight", spec=nf4),)
    )
    fifo_rs_cfg = RsLoRAConfig(
        rank=4,
        alpha=8.0,
        fan_in_fan_out=True,
        target=TargetSpec(
            tags_any=("attention.q", "attention.v"), target_kind="projection_segment"
        ),
    )
    fifo_rs = mxq.apply_loftq(
        fifo_qkv,
        fifo_qkv_plan,
        fifo_rs_cfg,
        num_iters=2,
        svd="full",
        device=jax.devices()[0],
    )
    assert isinstance(fifo_rs.attn.qkv, LoRAMergedLinear)
    assert jnp.all(fifo_rs.attn.qkv.lora_B[64:128, :] == 0.0)
    x_fifo = jr.normal(jr.PRNGKey(14), (64,))
    y_fifo = mxq.call_resolved(fifo_rs, lambda m: m.attn.qkv(x_fifo), checkpoint=True)
    y_ref = x_fifo @ (
        fifo_rs.attn.qkv.base.weight.dequantize(jnp.float32)
        + fifo_rs.attn.qkv.delta_weight()
    )
    assert jnp.allclose(y_fifo, y_ref, atol=1e-4)

    # Custom plan targeting non-weight leaf (bias) on a target ∩ plan module succeeds
    lin_with_bias = eqx.nn.Linear(64, 64, use_bias=True, key=jr.PRNGKey(15))
    bias_plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(pattern="weight", spec=nf4),
            lignax.Rule(pattern="bias", spec=lignax.presets.w8_per_channel),
        )
    )
    wrapped_bias = mxq.apply_loftq(
        lin_with_bias,
        bias_plan,
        LoRAConfig(rank=4, target=TargetSpec(include=("weight",))),
        num_iters=1,
        svd="full",
    )
    assert isinstance(wrapped_bias.base.weight, lignax.QArray)
    assert isinstance(wrapped_bias.base.bias, lignax.QArray)


def test_loftq_checks_rounded_weights_outside_the_adapter_targets():
    model = _PartialModel(key=jr.key(9))
    model = eqx.tree_at(
        lambda m: m.proj.weight, model, replace_fn=lambda w: w.at[0, 0].set(jnp.inf)
    )
    plan = mxq.weight_plan(model, lignax.presets.mxfp4, min_in_features=64)
    config = LoRAConfig(rank=4, target=TargetSpec(include=("qkv.weight",)))
    with pytest.raises(ValueError, match=r"proj\.weight"):
        mxq.apply_loftq(model, plan, config, svd="full")


def test_loftq_four_partitions_compute_dtype_and_device_placement():
    k = jr.PRNGKey(20)
    nf4 = lignax.presets.make_nf4(block_size=64)

    # BF16 model: plan matches qkv & proj (in_features=64), skips small (in_features=16)
    model_bf16 = _PartialModel(dtype=jnp.bfloat16, key=k)
    plan = mxq.weight_plan(model_bf16, nf4, min_in_features=64)
    # target selects qkv (target ∩ plan) and small (target \ plan); proj is (plan \ target); norm/head are remaining
    cfg = LoRAConfig(
        rank=4, alpha=8.0, target=TargetSpec(include=("qkv.weight", "small.weight"))
    )

    # Without key: fails because target \ plan is non-empty (even for svd="full")
    with pytest.raises(ValueError, match="key"):
        mxq.apply_loftq(model_bf16, plan, cfg, num_iters=1, svd="full", key=None)

    target_device = jax.devices()[0]
    model_bf16 = jax.device_put(model_bf16, jax.devices("cpu")[0])
    out_bf16 = mxq.apply_loftq(
        model_bf16,
        plan,
        cfg,
        num_iters=2,
        svd="full",
        device=target_device,
        key=jr.PRNGKey(21),
    )
    # 1. target ∩ plan: LoftQ quantized + LoRA in BF16 compute_dtype
    assert isinstance(out_bf16.qkv, LoRALinear)
    assert isinstance(out_bf16.qkv.base.weight, lignax.QArray)
    assert out_bf16.qkv.base.weight.compute_dtype == "bfloat16"
    assert out_bf16.qkv.lora_A.dtype == jnp.bfloat16
    assert out_bf16.qkv.lora_B.dtype == jnp.bfloat16
    # 2. plan \ target: quantized QArray without LoRA
    assert isinstance(out_bf16.proj, eqx.nn.Linear)
    assert isinstance(out_bf16.proj.weight, lignax.QArray)
    assert out_bf16.proj.weight.compute_dtype == "bfloat16"
    # 3. target \ plan: float LoRA preserving step-0 zero B and BF16 dtype
    assert isinstance(out_bf16.small, LoRALinear)
    assert isinstance(out_bf16.small.base.weight, jax.Array)
    assert out_bf16.small.lora_A.dtype == jnp.bfloat16
    assert jnp.all(out_bf16.small.lora_B == 0.0)
    # 4. All array leaves placed on target device
    for leaf in jtu.tree_leaves(out_bf16):
        if eqx.is_array(leaf):
            assert target_device in leaf.devices()

    # Explicit compute_dtype=jnp.float32 overrides BF16
    out_fp32_cd = mxq.apply_loftq(
        model_bf16,
        plan,
        cfg,
        num_iters=1,
        svd="full",
        compute_dtype=jnp.float32,
        key=jr.PRNGKey(22),
    )
    assert out_fp32_cd.qkv.base.weight.compute_dtype == "float32"
    assert out_fp32_cd.qkv.lora_A.dtype == jnp.float32
    assert out_fp32_cd.proj.weight.compute_dtype == "float32"


def test_loftq_plan_matches_before_and_after_preparing_activations():
    nf4 = lignax.presets.make_nf4(block_size=16)
    model = {
        name: eqx.nn.Linear(16, 16, key=jr.PRNGKey(seed))
        for seed, name in enumerate(("proj", "qkv"))
    }
    wrapped = mxq.prepare_activations(
        model, mxq.activation_plan(model, lignax.presets.a8_dynamic_per_token)
    )
    cfg = LoRAConfig(rank=4, target=TargetSpec(include=("qkv.*weight",)))

    plans = [mxq.weight_plan(m, nf4, min_in_features=16) for m in (model, wrapped)]
    expected = mxq.apply_loftq(model, plans[0], cfg, svd="full")
    for plan in plans:
        out = mxq.apply_loftq(wrapped, plan, cfg, svd="full")
        assert isinstance(out["qkv"], ActQuantized)
        assert isinstance(out["qkv"].layer, LoRALinear)
        assert isinstance(out["proj"], ActQuantized)
        assert isinstance(out["proj"].layer.weight, lignax.QArray)
        assert eqx.tree_equal(mxq.strip_activations(out), expected)


def test_loftq_upfront_validation_guards():
    k = jr.PRNGKey(30)
    nf4 = lignax.presets.make_nf4(block_size=16)
    lin = eqx.nn.Linear(32, 32, key=k)
    plan = mxq.weight_plan(lin, nf4, min_in_features=16)
    valid_cfg = LoRAConfig(rank=4, alpha=8.0, target=TargetSpec(include=("weight",)))

    with pytest.raises(ValueError, match="float16 cannot represent"):
        mxq.apply_loftq(
            lin,
            plan,
            dataclasses.replace(valid_cfg, alpha=1e-16),
            svd="full",
            compute_dtype=jnp.float16,
        )
    # num_iters < 1
    with pytest.raises(ValueError, match="num_iters"):
        mxq.apply_loftq(lin, plan, valid_cfg, num_iters=0, svd="full")
    # invalid svd
    with pytest.raises(ValueError, match="svd"):
        mxq.apply_loftq(lin, plan, valid_cfg, svd="bogus")  # type: ignore[arg-type]
    # svd="lowrank" with key=None
    with pytest.raises(ValueError, match="key"):
        mxq.apply_loftq(lin, plan, valid_cfg, svd="lowrank", key=None)
    # rank < 1 / alpha <= 0 / init != kaiming_A_zero_B / rank > min(out, in)
    with pytest.raises(ValueError, match="rank"):
        mxq.apply_loftq(
            lin,
            plan,
            LoRAConfig(rank=0, target=TargetSpec(include=("weight",))),
            svd="full",
        )
    for alpha in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="alpha"):
            mxq.apply_loftq(
                lin, plan, dataclasses.replace(valid_cfg, alpha=alpha), svd="full"
            )
    with pytest.raises(ValueError, match="kaiming_A_zero_B"):
        mxq.apply_loftq(
            lin,
            plan,
            LoRAConfig(rank=4, init="pissa", target=TargetSpec(include=("weight",))),
            svd="full",
        )
    with pytest.raises(ValueError, match="exceeds"):
        mxq.apply_loftq(
            lin,
            plan,
            LoRAConfig(rank=64, target=TargetSpec(include=("weight",))),
            svd="full",
        )

    # Unsupported LoRA config subclasses
    for bad_cfg in (
        PiSSAConfig(rank=4, target=TargetSpec(include=("weight",))),
        AdaLoRAConfig(rank=4, target=TargetSpec(include=("weight",))),
        LoRAFAConfig(rank=4, target=TargetSpec(include=("weight",))),
        RandLoRAConfig(rank=2, target=TargetSpec(include=("weight",))),
        StaticRankMaskedLoRAConfig(rank=4, target=TargetSpec(include=("weight",))),
    ):
        with pytest.raises(ValueError, match="LoRAConfig and RsLoRAConfig"):
            mxq.apply_loftq(lin, plan, bad_cfg, svd="full")

    # Already quantized or PEFT-wrapped model
    q_lin = lignax.convert(lignax.prepare(lin, plan))
    with pytest.raises(ValueError, match="unquantized"):
        mxq.apply_loftq(q_lin, plan, valid_cfg, svd="full")
    wrapped_lin = apply_lora(lin, valid_cfg, key=jr.PRNGKey(31))
    with pytest.raises(ValueError, match="PEFT"):
        mxq.apply_loftq(wrapped_lin, plan, valid_cfg, svd="full")

    # Non-dynamic range (Learned / Fixed) and non-nearest rounding
    learned_plan = mxq.weight_plan(
        lin, lignax.presets.w4_per_channel, min_in_features=16
    )
    with pytest.raises(ValueError, match="dynamic"):
        mxq.apply_loftq(lin, learned_plan, valid_cfg, svd="full")
    stoch_plan = mxq.weight_plan(
        lin, dataclasses.replace(nf4, rounding="stochastic"), min_in_features=16
    )
    with pytest.raises(ValueError, match="nearest"):
        mxq.apply_loftq(lin, stoch_plan, valid_cfg, svd="full")

    # Empty intersection
    model = _PartialModel(key=k)
    plan_big = mxq.weight_plan(
        model, lignax.presets.make_nf4(block_size=64), min_in_features=64
    )
    with pytest.raises(ValueError, match="empty intersection"):
        mxq.apply_loftq(
            model,
            plan_big,
            LoRAConfig(rank=4, target=TargetSpec(include=("small.weight",))),
            svd="full",
            key=jr.PRNGKey(32),
        )

    # Non-linear target raises TypeError
    conv = eqx.nn.Conv2d(32, 32, kernel_size=3, key=k)
    conv_plan = mxq.weight_plan(
        conv, lignax.presets.w8_per_channel, min_in_features=16, allow_conv=True
    )
    with pytest.raises(TypeError, match="linear-like"):
        mxq.apply_loftq(
            conv,
            conv_plan,
            LoRAConfig(rank=4, target=TargetSpec(include=("weight",))),
            svd="full",
        )


def test_loftq_lowrank_cross_device_and_replicated_sharding_with_committed_key():
    script = """
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import meristax.finetune as mxft
import meristax.quantize as mxq

d0, d1 = jax.devices()[:2]
mesh = Mesh(jax.devices()[:2], ("data",))
replicated = NamedSharding(mesh, PartitionSpec())

class Net(eqx.Module):
    big: eqx.nn.Linear
    small: eqx.nn.Linear

    def __init__(self, key):
        k1, k2 = jr.split(key)
        self.big = eqx.nn.Linear(64, 64, key=k1)
        self.small = eqx.nn.Linear(16, 16, key=k2)

with jax.default_device(d0):
    model = Net(jr.PRNGKey(0))
    committed_key = jax.device_put(jr.PRNGKey(1), d0)
    plan = mxq.weight_plan(model, lignax.presets.make_nf4(block_size=16), min_in_features=64)
    cfg = mxft.LoRAConfig(
        rank=4,
        alpha=8.0,
        target=mxft.TargetSpec(include=("big.weight", "small.weight")),
    )

    # 1. Stream CPU/d0 weights + committed d0 key onto d1 with svd="lowrank"
    out_d1 = mxq.apply_loftq(
        model, plan, cfg, num_iters=2, svd="lowrank", device=d1, key=committed_key
    )
    for leaf in jtu.tree_leaves(out_d1):
        if eqx.is_array(leaf):
            assert leaf.devices() == {d1}, leaf.devices()

    # 2. Stream onto 2-device replicated NamedSharding with committed d0 key
    out_rep = mxq.apply_loftq(
        model, plan, cfg, num_iters=2, svd="lowrank", device=replicated, key=committed_key
    )
    for leaf in jtu.tree_leaves(out_rep):
        if eqx.is_array(leaf):
            assert leaf.sharding == replicated, leaf.sharding

    # 3. device=None when model already lives on d1 while key is committed to d0
    model_d1 = jtu.tree_map(
        lambda x: jax.device_put(x, d1) if eqx.is_array(x) else x, model
    )
    out_none = mxq.apply_loftq(
        model_d1,
        plan,
        mxft.LoRAConfig(rank=4, alpha=8.0, target=mxft.TargetSpec(include=("big.weight",))),
        num_iters=2,
        svd="lowrank",
        device=None,
        key=committed_key,
    )
    assert out_none.big.lora_A.devices() == {d1}
    assert out_none.big.base.weight.values.devices() == {d1}
"""
    assert_succeeds(start_python(script, devices=2))
