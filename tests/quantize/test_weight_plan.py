"""Tests for ``meristax.quantize.weight_plan``."""

from __future__ import annotations

import subprocess
import sys

import equinox as eqx
import jax
import jax.random as jr
import lignax
import pytest

import meristax.quantize as mxq
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.core.layers.ffn import WeightNormLinear
from meristax.language.models import TextTransformerEncoder
from meristax.tabular.models import TabPFN
from meristax.timeseries.models import T0
from meristax.training.config import TargetSpec
from meristax.training.peft.lora import LoRAConfig, apply_lora
from meristax.vision.models import ConvNeXt, VisionTransformer


def test_weight_plan_covers_all_five_modalities():
    k = jr.PRNGKey(0)
    spec_per_ch = lignax.presets.w8_per_channel
    spec_nf4 = lignax.presets.make_nf4(block_size=16)

    # 1. Vision (ViT)
    vit = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=4,
        depths=[2],
        num_classes=4,
        key=k,
    )
    vit_plan = mxq.weight_plan(vit, spec_nf4, min_in_features=16)
    vit_report = lignax.explain(vit, vit_plan)
    assert vit_report.matched
    assert not any(
        "head" in p or "patch_embed" in p or "norm" in p for p in vit_report.matched
    )
    assert len(vit_plan.rules) == 1

    # 2. Language (TextTransformerEncoder)
    text = TextTransformerEncoder(
        dim=32, mlp_ratio=2.0, depth=2, num_heads=4, vocab_size=64, key=k
    )
    text_plan = mxq.weight_plan(text, spec_nf4, min_in_features=16)
    text_report = lignax.explain(text, text_plan)
    assert text_report.matched
    assert not any("token_embed" in p for p in text_report.matched)

    # 3. Audio (AudioSpectrogramTransformer)
    ast_model = AudioSpectrogramTransformer(
        input_fdim=32,
        input_tdim=32,
        dim=32,
        patch_size=8,
        fstride=8,
        tstride=8,
        num_heads=4,
        depths=[2],
        num_classes=4,
        key=k,
    )
    ast_plan = mxq.weight_plan(ast_model, spec_nf4, min_in_features=16)
    ast_report = lignax.explain(ast_model, ast_plan)
    assert ast_report.matched
    assert not any("head" in p or "patch_embed" in p for p in ast_report.matched)

    # 4. Tabular (TabPFN)
    tab = TabPFN(
        num_classes=4,
        num_buckets=16,
        dim=32,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        mlp_ratio=2.0,
        num_inducing_points=8,
        num_cls_tokens=2,
        decoder_head_dim=16,
        decoder_num_heads=2,
        scaling_mlp_hidden_dim=16,
        key=k,
    )
    tab_plan = mxq.weight_plan(tab, spec_per_ch, min_in_features=16)
    tab_report = lignax.explain(tab, tab_plan)
    assert tab_report.matched

    # 5. Timeseries (T0)
    ts = T0(
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_hidden_dim=64,
        patch_size=8,
        group_every_n=1,
        dropout=0.0,
        key=k,
    )
    ts_plan = mxq.weight_plan(ts, spec_nf4, min_in_features=16)
    ts_report = lignax.explain(ts, ts_plan)
    assert ts_report.matched


def test_weight_plan_conv_adaptation_and_spatial_block_skip():
    k = jr.PRNGKey(1)

    class _HybridModel(eqx.Module):
        conv1d: eqx.nn.Conv1d
        conv2d: eqx.nn.Conv2d
        dw_conv: eqx.nn.Conv2d
        conv_t: eqx.nn.ConvTranspose2d
        wn_linear: WeightNormLinear
        proj: eqx.nn.Linear

        def __init__(self, key: jax.Array):
            ks = jr.split(key, 6)
            self.conv1d = eqx.nn.Conv1d(32, 32, kernel_size=3, key=ks[0])
            self.conv2d = eqx.nn.Conv2d(32, 32, kernel_size=3, key=ks[1])
            self.dw_conv = eqx.nn.Conv2d(32, 32, kernel_size=3, groups=32, key=ks[2])
            self.conv_t = eqx.nn.ConvTranspose2d(32, 32, kernel_size=3, key=ks[3])
            self.wn_linear = WeightNormLinear(32, 32, key=ks[4])
            self.proj = eqx.nn.Linear(32, 32, key=ks[5])

    model = _HybridModel(k)

    # Per-channel linear spec automatically adapts to Conv1d (-2, -1) and Conv2d (-3, -2, -1)
    plan = mxq.weight_plan(
        model, lignax.presets.w8_per_channel, min_in_features=16, allow_conv=True
    )
    report = lignax.explain(model, plan)
    assert set(report.matched) == {
        "conv1d.weight",
        "conv2d.weight",
        "dw_conv.weight",
        "conv_t.weight",
        "proj.weight",
    }
    # WeightNormLinear is excluded
    assert "wn_linear.weight_v" not in report.matched
    # Adapted specs produce valid QArrays via lignax.convert
    q_model = lignax.convert(lignax.prepare(model, plan))
    assert q_model.conv1d.weight.encoding.scales[0].granularity == lignax.Channel(
        (-2, -1)
    )
    assert q_model.conv2d.weight.encoding.scales[0].granularity == lignax.Channel(
        (-3, -2, -1)
    )
    # A depthwise kernel (out, 1, kh, kw) gets one scale per output channel too
    assert q_model.dw_conv.weight.encoding.scales[0].granularity == lignax.Channel(
        (-3, -2, -1)
    )
    assert q_model.dw_conv.weight.scale.shape == (32, 1, 1, 1)
    # A transposed convolution stores its kernel as (out, in, kh, kw) as well
    assert q_model.conv_t.weight.encoding.scales[0].granularity == lignax.Channel(
        (-3, -2, -1)
    )
    assert q_model.conv_t.weight.scale.shape == (32, 1, 1, 1)
    assert q_model.proj.weight.encoding.scales[0].granularity == lignax.Channel((-1,))

    # Block2D (nvfp4_2d) skips Conv weights (spatial axes) while keeping Linear
    plan_2d = mxq.weight_plan(
        model, lignax.presets.nvfp4_2d, min_in_features=16, allow_conv=True
    )
    assert set(lignax.explain(model, plan_2d).matched) == {"proj.weight"}

    # Multi-level ScaleLevel with spatial Block.axis or Block.reduce_axes skips Conv
    spatial_reduce_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Block(axis=-3, size=16, reduce_axes=(-1,)),
                    scale_dtype="float32",
                ),
            ),
        ),
        range=lignax.AbsMax(),
    )
    with pytest.raises(ValueError, match="matched 0 weights"):
        mxq.weight_plan(
            eqx.nn.Conv2d(32, 32, kernel_size=3, key=k),
            spatial_reduce_spec,
            min_in_features=16,
            allow_conv=True,
        )

    # Multi-level ScaleLevel (nvfp4: Block(-1, 16) + Tensor()) skips Conv because inner Block hits spatial axis
    with pytest.raises(ValueError, match="matched 0 weights"):
        mxq.weight_plan(
            eqx.nn.Conv2d(32, 32, kernel_size=3, key=k),
            lignax.presets.nvfp4,
            min_in_features=16,
            allow_conv=True,
        )

    # ConvNeXt hybrid model with allow_conv=True works cleanly
    convnext = ConvNeXt(
        in_channels=3, depths=[1, 1], dims=[32, 64], num_classes=4, key=k
    )
    cnx_plan = mxq.weight_plan(
        convnext, lignax.presets.w8_per_channel, min_in_features=16, allow_conv=True
    )
    cnx_report = lignax.explain(convnext, cnx_plan)
    assert cnx_report.matched
    assert len(cnx_plan.rules) <= 4


def test_plans_distinguish_a_width_one_weight_from_a_scalar_input():
    class Model(eqx.Module):
        proj: eqx.nn.Linear
        head: eqx.nn.Linear

    model = Model(
        eqx.nn.Linear(64, 4, key=jr.key(1)),
        eqx.nn.Linear("scalar", "scalar", key=jr.key(2)),
    )
    spec = lignax.presets.w4_per_channel
    for plan in (
        mxq.weight_plan(model, spec, include_head=True),
        mxq.weight_plan(model, spec, min_in_features=1),
    ):
        assert set(lignax.explain(model, plan).matched) == {"proj.weight"}
    both = mxq.weight_plan(model, spec, include_head=True, min_in_features=1)
    assert set(lignax.explain(model, both).matched) == {"proj.weight", "head.weight"}

    acts = mxq.activation_plan(
        model, lignax.presets.a8_dynamic_per_token, include_head=True
    )
    assert [site.path for site in acts.sites] == ["proj.quantizer"]
    assert ("head.quantizer", "scalar_input") in mxq.explain_activations(
        model, acts
    ).skipped


def test_weight_plan_compact_rules_glob_escaping_and_guards():
    k = jr.PRNGKey(2)

    # >1,000-leaf model stays <= 4 grouped rules
    class _WideStack(eqx.Module):
        layers: tuple[eqx.nn.Linear, ...]

        def __init__(self, key: jax.Array):
            ks = jr.split(key, 520)  # 520 linears * 2 (weight + bias) = 1040 leaves
            self.layers = tuple(eqx.nn.Linear(16, 16, key=subk) for subk in ks)

    wide = _WideStack(k)
    wide_plan = mxq.weight_plan(
        wide, lignax.presets.make_nf4(block_size=16), min_in_features=16
    )
    assert len(wide_plan.rules) <= 4
    assert len(lignax.explain(wide, wide_plan).matched) == 520

    # Literal glob metacharacters in DictKey segments are escaped and don't match siblings
    class _DictModel(eqx.Module):
        named: dict[str, eqx.nn.Linear]

        def __init__(self, key: jax.Array):
            k1, k2 = jr.split(key, 2)
            self.named = {
                "a*b?[0]": eqx.nn.Linear(32, 32, key=k1),
                "aXbY0": eqx.nn.Linear(8, 32, key=k2),  # skipped by min_in_features
            }

    dm = _DictModel(k)
    dm_plan = mxq.weight_plan(
        dm, lignax.presets.make_nf4(block_size=16), min_in_features=16
    )
    dm_report = lignax.explain(dm, dm_plan)
    assert len(dm_report.matched) == 1
    assert any("a*b?[0]" in p for p in dm_report.matched)
    assert not any("aXbY0" in p for p in dm_report.matched)

    # TargetSpec intersection works
    vit = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=4,
        depths=[1],
        num_classes=4,
        key=k,
    )
    qkv_only = mxq.weight_plan(
        vit,
        lignax.presets.make_nf4(block_size=16),
        target=TargetSpec(tags_any=("attention.qkv",)),
        min_in_features=16,
    )
    matched_paths = list(lignax.explain(vit, qkv_only).matched)
    assert len(matched_paths) == 1
    assert "qkv" in matched_paths[0]

    # PEFT-wrapped modules are excluded
    wrapped_vit = apply_lora(
        vit,
        LoRAConfig(rank=4, target=TargetSpec(tags_any=("attention.qkv",))),
        key=jr.PRNGKey(3),
    )
    peft_plan = mxq.weight_plan(
        wrapped_vit, lignax.presets.make_nf4(block_size=16), min_in_features=16
    )
    peft_matched = lignax.explain(wrapped_vit, peft_plan).matched
    assert peft_matched
    assert not any("qkv" in p or "lora_" in p for p in peft_matched)

    # Invalid min_in_features
    for bad in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="min_in_features"):
            mxq.weight_plan(
                vit, lignax.presets.make_nf4(block_size=16), min_in_features=bad
            )  # type: ignore[arg-type]

    # Already-quantized model rejected with QuantPlan hint
    q_vit = lignax.convert(lignax.prepare(vit, qkv_only))
    with pytest.raises(ValueError, match="QuantPlan"):
        mxq.weight_plan(
            q_vit, lignax.presets.make_nf4(block_size=16), min_in_features=16
        )

    # Empty plan rejected with summary
    with pytest.raises(ValueError, match="matched 0 weights"):
        mxq.weight_plan(
            vit, lignax.presets.make_nf4(block_size=16), min_in_features=1024
        )


def test_weight_plan_does_not_import_training_when_target_is_none():
    code = """
import sys
import equinox as eqx
import jax.random as jr
import lignax
import meristax.quantize as mxq

class _FakePeft(eqx.Module):
    _is_peft_wrapper = True
    base: eqx.nn.Linear

class _Model(eqx.Module):
    wrapped: _FakePeft
    plain: eqx.nn.Linear

k1, k2 = jr.split(jr.PRNGKey(0), 2)
m = _Model(wrapped=_FakePeft(eqx.nn.Linear(32, 32, key=k1)), plain=eqx.nn.Linear(32, 32, key=k2))
plan = mxq.weight_plan(m, lignax.presets.make_nf4(block_size=16), min_in_features=16)
matched = set(lignax.explain(m, plan).matched)
assert matched == {"plain.weight"}, f"unexpected matched={matched}"
assert "meristax.training" not in sys.modules, "meristax.training was eagerly imported"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_weight_plan_rejects_compute_layers():
    import lignax.compute as lc

    lin = eqx.nn.Linear(64, 64, key=jr.PRNGKey(0))
    comp = mxq.prepare_compute(
        lin,
        mxq.compute_plan(
            lin, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
        ),
    )
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.weight_plan(comp, lignax.presets.w4_per_channel, min_in_features=16)
