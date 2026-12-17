"""Tests for lazy quantization tagging, masks, selectors, optimizer groups, and accounting."""

from __future__ import annotations

import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
from finetune.fixtures import FLAT_GRAPH_BUFFERS, FlatGraphModel, flat_graph_tagger
from meristax.core import parameters
from meristax.core.emamodel import update_ema_model
from meristax.core.layers.norm import LayerScale
from meristax.core.tags import CANONICAL_TAGS, canonical_tags_for_path
from meristax.finetune.labels import make_param_labels
from meristax.finetune.regularization import mixout_tree
from meristax.finetune.tags import infer_role, iter_param_infos
from meristax.utils import count_params


class _ScaleLayer(eqx.Module):
    scale: jax.Array

    def __init__(self, dim: int):
        self.scale = jnp.ones((dim,))


class _TinyBlock(eqx.Module):
    attn: eqx.Module
    ls1: LayerScale
    gain: _ScaleLayer
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    norm: eqx.nn.LayerNorm

    def __init__(self, dim: int, *, key: jax.Array):
        k1, k2, k3 = jr.split(key, 3)

        class _Attn(eqx.Module):
            qkv: eqx.nn.Linear
            proj: eqx.nn.Linear

            def __init__(self, d: int, k: jax.Array):
                kq, kp = jr.split(k)
                self.qkv = eqx.nn.Linear(d, d * 3, use_bias=False, key=kq)
                self.proj = eqx.nn.Linear(d, d, use_bias=False, key=kp)

        self.attn = _Attn(dim, k1)
        self.ls1 = LayerScale(dim)
        self.gain = _ScaleLayer(dim)
        self.fc1 = eqx.nn.Linear(dim, dim * 2, use_bias=True, key=k2)
        self.fc2 = eqx.nn.Linear(dim * 2, dim, use_bias=False, key=k3)
        self.norm = eqx.nn.LayerNorm(dim)


class _TinyQuantBackbone(eqx.Module):
    patch_embed: eqx.nn.Linear
    blocks: tuple[_TinyBlock, ...]
    norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear

    def __init__(self, dim: int = 16, depth: int = 2, num_classes: int = 4, *, key):
        keys = jr.split(key, depth + 2)
        self.patch_embed = eqx.nn.Linear(dim, dim, key=keys[0])
        self.blocks = tuple(_TinyBlock(dim, key=keys[i + 1]) for i in range(depth))
        self.norm = eqx.nn.LayerNorm(dim)
        self.head = eqx.nn.Linear(dim, num_classes, key=keys[-1])


def _lsq_plus_spec() -> lignax.QSpec:
    return lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("int4_narrow"),
            scales=(
                lignax.ScaleLevel(
                    lignax.per_channel_linear(),
                    "float32",
                    symmetric=False,
                ),
            ),
        ),
        range=lignax.learned(),
        rounding="nearest",
        estimator=lignax.ste_clipped,
    )


def _fp8_spec() -> lignax.QSpec:
    return lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("fp8_e4m3fn"),
            scales=(lignax.ScaleLevel(lignax.per_channel_linear(), "float32", True),),
        ),
        range=lignax.absmax,
        rounding="nearest",
        estimator=lignax.ste_clipped,
    )


def _quantize_block_qkv_and_fc1(
    model: _TinyQuantBackbone,
    spec: lignax.QSpec,
    *,
    convert: bool = False,
    compute_dtype: jnp.dtype = jnp.float32,
):
    plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(pattern="blocks.*.attn.qkv.weight", spec=spec),
            lignax.Rule(pattern="blocks.*.fc1.weight", spec=spec),
        )
    )
    prepared = lignax.prepare(model, plan, compute_dtype=compute_dtype)
    return lignax.convert(prepared) if convert else prepared


def test_lazy_import_keeps_lignax_unloaded_for_float_workflows(tmp_path):
    script = f"""
import sys
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import meristax

assert "lignax" not in sys.modules

import meristax.finetune as mxft
from meristax.serialization import load_weights, save_model
from meristax.utils import count_params

class TinyFloat(eqx.Module):
    linear: eqx.nn.Linear
    head: eqx.nn.Linear

    def __init__(self, *, key):
        k1, k2 = jr.split(key)
        self.linear = eqx.nn.Linear(8, 8, key=k1)
        self.head = eqx.nn.Linear(8, 4, key=k2)

    def features(self, x, *, key=None, inference=True):
        return self.linear(x)

    def __call__(self, x, *, key=None, inference=True):
        return self.head(self.features(x, key=key, inference=inference))

model = TinyFloat(key=jr.PRNGKey(0))
assert count_params(model) > 0
plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
mxft.validate_plan(plan)
lora = mxft.apply_lora(
    model,
    mxft.LoRAConfig(rank=2, target=mxft.TargetSpec(include=("linear",))),
    key=jr.PRNGKey(1),
)
_ = mxft.extract_features(model, jnp.ones((8,)), pool="none")
ckpt = {str(tmp_path / "float_ckpt")!r}
save_model(ckpt, model, {{"dim": 8}})
_ = load_weights(model, path=ckpt, dtype=jnp.bfloat16)

assert "lignax" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_canonical_tags_and_no_decay_defaults():
    for tag in ("quant.latent", "quant.scale", "quant.zero_point", "quant.frozen"):
        assert tag in CANONICAL_TAGS
    assert "quant.scale" in parameters.DEFAULT_NO_DECAY_TAGS
    assert "quant.zero_point" in parameters.DEFAULT_NO_DECAY_TAGS
    assert "quant.latent" not in parameters.DEFAULT_NO_DECAY_TAGS


def test_lazy_leaf_roles_masks_partition_ema_and_mixout():
    model = _TinyQuantBackbone(dim=16, depth=1, key=jr.PRNGKey(0))
    qat_model = _quantize_block_qkv_and_fc1(model, _lsq_plus_spec(), convert=False)
    fp8_model = _quantize_block_qkv_and_fc1(model, _fp8_spec(), convert=True)

    # Verify tags and masks on QAT FakeQuantized leaves
    infos_by_path = {info.path: info for info in iter_param_infos(qat_model)}
    qkv_weight = ("blocks", 0, "attn", "qkv", "weight", "weight")
    qkv_base_scale = ("blocks", 0, "attn", "qkv", "weight", "quantizer", "base_scale")
    qkv_raw_scale = ("blocks", 0, "attn", "qkv", "weight", "quantizer", "raw_scale")
    qkv_raw_zp = ("blocks", 0, "attn", "qkv", "weight", "quantizer", "raw_zero_point")

    assert "quant.latent" in infos_by_path[qkv_weight].tags
    assert "attention.qkv" in infos_by_path[qkv_weight].tags
    assert {"buffer", "quant.frozen"} <= infos_by_path[qkv_base_scale].tags
    assert "quant.scale" in infos_by_path[qkv_raw_scale].tags
    assert "quant.zero_point" in infos_by_path[qkv_raw_zp].tags

    t_mask = parameters.trainable_mask(qat_model)
    d_mask = parameters.weight_decay_mask(qat_model)
    assert t_mask.blocks[0].attn.qkv.weight.weight is True
    assert d_mask.blocks[0].attn.qkv.weight.weight is True
    assert t_mask.blocks[0].attn.qkv.weight.quantizer.base_scale is False
    assert d_mask.blocks[0].attn.qkv.weight.quantizer.base_scale is False
    assert t_mask.blocks[0].attn.qkv.weight.quantizer.raw_scale is True
    assert d_mask.blocks[0].attn.qkv.weight.quantizer.raw_scale is False
    assert t_mask.blocks[0].attn.qkv.weight.quantizer.raw_zero_point is True
    assert d_mask.blocks[0].attn.qkv.weight.quantizer.raw_zero_point is False

    # Partitioned trees keep exact tag lookup without crashing on None siblings,
    # including custom taggers that inspect leaf.ndim on E2E-QP / inexact slices.
    trainable_slice, frozen_slice = eqx.partition(qat_model, t_mask)
    split_d_mask = parameters.weight_decay_mask(trainable_slice)
    assert split_d_mask.blocks[0].attn.qkv.weight.weight is True
    assert split_d_mask.blocks[0].attn.qkv.weight.quantizer.raw_scale is False
    assert split_d_mask.blocks[0].attn.qkv.weight.quantizer.raw_zero_point is False
    assert (
        parameters.trainable_mask(frozen_slice)
        .blocks[0]
        .attn.qkv.weight.quantizer.base_scale
        is False
    )

    def shape_inspecting_tagger(path, leaf):
        if leaf.ndim == 2 and path[0] == "head":
            return ("head",)
        return ()

    e2e_split = mxft.prepare_finetune(
        qat_model, trainable=mxft.quant_scales_trainable_spec()
    )
    e2e_wd = parameters.weight_decay_mask(
        e2e_split.trainable, tagger=shape_inspecting_tagger
    )
    assert e2e_wd.blocks[0].attn.qkv.weight.quantizer.raw_scale is False
    assert e2e_wd.blocks[0].attn.qkv.weight.quantizer.raw_zero_point is False

    nf4_inexact = eqx.filter(
        _quantize_block_qkv_and_fc1(
            model, lignax.presets.make_nf4(block_size=16), convert=True
        ),
        eqx.is_inexact_array,
    )
    nf4_buf_mask = parameters.buffer_mask(nf4_inexact, tagger=shape_inspecting_tagger)
    assert nf4_buf_mask.blocks[0].attn.qkv.weight.scale is True

    # FP8 QArray leaves are frozen across masks, EMA, and mixout_tree
    fp8_t_mask = parameters.trainable_mask(fp8_model)
    assert fp8_t_mask.blocks[0].attn.qkv.weight.values is False
    assert fp8_t_mask.blocks[0].attn.qkv.weight.scale is False
    assert fp8_t_mask.blocks[0].attn.proj.weight is True

    # Perturb anchor and verify EMA and mixout never alter or upcast frozen leaves
    shifted_fp8 = eqx.tree_at(
        lambda m: (
            m.blocks[0].attn.qkv.weight.scale,
            m.blocks[0].attn.proj.weight,
        ),
        fp8_model,
        (
            fp8_model.blocks[0].attn.qkv.weight.scale * 2.0,
            fp8_model.blocks[0].attn.proj.weight + 1.0,
        ),
    )
    ema = update_ema_model(fp8_model, eqx.filter(shifted_fp8, eqx.is_array), decay=0.5)
    # Buffers copy current value without averaging; dtype is preserved.
    assert (
        ema.blocks[0].attn.qkv.weight.values.dtype
        == fp8_model.blocks[0].attn.qkv.weight.values.dtype
    )
    assert jnp.array_equal(
        ema.blocks[0].attn.qkv.weight.scale, shifted_fp8.blocks[0].attn.qkv.weight.scale
    )

    mixed_fp8 = mixout_tree(
        fp8_model,
        shifted_fp8,
        key=jr.PRNGKey(7),
        p=0.9,
        inference=False,
    )
    assert (
        mixed_fp8.blocks[0].attn.qkv.weight.values.dtype
        == fp8_model.blocks[0].attn.qkv.weight.values.dtype
    )
    assert jnp.array_equal(
        mixed_fp8.blocks[0].attn.qkv.weight.scale,
        fp8_model.blocks[0].attn.qkv.weight.scale,
    )
    assert not jnp.array_equal(
        mixed_fp8.blocks[0].attn.proj.weight, fp8_model.blocks[0].attn.proj.weight
    )

    # LearnedQuantizer.base_scale is untouched by mixout_tree
    shifted_qat = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.weight.quantizer.base_scale,
        qat_model,
        qat_model.blocks[0].attn.qkv.weight.quantizer.base_scale + 5.0,
    )
    mixed_qat = mixout_tree(qat_model, shifted_qat, key=jr.PRNGKey(8), p=0.9)
    assert jnp.array_equal(
        mixed_qat.blocks[0].attn.qkv.weight.quantizer.base_scale,
        qat_model.blocks[0].attn.qkv.weight.quantizer.base_scale,
    )


def test_evaluate_tagger_custom_head_and_flat_graph_buffers():
    flat = FlatGraphModel(dim=16, depth=2, num_classes=4, key=jr.PRNGKey(0))
    plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(
                pattern=r"modules.blocks\.1\.attn\.qkv.weight",
                spec=_lsq_plus_spec(),
            ),
            lignax.Rule(
                pattern=r"modules.head\.fc.weight",
                spec=_lsq_plus_spec(),
            ),
        )
    )
    qat_flat = lignax.prepare(flat, plan)
    infos = {
        info.path: info for info in iter_param_infos(qat_flat, tagger=flat_graph_tagger)
    }

    # Exact-path FLAT_GRAPH_BUFFERS entry propagates "buffer" to quantized children
    assert ("modules", "blocks.1.attn.qkv", "weight") in FLAT_GRAPH_BUFFERS
    assert "buffer" in infos[("modules", "blocks.1.attn.qkv", "weight", "weight")].tags
    assert (
        "buffer"
        in infos[
            ("modules", "blocks.1.attn.qkv", "weight", "quantizer", "raw_scale")
        ].tags
    )
    assert (
        "buffer"
        in infos[
            ("modules", "blocks.1.attn.qkv", "weight", "quantizer", "raw_zero_point")
        ].tags
    )

    # Exact-path custom head tagger matches logical slot on all quantized children
    def custom_head_tagger(path, leaf):
        tags = set(canonical_tags_for_path(path, leaf))
        if path == ("modules", "head.fc", "weight"):
            assert leaf.shape == flat.modules["head.fc"].weight.shape
            tags.add("head")
        return frozenset(tags)

    head_infos = {
        info.path: info
        for info in iter_param_infos(qat_flat, tagger=custom_head_tagger)
    }
    assert "head" in head_infos[("modules", "head.fc", "weight", "weight")].tags
    assert (
        "head"
        in head_infos[("modules", "head.fc", "weight", "quantizer", "raw_scale")].tags
    )
    assert (
        "head"
        in head_infos[
            ("modules", "head.fc", "weight", "quantizer", "raw_zero_point")
        ].tags
    )

    # Buffers remain excluded by trainable_mask
    t_mask = parameters.trainable_mask(qat_flat, tagger=flat_graph_tagger)
    assert t_mask.modules["blocks.1.attn.qkv"].weight.weight is False
    assert t_mask.modules["blocks.1.attn.qkv"].weight.quantizer.raw_scale is False

    fixed = mxq.prepare_fixed_codes(lignax.convert(qat_flat), train_zero_points=True)
    tuning = mxft.prepare_finetune(
        fixed, trainable=mxft.quant_scales_trainable_spec(), tagger=flat_graph_tagger
    )
    blocked = tuning.trainable_mask.modules["blocks.1.attn.qkv"].weight
    assert blocked.scale is False and blocked.zero_point is False
    head = tuning.trainable_mask.modules["head.fc"].weight
    assert head.scale is True and head.zero_point is True and head.base.scale is False
    fixed_tags = {
        info.path[3:]: info.tags
        for info in iter_param_infos(fixed, tagger=custom_head_tagger)
        if info.path[:3] == ("modules", "head.fc", "weight")
    }
    assert {"head", "quant.frozen", "buffer"} <= fixed_tags["base", "scale"]
    assert {"head", "quant.scale"} <= fixed_tags[("scale",)]
    assert {"head", "quant.zero_point"} <= fixed_tags[("zero_point",)]


def test_selectors_layerscale_glob_does_not_collide_with_qarray_scale():
    model = _TinyQuantBackbone(dim=16, depth=2, key=jr.PRNGKey(0))
    nf4_spec = lignax.presets.make_nf4(block_size=16)
    q_model = _quantize_block_qkv_and_fc1(model, nf4_spec, convert=True)

    # include=("*.scale",) selects ONLY _ScaleLayer.scale, never QArray.scale
    selected_scales = mxft.resolve_target(
        q_model, mxft.TargetSpec(include=("*.scale",))
    )
    assert len(selected_scales) == 2
    assert all(
        info.path[-2] == "gain" and info.path[-1] == "scale" for info in selected_scales
    )

    # exclude=("*.scale",) drops LayerScale.scale but retains quantized linear weights
    kept = mxft.resolve_target(
        q_model, mxft.TargetSpec(tags_any=("attention.qkv",), exclude=("*.scale",))
    )
    assert len(kept) == 2
    assert all(info.path[-3:] == ("qkv", "weight", "scale") for info in kept)


def test_fixed_code_tuning_rejects_latents_and_unsupported_formats():
    model = eqx.nn.Linear(32, 8, key=jr.key(9))
    plan = mxq.weight_plan(model, lignax.presets.make_nf4(16), min_in_features=16)
    qat = lignax.prepare(model, plan)
    with pytest.raises(ValueError, match="lignax.convert"):
        mxq.prepare_fixed_codes(qat)
    with pytest.raises(ValueError, match="integer"):
        mxq.prepare_fixed_codes(lignax.convert(qat))


@pytest.mark.parametrize("train_zero_points", [False, True])
def test_fixed_code_tuning_preserves_codes_and_dequantization_gradients(
    train_zero_points,
):
    base = eqx.nn.Linear(8, 1, use_bias=False, key=jr.key(0))
    spec = lignax.QSpec(
        encoding=lignax.Encoding(
            lignax.IntFormat(bits=4, signed=True),
            (lignax.ScaleLevel(lignax.Block(-1, 8), "float32", False),),
        ),
        range=lignax.MinMax(),
    )
    weight = jnp.array([[-7.0, -4.0, -3.0, -1.0, 0.0, 2.0, 6.0, 8.0]])
    q = lignax.quantize(weight, spec)
    model = mxq.prepare_fixed_codes(
        eqx.tree_at(lambda m: m.weight, base, q), train_zero_points=train_zero_points
    )
    plan = mxft.prepare_finetune(model, trainable=mxft.quant_scales_trainable_spec())
    assert plan.report.trainable_params == 1 + train_zero_points
    assert sum(plan.report.frozen_by_label.values()) == 8
    assert (
        sum(
            x.size
            for x in jax.tree.leaves(model)
            if jnp.issubdtype(x.dtype, jnp.floating)
        )
        == 2 + train_zero_points
    )

    def loss(p, frozen, checkpoint):
        m = eqx.combine(p, frozen)
        return mxq.call_resolved(
            m, lambda layer: layer(jnp.ones(8))[0], checkpoint=checkpoint
        )

    run = eqx.filter_jit(eqx.filter_value_and_grad(loss))
    params = eqx.tree_at(lambda m: m.weight.scale, plan.trainable, q.scale * 1.17)
    for checkpoint in (False, True):
        y, grad = run(params, plan.frozen, checkpoint)
        assert jnp.allclose(y, weight.sum() * 1.17)
        assert jnp.allclose(grad.weight.scale, weight.sum())
        if train_zero_points:
            assert jnp.allclose(grad.weight.zero_point, -8 * 1.17)
        else:
            assert grad.weight.zero_point is None
    if train_zero_points:
        # For sum((codes - zp) * s), descent increases zp. Reverse the sign
        # of the loss to check recovery from the opposite side.
        for point, sign in ((-9.0, 1.0), (8.0, -1.0)):
            beyond = eqx.tree_at(
                lambda m: m.weight.zero_point, params, jnp.full_like(q.scale, point)
            )
            _, grad = run(beyond, plan.frozen, False)
            assert jnp.allclose(grad.weight.zero_point, -8 * 1.17 if sign > 0 else 0)
            reverse = jax.grad(lambda p: -loss(p, plan.frozen, False))(beyond)
            assert jnp.allclose(reverse.weight.zero_point, 8 * 1.17 if sign < 0 else 0)
            deployed = mxq.freeze_codes(plan.combine(beyond))
            assert jnp.array_equal(deployed.weight.values, q.values)
            expected = -8 if sign > 0 else 7
            assert jnp.all(deployed.weight.zero_point == expected)
    frozen = mxq.freeze_codes(plan.combine(params))
    assert jnp.array_equal(frozen.weight.values, q.values)
    assert jnp.allclose(frozen.weight.dequantize(), weight * 1.17)


def test_fixed_code_tuning_positivity_floor_and_recovery_gradient():
    base = eqx.nn.Linear(8, 1, use_bias=False, key=jr.key(0))
    spec = lignax.QSpec(
        encoding=lignax.Encoding(
            lignax.IntFormat(bits=4, signed=True),
            (lignax.ScaleLevel(lignax.Block(-1, 8), "float32", True),),
        ),
        range=lignax.AbsMax(),
    )
    weight = jnp.array([[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]])
    q = lignax.quantize(weight, spec)
    q_holder = eqx.tree_at(lambda m: m.weight, base, q)

    for bad_min_scale in (0.0, -1e-4, 1e-40, 1e40, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="min_scale"):
            mxq.prepare_fixed_codes(q_holder, min_scale=bad_min_scale)

    min_scale = 1e-3
    model = mxq.prepare_fixed_codes(q_holder, min_scale=min_scale)
    plan = mxft.prepare_finetune(model, trainable=mxft.quant_scales_trainable_spec())
    codes_sum = float(jnp.sum(q.values.astype(jnp.float32)))
    assert codes_sum > 0.0

    def _loss(p, f, sign, checkpoint):
        return sign * mxq.call_resolved(
            eqx.combine(p, f),
            lambda layer: layer(jnp.ones(8))[0],
            checkpoint=checkpoint,
        )

    run = eqx.filter_jit(eqx.filter_value_and_grad(_loss))
    # Negative scale clamps to min_scale in forward, passes negative recovery gradient
    # (pushing scale upward), and zeroes positive gradient (blocking deeper negative drift).
    neg_params = eqx.tree_at(
        lambda m: m.weight.scale, plan.trainable, jnp.full_like(q.scale, -0.5)
    )
    for checkpoint in (False, True):
        val_pos, grad_pos = run(neg_params, plan.frozen, 1.0, checkpoint)
        assert jnp.allclose(val_pos, codes_sum * min_scale)
        assert jnp.allclose(grad_pos.weight.scale, 0.0)

        val_rec, grad_rec = run(neg_params, plan.frozen, -1.0, checkpoint)
        assert jnp.allclose(val_rec, -codes_sum * min_scale)
        assert jnp.allclose(grad_rec.weight.scale, -codes_sum)

    # freeze_codes hard-clamps non-positive scales to min_scale.
    frozen = mxq.freeze_codes(plan.combine(neg_params))
    assert jnp.allclose(frozen.weight.scale, min_scale)
    assert jnp.all(frozen.weight.scale > 0.0)
    assert jnp.array_equal(frozen.weight.values, q.values)


def test_role_precedence_disjoint_llrd_groups_and_scale_only_selection():
    # Role precedence: quant.scale and quant.zero_point beat PEFT tags; structural roles beat quant.latent
    assert infer_role({"quant.scale", "adapter", "attention.qkv"}) == "quant.scale"
    assert infer_role({"quant.zero_point", "lora", "head"}) == "quant.zero_point"
    assert infer_role({"quant.latent", "attention.qkv"}) == "attention.qkv"
    assert infer_role({"quant.latent"}) == "quant.latent"

    model = _TinyQuantBackbone(dim=16, depth=2, key=jr.PRNGKey(0))
    plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(pattern="blocks.*.attn.qkv.weight", spec=_lsq_plus_spec()),
            lignax.Rule(pattern="blocks.*.fc1.weight", spec=_lsq_plus_spec()),
            lignax.Rule(pattern="head.weight", spec=_lsq_plus_spec()),
        )
    )
    qat_model = lignax.prepare(model, plan)

    # Uniform LR: five disjoint non-PEFT families preserve every tag across group merging
    ft_uniform = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=1.0),
    )
    mxft.validate_plan(ft_uniform)
    groups = ft_uniform.group_specs
    assert "quant_scale_no_decay" in groups
    assert "quant_zero_point_no_decay" in groups
    assert "quant.scale" in groups["quant_scale_no_decay"].tags
    assert "quant.zero_point" in groups["quant_zero_point_no_decay"].tags
    assert groups["quant_scale_no_decay"].weight_decay is False
    assert groups["quant_zero_point_no_decay"].weight_decay is False

    # Quantized latents are disjoint from unquantized float weights and no-decay biases/norms
    assert "quant_latent_block_00_decay" in groups
    assert "quant.latent" in groups["quant_latent_block_00_decay"].tags
    assert groups["quant_latent_block_00_decay"].weight_decay is True
    assert "block_00_decay" in groups
    assert "quant.latent" not in groups["block_00_decay"].tags
    assert "block_00_no_decay" in groups
    assert "quant.scale" not in groups["block_00_no_decay"].tags
    assert "quant.zero_point" not in groups["block_00_no_decay"].tags

    # Non-uniform LLRD + head multiplier splits quant_scale / quant_zero_point cleanly without ValueError
    ft_llrd = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.8, head_lr_multiplier=2.5),
    )
    mxft.validate_plan(ft_llrd)
    assert "quant_scale_block_00_no_decay" in ft_llrd.group_specs
    assert "quant_scale_head_no_decay" in ft_llrd.group_specs
    assert "quant_zero_point_head_no_decay" in ft_llrd.group_specs
    assert ft_llrd.group_specs[
        "quant_scale_head_no_decay"
    ].lr_multiplier == pytest.approx(2.5)
    assert "quant.scale" in ft_llrd.group_specs["quant_scale_head_no_decay"].tags

    # make_param_labels with trainable_paths=None excludes quant.frozen leaves
    fp8_model = _quantize_block_qkv_and_fc1(model, _fp8_spec(), convert=True)
    labels_tree = make_param_labels(fp8_model)
    assert labels_tree.blocks[0].attn.qkv.weight.values is None
    assert labels_tree.blocks[0].attn.qkv.weight.scale is None
    assert labels_tree.blocks[0].attn.proj.weight is not None

    # Scale-only E2E-QP selection excludes head by default, includes head when requested
    e2e_plan = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.quant_scales_trainable_spec(),
    )
    mxft.validate_plan(e2e_plan)
    e2e_trainable = [row for row in e2e_plan.report.parameters if row.trainable]
    assert e2e_trainable
    assert all(
        {"quant.scale", "quant.zero_point"} & set(row.tags) for row in e2e_trainable
    )
    assert not any("quant.latent" in row.tags for row in e2e_trainable)
    # Head latent weight stays frozen, while head quantizer scales are selected
    assert e2e_plan.trainable_mask.head.weight.weight is False
    assert e2e_plan.trainable_mask.head.bias is False

    e2e_with_head = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.quant_scales_trainable_spec(train_head=True),
    )
    assert e2e_with_head.trainable_mask.head.weight.weight is True
    assert e2e_with_head.trainable_mask.head.bias is True

    # Orthogonal train_quant_scales=True unions quant scales onto non-full/non-frozen modes
    norm_plus_scales = mxft.prepare_finetune(
        qat_model,
        trainable=mxft.TrainableSpec(
            mode="norm", train_head=False, train_quant_scales=True
        ),
    )
    assert norm_plus_scales.trainable_mask.norm.weight is True
    assert (
        norm_plus_scales.trainable_mask.blocks[0].attn.qkv.weight.quantizer.raw_scale
        is True
    )
    assert norm_plus_scales.trainable_mask.blocks[0].attn.qkv.weight.weight is False


def test_trainable_report_conservation_and_quantization_fingerprints():
    model = _TinyQuantBackbone(dim=16, depth=2, key=jr.PRNGKey(0))
    nf4_model = _quantize_block_qkv_and_fc1(
        model, lignax.presets.make_nf4(block_size=16), convert=True
    )
    nf4_bf16 = lignax.with_compute_dtype(nf4_model, jnp.bfloat16)
    fp8_model = _quantize_block_qkv_and_fc1(model, _fp8_spec(), convert=True)
    lsq_model = _quantize_block_qkv_and_fc1(model, _lsq_plus_spec(), convert=False)

    # count_params equals float model count on QArray models
    float_count = count_params(model)
    assert count_params(nf4_model) == pytest.approx(float_count)
    assert count_params(fp8_model) == pytest.approx(float_count)

    for variant, spec in (
        (model, mxft.TrainableSpec(mode="head")),
        (nf4_model, mxft.TrainableSpec(mode="head")),
        (fp8_model, mxft.TrainableSpec(mode="head")),
        (lsq_model, mxft.quant_scales_trainable_spec()),
        (lsq_model, mxft.TrainableSpec(mode="full")),
    ):
        ft_plan = mxft.prepare_finetune(variant, trainable=spec)
        mxft.validate_plan(
            ft_plan, expected_fingerprint=ft_plan.report.plan_fingerprint
        )
        report = ft_plan.report
        assert (
            report.trainable_params + sum(report.frozen_by_label.values())
            == report.total_params
        )
        assert all(v > 0 for v in report.frozen_by_label.values())

    # NF4 and FP8 models have identical logical total_params to float model
    float_report = mxft.prepare_finetune(
        model, trainable=mxft.TrainableSpec(mode="head")
    ).report
    nf4_report = mxft.prepare_finetune(
        nf4_model, trainable=mxft.TrainableSpec(mode="head")
    ).report
    nf4_bf16_report = mxft.prepare_finetune(
        nf4_bf16, trainable=mxft.TrainableSpec(mode="head")
    ).report
    fp8_report = mxft.prepare_finetune(
        fp8_model, trainable=mxft.TrainableSpec(mode="head")
    ).report

    assert nf4_report.total_params == float_report.total_params
    assert fp8_report.total_params == float_report.total_params
    assert nf4_report.model_signature != float_report.model_signature
    assert nf4_report.model_signature != fp8_report.model_signature
    assert nf4_report.model_signature != nf4_bf16_report.model_signature
    assert nf4_report.plan_fingerprint != nf4_bf16_report.plan_fingerprint

    # Frozen FakeQuantized weights report granular structural buckets in E2E-QP
    e2e_report = mxft.prepare_finetune(
        lsq_model, trainable=mxft.quant_scales_trainable_spec()
    ).report
    assert "attention.qkv" in e2e_report.frozen_by_label
    assert "head" in e2e_report.frozen_by_label


def test_activation_quantizer_tags_labels_regularizers_conservation_and_surgery():
    from meristax.finetune.heads import LinearHead
    from meristax.finetune.regularization import (
        adapter_norm_loss,
        ewc_loss,
        l2_sp_loss,
        mixout_tree,
        task_vector_norm_loss,
    )
    from meristax.finetune.surgery import replace_head
    from meristax.vision.models import VisionTransformer

    vit = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[4],
        depths=[1],
        num_classes=4,
        key=jr.PRNGKey(60),
    )
    img = jr.normal(jr.PRNGKey(61), (3, 32, 32))
    plan = mxq.activation_plan(
        vit, lignax.presets.a8_learned_per_tensor, include_head=True, asymmetry="auto"
    )
    cal_learned, _ = mxq.calibrate_activations(
        vit, plan, lambda m, x: m(x, inference=True), [(img,)], mode="learned"
    )
    cal_static = lignax.convert(cal_learned)

    # 1. Tags on float weights inside ActQuantized strip '.layer'; quantizer leaves strip projection tags.
    infos = {info.logical_id: info for info in mxft.iter_param_infos(cal_learned)}
    qkv_weight = next(
        i for k, i in infos.items() if k.endswith("attn.qkv.layer.weight")
    )
    assert "attention.qkv" in qkv_weight.tags and "weight" in qkv_weight.tags

    qkv_scale = next(
        i for k, i in infos.items() if k.endswith("attn.qkv.quantizer.raw_scale")
    )
    assert {
        "quant.scale",
        "quant.activation",
        "quant.activation.input",
    } <= qkv_scale.tags
    assert "weight" not in qkv_scale.tags
    assert "attention.qkv" not in qkv_scale.tags

    probs_zp = next(
        i for k, i in infos.items() if k.endswith("act_quant.probs.raw_zero_point")
    )
    assert {
        "quant.zero_point",
        "quant.activation",
        "quant.activation.probs",
    } <= probs_zp.tags

    # A convolution result quantizer carries its own site tag, not the input one.
    conv = eqx.nn.Conv2d(4, 6, 3, key=jr.PRNGKey(62))
    conv_learned, _ = mxq.calibrate_activations(
        conv,
        mxq.activation_plan(
            conv, lignax.presets.a8_learned_per_tensor, include_conv_outputs=True
        ),
        lambda m, x: m(x),
        [jr.normal(jr.PRNGKey(63), (4, 8, 8))],
        mode="learned",
    )
    conv_infos = {i.logical_id: i for i in mxft.iter_param_infos(conv_learned)}
    out_scale = conv_infos["output_quantizer.raw_scale"]
    assert {
        "quant.scale",
        "quant.activation",
        "quant.activation.output",
    } <= out_scale.tags
    assert not {"quant.activation.input", "weight"} & out_scale.tags
    assert "quant.activation.input" in conv_infos["quantizer.raw_scale"].tags

    # 2. Optimizer labels & TrainableReport conservation across modes (static + learned trainable/frozen).
    for mode_spec in (
        mxft.TrainableSpec(mode="full"),
        mxft.TrainableSpec(mode="head"),
        mxft.quant_scales_trainable_spec(),
    ):
        ft_learned = mxft.prepare_finetune(cal_learned, trainable=mode_spec)
        rep = ft_learned.report
        assert (
            rep.trainable_params + sum(rep.frozen_by_label.values()) == rep.total_params
        )

        if mode_spec != mxft.quant_scales_trainable_spec():
            ft_static = mxft.prepare_finetune(cal_static, trainable=mode_spec)
            rep_s = ft_static.report
            assert (
                rep_s.trainable_params + sum(rep_s.frozen_by_label.values())
                == rep_s.total_params
            )

    full_plan = mxft.prepare_finetune(
        cal_learned, trainable=mxft.TrainableSpec(mode="full")
    )
    assert "quant_act_scale_no_decay" in full_plan.group_specs
    assert "quant_act_zero_point_no_decay" in full_plan.group_specs
    assert "quant.activation" in full_plan.group_specs["quant_act_scale_no_decay"].tags
    assert full_plan.group_specs["quant_act_scale_no_decay"].weight_decay is False
    assert full_plan.group_specs["quant_act_zero_point_no_decay"].weight_decay is False

    # 3. All regularizers & mixout_tree exclude quant.scale / quant.zero_point leaves.
    mutated = jtu.tree_map_with_path(
        lambda kp, x: (
            x + 5.0
            if eqx.is_inexact_array(x)
            and any(str(p).endswith(("raw_scale", "raw_zero_point")) for p in kp)
            else x
        ),
        cal_learned,
    )
    assert float(l2_sp_loss(mutated, cal_learned)) == 0.0
    ones_fisher = jtu.tree_map(
        lambda x: jnp.ones_like(x) if eqx.is_inexact_array(x) else x, cal_learned
    )
    assert float(ewc_loss(mutated, cal_learned, ones_fisher)) == 0.0
    assert (
        float(adapter_norm_loss(mutated, tags=("quant.scale", "quant.zero_point")))
        == 0.0
    )
    delta_only_scales = jtu.tree_map_with_path(
        lambda kp, x: (
            jnp.full_like(x, 3.0)
            if eqx.is_inexact_array(x)
            and any(str(p).endswith(("raw_scale", "raw_zero_point")) for p in kp)
            else (jnp.zeros_like(x) if eqx.is_inexact_array(x) else x)
        ),
        cal_learned,
    )
    assert float(task_vector_norm_loss(delta_only_scales)) == 0.0

    mixed = mixout_tree(
        mutated, cal_learned, key=jr.PRNGKey(62), p=0.5, inference=False
    )
    for kp, orig_leaf, mix_leaf in zip(
        [k for k, _ in jtu.tree_leaves_with_path(mutated)],
        jtu.tree_leaves(mutated),
        jtu.tree_leaves(mixed),
        strict=True,
    ):
        if eqx.is_inexact_array(orig_leaf) and any(
            str(p).endswith(("raw_scale", "raw_zero_point", "base_scale")) for p in kp
        ):
            assert jnp.array_equal(orig_leaf, mix_leaf)

    # 4. replace_head collapses ActQuantized head paths and unwraps head dimensions cleanly.
    new_head = LinearHead(32, 7, key=jr.PRNGKey(63))
    replaced = replace_head(
        cal_static, new_head, selector=mxft.TargetSpec(tags_any=("head",))
    )
    assert isinstance(replaced.head, LinearHead)
    assert jnp.array_equal(replaced.head.linear.weight, new_head.linear.weight)
    assert replaced(img, inference=True).shape == (7,)
