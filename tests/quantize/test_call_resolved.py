"""Tests for ``meristax.quantize.call_resolved`` and rematerialization budgets."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.core._quantize import is_quantized_weight, is_resolution_wrapper
from meristax.core.implicit import (
    DEQBlock,
    get_injector,
    get_stabilizer,
    get_strategy,
)
from meristax.core.layers.generic import BlockChunk
from meristax.finetune.config import TargetSpec, TrainableSpec
from meristax.finetune.feature_extraction import (
    AttentionPoolingProbe,
    extract_features,
)
from meristax.finetune.peft.adapters import (
    OrthogonalAdapterConfig,
    apply_orthogonal_adapters,
)
from meristax.finetune.peft.dora import DoRAConfig, apply_dora
from meristax.finetune.peft.lora import LoRAConfig, apply_lora
from meristax.language.models import TextTransformerEncoder
from meristax.tabular.models import TabPFN
from meristax.timeseries.models import T0
from meristax.utils import cost_analysis
from meristax.vision.layers.attention import MaskedKeyAttention
from meristax.vision.models import VisionTransformer
from meristax.vision.models.sam3.detector import (
    _parameter_dtype as sam3_parameter_dtype,
)


class _LinearStack(eqx.Module):
    blocks: tuple[eqx.nn.Linear, ...]

    def __init__(self, depth: int, width: int, *, dtype: jnp.dtype, key: jax.Array):
        ks = jr.split(key, depth)
        layers = []
        for subk in ks:
            lin = eqx.nn.Linear(width, width, use_bias=False, key=subk)
            lin = eqx.tree_at(lambda m: m.weight, lin, lin.weight.astype(dtype))
            layers.append(lin)
        self.blocks = tuple(layers)

    def __call__(
        self, x: jax.Array, *, key: jax.Array | None = None, inference: bool = True
    ) -> jax.Array:
        for block in self.blocks:
            if getattr(block, "_needs_key", False):
                x = jax.vmap(lambda row, b=block: b(row, key=key, inference=inference))(
                    x
                )
            else:
                x = jax.vmap(block)(x)
            x = jax.nn.gelu(x)
        return x


def _quantize_converted(
    model: eqx.Module, spec: lignax.QSpec, *, min_in_features: int = 16
):
    return lignax.convert(
        lignax.prepare(
            model, mxq.weight_plan(model, spec, min_in_features=min_in_features)
        )
    )


def _tiny_vit(*, depths: list[int] | None = None, attn_layer=None, key: jax.Array):
    kwargs: dict[str, object] = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": 4,
        "depths": [1] if depths is None else depths,
        "num_classes": 4,
        "key": key,
    }
    if attn_layer is not None:
        kwargs["attn_layer"] = attn_layer
    return VisionTransformer(**kwargs)  # type: ignore[arg-type]


def _compile_step_analysis(
    model: eqx.Module,
    x: jax.Array,
    trainable_mask,
    *,
    checkpoint: bool,
) -> tuple[int, float]:
    trainable, frozen = eqx.partition(model, trainable_mask)
    frozen_arrs, static = eqx.partition(frozen, eqx.is_array)

    @jax.jit
    def step(tr, fr, inp):
        def loss_fn(tr_inner):
            combined = eqx.combine(tr_inner, fr, static)
            out = mxq.call_resolved(
                combined,
                lambda m: m(inp, key=jr.PRNGKey(99), inference=False),
                checkpoint=checkpoint,
            )
            return jnp.mean(out.astype(jnp.float32) ** 2)

        return jax.value_and_grad(loss_fn)(tr)

    compiled = step.lower(trainable, frozen_arrs, x).compile()
    memory = compiled.memory_analysis()
    cost = compiled.cost_analysis()
    assert memory is not None and cost is not None
    temp_bytes = int(memory.temp_size_in_bytes)
    if isinstance(cost, list):
        flops = float(sum(entry.get("flops", 0.0) for entry in cost))
    else:
        flops = float(cost.get("flops", 0.0))
    return temp_bytes, flops


def test_call_resolved_float_passthrough_and_packed_rejection():
    k = jr.PRNGKey(0)
    lin = eqx.nn.Linear(32, 32, key=k)
    x = jr.normal(jr.PRNGKey(1), (32,))

    seen = []

    def fn(m):
        seen.append(m)
        return m(x)

    out = mxq.call_resolved(lin, fn, checkpoint=True)
    assert seen[0] is lin
    assert jnp.array_equal(out, lin(x))

    plan = mxq.weight_plan(
        lin, lignax.presets.make_nf4(block_size=16), min_in_features=16
    )
    q_lin = lignax.convert(lignax.prepare(lin, plan))
    packed_lin = lignax.pack_tree(q_lin)
    with pytest.raises(ValueError, match="unpack_tree"):
        mxq.call_resolved(packed_lin, lambda m: m(x), checkpoint=True)
    with pytest.raises(ValueError, match="unpack_tree"):
        cost_analysis(packed_lin, x)


def test_call_resolved_stochastic_qat_blockchunk_and_bf16_qlora():
    k = jr.PRNGKey(11)
    nf4 = lignax.presets.make_nf4(block_size=16)
    stoch_qat = dataclasses.replace(nf4, rounding="stochastic")
    q_key = jr.PRNGKey(77)

    # VisionTransformer with MaskedKeyAttention + stochastic QAT
    vit = _tiny_vit(depths=[2], attn_layer=MaskedKeyAttention, key=k)
    img = jr.normal(jr.PRNGKey(1), (3, 32, 32))
    vit_plan = mxq.weight_plan(vit, stoch_qat, min_in_features=16)
    fq_vit = lignax.prepare(vit, vit_plan)
    out_false = mxq.call_resolved(
        fq_vit, lambda m: m(img, inference=True), key=q_key, checkpoint=False
    )
    out_true = mxq.call_resolved(
        fq_vit, lambda m: m(img, inference=True), key=q_key, checkpoint=True
    )
    assert jnp.allclose(out_false, out_true, atol=1e-5)

    # Orthogonal BlockChunk(..., checkpoint=True) activation checkpointing composes cleanly
    chunk = vit.blocks[0]
    assert isinstance(chunk, BlockChunk)
    q_chunk = _quantize_converted(chunk, nf4)
    tok_seq = jr.normal(jr.PRNGKey(10), (16, 32))
    c_out_f = mxq.call_resolved(
        q_chunk,
        lambda c: c(tok_seq, key=jr.PRNGKey(12), inference=True, checkpoint=True),
        checkpoint=False,
    )
    c_out_t = mxq.call_resolved(
        q_chunk,
        lambda c: c(tok_seq, key=jr.PRNGKey(12), inference=True, checkpoint=True),
        checkpoint=True,
    )
    assert jnp.allclose(c_out_f, c_out_t, atol=1e-5)

    # Bit-identical stochastic QAT draws under checkpoint=False vs True
    dyn_fq, stat_fq = eqx.partition(fq_vit, eqx.is_inexact_array)

    def _loss(d, *, ckpt: bool):
        m = eqx.combine(d, stat_fq)
        return jnp.mean(
            mxq.call_resolved(
                m, lambda mod: mod(img, inference=True), key=q_key, checkpoint=ckpt
            )
            ** 2
        )

    l_f, g_f = jax.value_and_grad(_loss)(dyn_fq, ckpt=False)
    l_t, g_t = jax.value_and_grad(_loss)(dyn_fq, ckpt=True)
    assert jnp.allclose(l_f, l_t, atol=1e-5)
    for gf, gt in zip(jtu.tree_leaves(g_f), jtu.tree_leaves(g_t), strict=True):
        assert jnp.allclose(gf, gt, atol=1e-5)

    # BF16 equivalence on QLoRA ViT
    q_vit = lignax.with_compute_dtype(lignax.convert(fq_vit, key=q_key), jnp.bfloat16)
    q_vit = jtu.tree_map(
        lambda x: (
            x.astype(jnp.bfloat16)
            if eqx.is_inexact_array(x) and not is_quantized_weight(x)
            else x
        ),
        q_vit,
        is_leaf=is_quantized_weight,
    )
    q_vit = apply_lora(q_vit, LoRAConfig(rank=4), key=jr.PRNGKey(2))
    img_bf16 = img.astype(jnp.bfloat16)
    plan_lora = mxft.prepare_finetune(
        q_vit, trainable=TrainableSpec(mode="peft", train_head=False)
    )
    dyn_l, stat_l = eqx.partition(q_vit, plan_lora.trainable_mask)

    def _bf16_loss(d, *, ckpt: bool):
        m = eqx.combine(d, stat_l)
        return jnp.mean(
            mxq.call_resolved(
                m, lambda mod: mod(img_bf16, inference=True), checkpoint=ckpt
            ).astype(jnp.float32)
            ** 2
        )

    lf, gf = jax.value_and_grad(_bf16_loss)(dyn_l, ckpt=False)
    lt, gt = jax.value_and_grad(_bf16_loss)(dyn_l, ckpt=True)
    assert jnp.allclose(lf, lt, atol=1e-2)
    for a, b in zip(jtu.tree_leaves(gf), jtu.tree_leaves(gt), strict=True):
        assert jnp.allclose(a, b, atol=1e-2)


def test_call_resolved_equivalence_across_non_vision_modalities():
    k = jr.PRNGKey(11)
    nf4 = lignax.presets.make_nf4(block_size=16)

    # Language
    text = TextTransformerEncoder(
        dim=32, mlp_ratio=2.0, depth=1, num_heads=4, vocab_size=64, key=k
    )
    q_text = _quantize_converted(text, nf4)
    tok = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    # TextTransformerEncoder uses padding_mask == 0.0 for valid tokens, 1.0 for pad.
    pad = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
    text_f = mxq.call_resolved(
        q_text, lambda m: m(tok, pad, inference=True), checkpoint=False
    )
    text_t = mxq.call_resolved(
        q_text, lambda m: m(tok, pad, inference=True), checkpoint=True
    )
    assert float(jnp.linalg.norm(text_f)) > 0.0
    assert jnp.allclose(text_f, text_t, atol=1e-5)

    # Audio
    ast_m = AudioSpectrogramTransformer(
        input_fdim=32,
        input_tdim=32,
        dim=32,
        patch_size=8,
        fstride=8,
        tstride=8,
        num_heads=4,
        depths=[1],
        num_classes=4,
        key=k,
    )
    q_ast = _quantize_converted(ast_m, nf4)
    spec_in = jr.normal(jr.PRNGKey(3), (32, 32))
    assert jnp.allclose(
        mxq.call_resolved(
            q_ast, lambda m: m(spec_in, inference=True), checkpoint=False
        ),
        mxq.call_resolved(q_ast, lambda m: m(spec_in, inference=True), checkpoint=True),
        atol=1e-5,
    )

    # Tabular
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
    q_tab = _quantize_converted(tab, lignax.presets.w8_per_channel)
    x_rows = jr.normal(jr.PRNGKey(4), (9, 4))
    y_train = jnp.array([0, 1, 2, 3, 0, 1], dtype=jnp.int32)
    assert jnp.allclose(
        mxq.call_resolved(
            q_tab, lambda m: m(x_rows, y_train, 6, inference=True), checkpoint=False
        ),
        mxq.call_resolved(
            q_tab, lambda m: m(x_rows, y_train, 6, inference=True), checkpoint=True
        ),
        atol=1e-5,
    )

    # Timeseries
    ts = T0(
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        mlp_hidden_dim=64,
        patch_size=8,
        group_every_n=1,
        dropout=0.0,
        key=k,
    )
    q_ts = _quantize_converted(ts, nf4)
    ts_in = jr.normal(jr.PRNGKey(6), (2, 16))
    # T0 uses mask == 0 for valid timesteps and 1 for padding.
    ts_mask = jnp.zeros((2, 16), dtype=jnp.int32)
    ts_grp = jnp.zeros((2, 16), dtype=jnp.int32)
    ts_vt = jnp.zeros((2, 16), dtype=jnp.int32)
    ts_f = mxq.call_resolved(
        q_ts,
        lambda m: m(ts_in, ts_mask, ts_grp, ts_vt, inference=True),
        checkpoint=False,
    )
    ts_t = mxq.call_resolved(
        q_ts,
        lambda m: m(ts_in, ts_mask, ts_grp, ts_vt, inference=True),
        checkpoint=True,
    )
    assert float(jnp.linalg.norm(ts_f)) > 0.0
    assert jnp.allclose(ts_f, ts_t, atol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_checkpointed_qdora_norm_uses_the_deployed_weight(monkeypatch, dtype):
    # Exercise the tiled path without a large projection.
    monkeypatch.setattr("meristax.finetune.peft.dora._DIRECT_NORM_BYTES", 8192)
    base = _LinearStack(1, 128, dtype=dtype, key=jr.PRNGKey(31))
    quantized = lignax.with_compute_dtype(
        _quantize_converted(base, lignax.presets.make_nf4(block_size=64)), dtype
    )
    model = apply_dora(
        quantized,
        DoRAConfig(rank=8, target=TargetSpec(include=("blocks.*.weight",))),
        key=jr.PRNGKey(2),
    )
    # Coordinate vectors pick exact columns. At B=0 the scale must be one,
    # and its magnitude derivative is the reciprocal of the row norm.
    x = jnp.eye(128, dtype=dtype)[:32]
    w = quantized.blocks[0].weight.dequantize().astype(jnp.float32)
    expected_grad = 2 * jnp.sum(w[:, :32] ** 2, axis=1) / jnp.linalg.norm(w, axis=1)

    @eqx.filter_jit
    @eqx.filter_value_and_grad(has_aux=True)
    def loss(magnitude, model, x, checkpoint):
        layer = eqx.tree_at(lambda m: m.blocks[0].magnitude, model, magnitude)
        y = mxq.call_resolved(
            layer, lambda m: jax.vmap(m.blocks[0])(x), checkpoint=checkpoint
        )
        return jnp.sum(y.astype(jnp.float32) ** 2), y

    for checkpoint in (False, True):
        (_, result), grad = loss(model.blocks[0].magnitude, model, x, checkpoint)
        assert jnp.array_equal(result, w.T[:32])
        assert jnp.allclose(
            grad.astype(jnp.float32), expected_grad, rtol=jnp.finfo(dtype).eps / 2
        )


@pytest.mark.parametrize("strength", [0.75, 0.95], ids=["factored", "cancellation"])
@jax.default_matmul_precision("default")
def test_qdora_norm_uses_unrounded_adapter_on_a_bfloat16_base(monkeypatch, strength):
    # Exercise the mixed-dtype cross term and the direct fallback with the
    # same sign and direction. Include partial tiles in the backward pass.
    monkeypatch.setattr("meristax.finetune.peft.dora._DIRECT_NORM_BYTES", 1024)
    monkeypatch.setattr("meristax.finetune.peft.dora._MIXED_CROSS_BYTES", 1536)
    unit = jnp.eye(1, 16, dtype=jnp.bfloat16)
    width, rank = 32, 16
    weights = jnp.broadcast_to(unit, (width, 16))
    base = eqx.nn.Linear(16, width, use_bias=False, key=jr.key(1))
    base = eqx.tree_at(lambda m: m.weight, base, weights)
    quantized = lignax.with_compute_dtype(
        _quantize_converted(base, lignax.presets.make_nf4(block_size=16)), jnp.bfloat16
    )
    module = apply_dora(
        quantized,
        DoRAConfig(rank=rank, alpha=rank, target=TargetSpec(include=("weight",))),
        key=jr.key(2),
    )
    a = weights[:rank].astype(jnp.float32) * (1 + 2**-9)
    b = jnp.full((width, rank), -strength / rank, dtype=jnp.float32)
    module = eqx.tree_at(lambda m: (m.lora_A, m.lora_B), module, (a, b))

    def norm(a, b):
        layer = eqx.tree_at(lambda m: (m.lora_A, m.lora_B), module, (a, b))
        return layer._direction_norm().mean()

    value, (da, db) = jax.jit(jax.value_and_grad(norm, argnums=(0, 1)))(a, b)
    # The direction has one positive component, so its norm is 1 + rank * b * a.
    assert jnp.allclose(value, 1 + rank * b[0, 0] * a[0, 0], rtol=5e-5)
    assert jnp.allclose(da, b[0, 0] * unit, rtol=5e-5)
    assert jnp.allclose(db, a[0, 0] / width, rtol=5e-5)
    for checkpoint in (False, True):
        output = eqx.filter_jit(mxq.call_resolved)(
            module, lambda m: jax.vmap(m)(weights), checkpoint=checkpoint
        )
        assert jnp.array_equal(output, jnp.ones_like(output))


def test_call_resolved_peft_wrappers_masked_attention_and_sam3_dtype():
    k = jr.PRNGKey(21)
    nf4 = lignax.presets.make_nf4(block_size=16)

    # 1. DoRALinear(dropout > 0, inference=False) under jax.vmap
    stack = _LinearStack(2, 32, dtype=jnp.float32, key=k)
    q_stack = _quantize_converted(stack, nf4)
    dora_stack = apply_dora(
        q_stack,
        DoRAConfig(
            rank=4, dropout=0.1, target=TargetSpec(include=("blocks.*.weight",))
        ),
        key=jr.PRNGKey(22),
    )
    x_batch = jr.normal(jr.PRNGKey(23), (4, 32))
    out_f = mxq.call_resolved(
        dora_stack,
        lambda m: m(x_batch, key=jr.PRNGKey(24), inference=False),
        checkpoint=False,
    )
    out_t = mxq.call_resolved(
        dora_stack,
        lambda m: m(x_batch, key=jr.PRNGKey(24), inference=False),
        checkpoint=True,
    )
    assert jnp.allclose(out_f, out_t, atol=1e-5)

    # 2. OrthogonalLinear under checkpoint=True
    orth_stack = apply_orthogonal_adapters(
        q_stack,
        OrthogonalAdapterConfig(target=TargetSpec(include=("blocks.*.weight",))),
    )
    out_of = mxq.call_resolved(orth_stack, lambda m: m(x_batch), checkpoint=False)
    out_ot = mxq.call_resolved(orth_stack, lambda m: m(x_batch), checkpoint=True)
    assert jnp.allclose(out_of, out_ot, atol=1e-5)

    # 3. Sam3 _parameter_dtype & static attribute forwarding inside _ResolvedLayer
    q_bf16 = lignax.with_compute_dtype(q_stack, jnp.bfloat16)

    def check_sam3_dtype(wrapped):
        assert is_resolution_wrapper(wrapped.blocks[0])
        assert sam3_parameter_dtype(wrapped) == jnp.bfloat16
        return wrapped.blocks[0].in_features

    assert mxq.call_resolved(q_bf16, check_sam3_dtype, checkpoint=True) == 32

    # 4. MaskedKeyAttention composed with LoRA and DoRA under checkpoint=True
    masked_vit = _tiny_vit(depths=[1], attn_layer=MaskedKeyAttention, key=k)
    q_masked = _quantize_converted(masked_vit, nf4)
    img = jr.normal(jr.PRNGKey(28), (3, 32, 32))
    for adapted_masked in (
        apply_lora(q_masked, LoRAConfig(rank=4), key=jr.PRNGKey(94)),
        apply_dora(q_masked, DoRAConfig(rank=4), key=jr.PRNGKey(95)),
    ):
        mf = mxq.call_resolved(
            adapted_masked, lambda m: m(img, inference=True), checkpoint=False
        )
        mt = mxq.call_resolved(
            adapted_masked, lambda m: m(img, inference=True), checkpoint=True
        )
        assert jnp.allclose(mf, mt, atol=1e-5)


def test_call_resolved_deq_exclusion_and_feature_probe_guards():
    k = jr.PRNGKey(21)
    nf4 = lignax.presets.make_nf4(block_size=16)

    # 1. DEQBlock exclusion: weights inside DEQBlock resolve eagerly outside _ResolvedLayer
    class _ResidualCell(eqx.Module):
        proj: eqx.nn.Linear

        def __init__(self, dim: int, *, key: jax.Array, **kwargs):
            del kwargs
            lin = eqx.nn.Linear(dim, dim, use_bias=False, key=key)
            self.proj = eqx.tree_at(lambda m: m.weight, lin, lin.weight * 0.05)

        def __call__(self, z: jax.Array, *args, **kwargs) -> jax.Array:
            del args, kwargs
            return 0.1 * jnp.tanh(self.proj(z))

    deq_block = DEQBlock(
        channels=32,
        depth=1,
        module=_ResidualCell,
        module_kwargs={"dim": 32},
        injector=get_injector("add")(),
        stabilizer=get_stabilizer("identity")(),
        strategy=get_strategy("entry")(),
        tol=1e-4,
        max_steps=6,
        key=jr.PRNGKey(25),
    )
    q_deq = _quantize_converted(deq_block, nf4)
    x_deq = jr.normal(jr.PRNGKey(26), (32,))

    def run_deq(wrapped_deq):
        inner_proj = wrapped_deq.cell.blocks[0].proj
        assert not is_resolution_wrapper(inner_proj)
        assert isinstance(inner_proj.weight, jax.Array)
        return wrapped_deq(x_deq, key=jr.PRNGKey(27), inference=True)

    deq_out_f, _ = mxq.call_resolved(
        q_deq, lambda m: m(x_deq, key=jr.PRNGKey(27), inference=True), checkpoint=False
    )
    deq_out_t, _ = mxq.call_resolved(q_deq, run_deq, checkpoint=True)
    assert jnp.allclose(deq_out_f, deq_out_t, atol=1e-5)

    # 2. Direct extract_features & AttentionPoolingProbe raise TypeError; wrapped call succeeds
    q_vit = _quantize_converted(_tiny_vit(depths=[1], key=k), nf4)
    img = jr.normal(jr.PRNGKey(28), (3, 32, 32))
    with pytest.raises(TypeError, match="call_resolved"):
        extract_features(q_vit, img, inference=True)

    probe = mxft.make_attention_pool_probe(
        q_vit,
        in_features=32,
        out_features=4,
        embed_dim=32,
        num_heads=4,
        key=jr.PRNGKey(29),
    )
    assert isinstance(probe, AttentionPoolingProbe)
    with pytest.raises(TypeError, match="call_resolved"):
        probe(img, inference=True)

    feats = mxq.call_resolved(
        q_vit, lambda m: extract_features(m, img, inference=True), checkpoint=True
    )
    assert jnp.all(jnp.isfinite(feats))
    probe_out = mxq.call_resolved(
        probe, lambda p: p(img, inference=True), checkpoint=True
    )
    assert jnp.all(jnp.isfinite(probe_out))


def test_call_resolved_cost_analysis_and_partition_axes_paths():
    k = jr.PRNGKey(21)
    nf4 = lignax.presets.make_nf4(block_size=16)
    vit = _tiny_vit(depths=[1], key=k)
    q_vit = _quantize_converted(vit, nf4)
    stoch_fq = lignax.prepare(
        vit,
        mxq.weight_plan(
            vit, dataclasses.replace(nf4, rounding="stochastic"), min_in_features=16
        ),
    )
    img = jr.normal(jr.PRNGKey(28), (3, 32, 32))

    # cost_analysis reports positive non-constant-folded FLOPs on QArray & stochastic FakeQuantized,
    # and preserves existing resolution wrappers on pure-wrapped and mixed models.
    ca_q = cost_analysis(q_vit, img)
    assert ca_q["gflops"] > 0
    ca_q_wrapped = mxq.call_resolved(
        q_vit, lambda m: cost_analysis(m, img), checkpoint=True
    )
    assert ca_q_wrapped["gflops"] > 0
    assert ca_q_wrapped["mparams"] == ca_q["mparams"]
    assert 0 < ca_q_wrapped["memory_mib"] <= 1.05 * ca_q["memory_mib"]
    # XLA counts memory traffic after backend-specific fusion. Keep the CPU
    # regression bound and check live temporary storage in the depth test.
    if jax.default_backend() == "cpu":
        assert ca_q_wrapped["memory_mib"] == pytest.approx(ca_q["memory_mib"], rel=0.05)
    ca_fq = cost_analysis(stoch_fq, img)
    assert ca_fq["gflops"] > 0

    class _InspectingWrapper(eqx.Module):
        _is_resolution_wrapper: ClassVar[bool] = True
        layer: eqx.nn.Linear
        saw_quantized: list[bool] = eqx.field(static=True)

        def __call__(self, x: jax.Array) -> jax.Array:
            self.saw_quantized.append(isinstance(self.layer.weight, lignax.QArray))
            return lignax.resolve(self.layer)(x)

    class _MixedPair(eqx.Module):
        a: eqx.Module
        b: eqx.nn.Linear

        def __call__(
            self, x: jax.Array, *, inference: bool = True, key: jax.Array | None = None
        ) -> jax.Array:
            del inference, key
            return self.a(x) + self.b(x)

    ca_q1 = _quantize_converted(
        eqx.nn.Linear(32, 32, use_bias=False, key=jr.PRNGKey(88)), nf4
    )
    ca_q2 = _quantize_converted(
        eqx.nn.Linear(32, 32, use_bias=False, key=jr.PRNGKey(89)), nf4
    )
    saw_quantized: list[bool] = []
    mixed_ca_net = _MixedPair(
        a=_InspectingWrapper(layer=ca_q1, saw_quantized=saw_quantized),
        b=ca_q2,
    )
    ca_mixed = cost_analysis(mixed_ca_net, jr.normal(jr.PRNGKey(90), (32,)))
    assert saw_quantized == [True]
    assert ca_mixed["gflops"] > 0

    # partition_axes callable receives identical canonical paths under checkpoint=False/True
    q_key = jr.PRNGKey(91)
    seen_false: list[str] = []
    seen_true: list[str] = []
    out_pa_f = mxq.call_resolved(
        stoch_fq,
        lambda m: m(img, inference=True),
        key=q_key,
        partition_axes=lambda path, _leaf: seen_false.append(path) or (),
        checkpoint=False,
    )
    out_pa_t = mxq.call_resolved(
        stoch_fq,
        lambda m: m(img, inference=True),
        key=q_key,
        partition_axes=lambda path, _leaf: seen_true.append(path) or (),
        checkpoint=True,
    )
    assert set(seen_false) == set(seen_true) and seen_true
    assert jnp.allclose(out_pa_f, out_pa_t, atol=1e-5)


def test_call_resolved_nested_preserves_outer_wrappers_and_rng_parity():
    k = jr.PRNGKey(21)
    nf4 = lignax.presets.make_nf4(block_size=16)
    stoch_nf4 = dataclasses.replace(nf4, rounding="stochastic")
    vit = _tiny_vit(depths=[1], key=k)
    stoch_fq = lignax.prepare(vit, mxq.weight_plan(vit, stoch_nf4, min_in_features=16))
    img = jr.normal(jr.PRNGKey(28), (3, 32, 32))
    q_key = jr.PRNGKey(91)
    single_out = mxq.call_resolved(
        stoch_fq, lambda m: m(img, inference=True), key=q_key, checkpoint=True
    )

    # 1. Pure nested checkpoint=True preserves outer wrapper and RNG parity
    def _nested_call(outer_wrapped):
        assert is_resolution_wrapper(outer_wrapped.blocks[0].blocks[0].attn.qkv)

        def _inner(inner_wrapped):
            inner_qkv = inner_wrapped.blocks[0].blocks[0].attn.qkv
            assert is_resolution_wrapper(inner_qkv)
            assert isinstance(inner_qkv.layer.weight, lignax.FakeQuantized)
            return inner_wrapped(img, inference=True)

        return mxq.call_resolved(outer_wrapped, _inner, key=q_key, checkpoint=True)

    nested_out = mxq.call_resolved(stoch_fq, _nested_call, key=q_key, checkpoint=True)
    assert jnp.array_equal(nested_out, single_out)

    # 2. Pure nested checkpoint=False inside checkpoint=True with key=None passes through
    def _nested_nockpt_call(outer_wrapped):
        def _inner_nockpt(inner_wrapped):
            assert inner_wrapped is outer_wrapped
            inner_qkv = inner_wrapped.blocks[0].blocks[0].attn.qkv
            assert is_resolution_wrapper(inner_qkv)
            assert isinstance(inner_qkv.layer.weight, lignax.FakeQuantized)
            return inner_wrapped(img, inference=True)

        return mxq.call_resolved(
            outer_wrapped, _inner_nockpt, key=None, checkpoint=False
        )

    nested_nockpt_out = mxq.call_resolved(
        stoch_fq, _nested_nockpt_call, key=q_key, checkpoint=True
    )
    assert jnp.array_equal(nested_nockpt_out, single_out)

    # 3. Mixed tree: one already-wrapped _ResolvedLayer alongside an unwrapped quantized linear
    extra_lin = eqx.nn.Linear(32, 32, key=jr.PRNGKey(92))
    q_extra = _quantize_converted(extra_lin, nf4)
    stoch_extra = lignax.prepare(
        extra_lin, mxq.weight_plan(extra_lin, stoch_nf4, min_in_features=16)
    )
    probe_vec = jr.normal(jr.PRNGKey(93), (32,))

    def _check_mixed(outer_wrapped):
        pair = (outer_wrapped.blocks[0].blocks[0].attn.qkv, q_extra)

        def _inner_pair(inner_pair):
            assert is_resolution_wrapper(inner_pair[0])
            assert isinstance(inner_pair[0].layer.weight, lignax.FakeQuantized)
            assert is_resolution_wrapper(inner_pair[1])
            assert isinstance(inner_pair[1].layer.weight, lignax.QArray)
            return inner_pair[1](probe_vec)

        return mxq.call_resolved(pair, _inner_pair, key=q_key, checkpoint=True)

    assert jnp.all(
        jnp.isfinite(
            mxq.call_resolved(stoch_fq, _check_mixed, key=q_key, checkpoint=True)
        )
    )

    def _mixed_outputs(inner_pair, outer_qkv):
        inner_qkv = inner_pair[0].blocks[0].blocks[0].attn.qkv
        assert inner_qkv is outer_qkv
        assert is_resolution_wrapper(inner_qkv)
        assert isinstance(inner_qkv.layer.weight, lignax.FakeQuantized)
        assert not is_resolution_wrapper(inner_pair[1])
        assert isinstance(inner_pair[1].weight, jax.Array)
        return inner_pair[0](img, inference=True), inner_pair[1](probe_vec)

    # 4. Mixed tree under inner checkpoint=False (deterministic unwrapped QArray, key=None)
    expected_q_extra = mxq.call_resolved(
        q_extra, lambda m: m(probe_vec), checkpoint=False
    )

    def _check_mixed_nockpt_det(outer_wrapped):
        outer_qkv = outer_wrapped.blocks[0].blocks[0].attn.qkv
        pair = (outer_wrapped, q_extra)

        return mxq.call_resolved(
            pair, lambda p: _mixed_outputs(p, outer_qkv), key=None, checkpoint=False
        )

    mixed_vit_out, mixed_extra_out = mxq.call_resolved(
        stoch_fq, _check_mixed_nockpt_det, key=q_key, checkpoint=True
    )
    assert jnp.array_equal(mixed_vit_out, single_out)
    assert jnp.allclose(mixed_extra_out, expected_q_extra, atol=1e-5)

    # 5. Mixed tree under inner checkpoint=False where both sides are stochastic FakeQuantized
    inner_key = jr.PRNGKey(96)
    expected_stoch_extra = mxq.call_resolved(
        (None, stoch_extra),
        lambda p: p[1](probe_vec),
        key=inner_key,
        checkpoint=False,
    )

    def _check_mixed_nockpt_stoch(outer_wrapped):
        outer_qkv = outer_wrapped.blocks[0].blocks[0].attn.qkv
        pair = (outer_wrapped, stoch_extra)
        seen_paths: list[str] = []

        out_vit, out_extra = mxq.call_resolved(
            pair,
            lambda p: _mixed_outputs(p, outer_qkv),
            key=inner_key,
            partition_axes=lambda path, _leaf: seen_paths.append(path) or (),
            checkpoint=False,
        )
        assert seen_paths == ["1.weight"]
        return out_vit, out_extra

    mixed_svit, mixed_sextra = mxq.call_resolved(
        stoch_fq, _check_mixed_nockpt_stoch, key=q_key, checkpoint=True
    )
    assert jnp.array_equal(mixed_svit, single_out)
    assert jnp.array_equal(mixed_sextra, expected_stoch_extra)

    # 6. Custom _reads_base_weight=True wrapper holding unwrapped QArray + nested _ResolvedLayer
    class _CustomReadsBaseWithNested(eqx.Module):
        _reads_base_weight: ClassVar[bool] = True
        base: eqx.nn.Linear
        other: eqx.Module

        def __call__(self, x: jax.Array) -> jax.Array:
            y = self.base.weight @ x
            if self.base.bias is not None:
                y = y + self.base.bias
            return y + self.other(x)

    expected_stoch_extra_solo = mxq.call_resolved(
        stoch_extra, lambda m: m(probe_vec), key=q_key, checkpoint=True
    )

    def _check_reads_base_nested(outer_wrapped_extra):
        wrapper = _CustomReadsBaseWithNested(base=q_extra, other=outer_wrapped_extra)
        return mxq.call_resolved(
            wrapper, lambda m: m(probe_vec), key=None, checkpoint=True
        )

    reads_base_out = mxq.call_resolved(
        stoch_extra, _check_reads_base_nested, key=q_key, checkpoint=True
    )
    assert jnp.allclose(
        reads_base_out, expected_q_extra + expected_stoch_extra_solo, atol=1e-5
    )

    # 7. Mixed tree with existing stochastic _ResolvedLayer nested inside a DEQBlock
    class _MixedDEQCell(eqx.Module):
        proj_wrapped: eqx.Module
        proj_unwrapped: eqx.nn.Linear

        def __call__(self, z: jax.Array, *args, **kwargs) -> jax.Array:
            del args, kwargs
            return 0.05 * jnp.tanh(self.proj_wrapped(z) + self.proj_unwrapped(z))

    deq_lin_unwrapped = eqx.nn.Linear(32, 32, use_bias=False, key=jr.PRNGKey(97))
    deq_lin_unwrapped = eqx.tree_at(
        lambda m: m.weight, deq_lin_unwrapped, deq_lin_unwrapped.weight * 0.05
    )
    deq_q_unwrapped = _quantize_converted(deq_lin_unwrapped, nf4)
    for inner_ckpt in (True, False):

        def _check_mixed_deq(outer_wrapped_extra, *, _ckpt=inner_ckpt):
            mixed_deq = DEQBlock(
                channels=32,
                depth=1,
                module=lambda **kw: _MixedDEQCell(
                    proj_wrapped=outer_wrapped_extra, proj_unwrapped=deq_q_unwrapped
                ),
                module_kwargs={},
                injector=get_injector("add")(),
                stabilizer=get_stabilizer("identity")(),
                strategy=get_strategy("entry")(),
                tol=1e-4,
                max_steps=4,
                key=jr.PRNGKey(98),
            )

            def _run_mixed_deq(resolved_deq):
                cell = resolved_deq.cell.blocks[0]
                assert cell.proj_wrapped is outer_wrapped_extra
                assert is_resolution_wrapper(cell.proj_wrapped)
                assert not is_resolution_wrapper(cell.proj_unwrapped)
                assert isinstance(cell.proj_unwrapped.weight, jax.Array)
                return resolved_deq(probe_vec, key=jr.PRNGKey(99), inference=True)

            return mxq.call_resolved(
                mixed_deq, _run_mixed_deq, key=None, checkpoint=_ckpt
            )

        mixed_deq_out, _ = mxq.call_resolved(
            stoch_extra, _check_mixed_deq, key=q_key, checkpoint=True
        )
        assert jnp.all(jnp.isfinite(mixed_deq_out))


@pytest.mark.parametrize("method", ["qlora", "qdora", "orthogonal"])
def test_call_resolved_xla_temp_memory_depth_invariance_and_flops(method: str):
    k = jr.PRNGKey(31)
    nf4 = lignax.presets.make_nf4(block_size=64)
    width = 1024
    x_mem = jr.normal(jr.PRNGKey(32), (2, width), dtype=jnp.bfloat16)
    x_flops = jr.normal(jr.PRNGKey(33), (64, width), dtype=jnp.bfloat16)
    target = TargetSpec(include=("blocks.*.weight",))

    def build_model(depth: int):
        base = _LinearStack(depth, width, dtype=jnp.bfloat16, key=k)
        q_base = lignax.with_compute_dtype(
            _quantize_converted(base, nf4, min_in_features=64), jnp.bfloat16
        )
        if method == "qlora":
            return apply_lora(
                q_base, LoRAConfig(rank=8, target=target), key=jr.PRNGKey(1)
            )
        if method == "qdora":
            return apply_dora(
                q_base, DoRAConfig(rank=8, target=target), key=jr.PRNGKey(2)
            )
        return apply_orthogonal_adapters(
            q_base,
            OrthogonalAdapterConfig(
                block_size=32, parameterization="butterfly_cayley", target=target
            ),
        )

    m8 = build_model(8)
    m16 = build_model(16)
    mask8 = mxft.prepare_finetune(
        m8, trainable=TrainableSpec(mode="peft", train_head=False)
    ).trainable_mask
    mask16 = mxft.prepare_finetune(
        m16, trainable=TrainableSpec(mode="peft", train_head=False)
    ).trainable_mask

    mem8_ckpt, _ = _compile_step_analysis(m8, x_mem, mask8, checkpoint=True)
    mem16_ckpt, _ = _compile_step_analysis(m16, x_mem, mask16, checkpoint=True)
    mem16_nockpt, _ = _compile_step_analysis(m16, x_mem, mask16, checkpoint=False)

    assert mem16_ckpt < 1.15 * mem8_ckpt, (
        f"{method}: temp_size_in_bytes not depth-invariant (8={mem8_ckpt}, 16={mem16_ckpt})"
    )
    assert mem16_ckpt < 0.35 * mem16_nockpt, (
        f"{method}: checkpoint=True temp memory ({mem16_ckpt}) not < 0.35x checkpoint=False ({mem16_nockpt})"
    )
    if method in ("qlora", "qdora"):
        _, flops16_ckpt = _compile_step_analysis(m16, x_flops, mask16, checkpoint=True)
        _, flops16_nockpt = _compile_step_analysis(
            m16, x_flops, mask16, checkpoint=False
        )
        assert flops16_ckpt <= 1.05 * flops16_nockpt, (
            f"{method}: checkpoint=True FLOPs ({flops16_ckpt}) > 1.05x checkpoint=False ({flops16_nockpt})"
        )

    if method == "qlora":
        # Nested call_resolved(..., checkpoint=False) inside checkpoint=True
        # must retain the outer per-layer rematerialization memory budget.
        trainable16, frozen16 = eqx.partition(m16, mask16)
        frozen16_arrs, static16 = eqx.partition(frozen16, eqx.is_array)

        @jax.jit
        def nested_step(tr, fr, inp):
            def loss_fn(tr_inner):
                combined = eqx.combine(tr_inner, fr, static16)
                out = mxq.call_resolved(
                    combined,
                    lambda outer_m: mxq.call_resolved(
                        outer_m,
                        lambda inner_m: inner_m(
                            inp, key=jr.PRNGKey(99), inference=False
                        ),
                        checkpoint=False,
                    ),
                    checkpoint=True,
                )
                return jnp.mean(out.astype(jnp.float32) ** 2)

            return jax.value_and_grad(loss_fn)(tr)

        nested_mem = int(
            nested_step.lower(trainable16, frozen16_arrs, x_mem)
            .compile()
            .memory_analysis()
            .temp_size_in_bytes
        )
        assert nested_mem == mem16_ckpt
        assert nested_mem < 0.35 * mem16_nockpt


def test_call_resolved_activation_only_passthrough_and_qlora_act_quant_conservation():
    # 1. Activation-only model (float weights + ActQuantized) passes straight through call_resolved
    lin = eqx.nn.Linear(32, 32, key=jr.PRNGKey(90))
    act_lin = mxq.prepare_activations(
        lin, mxq.activation_plan(lin, lignax.presets.a8_dynamic_per_token)
    )
    seen = []

    def probe(m):
        seen.append(m)
        return m(jnp.ones((32,), dtype=jnp.float32))

    mxq.call_resolved(act_lin, probe, checkpoint=True)
    assert seen[0] is act_lin

    # 2. QLoRA + ActQuantized: ActQuantized -> LoRALinear -> _ResolvedLayer -> Linear
    # and QDoRA + ActQuantized: ActQuantized -> _ResolvedLayer -> DoRALinear -> Linear
    # preserve exact wrapper lattices and memory depth-invariance without LoRA recomputation.
    from meristax.core._quantize import is_act_quant_wrapper, is_resolution_wrapper
    from meristax.core.layers._apply import _apply_linear
    from meristax.finetune.peft.dora import DoRAConfig, DoRALinear, apply_dora
    from meristax.finetune.peft.lora import LoRALinear

    class _BatchedStack(eqx.Module):
        blocks: tuple[eqx.nn.Linear, ...]

        def __init__(self, depth: int, width: int, *, key: jax.Array):
            ks = jr.split(key, depth)
            layers = []
            for subk in ks:
                layer = eqx.nn.Linear(width, width, use_bias=False, key=subk)
                layer = eqx.tree_at(
                    lambda m: m.weight, layer, layer.weight.astype(jnp.bfloat16)
                )
                layers.append(layer)
            self.blocks = tuple(layers)

        def __call__(
            self, x: jax.Array, *, key: jax.Array | None = None, inference: bool = True
        ) -> jax.Array:
            for idx, block in enumerate(self.blocks):
                x = _apply_linear(block, x, key=key, inference=inference, site=idx)
                x = jax.nn.gelu(x)
            return x

    nf4 = lignax.presets.make_nf4(block_size=64)
    width = 512
    x_mem = jr.normal(jr.PRNGKey(91), (2, width), dtype=jnp.bfloat16)
    x_flops = jr.normal(jr.PRNGKey(92), (32, width), dtype=jnp.bfloat16)

    def build_qlora_act(depth: int):
        base = _BatchedStack(depth, width, key=jr.PRNGKey(93))
        q_base = lignax.with_compute_dtype(
            _quantize_converted(base, nf4, min_in_features=64), jnp.bfloat16
        )
        qlora = apply_lora(
            q_base,
            LoRAConfig(rank=8, target=TargetSpec(include=("blocks.*.weight",))),
            key=jr.PRNGKey(94),
        )
        a_plan = mxq.activation_plan(qlora, lignax.presets.a8_dynamic_per_token)
        return mxq.prepare_activations(qlora, a_plan)

    m4 = build_qlora_act(4)
    m8 = build_qlora_act(8)

    # Assert exact QLoRA & QDoRA wrapper lattices inside call_resolved(..., checkpoint=True)
    qlora_seen: list[object] = []
    mxq.call_resolved(
        m4, lambda m: qlora_seen.append(m.blocks[0]) or m(x_mem), checkpoint=True
    )
    b0_lora = qlora_seen[0]
    assert is_act_quant_wrapper(b0_lora)
    assert isinstance(b0_lora.layer, LoRALinear)
    assert is_resolution_wrapper(b0_lora.layer.base)
    assert isinstance(b0_lora.layer.base.layer, eqx.nn.Linear)

    base_dora = _BatchedStack(1, 64, key=jr.PRNGKey(95))
    q_dora_base = _quantize_converted(
        base_dora, lignax.presets.make_nf4(block_size=16), min_in_features=16
    )
    qdora_act = mxq.prepare_activations(
        apply_dora(
            q_dora_base,
            DoRAConfig(rank=4, target=TargetSpec(include=("blocks.*.weight",))),
            key=jr.PRNGKey(96),
        ),
        mxq.activation_plan(q_dora_base, lignax.presets.a8_dynamic_per_token),
    )
    qdora_seen: list[object] = []
    mxq.call_resolved(
        qdora_act,
        lambda m: (
            qdora_seen.append(m.blocks[0]) or m(jnp.ones((2, 64), dtype=jnp.float32))
        ),
        checkpoint=True,
    )
    b0_dora = qdora_seen[0]
    assert is_act_quant_wrapper(b0_dora)
    assert is_resolution_wrapper(b0_dora.layer)
    assert isinstance(b0_dora.layer.layer, DoRALinear)
    assert isinstance(b0_dora.layer.layer.base, eqx.nn.Linear)
    mask4 = mxft.prepare_finetune(
        m4, trainable=TrainableSpec(mode="peft", train_head=False)
    ).trainable_mask
    mask8 = mxft.prepare_finetune(
        m8, trainable=TrainableSpec(mode="peft", train_head=False)
    ).trainable_mask

    mem4_ckpt, _ = _compile_step_analysis(m4, x_mem, mask4, checkpoint=True)
    mem8_ckpt, _ = _compile_step_analysis(m8, x_mem, mask8, checkpoint=True)
    mem8_nockpt, _ = _compile_step_analysis(m8, x_mem, mask8, checkpoint=False)

    assert mem8_ckpt < 1.25 * mem4_ckpt
    assert mem8_ckpt < 0.65 * mem8_nockpt

    _, flops8_ckpt = _compile_step_analysis(m8, x_flops, mask8, checkpoint=True)
    _, flops8_nockpt = _compile_step_analysis(m8, x_flops, mask8, checkpoint=False)
    assert flops8_ckpt <= 1.05 * flops8_nockpt


def test_call_resolved_compute_key_forwarding_and_hybrid_isolation():
    import lignax.compute as lc

    from meristax.core.layers import ComputeLinear

    class _HybridPair(eqx.Module):
        comp: ComputeLinear
        plain_q: eqx.nn.Linear

        def __call__(self, x: jax.Array) -> jax.Array:
            return self.comp(x) + jax.vmap(self.plain_q)(x)

    lin_a = eqx.nn.Linear(32, 32, use_bias=False, key=jr.PRNGKey(101))
    lin_b = eqx.nn.Linear(32, 32, use_bias=False, key=jr.PRNGKey(102))
    x = jr.normal(jr.PRNGKey(103), (4, 32), dtype=jnp.float32)

    # 1. Float-weight compute model binds step keys inside call_resolved even without QArrays
    comp_float = ComputeLinear.from_linear(lin_a, lc.presets.nvfp4, backend="emulated")
    key = jr.PRNGKey(104)
    seen_keys: list[jax.Array | None] = []

    def _run_float(m: ComputeLinear) -> jax.Array:
        seen_keys.append(m.quant_key)
        return m(x)

    out_cr = mxq.call_resolved(comp_float, _run_float, key=key, checkpoint=False)
    assert seen_keys[0] is not None
    out_direct = mxq.bind_compute_keys(comp_float, key)(x)
    assert jnp.allclose(out_cr, out_direct, atol=1e-6)

    # 2. partition_axes rejected on stochastic compute layers lacking ShardAxes
    with pytest.raises(ValueError, match="ShardAxes"):
        mxq.call_resolved(
            comp_float,
            lambda m: m(x),
            key=key,
            partition_axes=("tp",),
        )

    # 3. Hybrid model with ComputeLinear(weight=QArray) + plain eqx.nn.Linear(weight=QArray)
    q_comp_w = lignax.quantize(lin_a.weight, lignax.presets.nvfp4_2d)
    q_plain_w = lignax.quantize(lin_b.weight, lignax.presets.w8_per_channel)
    hybrid = _HybridPair(
        comp=ComputeLinear(q_comp_w, None, policy=lc.presets.nvfp4, backend="emulated"),
        plain_q=eqx.tree_at(lambda m: m.weight, lin_b, q_plain_w),
    )

    for ckpt in (False, True):
        observed: list[tuple[bool, bool]] = []

        def _inspect_hybrid(
            m: _HybridPair, _observed: list[tuple[bool, bool]] = observed
        ) -> jax.Array:
            _observed.append(
                (
                    isinstance(m.comp, ComputeLinear)
                    and isinstance(m.comp.weight, lignax.QArray),
                    m.comp.quant_key is not None,
                )
            )
            return m(x)

        out = mxq.call_resolved(hybrid, _inspect_hybrid, key=key, checkpoint=ckpt)
        assert observed == [(True, True)]
        assert jnp.all(jnp.isfinite(out))
