"""Quantization-aware PEFT, QDoRA, merge/soup guards, and bundle lineage tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import pytest

import meristax.finetune as mxft
from meristax.core._quantize import (
    extract_quantization_fingerprint,
    is_peft_wrapper,
)
from meristax.finetune import merging as mx_merging
from meristax.finetune.config import FineTuneBundleError, TargetSpec, TrainableSpec
from meristax.finetune.peft._compat import hash_inexact_pytree, is_linear_like
from meristax.finetune.peft.adapters import (
    AdapterConfig,
    AdapterFusion,
    AdaptFormerAdapter,
    AdaptFormerConfig,
    BottleneckAdapter,
    OrthogonalAdapterConfig,
    OrthogonalLinear,
    apply_adapters,
    apply_adaptformer,
    apply_orthogonal_adapters,
    merge_orthogonal_adapters,
    strip_adapters,
)
from meristax.finetune.peft.dora import (
    DoRAConfig,
    DoRALinear,
    apply_dora,
    iter_dora_modules,
    merge_dora,
)
from meristax.finetune.peft.ia3 import IA3Config, apply_ia3, merge_ia3
from meristax.finetune.peft.lora import (
    AdaLoRAConfig,
    EVAInitializerConfig,
    FourierFTConfig,
    LoRAConfig,
    LoRAFAConfig,
    PiSSAConfig,
    RandLoRAConfig,
    apply_adalora,
    apply_eva_lora,
    apply_fourierft,
    apply_lora,
    apply_lora_fa,
    apply_randlora,
    extract_lora_delta,
    load_lora_delta,
    merge_fourierft,
    merge_lora,
    merge_lora_fa,
    merge_randlora,
    strip_lora,
)
from meristax.finetune.peft.merge import (
    _UNMERGEABLE_PEFT_WRAPPERS,
    MERGEABLE_PEFT_WRAPPERS,
    merge_peft,
)
from meristax.finetune.peft.prefix import (
    PrefixConfig,
    PrefixProjection,
    apply_prefixes,
)
from meristax.finetune.peft.prompts import SoftPromptConfig, apply_prompts
from meristax.finetune.peft.scale_shift import (
    ScaleShift,
    ScaleShiftConfig,
    apply_scale_shift,
    merge_scale_shift,
)
from meristax.finetune.peft.vera import VeRAConfig, apply_vera, merge_vera
from meristax.finetune.serialization import (
    _dtype_summary,
    load_delta,
    save_delta,
)
from meristax.vision._encoder_identity import encoder_array_digest


class _TinyAttn(eqx.Module):
    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(self, dim: int, num_heads: int, *, use_bias: bool, key: jax.Array):
        k1, k2 = jr.split(key, 2)
        self.qkv = eqx.nn.Linear(dim, 3 * dim, use_bias=use_bias, key=k1)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=use_bias, key=k2)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

    def __call__(self, x: jax.Array) -> jax.Array:
        seq, dim = x.shape
        qkv = jax.vmap(self.qkv)(x).reshape(seq, 3, self.num_heads, self.head_dim)
        q, k, v = jnp.moveaxis(qkv, 1, 0)
        q = jnp.swapaxes(q, 0, 1)
        k = jnp.swapaxes(k, 0, 1)
        v = jnp.swapaxes(v, 0, 1)
        attn = jax.nn.softmax(
            jnp.einsum("hqd,hkd->hqk", q, k) / jnp.sqrt(self.head_dim), axis=-1
        )
        out = jnp.einsum("hqk,hkd->hqd", attn, v)
        out = jnp.swapaxes(out, 0, 1).reshape(seq, dim)
        return jax.vmap(self.proj)(out)


class _TinyMlp(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(self, dim: int, *, use_bias: bool, key: jax.Array):
        k1, k2 = jr.split(key, 2)
        self.fc1 = eqx.nn.Linear(dim, dim, use_bias=use_bias, key=k1)
        self.fc2 = eqx.nn.Linear(dim, dim, use_bias=use_bias, key=k2)

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.vmap(self.fc2)(jax.nn.gelu(jax.vmap(self.fc1)(x)))


class _TinyBlock(eqx.Module):
    norm1: eqx.nn.LayerNorm
    attn: _TinyAttn
    norm2: eqx.nn.LayerNorm
    mlp: _TinyMlp

    def __init__(self, dim: int, num_heads: int, *, use_bias: bool, key: jax.Array):
        k1, k2 = jr.split(key, 2)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim, num_heads, use_bias=use_bias, key=k1)
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.mlp = _TinyMlp(dim, use_bias=use_bias, key=k2)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = x + self.attn(jax.vmap(self.norm1)(x))
        x = x + self.mlp(jax.vmap(self.norm2)(x))
        return x


class _TinyTokenModel(eqx.Module):
    token_embed: eqx.nn.Embedding
    blocks: tuple[_TinyBlock, ...]
    norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear
    dim: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        dim: int = 32,
        num_heads: int = 4,
        depth: int = 2,
        num_classes: int = 4,
        use_bias: bool = True,
        dtype: jnp.dtype = jnp.float32,
        key: jax.Array,
    ):
        keys = jr.split(key, depth + 2)
        emb = eqx.nn.Embedding(vocab_size, dim, key=keys[0])
        self.token_embed = eqx.tree_at(
            lambda e: e.weight, emb, emb.weight.astype(dtype)
        )
        blocks = []
        for i in range(depth):
            block = _TinyBlock(dim, num_heads, use_bias=use_bias, key=keys[i + 1])
            block = jax.tree_util.tree_map(
                lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, block
            )
            blocks.append(block)
        self.blocks = tuple(blocks)
        self.norm = eqx.nn.LayerNorm(dim)
        head = eqx.nn.Linear(dim, num_classes, use_bias=use_bias, key=keys[-1])
        self.head = jax.tree_util.tree_map(
            lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, head
        )
        self.dim = dim

    def features(self, tokens: jax.Array) -> jax.Array:
        x = jax.vmap(self.token_embed)(tokens)
        for block in self.blocks:
            x = block(x)
        return jax.vmap(self.norm)(x)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        x = self.features(tokens)
        return self.head(x[0])


class _TinyConvModel(eqx.Module):
    conv: eqx.nn.Conv2d
    head: eqx.nn.Linear

    def __init__(self, *, use_bias: bool = True, key: jax.Array):
        k1, k2 = jr.split(key, 2)
        self.conv = eqx.nn.Conv2d(
            8, 16, kernel_size=3, padding=1, use_bias=use_bias, key=k1
        )
        self.head = eqx.nn.Linear(16, 4, use_bias=use_bias, key=k2)

    def __call__(self, x: jax.Array) -> jax.Array:
        y = jax.nn.relu(self.conv(x))
        return self.head(jnp.mean(y, axis=(1, 2)))


def _quantize_linear_blocks(
    model: _TinyTokenModel,
    spec: lignax.QSpec,
    *,
    quantize_embed: bool = False,
    compute_dtype: jnp.dtype | None = None,
) -> _TinyTokenModel:
    rules = [lignax.Rule(pattern="blocks.**.weight", type_cls=eqx.nn.Linear, spec=spec)]
    if quantize_embed:
        rules.append(lignax.Rule(pattern="token_embed.weight", spec=spec))
    plan = lignax.QuantPlan(rules=tuple(rules))
    q_model = lignax.convert(lignax.prepare(model, plan))
    if compute_dtype is not None:
        q_model = lignax.with_compute_dtype(q_model, compute_dtype)
    return q_model


def _assert_finite_forward_and_grads(
    model: eqx.Module, x: jax.Array, trainable_mask
) -> None:
    dyn, stat = eqx.partition(model, trainable_mask)
    assert any(eqx.is_inexact_array(leaf) for leaf in jtu.tree_leaves(dyn))

    def loss_fn(d):
        combined = eqx.combine(d, stat)
        resolved = lignax.resolve(combined)
        out = resolved(x)
        return jnp.mean(out.astype(jnp.float32) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(dyn)
    assert jnp.isfinite(loss)
    grad_leaves = [
        leaf for leaf in jtu.tree_leaves(grads) if eqx.is_inexact_array(leaf)
    ]
    assert grad_leaves
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in grad_leaves)


def _assert_peft_step_finite(adapted: eqx.Module, x: jax.Array) -> None:
    plan = mxft.prepare_finetune(
        adapted, trainable=TrainableSpec(mode="peft", train_head=False)
    )
    _assert_finite_forward_and_grads(adapted, x, plan.trainable_mask)


def test_peft_wrapper_class_marker_parity():
    all_wrappers = (*MERGEABLE_PEFT_WRAPPERS, *_UNMERGEABLE_PEFT_WRAPPERS)
    assert len(all_wrappers) == 17
    for cls in all_wrappers:
        assert getattr(cls, "_is_peft_wrapper", False) is True, (
            f"{cls.__name__} missing marker"
        )

    non_wrappers = (
        BottleneckAdapter,
        AdaptFormerAdapter,
        AdapterFusion,
        ScaleShift,
        PrefixProjection,
        eqx.nn.Linear,
    )
    for cls in non_wrappers:
        assert getattr(cls, "_is_peft_wrapper", False) is False, (
            f"{cls.__name__} should not be marked"
        )

    # Ensure instances also match is_peft_wrapper
    k = jr.PRNGKey(0)
    lin = eqx.nn.Linear(8, 8, key=k)
    assert not is_peft_wrapper(lin)
    assert is_peft_wrapper(
        apply_lora(
            lin, LoRAConfig(rank=2, target=TargetSpec(include=("weight",))), key=k
        )
    )


@pytest.mark.parametrize(
    ("use_bias", "spec"),
    [
        (True, lignax.presets.make_nf4(block_size=16)),
        (False, lignax.presets.mxfp4),
    ],
    ids=["biased-nf4", "biasfree-mxfp4"],
)
def test_all_peft_methods_on_quantized_bases(use_bias: bool, spec: lignax.QSpec):
    k = jr.PRNGKey(7)
    base_float = _TinyTokenModel(dim=32, num_heads=4, depth=2, use_bias=use_bias, key=k)
    q_base = _quantize_linear_blocks(base_float, spec)
    tokens = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    linear_target = TargetSpec(tags_any=("attention.qkv", "attention.proj"))

    # 1-12. Linear & block PEFT methods on quantized backbone
    acts = {
        "blocks.0.attn.qkv": jr.normal(jr.PRNGKey(10), (12, 32)),
        "blocks.0.attn.proj": jr.normal(jr.PRNGKey(11), (12, 32)),
        "blocks.1.attn.qkv": jr.normal(jr.PRNGKey(12), (12, 32)),
        "blocks.1.attn.proj": jr.normal(jr.PRNGKey(13), (12, 32)),
    }
    adapted_models = (
        apply_lora(q_base, LoRAConfig(rank=4, target=linear_target), key=jr.PRNGKey(1)),
        apply_lora_fa(
            q_base, LoRAFAConfig(rank=4, target=linear_target), key=jr.PRNGKey(2)
        ),
        apply_randlora(
            q_base,
            RandLoRAConfig(rank=2, basis_count=3, target=linear_target),
            key=jr.PRNGKey(3),
        ),
        apply_fourierft(
            q_base,
            FourierFTConfig(num_coefficients=16, target=linear_target),
            key=jr.PRNGKey(4),
        ),
        apply_adalora(
            q_base, AdaLoRAConfig(rank=4, target=linear_target), key=jr.PRNGKey(5)
        ),
        apply_eva_lora(
            q_base,
            EVAInitializerConfig(rank_budget=16, per_layer_min_rank=2),
            activation_artifacts=acts,
            target=linear_target,
            key=jr.PRNGKey(6),
        ),
        apply_dora(q_base, DoRAConfig(rank=4, target=linear_target), key=jr.PRNGKey(7)),
        apply_ia3(q_base, IA3Config(target=linear_target)),
        apply_vera(q_base, VeRAConfig(rank=8, target=linear_target), key=jr.PRNGKey(9)),
        apply_orthogonal_adapters(
            q_base,
            OrthogonalAdapterConfig(
                block_size=8, parameterization="butterfly_cayley", target=linear_target
            ),
        ),
        apply_adapters(q_base, AdapterConfig(bottleneck=8), key=jr.PRNGKey(11)),
        apply_adaptformer(q_base, AdaptFormerConfig(bottleneck=8), key=jr.PRNGKey(12)),
        apply_prefixes(q_base, PrefixConfig(num_prefix_tokens=4), key=jr.PRNGKey(13)),
    )
    for adapted in adapted_models:
        _assert_peft_step_finite(adapted, tokens)

    # 13. Prompt tuning on quantized token_embed (default and from_embedding_if_available)
    q_embed_base = _quantize_linear_blocks(base_float, spec, quantize_embed=True)
    _assert_peft_step_finite(
        apply_prompts(q_embed_base, SoftPromptConfig(num_tokens=4), key=jr.PRNGKey(14)),
        tokens,
    )

    m_emb_init = apply_prompts(
        q_embed_base,
        SoftPromptConfig(num_tokens=4, init="from_embedding_if_available"),
        key=jr.PRNGKey(14),
    )
    assert jnp.all(jnp.isfinite(m_emb_init.prompts[0]))

    # 14. ScaleShift on quantized Conv2d
    conv_model = _TinyConvModel(use_bias=use_bias, key=jr.PRNGKey(15))
    conv_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Channel((-3, -2, -1)), scale_dtype="float32"
                ),
            ),
        ),
        range=lignax.AbsMax(),
    )
    q_conv = lignax.convert(
        lignax.prepare(
            conv_model,
            lignax.QuantPlan(
                rules=(lignax.Rule(pattern="conv.weight", spec=conv_spec),)
            ),
        )
    )
    m_conv = apply_scale_shift(
        q_conv,
        ScaleShiftConfig(axis="channel", target=TargetSpec(include=("conv.weight",))),
    )
    _assert_peft_step_finite(m_conv, jr.normal(jr.PRNGKey(16), (8, 6, 6)))


@pytest.mark.parametrize("policy", ["full", "detached"])
@pytest.mark.parametrize("residual", [0.0, 1e-4])
def test_factored_norm_preserves_cancelling_rows_and_gradients(policy, residual):
    # Exercise multiple direct tiles inside the factored implementation.
    base = eqx.nn.Linear(1024, 576, use_bias=False, key=jr.key(32))
    w = lignax.quantize(base.weight, lignax.presets.nf4).dequantize()
    base = eqx.tree_at(lambda m: m.weight, base, w)
    layer = DoRALinear(
        base,
        rank=1,
        alpha=1,
        scaling="alpha_over_r",
        dropout=0,
        eps=1e-6,
        train_base=False,
        mergeable=True,
        norm_impl="factored",
        norm_gradient=policy,
        # Put the small residual in A so a fused multiply-add and separately
        # rounded product agree on the reference direction.
        lora_A=-w[1:2] * (1 - residual),
        lora_B=jnp.zeros((w.shape[0], 1)).at[1, 0].set(1),
        key=jr.key(0),
    )

    def objective(a, b, *, dense):
        adapted = eqx.tree_at(lambda m: (m.lora_A, m.lora_B), layer, (a, b))
        if dense:
            direction = w + b @ a
            norm = jnp.sqrt(jnp.maximum(jnp.sum(direction**2, axis=1), layer.eps**2))
            if policy == "detached":
                norm = jax.lax.stop_gradient(norm)
            return jnp.sum(direction * (layer.magnitude / norm)[:, None] * w)
        return jnp.sum(adapted.weight() * w)

    run = jax.jit(
        jax.value_and_grad(objective, argnums=(0, 1)), static_argnames="dense"
    )
    actual = run(layer.lora_A, layer.lora_B, dense=False)
    reference = run(layer.lora_A, layer.lora_B, dense=True)
    for result, expected in zip(
        jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True
    ):
        assert jnp.allclose(result, expected, rtol=2e-4, atol=1e-3)

    def row_norm(a, b):
        adapted = eqx.tree_at(lambda m: (m.lora_A, m.lora_B), layer, (a, b))
        return adapted._direction_norm()[1]

    norm, (da, db) = jax.jit(jax.value_and_grad(row_norm, argnums=(0, 1)))(
        layer.lora_A, layer.lora_B
    )
    direction = w[1] + layer.lora_A[0]
    length = jnp.linalg.norm(direction)
    unit = (
        direction / length
        if residual and policy == "full"
        else jnp.zeros_like(direction)
    )
    assert jnp.allclose(norm, length, rtol=2e-4, atol=1e-7)
    assert jnp.allclose(da, layer.lora_B[1] * unit, rtol=2e-4, atol=1e-6)
    assert jnp.allclose(db[1], layer.lora_A @ unit, rtol=2e-4, atol=1e-6)

    output = eqx.filter_jit(lambda m, x: m(x))(layer, w[1])[1]
    expected = 0 if residual == 0 else jnp.sum(w[1] ** 2)
    assert jnp.allclose(output, expected, atol=5e-4)


@pytest.mark.parametrize("bias_dtype", [None, jnp.bfloat16, jnp.float32])
def test_qdora_bf16_native_projection_and_first_gradients(bias_dtype):
    base = eqx.nn.Linear(512, 64, use_bias=bias_dtype is not None, key=jr.key(0))
    if bias_dtype is not None:
        base = eqx.tree_at(lambda m: m.bias, base, base.bias.astype(bias_dtype))
    base = eqx.tree_at(
        lambda m: m.weight,
        base,
        lignax.quantize(base.weight, lignax.presets.nf4, compute_dtype=jnp.bfloat16),
    )
    quantized = apply_dora(
        base,
        DoRAConfig(rank=4, target=TargetSpec(include=("weight",))),
        key=jr.key(1),
    )
    layer = lignax.resolve(quantized)
    x = jr.normal(jr.key(2), (3, 512), dtype=jnp.bfloat16)

    def evaluate(m, inputs):
        return (
            m._magnitude_scale(),
            jax.vmap(m)(inputs),
            jax.vmap(m.base)(inputs).astype(inputs.dtype),
        )

    for run in (evaluate, eqx.filter_jit(evaluate)):
        scale, result, expected = run(layer, x)
        assert jnp.all(scale == 1)
        assert jnp.array_equal(result, expected)

    @eqx.filter_jit
    def single(model, value):
        resolved = lignax.resolve(model)
        return resolved(value), resolved.base(value).astype(value.dtype)

    result, expected = single(quantized, x[0])
    assert jnp.array_equal(result, expected)
    grad = eqx.filter_jit(eqx.filter_grad(lambda m: jnp.sum(jax.vmap(m)(x))))(layer)
    assert jnp.any(grad.lora_B != 0)
    assert jnp.any(grad.magnitude != 0)


def test_qdora_auto_factored_step0_stochastic_and_x64():
    k = jr.PRNGKey(21)
    float_model = _TinyTokenModel(dim=32, num_heads=4, depth=1, key=k)
    q_model_fp32 = _quantize_linear_blocks(
        float_model, lignax.presets.make_nf4(block_size=16)
    )
    q_model_bf16 = lignax.with_compute_dtype(q_model_fp32, jnp.bfloat16)

    target = TargetSpec(tags_any=("attention.qkv", "attention.proj"))

    # norm_impl="auto" resolves to "dense" on float, "factored" on quantized
    dora_float = apply_dora(
        float_model, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(1)
    )
    assert all(mod.norm_impl == "dense" for _, mod in iter_dora_modules(dora_float))

    dora_fp32 = apply_dora(
        q_model_fp32, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(1)
    )
    assert all(mod.norm_impl == "factored" for _, mod in iter_dora_modules(dora_fp32))

    # Step-0 equivalence (FP32)
    tokens = jnp.array([0, 3, 5, 7], dtype=jnp.int32)
    base_out = lignax.resolve(q_model_fp32)(tokens)
    dora_out = lignax.resolve(dora_fp32)(tokens)
    assert jnp.allclose(dora_out, base_out, atol=1e-5)

    # Step-0 equivalence & BF16 factored norms
    dora_bf16 = apply_dora(
        q_model_bf16, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(2)
    )
    assert all(mod.norm_impl == "factored" for _, mod in iter_dora_modules(dora_bf16))
    assert all(
        mod.magnitude.dtype == jnp.bfloat16 for _, mod in iter_dora_modules(dora_bf16)
    )
    # Verify BF16 factored norm matches FP32 dense norm closely
    _, dora_mod = iter_dora_modules(dora_bf16)[0]
    resolved_dora = lignax.resolve(dora_mod)
    factored_norm = resolved_dora._direction_norm()
    assert factored_norm.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(factored_norm))
    dense_ref = jnp.linalg.norm(
        resolved_dora.base.weight.astype(jnp.float32)
        + (
            resolved_dora.lora_B.astype(jnp.float32)
            @ resolved_dora.lora_A.astype(jnp.float32)
        )
        * resolved_dora.scaling,
        axis=1,
    )
    assert jnp.allclose(factored_norm, dense_ref, atol=1e-2)
    # Step-0 magnitude matches resolved compute_dtype norms so scale == 1.0 identically
    assert jnp.all(resolved_dora._magnitude_scale() == 1.0)
    base_bf16_out = lignax.resolve(q_model_bf16)(tokens)
    dora_bf16_out = lignax.resolve(dora_bf16)(tokens)
    assert jnp.allclose(dora_bf16_out, base_bf16_out, atol=1e-5)

    from meristax.quantize import call_resolved

    @eqx.filter_jit
    def forward(model, checkpoint):
        return call_resolved(model, lambda m: m(tokens), checkpoint=checkpoint)

    for checkpoint in (False, True):
        assert jnp.allclose(
            forward(q_model_bf16, checkpoint), forward(dora_bf16, checkpoint), atol=1e-5
        )

    # Deterministic init on stochastic FakeQuantized (no quantization key needed!)
    stoch_spec = dataclasses.replace(
        lignax.presets.make_nf4(block_size=16), rounding="stochastic"
    )
    plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(
                pattern="blocks.**.weight", type_cls=eqx.nn.Linear, spec=stoch_spec
            ),
        )
    )
    fq_stoch = lignax.prepare(float_model, plan)
    dora_stoch_a = apply_dora(
        fq_stoch, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(3)
    )
    dora_stoch_b = apply_dora(
        fq_stoch, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(3)
    )
    for (_, ma), (_, mb) in zip(
        iter_dora_modules(dora_stoch_a), iter_dora_modules(dora_stoch_b), strict=True
    ):
        assert ma.norm_impl == "factored"
        assert jnp.array_equal(ma.magnitude, mb.magnitude)

    # float64 preservation under jax_enable_x64
    with jax.enable_x64():
        lin64 = eqx.nn.Linear(16, 16, key=jr.PRNGKey(4))
        lin64 = eqx.tree_at(lambda m: m.weight, lin64, lin64.weight.astype(jnp.float64))
        lin64 = eqx.tree_at(lambda m: m.bias, lin64, lin64.bias.astype(jnp.float64))
        dora64 = DoRALinear(
            lin64,
            rank=4,
            alpha=8.0,
            scaling="alpha_over_r",
            dropout=0.0,
            eps=1e-6,
            train_base=False,
            mergeable=True,
            norm_impl="factored",
            key=jr.PRNGKey(5),
        )
        assert dora64.magnitude.dtype == jnp.float64
        assert dora64._direction_norm().dtype == jnp.float64


def test_merge_unmerge_pissa_packed_and_soup_guards():
    k = jr.PRNGKey(31)
    float_model = _TinyTokenModel(dim=32, num_heads=4, depth=1, key=k)
    q_base = _quantize_linear_blocks(
        float_model, lignax.presets.make_nf4(block_size=16)
    )
    target = TargetSpec(tags_any=("attention.qkv", "attention.proj"))

    # Packed QArray rejected in is_linear_like, apply_lora, hash_inexact_pytree
    packed_model = lignax.pack_tree(q_base)
    with pytest.raises(ValueError, match="unpack_tree"):
        is_linear_like(packed_model.blocks[0].attn.qkv)
    with pytest.raises(ValueError, match="unpack_tree"):
        hash_inexact_pytree(
            packed_model,
            include_head=True,
            include_values=False,
            logical_ids_only=False,
            prefix="",
        )

    # PiSSA fails fast with ValueError naming apply_loftq (never falls back!)
    with pytest.raises(ValueError, match="apply_loftq"):
        apply_lora(q_base, PiSSAConfig(rank=4, target=target), key=jr.PRNGKey(1))
    with pytest.raises(ValueError, match="apply_loftq"):
        apply_lora(
            q_base, LoRAConfig(rank=4, init="pissa", target=target), key=jr.PRNGKey(1)
        )

    # Direct load_lora_delta of a PiSSA bundle onto a quantized base raises FineTuneBundleError
    pissa_float = apply_lora(
        float_model, PiSSAConfig(rank=4, target=target), key=jr.PRNGKey(1)
    )
    pissa_bundle = extract_lora_delta(pissa_float)
    pissa_bundle_no_hash = dataclasses.replace(pissa_bundle, architecture_hash="")
    with pytest.raises(FineTuneBundleError, match="base_weight_delta"):
        load_lora_delta(q_base, pissa_bundle_no_hash)

    # Unmerged strip_lora and OrthogonalLinear.unmerge are no-ops on quantized bases
    q_lora = apply_lora(q_base, LoRAConfig(rank=4, target=target), key=jr.PRNGKey(2))
    stripped = strip_lora(q_lora)
    assert extract_quantization_fingerprint(
        stripped
    ) == extract_quantization_fingerprint(q_base)

    q_orth = apply_orthogonal_adapters(q_base, OrthogonalAdapterConfig(target=target))
    orth_mod: OrthogonalLinear = q_orth.blocks[0].attn.qkv  # type: ignore[assignment]
    assert orth_mod.unmerge() is orth_mod
    stripped_orth = strip_adapters(q_orth)
    assert extract_quantization_fingerprint(
        stripped_orth
    ) == extract_quantization_fingerprint(q_base)

    # Every merge path raises ValueError on quantized bases and prepare_finetune sets mergeable=False
    assert (
        mxft.prepare_finetune(
            q_lora, trainable=TrainableSpec(mode="peft", train_head=False)
        ).report.mergeable
        is False
    )
    q_adalora = apply_adalora(
        q_base, AdaLoRAConfig(rank=4, target=target), key=jr.PRNGKey(8)
    )
    assert (
        mxft.prepare_finetune(
            q_adalora, trainable=TrainableSpec(mode="peft", train_head=False)
        ).report.mergeable
        is False
    )
    with pytest.raises(ValueError):
        merge_peft(q_lora)
    with pytest.raises(ValueError):
        merge_lora(q_lora)
    with pytest.raises(ValueError):
        merge_lora(q_adalora)
    with pytest.raises(ValueError):
        merge_lora_fa(
            apply_lora_fa(
                q_base, LoRAFAConfig(rank=4, target=target), key=jr.PRNGKey(3)
            )
        )
    with pytest.raises(ValueError):
        merge_randlora(
            apply_randlora(
                q_base,
                RandLoRAConfig(rank=2, basis_count=2, target=target),
                key=jr.PRNGKey(4),
            )
        )
    with pytest.raises(ValueError):
        merge_fourierft(
            apply_fourierft(
                q_base,
                FourierFTConfig(num_coefficients=8, target=target),
                key=jr.PRNGKey(5),
            )
        )
    with pytest.raises(ValueError):
        merge_dora(
            apply_dora(q_base, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(6))
        )
    with pytest.raises(ValueError):
        merge_ia3(apply_ia3(q_base, IA3Config(target=target)))
    with pytest.raises(ValueError):
        merge_vera(
            apply_vera(q_base, VeRAConfig(rank=8, target=target), key=jr.PRNGKey(7))
        )
    with pytest.raises(ValueError):
        merge_orthogonal_adapters(q_orth)
    with pytest.raises(ValueError):
        merge_scale_shift(apply_scale_shift(q_base, ScaleShiftConfig(target=target)))

    # Dense 4D Conv and 1D LayerNorm ScaleShift merges stay functional while quantized Conv rejects
    conv_dense = _TinyConvModel(key=jr.PRNGKey(35))
    ss_dense_conv = apply_scale_shift(
        conv_dense,
        ScaleShiftConfig(axis="channel", target=TargetSpec(include=("conv.weight",))),
    )
    assert isinstance(merge_scale_shift(ss_dense_conv).conv, eqx.nn.Conv2d)
    ss_dense_norm = apply_scale_shift(
        float_model,
        ScaleShiftConfig(axis="feature", target=TargetSpec(include=("norm.weight",))),
    )
    assert isinstance(merge_scale_shift(ss_dense_norm).norm, eqx.nn.LayerNorm)
    conv_q_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Channel((-3, -2, -1)), scale_dtype="float32"
                ),
            ),
        ),
        range=lignax.AbsMax(),
    )
    conv_quant = lignax.convert(
        lignax.prepare(
            conv_dense,
            lignax.QuantPlan(
                rules=(lignax.Rule(pattern="conv.weight", spec=conv_q_spec),)
            ),
        )
    )
    with pytest.raises(ValueError):
        merge_scale_shift(
            apply_scale_shift(
                conv_quant,
                ScaleShiftConfig(
                    axis="channel", target=TargetSpec(include=("conv.weight",))
                ),
            )
        )

    # All 12 merging.py public functions reject quantized models / TaskVector.delta
    q_tv = mx_merging.TaskVector(delta=q_base)
    float_tv = mx_merging.task_vector(float_model, float_model)
    with pytest.raises(ValueError):
        mx_merging.interpolate_models(q_base, q_base)
    with pytest.raises(ValueError):
        mx_merging.uniform_soup([q_base, q_base])
    with pytest.raises(ValueError):
        mx_merging.greedy_soup([q_base], lambda _: 1.0)
    with pytest.raises(ValueError):
        mx_merging.task_vector(q_base, q_base)
    with pytest.raises(ValueError):
        mx_merging.apply_task_vector(q_base, float_tv)
    with pytest.raises(ValueError):
        mx_merging.apply_task_vector(float_model, q_tv)
    with pytest.raises(ValueError):
        mx_merging.ties_merge([q_tv])
    with pytest.raises(ValueError):
        mx_merging.dare_task_vector(q_tv, key=jr.PRNGKey(0))
    with pytest.raises(ValueError):
        mx_merging.breadcrumbs_task_vector(q_tv)
    with pytest.raises(ValueError):
        mx_merging.fisher_merge([q_base], [q_base])
    with pytest.raises(ValueError):
        mx_merging.regmean_merge([q_base], [q_base])
    with pytest.raises(ValueError):
        mx_merging.knots_task_vector([q_tv])
    with pytest.raises(ValueError):
        mx_merging.task_vector_bundle(q_tv, method="ties")


def test_bundle_lineage_roundtrip_and_fingerprint_validation_across_all_codecs(
    tmp_path: Path,
):
    k = jr.PRNGKey(41)
    float_model = _TinyTokenModel(dim=32, num_heads=4, depth=1, key=k)
    nf4_spec = lignax.presets.make_nf4(block_size=16)
    int4_asym_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(granularity=lignax.Block(-1, 16), symmetric=False),
            ),
        ),
        range=lignax.MinMax(),
    )
    q_base = _quantize_linear_blocks(float_model, nf4_spec)
    q_other = _quantize_linear_blocks(float_model, int4_asym_spec)
    target = TargetSpec(tags_any=("attention.qkv", "attention.proj"))

    codec_cases = [
        (
            "lora",
            apply_lora(q_base, LoRAConfig(rank=4, target=target), key=jr.PRNGKey(1)),
        ),
        (
            "dora",
            apply_dora(q_base, DoRAConfig(rank=4, target=target), key=jr.PRNGKey(2)),
        ),
        (
            "adapter",
            apply_orthogonal_adapters(q_base, OrthogonalAdapterConfig(target=target)),
        ),
        (
            "prompt",
            apply_prompts(q_base, SoftPromptConfig(num_tokens=4), key=jr.PRNGKey(3)),
        ),
        (
            "prefix",
            apply_prefixes(
                q_base, PrefixConfig(num_prefix_tokens=4), key=jr.PRNGKey(4)
            ),
        ),
        ("scale_shift", apply_scale_shift(q_base, ScaleShiftConfig(target=target))),
        ("ia3", apply_ia3(q_base, IA3Config(target=target))),
        (
            "vera",
            apply_vera(q_base, VeRAConfig(rank=8, target=target), key=jr.PRNGKey(5)),
        ),
    ]

    expected_fp = extract_quantization_fingerprint(q_base, include_compute_dtype=False)
    assert expected_fp is not None
    for method, adapted in codec_cases:
        spec_only = TrainableSpec(mode="peft", method_name=method, train_head=False)
        out_dir_no_base = tmp_path / f"{method}_nobase"
        out_dir_with_base = tmp_path / f"{method}_withbase"

        bundle_no_base = save_delta(
            adapted, out_dir_no_base, spec=spec_only, method=method
        )
        bundle_with_base = save_delta(
            adapted, out_dir_with_base, base_model=q_base, spec=spec_only, method=method
        )

        assert bundle_no_base.lineage.quantization_fingerprint == expected_fp
        assert bundle_with_base.lineage.quantization_fingerprint == expected_fp
        assert bundle_no_base.metadata["mergeable"] is False
        assert bundle_with_base.metadata["mergeable"] is False

        # Reload succeeds on matching base
        assert load_delta(q_base, out_dir_with_base) is not None

        # Pre-codec quantization_fingerprint mismatch raises FineTuneBundleError even with empty arch hash
        tampered_arch = dataclasses.replace(bundle_with_base, architecture_hash="")
        with pytest.raises(FineTuneBundleError, match="quantization fingerprint"):
            load_delta(q_other, tampered_arch)
        with pytest.raises(FineTuneBundleError, match="quantization fingerprint"):
            load_delta(float_model, tampered_arch)

    # with_compute_dtype reload invariance vs float-leaf recast rejection
    q_lora = apply_lora(q_base, LoRAConfig(rank=4, target=target), key=jr.PRNGKey(10))
    spec_only = TrainableSpec(mode="peft", method_name="lora", train_head=False)
    lora_dir = tmp_path / "lora_cd"
    save_delta(q_lora, lora_dir, base_model=q_base, spec=spec_only, method="lora")

    q_base_bf16_cd = lignax.with_compute_dtype(q_base, jnp.bfloat16)
    assert load_delta(q_base_bf16_cd, lora_dir) is not None

    q_base_float_recast = jtu.tree_map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x,
        q_base,
    )
    with pytest.raises(FineTuneBundleError):
        load_delta(q_base_float_recast, lora_dir)

    # train_quant_scales=True requires base_model in save_delta
    with pytest.raises(ValueError, match="requires base_model"):
        save_delta(
            q_lora,
            tmp_path / "fail_scales",
            spec=TrainableSpec(mode="peft", train_head=False, train_quant_scales=True),
        )


def test_quantized_hashing_unselected_change_detection_and_dtype_summary(
    tmp_path: Path,
):
    k = jr.PRNGKey(41)
    float_model = _TinyTokenModel(dim=32, num_heads=4, depth=1, key=k)
    nf4_spec = lignax.presets.make_nf4(block_size=16)
    int4_asym_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(granularity=lignax.Block(-1, 16), symmetric=False),
            ),
        ),
        range=lignax.MinMax(),
    )
    q_base = _quantize_linear_blocks(float_model, nf4_spec)
    q_base_bf16_cd = lignax.with_compute_dtype(q_base, jnp.bfloat16)
    target = TargetSpec(tags_any=("attention.qkv", "attention.proj"))
    spec_only = TrainableSpec(mode="peft", method_name="lora", train_head=False)

    # architecture_hash invariance across quantized value updates
    q_mutated = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.weight.values,
        q_base,
        jnp.zeros_like(q_base.blocks[0].attn.qkv.weight.values),
    )
    assert hash_inexact_pytree(
        q_base,
        include_head=True,
        include_values=False,
        logical_ids_only=False,
        prefix="",
    ) == hash_inexact_pytree(
        q_mutated,
        include_head=True,
        include_values=False,
        logical_ids_only=False,
        prefix="",
    )
    assert hash_inexact_pytree(
        q_base,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="",
    ) != hash_inexact_pytree(
        q_mutated,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="",
    )

    # _reject_unselected_changes catches QArray.values and integer QArray.zero_point mutations
    q_asym = _quantize_linear_blocks(float_model, int4_asym_spec)
    q_asym_lora = apply_lora(
        q_asym, LoRAConfig(rank=4, target=target), key=jr.PRNGKey(20)
    )
    q_asym_lora_val_mut = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.base.weight.values,
        q_asym_lora,
        jnp.zeros_like(q_asym_lora.blocks[0].attn.qkv.base.weight.values),
    )
    with pytest.raises(ValueError, match="differ from base_model"):
        save_delta(
            q_asym_lora_val_mut,
            tmp_path / "fail_vals",
            base_model=q_asym,
            spec=spec_only,
        )

    zp = q_asym_lora.blocks[0].attn.qkv.base.weight.zero_point
    assert zp is not None
    q_asym_lora_zp_mut = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.base.weight.zero_point,
        q_asym_lora,
        jnp.where(
            zp == 0, jnp.asarray(1, dtype=zp.dtype), jnp.asarray(0, dtype=zp.dtype)
        ),
    )
    with pytest.raises(ValueError, match="differ from base_model"):
        save_delta(
            q_asym_lora_zp_mut, tmp_path / "fail_zp", base_model=q_asym, spec=spec_only
        )

    # _dtype_summary includes all QArray children and excludes FourierFT frequency_indices
    q_fft = apply_fourierft(
        q_asym, FourierFTConfig(num_coefficients=16, target=target), key=jr.PRNGKey(21)
    )
    summary = _dtype_summary(q_fft)
    assert "int4" in summary
    assert "int32" not in summary  # FourierFT.frequency_indices excluded

    # FakeQuantized hash_inexact_pytree and encoder_array_digest mutation sensitivity
    lsq_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(granularity=lignax.Channel((-1,)), symmetric=False),
            ),
        ),
        range=lignax.Learned(),
    )
    fq_model = lignax.prepare(
        float_model,
        lignax.QuantPlan(
            rules=(
                lignax.Rule(
                    pattern="blocks.**.weight", type_cls=eqx.nn.Linear, spec=lsq_spec
                ),
            )
        ),
    )
    fq_mut = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.weight.quantizer.raw_scale,
        fq_model,
        fq_model.blocks[0].attn.qkv.weight.quantizer.raw_scale + 0.25,
    )
    assert hash_inexact_pytree(
        fq_model,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="",
    ) != hash_inexact_pytree(
        fq_mut,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="",
    )
    assert encoder_array_digest(fq_model) != encoder_array_digest(fq_mut)

    # Four-state extract_quantization_fingerprint sensitivity
    mixed_model = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.weight,
        fq_model,
        q_base.blocks[0].attn.qkv.weight,
    )
    fp_float = extract_quantization_fingerprint(float_model)
    fp_q = extract_quantization_fingerprint(q_base)
    fp_fq = extract_quantization_fingerprint(fq_model)
    fp_mixed = extract_quantization_fingerprint(mixed_model)
    assert fp_float is None
    assert len({fp_q, fp_fq, fp_mixed}) == 3
    assert extract_quantization_fingerprint(q_base, include_compute_dtype=True) != (
        extract_quantization_fingerprint(q_base_bf16_cd, include_compute_dtype=True)
    )


_TINY_VIT_CFG = {
    "img_size": 32,
    "in_channels": 3,
    "dim": 32,
    "patch_size": 8,
    "num_heads": [4],
    "depths": [1],
    "num_classes": 4,
}


def test_activation_quantization_peft_and_weight_order_invariance():
    import meristax.quantize as mxq
    from meristax.core._quantize import is_act_quant_wrapper
    from meristax.finetune.peft.lora import iter_adalora_modules
    from meristax.finetune.peft.prompts import VPTShallowConfig
    from meristax.vision.models import VisionTransformer

    vit = VisionTransformer(**_TINY_VIT_CFG, key=jr.PRNGKey(70))
    img = jr.normal(jr.PRNGKey(71), (3, 32, 32))
    qkv_target = TargetSpec(tags_any=("attention.qkv",))
    dyn_spec = lignax.presets.a8_dynamic_per_token

    # 1. Bidirectional PEFT <-> A order-invariance across all 15 first-stage PEFT apply_* methods.
    vit_act = mxq.prepare_activations(
        vit, mxq.activation_plan(vit, dyn_spec, asymmetry="auto")
    )
    eva_acts = {
        "blocks.0.blocks.0.attn.qkv": jr.normal(jr.PRNGKey(72), (16, 32)),
    }
    peft_appliers = [
        (
            "lora",
            lambda m: apply_lora(
                m, LoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(1)
            ),
        ),
        (
            "lora_fa",
            lambda m: apply_lora_fa(
                m, LoRAFAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(1)
            ),
        ),
        (
            "randlora",
            lambda m: apply_randlora(
                m,
                RandLoRAConfig(rank=4, basis_count=4, target=qkv_target),
                key=jr.PRNGKey(1),
            ),
        ),
        (
            "fourierft",
            lambda m: apply_fourierft(
                m,
                FourierFTConfig(num_coefficients=8, target=qkv_target),
                key=jr.PRNGKey(1),
            ),
        ),
        (
            "adalora",
            lambda m: apply_adalora(
                m, AdaLoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(1)
            ),
        ),
        (
            "eva_lora",
            lambda m: apply_eva_lora(
                m,
                EVAInitializerConfig(rank_budget=4, per_layer_min_rank=2),
                activation_artifacts=eva_acts,
                target=qkv_target,
                key=jr.PRNGKey(1),
            ),
        ),
        (
            "dora",
            lambda m: apply_dora(
                m, DoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(1)
            ),
        ),
        ("ia3", lambda m: apply_ia3(m, IA3Config(target=qkv_target))),
        (
            "vera",
            lambda m: apply_vera(
                m, VeRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(1)
            ),
        ),
        (
            "scale_shift",
            lambda m: apply_scale_shift(m, ScaleShiftConfig(target=qkv_target)),
        ),
        (
            "orthogonal",
            lambda m: apply_orthogonal_adapters(
                m, OrthogonalAdapterConfig(block_size=16, target=qkv_target)
            ),
        ),
        (
            "adapters",
            lambda m: apply_adapters(m, AdapterConfig(bottleneck=8), key=jr.PRNGKey(1)),
        ),
        (
            "adaptformer",
            lambda m: apply_adaptformer(
                m, AdaptFormerConfig(bottleneck=8), key=jr.PRNGKey(1)
            ),
        ),
        (
            "prefixes",
            lambda m: apply_prefixes(
                m, PrefixConfig(num_prefix_tokens=4), key=jr.PRNGKey(1)
            ),
        ),
        (
            "prompts",
            lambda m: apply_prompts(
                m, VPTShallowConfig(num_tokens=4), key=jr.PRNGKey(1)
            ),
        ),
    ]
    for name, applier in peft_appliers:
        m_ap = applier(vit_act)
        out_ap = m_ap(img, inference=True)
        assert out_ap.shape == (4,) and jnp.all(jnp.isfinite(out_ap)), (
            f"A->PEFT failed: {name}"
        )

        m_p = applier(vit)
        m_pa = mxq.prepare_activations(
            m_p, mxq.activation_plan(m_p, dyn_spec, asymmetry="auto")
        )
        out_pa = m_pa(img, inference=True)
        assert out_pa.shape == (4,) and jnp.all(jnp.isfinite(out_pa)), (
            f"PEFT->A failed: {name}"
        )
        assert jnp.allclose(out_ap, out_pa, atol=1e-5), (
            f"A->PEFT vs PEFT->A output mismatch for {name}: "
            f"max_diff={float(jnp.max(jnp.abs(out_ap - out_pa))):.3e}"
        )

        if name == "adalora":
            adalora_mods = iter_adalora_modules(m_ap)
            assert (
                adalora_mods and ".layer" not in adalora_mods[0][1].metadata.logical_id
            )
        if name == "lora":
            assert is_act_quant_wrapper(m_ap.blocks[0].blocks[0].attn.qkv)
            assert is_act_quant_wrapper(m_pa.blocks[0].blocks[0].attn.qkv)
            merged = merge_peft(m_ap)
            assert jnp.allclose(merged(img, inference=True), out_ap, atol=1e-5)

    # 2. Bidirectional W <-> A order-invariance
    nf4 = lignax.presets.make_nf4(block_size=16)
    w_then_a = mxq.prepare_activations(
        lignax.convert(
            lignax.prepare(vit, mxq.weight_plan(vit, nf4, min_in_features=16))
        ),
        mxq.activation_plan(vit, dyn_spec, asymmetry="auto"),
    )
    a_then_w = lignax.convert(
        lignax.prepare(vit_act, mxq.weight_plan(vit_act, nf4, min_in_features=16))
    )
    assert jnp.allclose(
        mxq.call_resolved(w_then_a, lambda m: m(img, inference=True)),
        mxq.call_resolved(a_then_w, lambda m: m(img, inference=True)),
        atol=1e-5,
    )


def test_activation_quantization_qlora_qdora_lifecycle_and_loftq(tmp_path: Path):
    import meristax.quantize as mxq
    from meristax.core._quantize import is_act_quant_wrapper
    from meristax.serialization import save_model
    from meristax.vision.layers.attention import MaskedKeyAttention
    from meristax.vision.models import VisionTransformer

    vit = VisionTransformer(**_TINY_VIT_CFG, key=jr.PRNGKey(70))
    img = jr.normal(jr.PRNGKey(71), (3, 32, 32))
    qkv_target = TargetSpec(tags_any=("attention.qkv",))
    dyn_spec = lignax.presets.a8_dynamic_per_token
    nf4 = lignax.presets.make_nf4(block_size=16)

    # QLoRA + A full lifecycle: calibrate(learned) -> apply_lora -> convert -> strip_lora -> save_model + save_delta -> load_delta
    q_base = lignax.convert(
        lignax.prepare(vit, mxq.weight_plan(vit, nf4, min_in_features=16))
    )
    a_plan = mxq.activation_plan(
        q_base, lignax.presets.a8_learned_per_tensor, asymmetry="auto"
    )
    q_learned, _ = mxq.calibrate_activations(
        q_base, a_plan, lambda m, x: m(x, inference=True), [(img,)], mode="learned"
    )
    qlora_learned = apply_lora(
        q_learned, LoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(73)
    )
    spec_peft = TrainableSpec(mode="peft", method_name="lora", train_head=False)
    with pytest.raises(ValueError, match="lignax.convert"):
        save_delta(
            qlora_learned,
            tmp_path / "fail_unconverted",
            base_model=q_learned,
            spec=spec_peft,
            method="lora",
        )

    qlora_conv = lignax.convert(qlora_learned)
    q_base_conv = strip_lora(qlora_conv)
    save_model(tmp_path / "qlora_act_base", q_base_conv, _TINY_VIT_CFG)
    bundle = save_delta(
        qlora_conv,
        tmp_path / "qlora_act_delta",
        base_model=q_base_conv,
        spec=spec_peft,
        method="lora",
    )
    assert bundle.metadata["mergeable"] is False
    reloaded = load_delta(q_base_conv, tmp_path / "qlora_act_delta")
    assert jnp.allclose(
        mxq.call_resolved(reloaded, lambda m: m(img, inference=True)),
        mxq.call_resolved(qlora_conv, lambda m: m(img, inference=True)),
        atol=1e-6,
    )

    fc2_aq = qlora_conv.blocks[0].blocks[0].mlp.fc2.quantizer
    assert isinstance(fc2_aq, lignax.StaticQuantizer) and fc2_aq.zero_point is not None
    mut_zp = eqx.tree_at(
        lambda m: m.blocks[0].blocks[0].mlp.fc2.quantizer.zero_point,
        qlora_conv,
        jnp.where(fc2_aq.zero_point == 0, jnp.uint8(1), jnp.uint8(0)),
    )
    with pytest.raises(ValueError, match="differ from base_model"):
        save_delta(
            mut_zp,
            tmp_path / "fail_act_zp",
            base_model=q_base_conv,
            spec=spec_peft,
            method="lora",
        )
    assert "uint8" in _dtype_summary(qlora_conv)

    vit_act = mxq.prepare_activations(
        vit, mxq.activation_plan(vit, dyn_spec, asymmetry="auto")
    )
    float_lora_act = apply_lora(
        vit_act, LoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(74)
    )
    b_float = save_delta(
        float_lora_act,
        tmp_path / "float_act_delta",
        base_model=vit_act,
        spec=spec_peft,
        method="lora",
    )
    assert b_float.metadata["mergeable"] is True

    # QDoRA + A MaskedKeyAttention zero-probe under call_resolved(checkpoint=True)
    vit_mk = VisionTransformer(
        **_TINY_VIT_CFG, attn_layer=MaskedKeyAttention, key=jr.PRNGKey(75)
    )
    q_mk = lignax.convert(
        lignax.prepare(vit_mk, mxq.weight_plan(vit_mk, nf4, min_in_features=16))
    )
    qdora_mk = apply_dora(
        q_mk, DoRAConfig(rank=4, target=qkv_target), key=jr.PRNGKey(76)
    )
    qdora_mk_a, _ = mxq.calibrate_activations(
        qdora_mk,
        mxq.activation_plan(
            qdora_mk, lignax.presets.a8_static_per_tensor, asymmetry="auto"
        ),
        lambda m, x: m(x, inference=True),
        [(img,)],
        mode="static",
    )
    out_mk_f = mxq.call_resolved(
        qdora_mk_a, lambda m: m(img, inference=True), checkpoint=False
    )
    out_mk_t = mxq.call_resolved(
        qdora_mk_a, lambda m: m(img, inference=True), checkpoint=True
    )
    assert jnp.allclose(out_mk_f, out_mk_t, atol=1e-5)

    loftq_act = mxq.apply_loftq(
        vit_act,
        mxq.weight_plan(vit_act, nf4, min_in_features=16),
        LoRAConfig(rank=4, target=qkv_target),
        svd="full",
        key=jr.PRNGKey(78),
    )
    assert is_act_quant_wrapper(loftq_act.blocks[0].blocks[0].attn.qkv)
    assert jnp.all(
        jnp.isfinite(mxq.call_resolved(loftq_act, lambda m: m(img, inference=True)))
    )


def test_activation_quantization_heads_fixed_codes_and_analysis():
    import meristax.quantize as mxq
    from meristax.core.layers._apply import _apply_linear
    from meristax.finetune.feature_extraction import (
        extract_features,
        make_attention_pool_probe,
    )
    from meristax.finetune.heads import (
        ContrastiveProjectionHead,
        CTCHead,
        DenseFeatureAdapter,
        LayerNormReadoutHead,
        LinearHead,
        MLPHead,
        MultiLabelHead,
        ProjectionHead,
    )
    from meristax.utils import cost_analysis
    from meristax.vision.models import VisionTransformer

    vit = VisionTransformer(**_TINY_VIT_CFG, key=jr.PRNGKey(70))
    img = jr.normal(jr.PRNGKey(71), (3, 32, 32))
    dyn_spec = lignax.presets.a8_dynamic_per_token
    vit_act = mxq.prepare_activations(
        vit, mxq.activation_plan(vit, dyn_spec, asymmetry="auto")
    )

    # All 7 non-identity vector readout heads + DenseFeatureAdapter batched dispatch & pure-float guard
    x_seq = jr.normal(jr.PRNGKey(77), (5, 16))
    heads = [
        LinearHead(16, 4, key=jr.PRNGKey(1)),
        LayerNormReadoutHead(16, LinearHead(16, 4, key=jr.PRNGKey(2))),
        MultiLabelHead(16, 4, key=jr.PRNGKey(3)),
        MLPHead(16, 4, hidden_dim=16, key=jr.PRNGKey(4)),
        ProjectionHead(16, 4, hidden_dim=16, key=jr.PRNGKey(5)),
        ContrastiveProjectionHead(16, 4, hidden_dim=16, key=jr.PRNGKey(6)),
        CTCHead(16, 4, key=jr.PRNGKey(7)),
        DenseFeatureAdapter(16, 8, key=jr.PRNGKey(8)),
    ]
    for head in heads:
        assert head._is_batched_dispatch is False
        h_plan = mxq.activation_plan(head, dyn_spec, include_head=True)
        h_act = mxq.prepare_activations(head, h_plan)
        assert h_act._is_batched_dispatch is True
        y_head = _apply_linear(h_act, x_seq, inference=True)
        assert y_head.shape[0] == 5 and jnp.all(jnp.isfinite(y_head))

    # Direct feature extraction, AttentionPoolingProbe, prepare_fixed_codes, encoder_array_digest, cost_analysis
    feats = extract_features(vit_act, img, inference=True)
    assert jnp.all(jnp.isfinite(feats))
    probe = make_attention_pool_probe(
        vit_act, in_features=32, out_features=4, num_heads=2, key=jr.PRNGKey(79)
    )
    assert probe(img, inference=True).shape == (4,)

    q_w8_a = mxq.prepare_activations(
        lignax.convert(
            lignax.prepare(
                vit,
                mxq.weight_plan(vit, lignax.presets.w8_per_channel, min_in_features=16),
            )
        ),
        mxq.activation_plan(vit, dyn_spec, asymmetry="auto"),
    )
    fixed_wa = mxq.prepare_fixed_codes(q_w8_a)
    assert jnp.all(
        jnp.isfinite(mxq.call_resolved(fixed_wa, lambda m: m(img, inference=True)))
    )
    assert encoder_array_digest(vit_act) != encoder_array_digest(vit)
    assert cost_analysis(vit_act, img)["gflops"] > 0.0


def test_compute_linear_peft_delta_roundtrip_discovery_and_pure_float_hlo(
    tmp_path: Path,
) -> None:
    import lignax.compute as lc
    import numpy as np

    import meristax.quantize as mxq
    from meristax.core._prng import site_key
    from meristax.core.layers import ComputeLinear
    from meristax.core.layers._apply import (
        _apply_module_last_dim,
        wants_batched_dispatch,
    )
    from meristax.finetune.heads import LinearHead
    from meristax.finetune.selectors import is_linear, resolve_target_paths
    from meristax.finetune.surgery import (
        _head_in_features,
        _head_layer,
        _head_out_features,
    )

    # 1) Unchanged pure-float PEFT dispatch & dropout PRNG parity
    plain = eqx.nn.Linear(32, 32, key=jr.PRNGKey(201))
    plain_lora = mxft.LoRALinear(
        plain,
        rank=4,
        alpha=8.0,
        scaling="alpha_over_r",
        dropout=0.3,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(202),
    )
    plain_lora = eqx.tree_at(
        lambda m: m.lora_B,
        plain_lora,
        jr.normal(jr.PRNGKey(203), plain_lora.lora_B.shape) * 0.1,
    )
    assert wants_batched_dispatch(plain_lora) is False
    x = jr.normal(jr.PRNGKey(204), (5, 32))
    k = jr.PRNGKey(205)
    y_dispatch = _apply_module_last_dim(plain_lora, x, key=k, inference=False, site=1)
    token_keys = jr.split(site_key(k, 1, inference=False), x.shape[0])
    y_manual = jax.vmap(lambda xi, ki: plain_lora(xi, key=ki, inference=False))(
        x, token_keys
    )
    np.testing.assert_allclose(y_dispatch, y_manual, rtol=1e-6, atol=1e-6)

    # 2) selectors.py and surgery.py linear discovery on ComputeLinear
    base_model = _TinyTokenModel(
        vocab_size=16, dim=32, num_heads=4, depth=1, key=jr.PRNGKey(206)
    )
    plan = mxq.compute_plan(
        base_model, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
    )
    comp_model = mxq.prepare_compute(base_model, plan, backend="emulated")
    assert is_linear(("blocks", 0, "mlp", "fc1"), comp_model.blocks[0].mlp.fc1) is True
    pred_paths = resolve_target_paths(comp_model, TargetSpec(predicate=is_linear))
    assert "blocks.0.mlp.fc1.weight" in pred_paths
    assert "blocks.0.attn.qkv.weight" in pred_paths

    comp_head = mxq.prepare_compute(
        LinearHead(32, 16, key=jr.PRNGKey(207)),
        mxq.compute_plan(
            LinearHead(32, 16, key=jr.PRNGKey(207)),
            lc.presets.fp8_rowwise,
            min_in_features=16,
            min_out_features=16,
            include_head=True,
        ),
        backend="emulated",
    )
    assert isinstance(_head_layer(comp_head, first=True), ComputeLinear)
    assert _head_in_features(comp_head) == 32
    assert _head_out_features(comp_head) == 16

    # 3) Model merging rejects ComputeLinear with strip_compute hint
    with pytest.raises(ValueError, match="strip_compute"):
        mx_merging.interpolate_models(comp_model, comp_model)

    # 4) PEFT delta save_delta / load_delta on ComputeLinear AND cross-load onto strip_compute float base
    target_fc1 = TargetSpec(include=("blocks.0.mlp.fc1.weight",))
    for method, wrapped in (
        (
            "lora",
            apply_lora(
                comp_model, LoRAConfig(rank=4, target=target_fc1), key=jr.PRNGKey(210)
            ),
        ),
        (
            "ia3",
            apply_ia3(comp_model, IA3Config(target=target_fc1)),
        ),
        (
            "vera",
            apply_vera(
                comp_model, VeRAConfig(rank=4, target=target_fc1), key=jr.PRNGKey(211)
            ),
        ),
        (
            "dora",
            apply_dora(
                comp_model, DoRAConfig(rank=4, target=target_fc1), key=jr.PRNGKey(212)
            ),
        ),
        (
            "scale_shift",
            apply_scale_shift(comp_model, ScaleShiftConfig(target=target_fc1)),
        ),
    ):
        delta_dir = tmp_path / f"delta_{method}"
        save_delta(
            wrapped,
            delta_dir,
            method=method,
            spec=TrainableSpec(mode="peft", method_name=method, train_head=False),
        )
        reloaded_comp = load_delta(comp_model, delta_dir)
        assert isinstance(reloaded_comp.blocks[0].mlp.fc1.base, ComputeLinear)
        reloaded_float = load_delta(mxq.strip_compute(comp_model), delta_dir)
        assert isinstance(reloaded_float.blocks[0].mlp.fc1.base, eqx.nn.Linear)
