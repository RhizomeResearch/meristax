"""PiSSA initialization tests."""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft

_LINEARS = mxft.TargetSpec(predicate=mxft.is_linear)


@pytest.mark.parametrize(
    ("dtype", "config", "rank", "scale", "tol"),
    [
        (jnp.bfloat16, mxft.PiSSAConfig(rank=1, target=_LINEARS), 1, 16, 0.02),
        (jnp.float16, mxft.PiSSAConfig(target=_LINEARS), 2, 8, 0.002),
        (
            jnp.float32,
            mxft.RsLoRAConfig(init="pissa", target=_LINEARS),
            2,
            16 / math.sqrt(2),
            1e-5,
        ),
        (
            jnp.float32,
            mxft.StaticRankMaskedLoRAConfig(
                init="pissa",
                rank_mask_init="target_rank",
                target_rank=1,
                target=_LINEARS,
            ),
            2,
            8,
            1e-5,
        ),
    ],
)
def test_pissa_factors_recover_the_selected_principal_components(
    dtype,
    config,
    rank,
    scale,
    tol,
):
    # The orthogonal columns have singular values 10 and 2. Compare the
    # product directly, since subtracting an incorrect product also preserves W.
    weight = jnp.array([[6, 0], [8, 0], [0, 2]], dtype=dtype)
    base = eqx.tree_at(
        lambda m: m.weight, eqx.nn.Linear(2, 3, use_bias=False, key=jr.key(1)), weight
    )
    module = mxft.apply_lora(base, config, key=jr.key(0))
    assert dict(module.metadata)["method"] == "pissa"
    assert module.rank == rank
    assert module.scaling == pytest.approx(scale)
    assert module.lora_A.shape == (rank, 2)
    assert module.lora_B.shape == (3, rank)
    assert module.lora_A.dtype == module.lora_B.dtype == weight.dtype
    expected = weight
    if rank == 1 or isinstance(config, mxft.StaticRankMaskedLoRAConfig):
        expected = weight.at[2, 1].set(0)
    assert jnp.allclose(module.delta_weight(), expected, rtol=tol, atol=tol)
    assert jnp.array_equal(module.base_weight_delta, -module.delta_weight())
    x = jnp.array([1, 1], dtype=dtype)
    assert jnp.allclose(module(x), base(x), rtol=tol, atol=tol)


def test_pissa_scales_before_rounding_the_half_precision_product():
    # The unscaled principal component is 240000, outside the FP16 range.
    weight = jnp.array([[60000]], dtype=jnp.float16)
    layer = eqx.tree_at(
        lambda m: m.weight, eqx.nn.Linear(1, 1, use_bias=False, key=jr.key(1)), weight
    )
    module = mxft.apply_lora(
        layer, mxft.PiSSAConfig(rank=1, alpha=0.25, target=_LINEARS), key=jr.key(2)
    )
    x = jnp.ones(1, dtype=jnp.float16)
    assert module.delta_weight().dtype == weight.dtype
    assert jnp.allclose(eqx.filter_jit(module)(x), layer(x), rtol=0.002)
    assert jnp.allclose(module.merge()(x), layer(x), rtol=0.002)


@pytest.mark.parametrize(
    ("weight", "alpha", "match"),
    [
        ([[math.nan]], 1.0, "finite base weight"),
        ([[60000]], 1e-6, "factors must be finite"),
        # A rank-one approximation can exceed every entry of its input.
        ([[60000, 60000], [60000, 0]], 1.0, "residual must be finite"),
    ],
)
def test_pissa_rejects_nonfinite_weights_factors_and_residuals(weight, alpha, match):
    weight = jnp.asarray(weight, dtype=jnp.float16)
    layer = eqx.tree_at(
        lambda m: m.weight,
        eqx.nn.Linear(*weight.shape, use_bias=False, key=jr.key(1)),
        weight,
    )
    with pytest.raises(ValueError, match=match):
        mxft.apply_lora(
            layer, mxft.PiSSAConfig(rank=1, alpha=alpha, target=_LINEARS), key=jr.key(2)
        )


def test_pissa_excludes_unselected_projection_rows_from_the_svd(
    tiny_vision_transformer,
):
    # The strongest singular direction belongs to the excluded K projection.
    weight = jnp.zeros((12, 4)).at[0, 0].set(6).at[4, 1].set(40).at[8, 0].set(8)
    base = eqx.tree_at(
        lambda model: model.blocks[0].attn.qkv.weight, tiny_vision_transformer, weight
    )
    target = mxft.TargetSpec(
        tags_any=("attention.q", "attention.v"),
        target_kind="projection_segment",
        max_depth=0,
    )
    module = (
        mxft.apply_lora(base, mxft.PiSSAConfig(rank=1, target=target), key=jr.key(0))
        .blocks[0]
        .attn.qkv
    )
    assert jnp.allclose(module.delta_weight(), weight.at[4, 1].set(0), atol=1e-5)
    assert jnp.array_equal(module.base_weight_delta, -module.delta_weight())
    assert jnp.allclose(module.base.weight + module.delta_weight(), weight, atol=1e-5)


def test_pissa_freeze_residual_preserves_base_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.PiSSAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)


def test_pissa_loraconfig_init_preserves_base_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            init="pissa",
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    module = model.blocks[0].attn.proj
    metadata = dict(module.metadata)

    assert module.base_weight_delta is not None
    assert metadata["method"] == "pissa"
    assert metadata["svd_effective"] == "exact_dense_top_rank"
    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)


def test_pissa_delta_roundtrip_preserves_residual_base(
    tmp_path,
    tiny_vision_transformer,
):
    x = jnp.ones((2, 3))
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.PiSSAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    path = tmp_path / "pissa"

    mxft.save_delta(model, path, base_model=tiny_vision_transformer, method="lora")
    bundle = mxft.extract_lora_delta(model)
    entry = bundle.adapter_config["entries"][0]
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert loaded.blocks[0].attn.proj.base_weight_delta is not None
    assert dict(entry["metadata"])["method"] == "pissa"
    assert jnp.allclose(
        entry["base_weight_delta"],
        -model.blocks[0].attn.proj.delta_weight(),
        atol=1e-6,
    )
    assert jnp.allclose(model(x), loaded(x), atol=1e-6)


def test_pissa_residual_delta_is_never_trainable(tiny_vision_transformer):
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.PiSSAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
    )

    assert model.blocks[0].attn.proj.base_weight_delta is not None
    assert plan.trainable.blocks[0].attn.proj.base_weight_delta is None
    assert plan.frozen.blocks[0].attn.proj.base_weight_delta is not None


def test_pissa_reports_svd_fallback_and_uses_independent_layer_keys(monkeypatch):
    def fail_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(jnp.linalg, "svd", fail_svd)
    linear = eqx.nn.Linear(3, 2, key=jr.key(1))
    with pytest.warns(RuntimeWarning, match="PiSSA.*SVD did not converge"):
        a, b = mxft.apply_lora(
            (linear, linear), mxft.PiSSAConfig(target=_LINEARS), key=jr.key(0)
        )
    assert dict(a.metadata)["method"] == "pissa_fallback"
    assert dict(a.metadata)["svd_effective"] == "none"
    assert a.base_weight_delta is None
    assert not jnp.array_equal(a.lora_A, b.lora_A)
    assert jnp.all(a.lora_B == 0)
    with pytest.raises(np.linalg.LinAlgError):
        mxft.apply_lora(
            linear,
            mxft.PiSSAConfig(target=_LINEARS, fallback_init="none"),
            key=jr.key(0),
        )


@pytest.mark.parametrize("alpha", [0.0, -1.0, math.nan])
def test_pissa_rejects_nonpositive_or_nonfinite_scaling(alpha):
    with pytest.raises(ValueError, match="PiSSA.*scaling"):
        mxft.apply_lora(
            eqx.nn.Linear(2, 2, key=jr.key(1)),
            mxft.PiSSAConfig(alpha=alpha, target=_LINEARS),
            key=jr.key(0),
        )
