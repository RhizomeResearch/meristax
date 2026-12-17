"""VeRA tests."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft


def test_vera_reproducible_frozen_random_bases(tiny_vision_transformer):
    config = mxft.VeRAConfig(
        rank=3,
        target=mxft.TargetSpec(tags_any=("attention.proj",)),
    )
    first = mxft.apply_vera(tiny_vision_transformer, config, key=jr.PRNGKey(0))
    second = mxft.apply_vera(tiny_vision_transformer, config, key=jr.PRNGKey(0))

    assert jnp.array_equal(
        first.blocks[0].attn.proj.vera_A, second.blocks[0].attn.proj.vera_A
    )
    assert jnp.array_equal(
        first.blocks[0].attn.proj.vera_B, second.blocks[0].attn.proj.vera_B
    )


def test_vera_shared_reuses_compatible_random_bases(tiny_vision_transformer):
    shared = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(
            rank=3,
            shared=True,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    unshared = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(
            rank=3,
            shared=False,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert jnp.array_equal(
        shared.blocks[0].attn.proj.vera_A,
        shared.blocks[1].attn.proj.vera_A,
    )
    assert jnp.array_equal(
        shared.blocks[0].attn.proj.vera_B,
        shared.blocks[1].attn.proj.vera_B,
    )
    assert shared.blocks[0].attn.proj.share_scope == "shape_compatible"
    assert (
        shared.blocks[0].attn.proj.basis_pool_key
        == shared.blocks[1].attn.proj.basis_pool_key
    )
    assert (
        shared.blocks[0].attn.proj.basis_key_data
        == shared.blocks[1].attn.proj.basis_key_data
    )
    assert not jnp.array_equal(
        unshared.blocks[0].attn.proj.vera_A,
        unshared.blocks[1].attn.proj.vera_A,
    )
    assert unshared.blocks[0].attn.proj.share_scope == "per_module"


def test_vera_zero_output_scale_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(rank=3, target=mxft.TargetSpec(tags_any=("attention.proj",))),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(tiny_vision_transformer(x), model(x), atol=1e-6)


def test_merge_vera_preserves_outputs_and_removes_wrapper(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(rank=3, target=mxft.TargetSpec(tags_any=("attention.proj",))),
        key=jr.PRNGKey(0),
    )
    model = eqx.tree_at(
        lambda tree: tree.blocks[0].attn.proj.vera_output_scale,
        model,
        jnp.asarray([0.5, -0.25, 0.75, 1.0]),
    )

    merged = mxft.merge_vera(model)

    assert not isinstance(merged.blocks[0].attn.proj, mxft.VeRALinear)
    assert jnp.allclose(model(x), merged(x), atol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "residual"), [(jnp.float32, 2**-12), (jnp.float16, 2**-10)]
)
def test_merge_vera_preserves_scale_updates_on_an_fp16_base(dtype, residual):
    base = eqx.nn.Linear(2, 2, use_bias=False, key=jr.key(1), dtype=jnp.float16)
    weight = jnp.array([[-1, 0], [0, -40000]], dtype=jnp.float16)
    layer = mxft.VeRALinear(
        eqx.tree_at(lambda m: m.weight, base, weight),
        rank=2,
        key=jr.key(2),
        vera_A=jnp.eye(2, dtype=jnp.float16),
        vera_B=jnp.eye(2, dtype=jnp.float16),
        vera_input_scale=jnp.array([1, 2], dtype=dtype),
        vera_output_scale=jnp.array([1 + residual, 40000], dtype=dtype),
    )
    # Identity bases make each update the product of the two trainable scales.
    x = jnp.ones(2, dtype=jnp.float16)
    expected = jnp.array([residual, 40000], dtype=x.dtype)
    assert jnp.array_equal(layer(x), expected)
    merged = mxft.merge_vera(layer)
    assert merged.weight.dtype == weight.dtype
    assert jnp.array_equal(merged(x), expected)


def test_fp16_zero_output_scale_preserves_identity_and_first_gradient():
    base = eqx.nn.Linear(1, 1, use_bias=False, key=jr.key(1), dtype=jnp.float16)
    layer = mxft.VeRALinear(
        eqx.tree_at(lambda m: m.weight, base, jnp.ones_like(base.weight)),
        rank=1,
        key=jr.key(2),
        vera_A=jnp.array([[128]], dtype=jnp.float16),
        vera_B=jnp.array([[2**-12]], dtype=jnp.float16),
        input_scale_init=1024,
    )
    # A*x in the forward pass and A*input_scale during the fold both exceed
    # FP16, but output_scale is zero and its derivative is exactly 2**14.
    x = jnp.array([512], dtype=jnp.float16)
    result, grad = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m(x)[0]))(layer)
    assert result.dtype == x.dtype
    assert result == 512
    assert grad.vera_output_scale[0] == 2**14
    assert grad.vera_input_scale[0] == 0
    assert layer.delta_weight().dtype == x.dtype
    assert mxft.merge_vera(layer)(x)[0] == 512
