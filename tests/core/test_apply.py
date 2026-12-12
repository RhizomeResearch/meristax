"""Tests for meristax.core.layers._apply: key routing to replaced vector layers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.core.layers._apply import (
    _apply_linear,
    _apply_module_last_dim,
    _call_vector_module,
    _layer_compute_dtype,
)
from support.jaxpr import assert_prng_free_jaxpr


class _NoiseLayer(eqx.Module):
    """A vector layer that asks its host for a key and adds noise drawn from it."""

    _needs_key = True

    def __call__(self, x, *, key=None, inference=None):
        if inference is True:
            return x
        if key is None:
            raise ValueError("no key")
        return x + jr.normal(key, x.shape)


@pytest.mark.parametrize("apply", (_apply_linear, _apply_module_last_dim))
def test_layers_that_need_a_key_get_one_per_vector_from_their_call_site(apply):
    x = jr.normal(jr.PRNGKey(0), (2, 3, 4))
    key = jr.PRNGKey(1)

    output = apply(_NoiseLayer(), x, key=key, inference=False, site=2)

    # One key per vector, split from the key folded with 2**30 + site.
    vector_keys = jr.split(jr.fold_in(key, 2**30 + 2), 6)
    noise = jax.vmap(lambda k: jr.normal(k, (4,)))(vector_keys).reshape(x.shape)
    assert jnp.array_equal(output, x + noise)
    assert not jnp.array_equal(
        output, apply(_NoiseLayer(), x, key=key, inference=False, site=3)
    )
    assert jnp.array_equal(apply(_NoiseLayer(), x, key=None, inference=True), x)
    assert_prng_free_jaxpr(
        lambda v, k: apply(_NoiseLayer(), v, key=k, inference=True), x, key
    )
    with pytest.raises(ValueError, match="no key"):
        apply(_NoiseLayer(), x, key=None, inference=False)


def test_call_vector_module_and_layer_compute_dtype_across_wrappers():
    import lignax

    import meristax.finetune as mxft
    import meristax.quantize as mxq

    linear = eqx.nn.Linear(8, 8, use_bias=False, key=jr.PRNGKey(0))
    x = jr.normal(jr.PRNGKey(1), (8,))
    assert jnp.array_equal(_call_vector_module(linear, x), linear(x))
    assert jnp.array_equal(
        _call_vector_module(_NoiseLayer(), x, key=None, inference=True), x
    )

    # Plain float32 and bfloat16.
    assert _layer_compute_dtype(linear) == jnp.float32
    linear_bf16 = eqx.tree_at(
        lambda m: m.weight, linear, linear.weight.astype(jnp.bfloat16)
    )
    assert _layer_compute_dtype(linear_bf16) == jnp.bfloat16

    class _Holder(eqx.Module):
        fc: eqx.nn.Linear

    holder = _Holder(linear_bf16)

    # PEFT LoRA wrapper around bfloat16 Linear.
    lora_holder = mxft.apply_lora(
        holder,
        mxft.LoRAConfig(rank=2, alpha=4.0, target=mxft.TargetSpec(include=("fc",))),
        key=jr.PRNGKey(2),
    )
    assert _layer_compute_dtype(lora_holder.fc) == jnp.bfloat16

    # Design 03 QArray, FakeQuantized, _FixedCodes, and _ResolvedLayer.
    plan = mxq.weight_plan(holder, lignax.presets.w8_per_channel, min_in_features=4)
    fq_holder = lignax.prepare(holder, plan, compute_dtype=jnp.bfloat16)
    assert _layer_compute_dtype(fq_holder.fc) == jnp.bfloat16

    q_holder = lignax.convert(fq_holder)
    assert _layer_compute_dtype(q_holder.fc) == jnp.bfloat16

    fixed = mxq.prepare_fixed_codes(q_holder)
    assert _layer_compute_dtype(fixed.fc) == jnp.bfloat16

    resolved_dtype = None

    def inspect_resolved(m):
        nonlocal resolved_dtype
        resolved_dtype = _layer_compute_dtype(m.fc)
        return jnp.zeros(())

    mxq.call_resolved(q_holder, inspect_resolved, checkpoint=True)
    assert resolved_dtype == jnp.bfloat16
