"""Model surgery preserves nested PyTree paths and excluded subtrees."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.training as mxt
from meristax.core.layers.dropout import DropPath, DropPathAdd


@pytest.mark.parametrize(
    ("layer_type", "setter"),
    (
        (eqx.nn.Dropout, mxt.set_dropout_rate),
        (DropPath, mxt.set_stochastic_depth_rate),
        (DropPathAdd, mxt.set_stochastic_depth_rate),
    ),
)
def test_probability_surgery_preserves_excluded_nested_subtree(layer_type, setter):
    model = {
        "encoder": (eqx.nn.Sequential([layer_type(0.2)]),),
        "head": {"dropout": layer_type(0.5)},
    }

    updated = setter(model, 0.4, exclude=("head",))

    assert updated["encoder"][0].layers[0].p == 0.4
    assert updated["head"]["dropout"].p == 0.5
    assert model["encoder"][0].layers[0].p == 0.2
    assert isinstance(updated["encoder"], tuple)
    assert isinstance(updated["encoder"][0].layers[0], layer_type)


_DROPOUT_WRAPPERS = {
    "lora": lambda m, rate: mxt.apply_lora(
        m,
        mxt.LoRAConfig(
            rank=2, dropout=rate, target=mxt.TargetSpec(predicate=mxt.is_linear)
        ),
        key=jr.PRNGKey(1),
    ),
    "lora_fa": lambda m, rate: mxt.apply_lora_fa(
        m,
        mxt.LoRAFAConfig(
            rank=2, dropout=rate, target=mxt.TargetSpec(predicate=mxt.is_linear)
        ),
        key=jr.PRNGKey(1),
    ),
    "dora": lambda m, rate: mxt.apply_dora(
        m,
        mxt.DoRAConfig(
            rank=2, dropout=rate, target=mxt.TargetSpec(predicate=mxt.is_linear)
        ),
        key=jr.PRNGKey(1),
    ),
}


@pytest.mark.parametrize("apply", _DROPOUT_WRAPPERS.values(), ids=_DROPOUT_WRAPPERS)
def test_disable_dropout_lets_hosts_that_drop_the_mode_evaluate_peft_wrappers(apply):
    # eqx.nn.MLP calls its layers without a key or mode.
    mlp = eqx.nn.MLP(4, 2, 8, 2, key=jr.PRNGKey(0))
    model = apply(mlp, 0.1)
    x = jnp.linspace(-1.0, 1.0, 4)

    evaluated = mxt.disable_dropout(model)

    with pytest.raises(ValueError, match="did not forward key"):
        model(x)
    assert jnp.allclose(evaluated(x), mxt.merge_peft(model)(x), atol=1e-5)
    assert eqx.tree_equal(evaluated, apply(mlp, 0.0))


# Every fine-tuning module with a dropout rate, and how to read that rate.
_DROPOUT_MODULES = {
    "mlp_head": (
        lambda: mxt.MLPHead(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "attention_pooling_head": (
        lambda: mxt.AttentionPoolingClassifierHead(
            4, 2, key=jr.PRNGKey(0), embed_dim=4, num_heads=1, dropout=0.1
        ),
        lambda m: m.dropout,
    ),
    "dense_feature_adapter": (
        lambda: mxt.DenseFeatureAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "bottleneck_adapter": (
        lambda: mxt.BottleneckAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "adapter_fusion": (
        lambda: mxt.AdapterFusion(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "prefix": (
        lambda: mxt.PrefixAttention(
            eqx.nn.Identity(), jnp.zeros((2, 1, 1, 4)), prefix_dropout=0.1
        ),
        lambda m: m.prefix_dropout,
    ),
    "prompt": (
        lambda: mxt.PromptedModel(
            eqx.nn.Identity(),
            (jnp.zeros((1, 4)),),
            mxt.VPTShallowConfig(num_tokens=1, prompt_dropout=0.1),
        ),
        lambda m: m.config.prompt_dropout,
    ),
}


@pytest.mark.parametrize(
    ("build", "rate_of"), _DROPOUT_MODULES.values(), ids=_DROPOUT_MODULES
)
def test_set_dropout_rate_reaches_every_training_dropout(build, rate_of):
    model = {"encoder": build(), "head": build()}

    updated = mxt.set_dropout_rate(model, 0.3, exclude=("head",))

    assert rate_of(updated["encoder"]) == 0.3
    assert rate_of(updated["head"]) == 0.1
    assert rate_of(mxt.disable_dropout(model)["encoder"]) == 0.0


@pytest.mark.parametrize("apply", _DROPOUT_WRAPPERS.values(), ids=_DROPOUT_WRAPPERS)
def test_set_dropout_rate_sets_peft_wrapper_dropout_outside_the_exclusion(apply):
    model = {
        "encoder": apply(eqx.nn.MLP(4, 2, 8, 1, key=jr.PRNGKey(0)), 0.1),
        "head": apply(eqx.nn.MLP(2, 2, 8, 1, key=jr.PRNGKey(2)), 0.1),
    }

    updated = mxt.set_dropout_rate(model, 0.3, exclude=("head",))

    assert [layer.dropout for layer in updated["encoder"].layers] == [0.3, 0.3]
    assert [layer.dropout for layer in updated["head"].layers] == [0.1, 0.1]
    assert [layer.dropout for layer in model["encoder"].layers] == [0.1, 0.1]
