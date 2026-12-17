"""Traversal and replacement contracts for PEFT injection and wrapper mapping."""

from collections import UserDict
from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.finetune.peft.base import map_wrappers


class Wrapper(eqx.Module):
    value: Any
    name: str = eqx.field(static=True)


def test_wrapper_mapping_stops_at_outer_matches_and_preserves_other_leaves():
    array = jnp.ones(2)
    inner = Wrapper(array, "inner")
    model = {"a": Wrapper(inner, "outer"), "b": [Wrapper(array, "sibling"), array]}
    calls = []

    def unwrap(module):
        calls.append(module.name)
        return module.value

    mapped = map_wrappers(model, Wrapper, unwrap)
    assert calls == ["outer", "sibling"]
    assert eqx.tree_equal(mapped["a"], inner)
    assert mapped["a"].value is array
    assert mapped["b"][0] is mapped["b"][1] is array
    assert model["a"].value is inner
    assert map_wrappers(inner, Wrapper, unwrap) is array


def test_wrapper_mapping_empty_selection_preserves_identity():
    model = {"a": jnp.ones(2), "b": None}
    assert (
        map_wrappers(model, Wrapper, lambda _: pytest.fail("unexpected match")) is model
    )


def test_wrapper_mapping_callback_failure_order():
    calls = []

    def replace(module):
        calls.append(module.name)
        if module.name == "b":
            raise ValueError("callback failed")
        return module.value

    with pytest.raises(ValueError, match="callback failed"):
        map_wrappers(tuple(Wrapper(None, name) for name in "abc"), Wrapper, replace)
    assert calls == ["a", "b"]


@jax.tree_util.register_pytree_with_keys_class
class _LayerMap(UserDict):
    def tree_flatten_with_keys(self):
        items = tuple((jax.tree_util.DictKey(k), v) for k, v in self.items())
        return items, tuple(self)

    @classmethod
    def tree_unflatten(cls, keys, values):
        return cls(zip(keys, values, strict=True))


@pytest.mark.parametrize(
    ("apply", "config"),
    [
        (mxft.apply_lora, mxft.LoRAConfig(rank=2)),
        (mxft.apply_lora_fa, mxft.LoRAFAConfig(rank=2, A_init="gaussian")),
        (mxft.apply_dora, mxft.DoRAConfig(rank=2)),
    ],
)
def test_injection_keeps_tied_weights_and_per_path_keys(apply, config, monkeypatch):
    config = replace(
        config,
        target=mxft.TargetSpec(predicate=mxft.is_linear, exclude=("spare",)),
    )
    linear = eqx.nn.Linear(8, 8, key=jr.key(1))
    existing = apply(linear, config, key=jr.key(2))
    model = _LayerMap({"b": (linear, linear), "a": existing, "spare": linear})
    calls = 0
    tree_at = eqx.tree_at

    def counted(where, tree, *args, **kwargs):
        nonlocal calls
        calls += isinstance(tree, _LayerMap)
        return tree_at(where, tree, *args, **kwargs)

    monkeypatch.setattr(eqx, "tree_at", counted)
    key = jr.key(3)
    updated = apply(model, config, key=key)
    assert calls <= 1
    assert updated["a"].lora_A is existing.lora_A
    assert updated["spare"].weight is linear.weight
    # The first sorted path is already wrapped and still consumes its subkey.
    for layer, subkey in zip(updated["b"], jr.split(key, 3)[1:], strict=True):
        assert layer.base.weight is linear.weight
        if isinstance(config, mxft.LoRAFAConfig):
            expected = jr.normal(subkey, (2, 8)) / jnp.sqrt(8)
        else:
            bound = jnp.sqrt(6 / 8)
            expected = jr.uniform(
                jr.split(subkey)[0], (2, 8), minval=-bound, maxval=bound
            )
        assert jnp.allclose(layer.lora_A, expected)
