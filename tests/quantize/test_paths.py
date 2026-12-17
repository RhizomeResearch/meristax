"""Tests for logical weight paths, activation wrapper detachment, value digests, and report JSON."""

from __future__ import annotations

import dataclasses
import json
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
from meristax.core.layers._quantize import ActQuantized
from meristax.quantize._paths import (
    compute_model_value_digest,
    detach_act_quant,
    logical_path,
    physical_paths,
    planned_specs,
    reattach_act_quant,
)
from meristax.quantize._report import audit_health, to_finite_json
from meristax.vision.layers.attention import Attention
from support.random_models import random_module
from support.subprocesses import assert_succeeds, start_python

_W4 = lignax.presets.w4_per_channel
_W8 = lignax.presets.w8_per_channel
_A8 = lignax.presets.a8_dynamic_per_token


class _Pair(eqx.Module):
    fc1: Any
    fc2: Any

    def __init__(self, key: jax.Array):
        self.fc1 = eqx.nn.Linear(8, 8, key=key)
        self.fc2 = eqx.nn.Linear(8, 4, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.relu(self.fc1(x)))


@pytest.fixture(scope="module")
def pair() -> _Pair:
    return random_module(_Pair)


def _wrap_fc1(model: _Pair) -> _Pair:
    """Quantize the activations of one projection, so both path spellings coexist."""
    quantizer = lignax.DynamicQuantizer(spec=_A8)
    return eqx.tree_at(lambda m: m.fc1, model, ActQuantized(model.fc1, quantizer))


def _rule(pattern: str, spec: lignax.QSpec | None = None, **kwargs: Any) -> lignax.Rule:
    return lignax.Rule(pattern=pattern, spec=spec, skip=spec is None, **kwargs)


def test_logical_paths_ignore_activation_and_resolution_wrappers(pair: _Pair):
    plan = mxq.weight_plan(pair, _W8, min_in_features=1)
    model = _wrap_fc1(lignax.convert(lignax.prepare(pair, plan)))

    def _paths(tree: Any) -> set[str]:
        return {
            logical_path(tree, key_path)
            for key_path, _ in jtu.tree_leaves_with_path(tree)
        }

    expected = {
        f"{layer}.{leaf}"
        for layer in ("fc1", "fc2")
        for leaf in ("weight.values", "weight.scale", "bias")
    }
    assert _paths(model) == expected
    assert mxq.call_resolved(model, _paths, checkpoint=True) == expected
    assert physical_paths(model) == {
        f"fc1.{leaf}": f"fc1.layer.{leaf}"
        for leaf in ("weight.values", "weight.scale", "bias")
    }
    assert physical_paths(pair) == {}


def test_detached_activation_quantizers_reattach_unchanged():
    model = {
        "conv": random_module(partial(eqx.nn.Conv2d, 2, 4, 3)),
        "attn": random_module(partial(Attention, 8, 2)),
        "float": random_module(partial(eqx.nn.Linear, 4, 4)),
    }
    plan = mxq.activation_plan(model, _A8, include_conv_outputs=True)
    plan = dataclasses.replace(
        plan, sites=tuple(s for s in plan.sites if not s.path.startswith("float"))
    )
    wrapped = mxq.prepare_activations(model, plan)
    assert wrapped["conv"].output_quantizer is not None

    stripped, stashed = detach_act_quant(wrapped)
    assert isinstance(stripped["conv"], eqx.nn.Conv)
    assert isinstance(stripped["attn"].qkv, eqx.nn.Linear)
    assert wrapped["attn"].act_quant is not None
    assert eqx.tree_equal(stripped, model)
    assert eqx.tree_equal(reattach_act_quant(stripped, stashed), wrapped)

    root = wrapped["conv"]
    assert eqx.tree_equal(reattach_act_quant(*detach_act_quant(root)), root)
    assert detach_act_quant(model["attn"])[0] is model["attn"]


def test_weight_plans_from_before_and_after_wrapping_select_the_same_weights(
    pair: _Pair,
):
    wrapped = _wrap_fc1(pair)
    stripped, _ = detach_act_quant(wrapped)
    for source in (pair, wrapped):
        plan = mxq.weight_plan(source, _W4, min_in_features=1)
        specs = planned_specs(wrapped, stripped, plan)
        assert specs == {"fc1.weight": _W4, "fc2.weight": _W4}


@pytest.mark.parametrize(
    ("rules", "default", "expected"),
    [
        ((_rule("fc1.**"), _rule("**.weight", _W4)), None, {"fc2.weight": _W4}),
        (
            (_rule("fc1.layer.weight", _W8), _rule("fc2.weight", _W4)),
            None,
            {"fc1.weight": _W8, "fc2.weight": _W4},
        ),
        ((_rule("**.bias"),), _W4, {"fc1.weight": _W4, "fc2.weight": _W4}),
        (
            (_rule("fc2.weight", _W4), _rule("absent", _W8, allow_empty=True)),
            None,
            {"fc2.weight": _W4},
        ),
    ],
    ids=["skip", "mixed_spellings", "default", "allow_empty"],
)
def test_planned_specs_follow_the_rules_of_the_plan(
    rules: tuple[lignax.Rule, ...],
    default: lignax.QSpec | None,
    expected: dict[str, lignax.QSpec],
    pair: _Pair,
):
    wrapped = _wrap_fc1(pair)
    stripped, _ = detach_act_quant(wrapped)
    plan = lignax.QuantPlan(rules, default=default)
    assert planned_specs(wrapped, stripped, plan) == expected


@pytest.mark.parametrize("key", [0, "0", "a.b", "a*[b]"])
def test_planned_specs_find_unusual_dictionary_keys(key: Any):
    model = {key: random_module(partial(eqx.nn.Linear, 8, 8))}
    plan = mxq.weight_plan(model, _W8, min_in_features=1)
    assert list(planned_specs(model, model, plan).values()) == [_W8]


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        (
            (_rule("fc1.weight", _W4), _rule("fc1.layer.weight", _W8)),
            "different specs for 'fc1.weight'",
        ),
        (
            (_rule("fc1.weight"), _rule("**.weight", _W4)),
            "different specs for 'fc1.weight'",
        ),
        ((_rule("**.weight", _W4), _rule("absent", _W8)), r"rules \[1\] match no"),
        (
            (_rule("fc2.weight", dataclasses.replace(_W4, rounding="stochastic")),),
            r"stochastic rounding of 'fc2\.weight'",
        ),
        (
            (_rule("fc2.weight", lignax.presets.make_nf4(block_size=5)),),
            r"fc2\.weight",
        ),
    ],
    ids=["spec_conflict", "skip_conflict", "unused_rule", "stochastic", "layout"],
)
def test_plans_that_cannot_be_applied_are_rejected(
    rules: tuple[lignax.Rule, ...], message: str, pair: _Pair
):
    wrapped = _wrap_fc1(pair)
    stripped, _ = detach_act_quant(wrapped)
    with pytest.raises(ValueError, match=message):
        planned_specs(wrapped, stripped, lignax.QuantPlan(rules))


def _from_bits(bits: list[int], unsigned: str, dtype: str) -> jax.Array:
    """Build a *dtype* array from raw element bits, keeping 64-bit types at full width."""
    with jax.enable_x64(True):
        return jnp.asarray(np.array(bits, unsigned).view(jnp.dtype(dtype)))


@pytest.mark.parametrize(
    ("dtype", "unsigned", "bits", "equivalent"),
    [
        ("float32", "uint32", [0x80000000, 0x3F800000], [0x00000000, 0x3F800000]),
        ("float64", "uint64", [1 << 63, 1], [0, 1]),
        ("bfloat16", "uint16", [0x8000, 0x3F80], [0x0000, 0x3F80]),
        ("float4_e2m1fn", "uint8", [0x8, 0x2], [0x0, 0x2]),
        ("float32", "uint32", [0xFFC12345, 0x7F800001], [0x7FC00000, 0x7FC00000]),
        ("bfloat16", "uint16", [0xFFC1, 0x7F81], [0x7FC0, 0x7FC0]),
        ("int4", "uint8", [0xF1, 0x02], [0x01, 0x02]),
        ("uint2", "uint8", [0xFD, 0x02], [0x01, 0x02]),
    ],
)
def test_digest_ignores_zero_signs_nan_payloads_and_padding_bits(
    dtype: str, unsigned: str, bits: list[int], equivalent: list[int]
):
    digests = {
        compute_model_value_digest({"w": _from_bits(raw, unsigned, dtype)})
        for raw in (bits, equivalent)
    }
    assert len(digests) == 1


@pytest.mark.parametrize(
    ("dtype", "unsigned", "bits", "changed"),
    [
        ("bool", "uint8", [0, 1, 1], [0, 1, 0]),
        ("int2", "uint8", [0, 1, 2], [0, 1, 3]),
        ("uint4", "uint8", [0, 1, 7], [0, 1, 15]),
        ("float8_e8m0fnu", "uint8", [0, 127, 128], [0, 127, 0]),
        ("bfloat16", "uint16", [0, 1, 0x3F80], [0, 1, 0x3F81]),
        ("float32", "uint32", [0x0, 0x3F800000], [0x1, 0x3F800000]),
        ("int64", "uint64", [1, 5], [1, 5 + (1 << 40)]),
        ("float32", "uint32", [1, 2, 3], [2, 1, 3]),
    ],
    ids=[
        "bool",
        "int2",
        "uint4",
        "e8m0",
        "bfloat16",
        "subnormal",
        "int64_high_word",
        "permutation",
    ],
)
def test_digest_changes_with_any_value(
    dtype: str, unsigned: str, bits: list[int], changed: list[int]
):
    digests = {
        compute_model_value_digest({"w": _from_bits(raw, unsigned, dtype)})
        for raw in (bits, changed)
    }
    assert len(digests) == 2


def test_digest_depends_on_paths_shapes_dtypes_and_keys_but_not_on_wrappers(
    pair: _Pair,
):
    x = jnp.arange(6, dtype=jnp.int32)
    trees = [
        {"a": x, "b": x + 1},
        {"a": x + 1, "b": x},
        {"a": x.reshape(2, 3), "b": x + 1},
        {"a": x.reshape(3, 2), "b": x + 1},
        {"a": x.astype(jnp.uint32), "b": x + 1},
        {"a": jr.key(0), "b": x + 1},
        {"a": jr.key(1), "b": x + 1},
    ]
    assert len({compute_model_value_digest(tree) for tree in trees}) == len(trees)

    digests = {compute_model_value_digest(model) for model in (pair, _wrap_fc1(pair))}
    assert len(digests) == 1


@pytest.mark.parametrize("dtype", ["int2", "uint2", "int4", "float32"])
def test_digest_does_not_depend_on_the_device(dtype: str):
    values = np.random.default_rng(0).integers(0, 2, (12, 8))
    tree = {"w": jax.device_put(values.astype(dtype), jax.devices("cpu")[0])}
    digest = compute_model_value_digest(tree)
    assert compute_model_value_digest(tree, device=jax.devices()[0]) == digest


def test_digest_does_not_depend_on_sharding():
    script = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from meristax.quantize._paths import compute_model_value_digest

mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("a", "b"))
tree = {
    "f": jax.random.normal(jax.random.key(0), (8, 6)),
    "i": jnp.arange(32, dtype=jnp.int8).reshape(4, 8).astype(jnp.int4),
}
expected = compute_model_value_digest(tree)
for spec in (PartitionSpec("a", "b"), PartitionSpec(("a", "b")), PartitionSpec()):
    tree["i"] = jax.device_put(tree["i"], NamedSharding(mesh, spec))
    tree["f"] = jax.device_put(tree["f"], NamedSharding(mesh, PartitionSpec("b")))
    assert compute_model_value_digest(tree) == expected, spec

# The value hash for adapters must also preserve row order on an explicit mesh,
# even when chunks cut across both tile boundaries and replicas.
import dataclasses
import lignax
from meristax import _safetensors
from meristax.core import _quantize

mesh = jax.make_mesh((2, 2), ("a", "b"))
data = np.random.default_rng(42).normal(size=(24, 16)).astype(np.float32)
spec = dataclasses.replace(lignax.presets.w4_per_channel, range=lignax.AbsMax())
q = lignax.quantize(jnp.asarray(data), spec)
expected = b"".join(_quantize.iter_quantized_bytes(q, include_values=True))
_safetensors._HOST_CHUNK_BYTES = 5 * data.shape[1]
with jax.set_mesh(mesh):
    for spec in (PartitionSpec("a", "b"), PartitionSpec("b")):
        codes = jax.device_put(q.values, NamedSharding(mesh, spec))
        scale = jax.device_put(q.scale, NamedSharding(mesh, PartitionSpec("a")))
        sharded = dataclasses.replace(q, values=codes, scale=scale)
        for table in (sharded, sharded.pack()):
            actual = _quantize.iter_quantized_bytes(table, include_values=True)
            assert b"".join(actual) == expected, spec
"""
    assert_succeeds(start_python(script, devices=4))


@dataclasses.dataclass(frozen=True)
class _Entry:
    path: str
    values: Any


def test_reports_convert_to_plain_json_values():
    report = {
        "entries": (
            _Entry("fc1", jnp.float32(0.5)),
            _Entry("fc2", np.array([1, 2], np.int32)),
        ),
        "count": np.int64(3),
        "done": np.bool_(True),
        "note": None,
    }
    expected = {
        "entries": [{"path": "fc1", "values": 0.5}, {"path": "fc2", "values": [1, 2]}],
        "count": 3,
        "done": True,
        "note": None,
    }
    assert json.loads(json.dumps(to_finite_json(report))) == expected


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (jnp.float32(jnp.nan), ValueError, r"report\['entry'\]\.values is nan"),
        (np.array([1.0, -np.inf]), ValueError, r"values\[1\] is -inf"),
        ({1: 2.0}, TypeError, "non-string key 1"),
        (object(), TypeError, "type object"),
    ],
)
def test_reports_reject_values_json_cannot_hold(
    value: Any, error: type[Exception], message: str
):
    with pytest.raises(error, match=message):
        to_finite_json({"entry": _Entry("fc1", value)})


def test_audit_returns_finite_python_scalars_and_rejects_broken_scales():
    weight = jnp.array([[1.0, -7.0], [0.5, 3.5]], jnp.float32)
    healthy = lignax.quantize(weight, dataclasses.replace(_W4, range=lignax.AbsMax()))
    broken = lignax.StaticQuantizer(
        scale=jnp.float32(jnp.inf),
        zero_point=None,
        global_scale=None,
        spec=lignax.presets.a8_static_per_tensor,
    )

    summary = audit_health({"weight": healthy})
    # Narrow int4 maps each row maximum (7 and 3.5) to code 7, reached once per row.
    assert summary["scale_min"] == pytest.approx(0.5)
    assert summary["scale_max"] == pytest.approx(1.0)
    assert summary["nonfinite_scale_count"] == 0
    assert summary["per_leaf"]["weight"]["saturation_fraction"] == pytest.approx(0.5)

    json.dumps(summary, allow_nan=False)

    with pytest.raises(ValueError, match="scales of act are not finite"):
        audit_health({"weight": healthy, "act": broken})


def test_audit_counts_the_2_bit_codes_of_small_weights():
    """A compiled program that counts 2-bit codes can read them wrongly on CUDA."""
    values = np.random.default_rng(0).normal(size=(12, 8))
    encoding = dataclasses.replace(_W4.encoding, format=lignax.formats.get("ternary"))
    spec = dataclasses.replace(_W4, encoding=encoding, range=lignax.AbsMax())
    quantized = lignax.quantize(jnp.asarray(values, jnp.float32), spec)
    # The largest code is 1, for what is above half of the largest value of a row.
    saturated = np.abs(values) > np.abs(values).max(axis=1, keepdims=True) / 2
    entry = audit_health({"weight": quantized})["per_leaf"]["weight"]
    assert entry["saturation_fraction"] == pytest.approx(saturated.mean())
