"""Tests for ``meristax.quantize._cloq``."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest
from lignax.ptq import InputStats

import meristax.quantize as mxq
from meristax.core._quantize import is_act_quant_wrapper
from meristax.finetune import load_delta, save_delta
from meristax.finetune.config import TargetSpec
from meristax.finetune.peft.lora import (
    LoRAConfig,
    LoRALinear,
    LoRAMergedLinear,
    RsLoRAConfig,
    strip_lora,
)
from meristax.quantize import _cloq
from meristax.quantize._cloq import apply_cloq
from meristax.quantize._configs import WeightPTQConfig
from meristax.quantize._input_stats import (
    InputStatsBundle,
    SiteInputStats,
    StatsCollectionReport,
)
from meristax.quantize._paths import compute_model_value_digest
from meristax.quantize._ptq import quantize_weights
from meristax.serialization import from_pretrained, save_model
from meristax.vision.models import VisionTransformer
from support.quantized import assert_same_arrays
from support.random_models import normal, random_module
from support.subprocesses import assert_succeeds, start_python

_DIM = 12
_W4 = lignax.presets.w4_per_channel
_W2 = dataclasses.replace(
    _W4, encoding=dataclasses.replace(_W4.encoding, format=lignax.IntFormat(bits=2))
)
_NF4 = lignax.presets.make_nf4(block_size=4)


def _correlated_inputs(features: int, *, seed: int = 0) -> np.ndarray:
    """Draw vectors whose components differ in scale and depend on each other."""
    mixing = normal(features, features, seed=seed + 1)
    scales = np.geomspace(3, 0.1, features, dtype=np.float32)
    return np.asarray(normal(96, features, seed=seed)) @ (np.asarray(mixing) * scales)


def _linear(in_features: int, out_features: int, *, seed: int = 0) -> eqx.nn.Linear:
    build = partial(eqx.nn.Linear, in_features, out_features)
    return random_module(build, scale=1.0, seed=seed)


def _plan(*patterns: str, spec: lignax.QSpec = _W4) -> lignax.QuantPlan:
    return lignax.QuantPlan(rules=tuple(lignax.Rule(p, spec=spec) for p in patterns))


def _target(*include: str) -> TargetSpec:
    return TargetSpec(include=include)


def _bundle(model: Any, inputs: Mapping[str, np.ndarray]) -> InputStatsBundle:
    """Describe *inputs* by weight path, as if they had been collected on *model*."""
    return InputStatsBundle(
        model_digest=compute_model_value_digest(model),
        stats_requested=frozenset({"hessian_full"}),
        shared_groups=(),
        bridges=(),
        sites={
            path: SiteInputStats(
                InputStats.observe(jnp.asarray(x)), None, None, None, None
            )
            for path, x in inputs.items()
        },
        deq_stats={},
        report=StatsCollectionReport(sites={}, deq_stats={}, num_waves=1),
    )


def _whitening(x: np.ndarray, percdamp: float = 0.01) -> np.ndarray:
    """Return ``H^(1/2)`` of the damped second moment, zero for inputs that are always zero."""
    x = x.astype(np.float64)
    hessian = x.T @ x / len(x)
    active = np.diag(hessian) > 0
    damping = percdamp * np.mean(np.diag(hessian)[active])
    values, vectors = np.linalg.eigh(hessian[np.ix_(active, active)])
    root = np.zeros_like(hessian)
    root[np.ix_(active, active)] = (vectors * np.sqrt(values + damping)) @ vectors.T
    return root


def _base_error(weight: Any, adapted: Any) -> np.ndarray:
    return np.asarray(weight, np.float64) - np.asarray(
        adapted.base.weight.dequantize(jnp.float32)
    )


def _assert_optimal(
    weight: Any, adapted: LoRALinear, root: np.ndarray, rows: Any = slice(None)
) -> None:
    """Compare with the smallest error that any matrix of this rank leaves.

    By the Eckart-Young theorem, it is the norm of the remaining singular values.
    """
    residual, delta = _base_error(weight, adapted), np.asarray(adapted.delta_weight())
    if adapted.fan_in_fan_out:
        residual, delta = residual.T, delta.T
    singular_values = np.linalg.svd(residual[rows] @ root, compute_uv=False)
    smallest = np.linalg.norm(singular_values[adapted.rank :])
    error = np.linalg.norm((residual - delta)[rows] @ root)
    assert error == pytest.approx(smallest, rel=1e-3)
    assert smallest < 0.9 * np.linalg.norm(singular_values)


class _TransposedLinear(eqx.Module):
    """Linear layer with its weight stored as ``(in_features, out_features)``."""

    weight: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return x @ self.weight


@pytest.mark.parametrize(
    ("base_method", "spec"),
    [("gptq", _W4), ("rtn", _W4), ("rtn", _NF4), ("rtn", _W2)],
    ids=["gptq", "rtn", "rtn_nf4", "rtn_int2"],
)
@pytest.mark.parametrize(
    "config",
    [
        LoRAConfig(rank=3, alpha=3.0, target=_target("weight")),
        RsLoRAConfig(rank=3, alpha=20.0, target=_target("weight")),
        RsLoRAConfig(rank=3, alpha=20.0, target=_target("weight"), fan_in_fan_out=True),
    ],
    ids=["lora", "rslora", "fan_in_fan_out"],
)
def test_adapter_minimizes_output_error_on_calibration_data(
    config: LoRAConfig, base_method: Any, spec: lignax.QSpec
):
    weight = np.array(normal(8, _DIM))
    # Such inputs must not take up rank, however large the errors of their weights.
    dead = [2, 7]
    weight[:, dead] *= 50
    x = _correlated_inputs(_DIM)
    x[:, dead] = 0
    model = _linear(_DIM, 8)
    if config.fan_in_fan_out:
        weight, model = weight.T, _TransposedLinear(jnp.zeros((_DIM, 8)))
    model = eqx.tree_at(lambda m: m.weight, model, jnp.asarray(weight))
    adapted, report = apply_cloq(
        model,
        _plan("weight", spec=spec),
        config,
        stats=_bundle(model, {"weight": x}),
        base_method=base_method,
        percdamp=0.02,
        svd="full",
    )
    root = _whitening(x, percdamp=0.02)
    _assert_optimal(weight, adapted, root)
    np.testing.assert_array_equal(adapted.lora_A[:, dead], 0)

    (entry,) = report.leaves.values()
    residual = _base_error(weight, adapted)
    delta = np.asarray(adapted.delta_weight())
    relative_residual = np.linalg.norm(residual) / np.linalg.norm(weight)
    if config.fan_in_fan_out:
        residual, delta = residual.T, delta.T
    second_moments = np.mean(np.delete(x, dead, axis=1) ** 2, axis=0)
    assert entry.damping_applied == pytest.approx(
        0.02 * second_moments.mean(), rel=1e-4
    )
    assert entry.relative_base_residual == pytest.approx(relative_residual, rel=1e-3)
    # Unlike the objective, the reported errors do not include the damping.
    for norm, error in (
        (entry.whitened_residual_norm, residual),
        (entry.whitened_error_norm, residual - delta),
    ):
        assert norm == pytest.approx(
            np.sqrt(np.square(x @ error.T).sum(1).mean()), rel=1e-3
        )
    assert entry.lora_A_max_abs == float(jnp.max(jnp.abs(adapted.lora_A)))
    assert entry.lora_B_max_abs == float(jnp.max(jnp.abs(adapted.lora_B)))
    assert json.loads(json.dumps(report.to_dict()))["leaves"].keys() == {"weight"}


@pytest.mark.parametrize(
    ("scale", "dtype"),
    [
        (1.0, jnp.bfloat16),
        (1e-16, jnp.float32),
        (1e20, jnp.float32),
        (0.0, jnp.float16),
    ],
)
def test_report_measures_the_stored_factors_across_weight_scales(
    scale: float, dtype: Any
):
    model = _linear(_DIM, 8)
    model = eqx.tree_at(lambda m: m.weight, model, model.weight * scale)
    x = _correlated_inputs(_DIM)
    adapted, report = apply_cloq(
        model,
        _plan("weight"),
        _WEIGHT_CONFIG,
        base_method="rtn",
        stats=_bundle(model, {"weight": x}),
        svd="full",
        compute_dtype=dtype,
    )
    entry = report.leaves["weight"]
    weight = np.asarray(model.weight, np.float64)
    residual = weight - np.asarray(adapted.base.weight.dequantize(), np.float64)
    a, b = (
        np.asarray(adapted.lora_A, np.float64),
        np.asarray(adapted.lora_B, np.float64),
    )
    assert entry.lora_A_max_abs == np.max(np.abs(a))
    assert entry.lora_B_max_abs == np.max(np.abs(b))
    ratio = np.linalg.norm(residual) / np.linalg.norm(weight) if scale else 0.0
    assert entry.relative_base_residual == pytest.approx(ratio, rel=1e-5, abs=0)
    for norm, error in (
        (entry.whitened_residual_norm, residual),
        (entry.whitened_error_norm, residual - adapted.scaling * b @ a),
    ):
        expected = np.linalg.norm(x @ error.T) / np.sqrt(len(x))
        assert norm == pytest.approx(expected, rel=5e-5, abs=0)


@pytest.mark.parametrize("svd", ["lowrank", "full"])
def test_projection_segments_keep_the_other_rows_of_a_fused_projection(svd: Any):
    """Only the rows of queries and values count, and may change."""

    class _Attention(eqx.Module):
        qkv: eqx.nn.Linear

    class _Host(eqx.Module):
        attn: _Attention

    # Wide enough for the randomized SVD, with errors that a few directions dominate.
    dim = 16
    x = _correlated_inputs(dim) * np.geomspace(1, 1e-3, dim, dtype=np.float32)
    model = _Host(_Attention(_linear(dim, 3 * dim)))
    target = TargetSpec(
        tags_any=("attention.q", "attention.v"), target_kind="projection_segment"
    )
    adapted, _ = apply_cloq(
        model,
        _plan("attn.qkv.weight"),
        RsLoRAConfig(rank=4, alpha=8.0, target=target),
        stats=_bundle(model, {"attn.qkv.weight": x}),
        svd=svd,
        key=jax.random.key(1) if svd == "lowrank" else None,
    )
    qkv = adapted.attn.qkv
    assert isinstance(qkv, LoRAMergedLinear)
    np.testing.assert_array_equal(qkv.lora_B[dim : 2 * dim], 0)
    rows = np.r_[:dim, 2 * dim : 3 * dim]
    _assert_optimal(model.attn.qkv.weight, qkv, _whitening(x), rows)


class _Block(eqx.Module):
    """Residual block whose first two projections share their input."""

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    proj: eqx.nn.Linear

    def __init__(self, seed: int):
        self.q, self.k, self.proj = (
            _linear(_DIM, _DIM, seed=3 * seed + i) for i in range(3)
        )

    def hidden(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(jax.vmap(self.q)(x) * jax.vmap(self.k)(x))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(self.proj)(self.hidden(x))


class _Model(eqx.Module):
    blocks: tuple[_Block, ...]
    head: eqx.nn.Linear

    def __init__(self):
        self.blocks = (_Block(0), _Block(1))
        self.head = _linear(_DIM, 4, seed=9)

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        return jax.vmap(self.head)(x)


@eqx.filter_jit
def _forward(model: eqx.Module, x: jax.Array) -> jax.Array:
    return jax.vmap(model)(x)


_BATCHES = [
    jnp.asarray(_correlated_inputs(_DIM, seed=seed).reshape(8, 12, _DIM))
    for seed in (20, 30)
]
_BLOCK_CONFIG = LoRAConfig(rank=3, target=_target("blocks.*.weight"))


def test_layers_are_fitted_in_order_with_one_factorization_per_shared_input(
    monkeypatch: pytest.MonkeyPatch,
):
    factored = []
    factor_hessian = _cloq.factor_hessian

    def _count(hessian: jax.Array, **kwargs: Any) -> Any:
        factored.append(hessian.shape)
        return factor_hessian(hessian, **kwargs)

    monkeypatch.setattr(_cloq, "factor_hessian", _count)
    model = _Model()
    plan = _plan("blocks.**.weight", "head.weight")
    adapted, report = apply_cloq(
        model, plan, _BLOCK_CONFIG, fn=_forward, batches=_BATCHES, svd="full"
    )
    # ``q`` and ``k`` of each block share one, next to ``proj`` and the head.
    assert len(factored) == 5
    assert report.base_mode == "float_quantized"
    assert len(report.leaves) == 6

    # The planned head is outside of the target, and is only quantized.
    assert isinstance(adapted.head, eqx.nn.Linear)
    assert isinstance(adapted.head.weight, lignax.QArray)

    # The last block was observed before its own weights were quantized, but after those
    # of the block before it.
    base = strip_lora(adapted)
    hidden = jnp.concatenate([jnp.reshape(x, (-1, _DIM)) for x in _BATCHES])
    float_base = jax.tree.map(
        lambda leaf: leaf.dequantize() if isinstance(leaf, lignax.QArray) else leaf,
        base,
        is_leaf=lambda leaf: isinstance(leaf, lignax.QArray),
    )
    hidden = float_base.blocks[0](hidden)
    _assert_optimal(
        model.blocks[1].q.weight, adapted.blocks[1].q, _whitening(np.asarray(hidden))
    )
    hidden = model.blocks[1].hidden(hidden)
    _assert_optimal(
        model.blocks[1].proj.weight,
        adapted.blocks[1].proj,
        _whitening(np.asarray(hidden)),
    )

    # Starting from the quantized model gives the same adapters, but for those whose inputs
    # depend on other weights of the same block.
    from_base, report = apply_cloq(
        model,
        plan,
        _BLOCK_CONFIG,
        fn=_forward,
        batches=_BATCHES,
        quantized_base=base,
        svd="full",
    )
    assert report.base_mode == "quantized_base"
    assert_same_arrays(strip_lora(from_base), base)
    for block, expected in zip(from_base.blocks, adapted.blocks, strict=True):
        for name in ("q", "k"):
            np.testing.assert_allclose(
                getattr(block, name).delta_weight(),
                getattr(expected, name).delta_weight(),
                rtol=1e-3,
                atol=1e-4,
            )


def test_plan_matches_before_and_after_preparing_activations():
    model = _Model()
    activations = mxq.activation_plan(model, lignax.presets.a8_dynamic_per_token)
    wrapped = mxq.prepare_activations(model, activations)
    config = LoRAConfig(rank=3, target=TargetSpec(include=("blocks.*.q.*weight",)))

    def _apply(model: Any, plan: lignax.QuantPlan) -> Any:
        inputs = {f"blocks.{i}.q.weight": _correlated_inputs(_DIM) for i in (0, 1)}
        stats = _bundle(model, inputs)
        return apply_cloq(model, plan, config, stats=stats, svd="full")

    expected, _ = _apply(model, _plan("blocks.*.q.weight"))
    for pattern in ("blocks.*.q.weight", "blocks.*.q.layer.weight"):
        adapted, report = _apply(wrapped, _plan(pattern))
        assert is_act_quant_wrapper(adapted.blocks[0].q)
        assert isinstance(adapted.blocks[0].q.layer, LoRALinear)
        assert_same_arrays(mxq.strip_activations(adapted), expected, rtol=1e-6)
        assert_same_arrays(adapted.blocks[0].proj, wrapped.blocks[0].proj)
        entry = report.leaves["blocks.0.q.weight"]
        assert entry.physical_path == "blocks.0.q.layer.weight"


def test_unplanned_targets_get_standard_adapters_on_the_device():
    model = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_array(leaf) else leaf, _Model()
    )
    device = jax.devices()[0]
    adapted, report = apply_cloq(
        model,
        _plan("blocks.0.q.weight"),
        LoRAConfig(rank=3, target=_target("blocks.0.q.weight", "head.weight")),
        stats=_bundle(model, {"blocks.0.q.weight": _correlated_inputs(_DIM)}),
        svd="full",
        device=device,
        key=jax.random.key(0),
    )
    assert report.leaves.keys() == {"blocks.0.q.weight"}
    calibrated = adapted.blocks[0].q
    assert calibrated.base.weight.compute_dtype == "bfloat16"
    assert calibrated.lora_A.dtype == calibrated.lora_B.dtype == jnp.bfloat16
    assert eqx.is_array(adapted.head.base.weight)
    assert adapted.head.metadata == ()
    np.testing.assert_array_equal(adapted.head.lora_B, 0)
    for leaf in jax.tree.leaves(adapted):
        if eqx.is_array(leaf):
            assert leaf.committed and leaf.devices() == {device}


def test_result_is_saved_as_a_quantized_base_and_a_delta(tmp_path: Path):
    settings = {
        "img_size": 16,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": [4],
        "depths": [1],
        "num_classes": 4,
    }
    model = random_module(partial(VisionTransformer, **settings))
    path = "blocks.0.blocks.0.attn.qkv.weight"
    adapted, _ = apply_cloq(
        model,
        _plan(path),
        LoRAConfig(rank=4, target=TargetSpec(tags_any=("attention.qkv",))),
        stats=_bundle(model, {path: _correlated_inputs(settings["dim"])}),
        svd="full",
    )
    base = strip_lora(adapted)
    save_model(tmp_path / "base", base, settings)
    bundle = save_delta(adapted, tmp_path / "delta", base_model=base)
    (entry,) = bundle.adapter_config["entries"]
    assert dict(entry["metadata"]) == {
        "method": "cloq",
        "cloq_base_method": "gptq",
        "cloq_percdamp": "0.01",
        "cloq_svd": "full",
    }
    assert bundle.metadata["calibration_artifact_references"] == ()

    restored = load_delta(from_pretrained(tmp_path / "base"), tmp_path / "delta")
    # A loaded model is in inference mode, so only the leaves are the same.
    assert_same_arrays(jax.tree.leaves(restored), jax.tree.leaves(adapted))


_MULTIDEVICE = """
import equinox as eqx
import jax
import lignax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.quantize import _cloq
from meristax.quantize._cloq import apply_cloq
from meristax.quantize._input_stats import collect_input_stats

model = eqx.nn.Linear(16, 16, key=jax.random.key(0))
x = np.random.default_rng(0).normal(size=(64, 16)).astype(np.float32)
fn = eqx.filter_jit(lambda model, x: jax.vmap(model)(x))
plan = mxq.weight_plan(model, lignax.presets.make_nf4(block_size=16), min_in_features=1)
lora = mxft.LoRAConfig(rank=3, target=mxft.TargetSpec(include=("weight",)))

def calibrated(base_method):
    def apply(model, **kwargs):
        stats = collect_input_stats(model, fn, [x])
        return apply_cloq(
            model, plan, lora, stats=stats, base_method=base_method, svd="full", **kwargs
        )[0]
    return apply

def uncalibrated(model, **kwargs):
    return mxq.apply_loftq(model, plan, lora, svd="full", **kwargs)

# The axes of this mesh are part of the array types.
mesh = jax.make_mesh((2,), ("model",))
def place(leaf):
    spec = P("model", *(None,) * (leaf.ndim - 1))
    return jax.device_put(leaf, NamedSharding(mesh, spec))
sharded = jax.tree.map(place, model)
other_device = jax.devices()[1]

for apply in (calibrated("gptq"), uncalibrated):
    expected = apply(model, key=jax.random.key(1))
    with jax.set_mesh(mesh):
        adapted = apply(sharded, key=jax.random.key(1))
    np.testing.assert_array_equal(
        adapted.base.weight.values, expected.base.weight.values
    )
    np.testing.assert_allclose(
        adapted.delta_weight(), expected.delta_weight(), atol=1e-4
    )
    assert adapted.base.weight.values.sharding == sharded.weight.sharding
    assert adapted.lora_A.sharding == NamedSharding(mesh, P())

# Rounding happens on the staging device too.
rounded_on = []
round_to_nearest = _cloq.round_to_nearest
def record(weight, *args, **kwargs):
    rounded_on.append(weight.devices())
    return round_to_nearest(weight, *args, **kwargs)
_cloq.round_to_nearest = record
calibrated("rtn")(model, device=other_device)
assert rounded_on == [{other_device}]
"""


def test_sharded_and_staged_weights_are_supported():
    assert_succeeds(start_python(_MULTIDEVICE, devices=2))


_WEIGHT_CONFIG = LoRAConfig(rank=3, target=_target("weight"))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"percdamp": 0.005}, "percdamp must be"),
        ({"percdamp": float("nan")}, "percdamp must be"),
        ({"svd": "lowrank"}, "requires key"),
        ({"base_method": "mse"}, "base_method must be"),
        ({"fn": _forward}, "together"),
        ({"fn": _forward, "batches": []}, "not both"),
        ({"stats": None}, "Pass either"),
    ],
)
def test_contradictory_settings_are_rejected(kwargs: dict[str, Any], message: str):
    model = _linear(_DIM, 16)
    stats = _bundle(model, {"weight": _correlated_inputs(_DIM)})
    kwargs = {"stats": stats, "svd": "full"} | kwargs
    with pytest.raises(ValueError, match=message):
        apply_cloq(model, _plan("weight"), _WEIGHT_CONFIG, **kwargs)


def test_unusable_statistics_are_rejected():
    model, x = _linear(_DIM, 16), _correlated_inputs(_DIM)

    def _apply(inputs: Mapping[str, np.ndarray], **kwargs: Any) -> Any:
        stats = _bundle(kwargs.pop("observed", model), inputs)
        return apply_cloq(
            model, _plan("weight"), _WEIGHT_CONFIG, stats=stats, svd="full", **kwargs
        )

    for inputs in ({}, {"weight": x[:0]}):
        with pytest.raises(ValueError, match="no observed Hessian.*weight"):
            _apply(inputs)
    with pytest.raises(ValueError, match="calibration input of weight is zero"):
        _apply({"weight": 0 * x})

    other = _linear(_DIM, 16, seed=1)
    with pytest.raises(ValueError, match="allow_stale=True"):
        _apply({"weight": x}, observed=other)
    _apply({"weight": x}, observed=other, allow_stale=True)

    # Tiny inputs need a large ``A``, which only some dtypes can represent.
    with pytest.raises(ValueError, match="float16 cannot represent"):
        _apply({"weight": 1e-12 * x}, compute_dtype="float16")


def test_base_that_does_not_match_the_model_and_plan_is_rejected():
    model, plan = _linear(_DIM, 16), _plan("weight")
    stats = _bundle(model, {"weight": _correlated_inputs(_DIM)})

    def _apply(base: Any, **kwargs: Any) -> Any:
        return apply_cloq(
            model,
            plan,
            _WEIGHT_CONFIG,
            stats=stats,
            quantized_base=base,
            svd="full",
            **kwargs,
        )

    def _quantize(model: Any, spec: lignax.QSpec) -> Any:
        config = WeightPTQConfig(method="rtn")
        return quantize_weights(model, _plan("weight", spec=spec), config=config)[0]

    base = _quantize(model, _W4)
    for mismatched in (model, _quantize(model, lignax.presets.w8_per_channel)):
        with pytest.raises(ValueError, match="disagree about the encoding of 'weight'"):
            _apply(mismatched)
    with pytest.raises(
        ValueError, match="other parameters than model, at bias, weight"
    ):
        _apply(_quantize(_linear(_DIM, 20), _W4))
    with pytest.raises(ValueError, match="unpack_tree"):
        _apply(lignax.pack_tree(base))
    for kwargs in ({"base_method": "rtn"}, {"compute_dtype": "float16"}):
        with pytest.raises(ValueError, match="no effect with quantized_base"):
            _apply(base, **kwargs)


@pytest.mark.parametrize(
    ("spec", "scale", "warns"),
    [
        (_W4, 1.0, False),
        (_W4, 3.0, True),
        # Rounding to 2 bits alone changes a weight by more than half of its norm.
        (_W2, 1.0, False),
        (_W2, 3.0, True),
    ],
)
def test_warns_if_the_base_comes_from_another_float_model(
    spec: lignax.QSpec, scale: float, warns: bool, log_messages: list[str]
):
    model, plan = _linear(_DIM, 16), _plan("weight", spec=spec)
    other = eqx.tree_at(lambda m: m.weight, model, scale * model.weight)
    base, _ = quantize_weights(other, plan, config=WeightPTQConfig(method="rtn"))
    _, report = apply_cloq(
        model,
        plan,
        _WEIGHT_CONFIG,
        stats=_bundle(model, {"weight": _correlated_inputs(_DIM)}),
        quantized_base=base,
        svd="full",
    )
    if spec is _W2:
        assert report.leaves["weight"].relative_base_residual > 0.5
    warning = re.compile("more than rounding explains.*scale migration", re.DOTALL)
    assert any(map(warning.search, log_messages)) is warns
