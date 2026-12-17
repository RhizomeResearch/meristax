"""Tests for the frozen post-training quantization stage configurations."""

from __future__ import annotations

import copy
import dataclasses
import pickle
from pathlib import Path
from typing import Any

import lignax
import pytest

from meristax.quantize import ActivationPlan
from meristax.quantize._configs import (
    ActivationPTQConfig,
    MigrationConfig,
    MixedPrecisionConfig,
    ReconstructionConfig,
    WeightPTQConfig,
)

_W4 = lignax.presets.w4_per_channel
_A8 = lignax.presets.a8_static_per_tensor
_WEIGHT_PLAN = lignax.QuantPlan(rules=(lignax.Rule("*.weight", spec=_W4),))
_ACTIVATION_PLAN = ActivationPlan(sites=(), asymmetry="auto")

_CANDIDATES = {"w4": _W4, "keep_float": None}
_INT6 = dataclasses.replace(
    _W4, encoding=dataclasses.replace(_W4.encoding, format=lignax.IntFormat(bits=6))
)

_REQUIRED: dict[type, dict[str, Any]] = {
    MixedPrecisionConfig: {"candidates": _CANDIDATES, "avg_bits": 4.0},
    ActivationPTQConfig: {"spec": _A8},
}


def _make(config: type, **overrides: Any) -> Any:
    return config(**(_REQUIRED.get(config, {}) | overrides))


@pytest.mark.parametrize(
    ("config", "field", "value"),
    [
        (MigrationConfig, "method", "cle"),
        (MigrationConfig, "alpha", -0.1),
        (MigrationConfig, "alpha", 1.1),
        (MigrationConfig, "alpha", float("nan")),
        (MigrationConfig, "num_grid", 1),
        (MigrationConfig, "scale_min", 0.0),
        (MigrationConfig, "scale_max", 1e-4),
        (MigrationConfig, "scale_max", float("inf")),
        (MigrationConfig, "allow_empty", 1),
        (WeightPTQConfig, "spec", "w4"),
        (WeightPTQConfig, "method", "awq"),
        (WeightPTQConfig, "error_prop_alpha", 1.5),
        (WeightPTQConfig, "actorder", "static"),
        (WeightPTQConfig, "percdamp", 0.0),
        (WeightPTQConfig, "magr_alpha", -1e-4),
        (WeightPTQConfig, "magr_iters", 0),
        (WeightPTQConfig, "bias_correction", "always"),
        (WeightPTQConfig, "unobserved_weights", "ignore"),
        (WeightPTQConfig, "min_in_features", 0),
        (MixedPrecisionConfig, "metric", "fisher"),
        (MixedPrecisionConfig, "avg_bits", 0.0),
        (MixedPrecisionConfig, "allocator", "greedy"),
        (MixedPrecisionConfig, "candidate_filter", "blocks.*"),
        (MixedPrecisionConfig, "weight_config", "gptq"),
        (ReconstructionConfig, "loss", "kl"),
        (ReconstructionConfig, "num_steps", 0),
        (ReconstructionConfig, "num_steps", 10.0),
        (ReconstructionConfig, "micro_batch_size", True),
        (ReconstructionConfig, "scan_chunk", 0),
        (ReconstructionConfig, "lr", 0.0),
        (ReconstructionConfig, "reg_weight", -1.0),
        (ReconstructionConfig, "fim_rank", 0),
        (ReconstructionConfig, "non_sequential", "gptq"),
        (ReconstructionConfig, "max_host_cache_bytes", 0),
        (ReconstructionConfig, "memmap_dir", 3),
        (ActivationPTQConfig, "spec", None),
        (ActivationPTQConfig, "mode", "fixed"),
        (ActivationPTQConfig, "method", "entropy"),
        (ActivationPTQConfig, "percentile", 50.0),
        (ActivationPTQConfig, "percentile", 100.1),
        (ActivationPTQConfig, "percentile", float("nan")),
        (ActivationPTQConfig, "percentile", "99"),
        (ActivationPTQConfig, "num_candidates", 1),
        (ActivationPTQConfig, "num_candidates", 10.5),
        (ActivationPTQConfig, "max_histogram_channels", 0),
        (ActivationPTQConfig, "asymmetry", "never"),
    ],
)
def test_rejects_invalid_field_values(config: type, field: str, value: Any):
    with pytest.raises(ValueError, match=rf"{config.__name__}\.{field} must be"):
        _make(config, **{field: value})


@pytest.mark.parametrize(
    ("config", "overrides"),
    [
        (MigrationConfig, {"alpha": 0, "num_grid": 2}),
        (MigrationConfig, {"alpha": 1.0, "scale_min": 1.0, "scale_max": 1.0}),
        (WeightPTQConfig, {"spec": _WEIGHT_PLAN, "error_prop_alpha": 1.0}),
        (WeightPTQConfig, {"method": "rtn", "bias_correction": True}),
        (ReconstructionConfig, {"memmap_dir": Path("cache"), "reg_weight": 0.0}),
        (ActivationPTQConfig, {"spec": _ACTIVATION_PLAN, "percentile": 100}),
    ],
)
def test_accepts_boundary_values(config: type, overrides: dict[str, Any]):
    built = _make(config, **overrides)
    assert {name: getattr(built, name) for name in overrides} == overrides


@pytest.mark.parametrize("method", ["rtn", "mse"])
def test_error_propagation_requires_gptq(method: str):
    with pytest.raises(ValueError, match="requires method='gptq'"):
        _make(WeightPTQConfig, method=method, error_prop_alpha=0.5)


@pytest.mark.parametrize(
    ("config", "plan", "override"),
    [
        (WeightPTQConfig, _WEIGHT_PLAN, {"allow_conv": True}),
        (WeightPTQConfig, _WEIGHT_PLAN, {"min_in_features": 1}),
        (ActivationPTQConfig, _ACTIVATION_PLAN, {"include_attention_probs": False}),
        (ActivationPTQConfig, _ACTIVATION_PLAN, {"include_conv_outputs": True}),
        (ActivationPTQConfig, _ACTIVATION_PLAN, {"asymmetry": "from_spec"}),
    ],
)
def test_rejects_site_filters_beside_a_prebuilt_plan(
    config: type, plan: Any, override: dict[str, Any]
):
    [name] = override
    with pytest.raises(ValueError, match=f"{name} would be ignored"):
        _make(config, spec=plan, **override)


@pytest.mark.parametrize(
    ("candidates", "message"),
    [
        ([("w4", _W4)], "must map names"),
        ({"": _W4}, "non-empty str"),
        ({"w4": "w4_per_channel"}, "must be a lignax.QSpec or None"),
        ({"w6": _INT6}, "6-bit format"),
        (
            {"w4": dataclasses.replace(_W4, rounding="stochastic")},
            "'w4' asks for stochastic rounding",
        ),
        ({}, "at least one"),
        ({"keep_float": None}, "at least one"),
    ],
)
def test_rejects_unusable_candidates(candidates: Any, message: str):
    with pytest.raises(ValueError, match=message):
        _make(MixedPrecisionConfig, candidates=candidates)


@pytest.mark.parametrize(
    ("budget", "message"),
    [
        ({}, "exactly one of"),
        ({"avg_bits": 4.0, "max_bytes": 100}, "exactly one of"),
        ({"max_bytes": 100.0}, "max_bytes must be an int"),
        ({"budgets": {}}, "budgets must be"),
        ({"budgets": {"latency": 1.0}}, "budgets must be"),
        ({"budgets": {"bytes": -1.0}}, "budgets must be"),
        (
            {"budgets": {"bytes": 1.0, "storage_bits": 8.0}, "allocator": "milp"},
            "constrains storage twice",
        ),
        ({"budgets": {"bytes": 1.0, "weight_bitops": 8.0}}, "allocator='milp'"),
    ],
)
def test_rejects_ambiguous_or_invalid_budgets(budget: dict[str, Any], message: str):
    with pytest.raises(ValueError, match=message):
        MixedPrecisionConfig(candidates=_CANDIDATES, **budget)


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        ({"avg_bits": 4.5}, {"storage_bits": 4500.0}),
        ({"max_bytes": 100}, {"storage_bits": 800.0}),
        ({"budgets": {"bytes": 2**53 + 1}}, {"storage_bits": 8 * (2**53 + 1)}),
        (
            {"budgets": {"bytes": 100, "weight_bitops": 7}, "allocator": "milp"},
            {"storage_bits": 800.0, "weight_bitops": 7.0},
        ),
    ],
)
def test_budgets_convert_to_table_cost_units(
    budget: dict[str, Any], expected: dict[str, float]
):
    config = MixedPrecisionConfig(candidates=_CANDIDATES, **budget)
    assert config.cost_budgets(total_params=1000) == expected


def test_mixed_precision_weight_config_cannot_fix_a_spec():
    with pytest.raises(ValueError, match="weight_config.spec must be None"):
        _make(MixedPrecisionConfig, weight_config=WeightPTQConfig(spec=_W4))


def test_mixed_precision_config_is_isolated_from_caller_mutation():
    candidates, budgets = dict(_CANDIDATES), {"bytes": 100.0}
    config = MixedPrecisionConfig(candidates=candidates, budgets=budgets)
    candidates["w6"] = _INT6
    budgets["storage_bits"] = 1.0

    assert config.candidates == _CANDIDATES
    assert config.budgets == {"bytes": 100.0}
    for duplicate in (
        dataclasses.replace(config),
        copy.deepcopy(config),
        pickle.loads(pickle.dumps(config)),
    ):
        assert duplicate == config
