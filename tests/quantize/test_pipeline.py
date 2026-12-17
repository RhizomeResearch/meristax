"""Tests for the post-training quantization pipeline (meristax.quantize._pipeline)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest
from lignax.allocate import allocate_lp_hull

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core._quantize import has_quantized_activations, has_quantized_weights
from meristax.quantize import _topology
from meristax.quantize._paths import node_at
from meristax.quantize._sensitivity import allocation_to_quant_plan
from meristax.serialization import inspect_checkpoint, load_weights, save_model
from meristax.vision.models.eomt import ScaleBlock
from support.quantized import (
    AudioAttentions,
    assert_same_arrays,
    ptq_config,
    weight_formats,
)
from support.random_models import normal, random_model_case, random_module
from support.subprocesses import assert_succeeds, start_python

_DIM = 8
_W8 = lignax.presets.w8_per_channel
_W4 = lignax.presets.w4_per_channel
_CANDIDATES = {"w4": _W4, "w8": _W8, "float": None}
_A8_STATIC = lignax.presets.a8_static_per_tensor
_A8_DYNAMIC = lignax.presets.a8_per_tensor
_A8_BLOCKS = dataclasses.replace(
    _A8_STATIC,
    encoding=dataclasses.replace(
        _A8_STATIC.encoding,
        scales=(lignax.ScaleLevel(lignax.Block(-1, 4, ()), "float32"),),
    ),
)


class _NormedBlock(eqx.Module):
    norm: eqx.nn.LayerNorm
    up: eqx.nn.Linear
    down: eqx.nn.Linear

    def __init__(self, key: jax.Array, *, use_bias: bool):
        self.norm = eqx.nn.LayerNorm(_DIM, use_bias=use_bias)
        self.up = eqx.nn.Linear(_DIM, _DIM, use_bias=use_bias, key=key)
        self.down = eqx.nn.Linear(_DIM, _DIM, use_bias=use_bias, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(lambda v: self.down(jnp.tanh(self.up(self.norm(v)))))(x)


class _NormedModel(eqx.Module):
    """Two blocks and a readout, on ``(tokens, _DIM)`` inputs."""

    blocks: tuple[_NormedBlock, ...]
    readout: eqx.nn.Linear

    def __init__(self, key: jax.Array, *, use_bias: bool = True):
        self.blocks = tuple(_NormedBlock(key, use_bias=use_bias) for _ in range(2))
        self.readout = eqx.nn.Linear(_DIM, 3, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        return self.readout(jnp.mean(x, axis=0))


_INNER = tuple(f"blocks.{k}.{name}.weight" for k in range(2) for name in ("up", "down"))


@pytest.fixture(scope="module")
def normed_model() -> _NormedModel:
    return random_module(_NormedModel, scale=0.3)


@pytest.fixture(scope="module")
def tokens() -> list[jax.Array]:
    scales = jnp.geomspace(0.2, 3, _DIM)
    return [scales * normal(4, 5, _DIM, seed=seed) for seed in range(2)]


@eqx.filter_jit
def _run(model: eqx.Module, x: jax.Array) -> jax.Array:
    return jax.vmap(model)(x)


def _run_loss(model: eqx.Module, x: jax.Array) -> jax.Array:
    return jnp.mean(jnp.square(jax.vmap(model)(x)))


_PLAIN_W4 = ptq_config(spec=_W4, method="rtn", bias_correction=False)


def _mixed(**kwargs: Any) -> mxq.MixedPrecisionConfig:
    options = {"candidates": _CANDIDATES, "weight_config": ptq_config(), **kwargs}
    return mxq.MixedPrecisionConfig(**options)


@jax.default_matmul_precision("highest")
def test_migrated_channels_shape_the_statistics_of_later_stages(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    """A shift of the inputs cannot be applied to a Hessian, so it must be collected after."""
    quantized, report = mxq.quantize_ptq(
        normed_model,
        _run,
        tokens,
        weights=ptq_config(spec=_W4, error_prop_alpha=0.5),
        activations=mxq.ActivationPTQConfig(_A8_STATIC, method="minmax"),
        migration="repq_ln",
        measure_stage_drift=True,
    )

    plan = mxq.weight_plan(normed_model, _W4, min_in_features=1)
    migrated, _, _ = mxq.migrate_scales(
        normed_model, _run, tokens, config="repq_ln", plan=plan
    )
    solved, _ = mxq.quantize_weights(
        migrated,
        plan,
        fn=_run,
        batches=tokens,
        config=mxq.WeightPTQConfig(error_prop_alpha=0.5),
    )
    sites = mxq.activation_plan(solved, _A8_STATIC)
    expected, _ = mxq.calibrate_activations(solved, sites, _run, tokens)
    assert_same_arrays(quantized, expected)

    assert report.stages_executed == ("migration", "weights", "activations")
    assert report.migration is not None and report.weight_ptq is not None
    assert all(entry.shift_folded for entry in report.migration.bridges)
    assert report.activation_calibration is not None
    assert report.activation_calibration.method == "minmax"
    assert report.topology == mxq.explain_ptq(
        normed_model,
        _run,
        tokens[0],
        weights=ptq_config(spec=_W4),
        activations=_A8_STATIC,
        migration="repq_ln",
    )
    reference = np.asarray(_run(normed_model, tokens[0]))
    drifts = report.stage_drift
    assert drifts is not None and drifts["migration"] < 1e-5
    for stage, model in (("weights", solved), ("activations", expected)):
        output = mxq.call_resolved(model, lambda m: _run(m, tokens[0]))
        drift = np.linalg.norm(output - reference) / np.linalg.norm(reference)
        assert drifts[stage] == pytest.approx(drift, rel=1e-3)


@pytest.mark.parametrize("metric", ["hessian_trace", "sse"])
def test_awq_balances_channels_for_the_allocated_formats(
    metric: str, normed_model: _NormedModel, tokens: list[jax.Array]
):
    quantized, report = mxq.quantize_ptq(
        normed_model,
        _run,
        tokens,
        weights=_mixed(metric=metric, avg_bits=10.0),
        migration="awq",
    )
    assert report.stages_executed == ("allocation", "migration", "weights")

    data = {} if metric == "sse" else {"fn": _run, "batches": tokens}
    table = mxq.score_sensitivity(
        normed_model, _CANDIDATES, metric=metric, min_in_features=1, **data
    )
    sizes = [node_at(normed_model, group.group_id).size for group in table.groups]
    alloc = allocate_lp_hull(table, budget=10.0 * sum(sizes))
    plan = allocation_to_quant_plan(normed_model, alloc, table, _CANDIDATES)
    migrated, _, _ = mxq.migrate_scales(
        normed_model, _run, tokens, config="awq", plan=plan
    )
    expected, _ = mxq.quantize_weights(migrated, plan, fn=_run, batches=tokens)
    assert weight_formats(quantized) == weight_formats(expected)
    assert {*weight_formats(quantized).values()} == {"int4_narrow", "int8_narrow"}
    assert_same_arrays(quantized, expected, rtol=1e-4, atol=1e-6)


def test_candidate_filter_sees_each_weight_and_candidate_once(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    seen = []

    def _record(path: str, layer: eqx.Module, spec: lignax.QSpec | None) -> bool:
        seen.append((path, spec))
        return True

    weights = _mixed(
        metric="sse",
        avg_bits=10.0,
        candidate_filter=_record,
        weight_config=ptq_config(method="rtn"),
    )
    mxq.quantize_ptq(normed_model, _run, tokens, weights=weights, migration="awq")
    paths = (*_INNER, "readout.weight")
    assert seen == [(path, spec) for path in paths for spec in _CANDIDATES.values()]


@pytest.mark.parametrize("method", ["rtn", "gptq"])
def test_reconstruction_starts_from_the_configured_method(
    method: str, normed_model: _NormedModel, tokens: list[jax.Array]
):
    config = mxq.ReconstructionConfig(
        num_steps=3, micro_batch_size=2, activation_aware=True, loss="fim"
    )
    key = jax.random.key(1)
    quantized, report = mxq.quantize_ptq(
        normed_model,
        _run,
        tokens,
        weights=ptq_config(spec=_W4, method=method),
        activations=_A8_DYNAMIC,
        reconstruct=config,
        loss_fn=_run_loss,
        key=key,
    )

    plan = mxq.weight_plan(normed_model, _W4, min_in_features=1)
    warm_start = None
    if method == "gptq":
        warm_start, _ = mxq.quantize_weights(
            normed_model, plan, fn=_run, batches=tokens
        )
    sites = mxq.activation_plan(normed_model, _A8_DYNAMIC)
    rounded, _ = mxq.reconstruct_blocks(
        normed_model,
        plan,
        _run,
        tokens,
        config=config,
        warm_start=warm_start,
        activation_plan=sites,
        loss_fn=_run_loss,
        key=key,
    )
    assert_same_arrays(quantized, mxq.prepare_activations(rounded, sites))
    # The readout is in no block, and stays in float.
    assert tuple(weight_formats(quantized)) == tuple(
        path.replace(".weight", ".layer.weight") for path in _INNER
    )
    assert report.reconstruction is not None
    if method == "gptq":
        assert report.stages_executed == ("weights", "reconstruction", "activations")
        assert report.weight_ptq is not None
        assert tuple(report.weight_ptq.leaves) == _INNER
    else:
        assert report.stages_executed == ("reconstruction", "activations")
        assert report.weight_ptq is None


def test_reconstruction_keeps_weights_without_inputs_in_float_if_asked(
    tokens: list[jax.Array],
):
    class _WithSpare(eqx.Module):
        used: eqx.nn.Linear
        spare: eqx.nn.Linear

        def __init__(self, key: jax.Array):
            self.used = eqx.nn.Linear(_DIM, _DIM, key=key)
            self.spare = eqx.nn.Linear(_DIM, _DIM, key=key)

        def __call__(self, x: jax.Array, key: None) -> jax.Array:
            return x + jax.vmap(self.used)(x)

    quantized, report = mxq.quantize_ptq(
        random_module(
            lambda key: eqx.nn.Sequential([_WithSpare(key), _WithSpare(key)]),
            scale=0.3,
        ),
        _run,
        tokens,
        weights=ptq_config(spec=_W4, unobserved_weights="skip"),
        reconstruct=mxq.ReconstructionConfig(num_steps=1),
    )
    assert report.weight_ptq is not None
    assert report.weight_ptq.skipped_unobserved_paths == tuple(
        f"layers.{k}.spare.weight" for k in range(2)
    )
    assert set(weight_formats(quantized)) == {
        f"layers.{k}.used.weight" for k in range(2)
    }


def test_reconstruction_streams_the_blocks_that_hold_the_allocated_weights(
    tokens: list[jax.Array],
):
    """Inner stacks are streamed if they hold half of the weights to quantize."""

    class _Stage(eqx.Module):
        wide: eqx.nn.Linear
        blocks: tuple[_NormedBlock, ...]

        def __init__(self, key: jax.Array):
            self.wide = eqx.nn.Linear(_DIM, 8 * _DIM, key=key)
            self.blocks = tuple(_NormedBlock(key, use_bias=True) for _ in range(2))

        def __call__(self, x: jax.Array, key: None) -> jax.Array:
            x = x + jax.vmap(self.wide)(x)[:, :_DIM]
            for block in self.blocks:
                x = block(x)
            return x

    model = random_module(
        lambda key: eqx.nn.Sequential([_Stage(key), _Stage(key)]), scale=0.3
    )
    options = {"min_in_features": 1, "method": "rtn"}
    before = mxq.explain_ptq(
        model, _run, tokens[0], weights=mxq.WeightPTQConfig(_W4, **options)
    )
    assert before.sequential_trunks == (("layers.0", "layers.1"),)
    _, report = mxq.quantize_ptq(
        model,
        _run,
        tokens,
        weights=_mixed(
            candidates={"w4": _W4, "float": None},
            metric="sse",
            # Float for the wide weights, and 4 bits for the others.
            candidate_filter=lambda path, _, spec: ("wide" in path) == (spec is None),
            avg_bits=32,
            weight_config=mxq.WeightPTQConfig(**options),
        ),
        reconstruct=mxq.ReconstructionConfig(num_steps=1, non_sequential="error"),
    )
    inner = tuple(tuple(f"layers.{k}.blocks.{i}" for i in range(2)) for k in range(2))
    assert report.topology.sequential_trunks == inner
    assert report.reconstruction is not None
    assert tuple(b.block_path for b in report.reconstruction.blocks) == sum(inner, ())


@pytest.mark.parametrize("candidates", [{"w4": _W4}, {"w4": _W4, "float": None}])
def test_budgeted_weights_may_not_stay_in_float(
    candidates: dict[str, Any], normed_model: _NormedModel, tokens: list[jax.Array]
):
    weights = _mixed(
        candidates=candidates,
        metric="sse",
        max_bytes=10_000,
        # Without a choice, so that it does not depend on the scores.
        candidate_filter=lambda path, layer, spec: spec is not None,
        weight_config=ptq_config(method="rtn"),
    )
    quantize = partial(mxq.quantize_ptq, normed_model, _run, tokens, weights=weights)
    with pytest.raises(ValueError, match=r"readout\.weight .*non_sequential='skip'"):
        quantize(reconstruct=mxq.ReconstructionConfig(num_steps=1))
    quantized, _ = quantize(
        reconstruct=mxq.ReconstructionConfig(num_steps=1, non_sequential="rtn")
    )
    assert "readout.weight" in weight_formats(quantized)


def test_plain_rounding_and_dynamic_activations_need_no_data(
    normed_model: _NormedModel,
):
    for method in ("rtn", "mse"):
        quantized, report = mxq.quantize_ptq(
            normed_model,
            weights=ptq_config(spec=_W4, method=method),
            activations=_A8_DYNAMIC,
        )
        assert has_quantized_weights(quantized)
        assert has_quantized_activations(quantized)
        assert report.stages_executed == ("weights", "activations")
        assert not report.topology.traced
        assert report.activation_calibration is None


def test_results_of_convolutions_are_quantized_on_request():
    config = mxq.ActivationPTQConfig(_A8_DYNAMIC, include_conv_outputs=True)
    conv = random_module(partial(eqx.nn.Conv1d, 4, 4, 1))
    quantized, _ = mxq.quantize_ptq(conv, activations=config)
    assert quantized.output_quantizer is not None


def test_single_use_iterator_serves_one_pass(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    weights = ptq_config(spec=_W8, method="rtn", bias_correction=False)
    _, report = mxq.quantize_ptq(
        normed_model, _run, iter(tokens), weights=weights, activations=_A8_STATIC
    )
    assert report.activation_calibration is not None
    assert report.activation_calibration.batches_processed == len(tokens)

    # GPTQ alone reads the data again for each block.
    corrected = ptq_config(spec=_W8, method="rtn")
    for options in (
        {"weights": _PLAN},
        {"weights": corrected, "activations": _A8_STATIC},
    ):
        iterator = iter(tokens)
        with pytest.raises(ValueError, match="single-use iterator"):
            mxq.quantize_ptq(normed_model, _run, iterator, **options)
        assert len([*iterator]) == len(tokens)


def test_allocation_scores_every_batch_of_a_single_use_iterator(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    solver = ptq_config(method="rtn", bias_correction=False)
    weights = _mixed(avg_bits=12, weight_config=solver)
    bounds = []
    for batches in (tokens, iter(tokens)):
        _, report = mxq.quantize_ptq(normed_model, _run, batches, weights=weights)
        assert report.allocation is not None
        bounds.append(report.allocation.upper_bound)
    assert bounds[0] is not None and bounds[0] == bounds[1]


@pytest.mark.parametrize("migration", [None, "awq"])
def test_stages_share_one_trace(
    migration: Any,
    monkeypatch: pytest.MonkeyPatch,
    normed_model: _NormedModel,
    tokens: list[jax.Array],
):
    traces = []
    trace_marked = _topology.trace_marked

    def _count(*args: Any, **kwargs: Any) -> Any:
        traces.append(args)
        return trace_marked(*args, **kwargs)

    monkeypatch.setattr(_topology, "trace_marked", _count)
    _, report = mxq.quantize_ptq(
        normed_model,
        _run,
        tokens,
        weights=ptq_config(spec=_W4),
        migration=migration,
        reconstruct=mxq.ReconstructionConfig(num_steps=2),
        key=jax.random.key(0),
    )
    assert {"weights", "reconstruction"} <= set(report.stages_executed)
    assert len(traces) == 1


_FIM = mxq.ReconstructionConfig(loss="fim")
_PLAN = lignax.QuantPlan(
    rules=tuple(
        lignax.Rule(f"blocks.*.{name}.weight", spec=_W4) for name in ("up", "down")
    )
)
_SITES = mxq.ActivationPlan(
    sites=(
        mxq.ActivationSite("blocks.0.up.quantizer", "input", _A8_STATIC, ""),
        mxq.ActivationSite("blocks.0.down.quantizer", "input", _A8_DYNAMIC, ""),
    ),
    asymmetry="from_spec",
)
_DEEPER_SITES = mxq.ActivationPlan(
    (mxq.ActivationSite("blocks.2.up.quantizer", "input", _A8_STATIC, ""),), "from_spec"
)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "at least one of weights, activations and migration"),
        ({"weights": mxq.WeightPTQConfig()}, "needs a WeightPTQConfig with a spec"),
        ({"weights": _W4, "batches": None}, "fn and batches must be passed together"),
        ({"weights": _PLAN, "tagger": lambda *_: ()}, "ignored by a pre-built"),
        ({"migration": "smoothquant", "tagger": lambda *_: ()}, "need weights or"),
        ({"migration": "awq", "activations": _A8_STATIC}, "needs weights"),
        (
            {"reconstruct": mxq.ReconstructionConfig(), "migration": "smoothquant"},
            "reconstruct needs weights",
        ),
        ({"weights": _PLAN, "reconstruct": _FIM}, "needs loss_fn"),
        ({"weights": _PLAN, "loss_fn": _run_loss}, "loss_fn would be ignored"),
        ({"weights": _PLAN, "fisher": {}}, "fisher would be ignored"),
        ({"weights": _PLAN, "key": jax.random.key(0)}, "key would be ignored"),
        (
            {"activations": _A8_STATIC, "compute_dtype": "float16"},
            "compute_dtype would be ignored",
        ),
        (
            {
                "weights": lignax.QuantPlan(
                    rules=(lignax.Rule("absent", spec=_W4, allow_empty=True),)
                )
            },
            "selects no weight",
        ),
        ({"activations": mxq.ActivationPlan((), "from_spec")}, "has no sites"),
        (
            {"weights": _mixed(avg_bits=8, metric="fisher_diagonal")},
            "needs loss_fn or fisher",
        ),
        (
            {
                "weights": _mixed(avg_bits=8, metric="fisher_diagonal"),
                "fisher": {},
                "migration": "smoothquant",
            },
            "changes the weights that fisher describes",
        ),
        *(
            (
                {
                    "weights": ptq_config(spec=_W4, **setting),
                    "reconstruct": mxq.ReconstructionConfig(),
                },
                "cannot be combined",
            )
            for setting in (
                {"error_prop_alpha": 0.5},
                {"magr": True},
                {"bias_correction": True},
            )
        ),
        (
            {
                "weights": _PLAN,
                "reconstruct": mxq.ReconstructionConfig(activation_aware=True),
            },
            "needs activations",
        ),
        (
            {
                "weights": _PLAN,
                "activations": _A8_STATIC,
                "reconstruct": mxq.ReconstructionConfig(activation_aware=True),
            },
            "needs key",
        ),
        ({"activations": _SITES}, "mixes dynamic, static ranges"),
        (
            {"activations": mxq.ActivationPTQConfig(_A8_STATIC, mode="dynamic")},
            "calibrate_activations",
        ),
        (
            {"activations": dataclasses.replace(_A8_STATIC, rounding="stochastic")},
            "Stochastic activation rounding",
        ),
        ({"activations": _A8_BLOCKS}, "does not support Block"),
        (
            {"activations": _DEEPER_SITES},
            r"'blocks\.2\.up\.quantizer' does not exist",
        ),
        (
            {"weights": _mixed(avg_bits=8, candidate_filter=lambda *_: False)},
            "No candidate fits",
        ),
    ],
)
def test_rejects_contradictory_options_before_reading_data(
    options: dict[str, Any], message: str, normed_model: _NormedModel
):
    def _batches() -> Any:
        pytest.fail("read the data")

    options = {"fn": _run, "batches": _batches, **options}
    with pytest.raises(ValueError, match=message):
        mxq.quantize_ptq(normed_model, **options)


@pytest.mark.parametrize(
    ("options", "users"),
    [
        ({"weights": ptq_config(spec=_W4)}, "weights"),
        ({"weights": ptq_config(spec=_W4, method="rtn", magr=True)}, "weights"),
        ({"activations": lignax.presets.a8_learned_per_tensor}, "activations"),
        (
            {
                "weights": _mixed(
                    metric="sse",
                    budgets={"weight_bitops": 1e9},
                    weight_config=ptq_config(method="rtn"),
                ),
                "migration": "awq",
            },
            "migration, allocation",
        ),
        (
            {"activations": _A8_DYNAMIC, "measure_stage_drift": True},
            "measure_stage_drift",
        ),
    ],
)
def test_names_the_stages_that_lack_data(
    options: dict[str, Any], users: str, normed_model: _NormedModel
):
    with pytest.raises(ValueError, match=rf"needed by: {users}\."):
        mxq.quantize_ptq(normed_model, **options)


def test_rejects_unusable_models_before_running_them(tokens: list[jax.Array]):
    def _abstract_only(model: eqx.Module, x: jax.Array) -> jax.Array:
        assert isinstance(x, jax.core.Tracer)
        return _run(model, x)

    without_bias = random_module(partial(_NormedModel, use_bias=False), scale=0.3)
    with pytest.raises(ValueError, match=r"shift_not_absorbed=2.*'smoothquant'"):
        mxq.quantize_ptq(
            without_bias,
            _abstract_only,
            tokens,
            weights=ptq_config(spec=_W4),
            migration="repq_ln",
        )
    activations = mxq.activation_plan(without_bias, _A8_DYNAMIC, min_in_features=1)
    prepared = mxq.prepare_activations(without_bias, activations)
    with pytest.raises(ValueError, match=r"already_quantized=2.*strip_activations"):
        mxq.quantize_ptq(prepared, _abstract_only, tokens, migration="smoothquant")
    explained = mxq.explain_ptq(prepared, _run, tokens[0], migration="smoothquant")
    assert {b.skip_reason for b in explained.bridges} == {"already_quantized"}

    norm = eqx.nn.BatchNorm(_DIM, "batch", mode="ema")
    with pytest.raises(ValueError, match="stateful layers: 1"):
        mxq.quantize_ptq(
            (without_bias, norm),
            lambda models, x: _abstract_only(models[0], x),
            tokens,
            weights=ptq_config(spec=_W4),
            reconstruct=mxq.ReconstructionConfig(),
        )

    strict = mxq.ReconstructionConfig(non_sequential="error")
    for pattern, message in (
        ("readout.weight", "No planned weight is in a stack of blocks"),
        ("**.weight", r"outside of the blocks .*readout\.weight"),
    ):
        plan = lignax.QuantPlan(rules=(lignax.Rule(pattern, spec=_W4),))
        with pytest.raises(ValueError, match=message):
            mxq.quantize_ptq(
                without_bias, _abstract_only, tokens, weights=plan, reconstruct=strict
            )
    outside = mxq.ActivationPlan(
        (mxq.ActivationSite("readout.quantizer", "input", _A8_DYNAMIC, ""),),
        "from_spec",
    )
    with pytest.raises(ValueError, match="no site in the reconstructed blocks"):
        mxq.quantize_ptq(
            without_bias,
            _abstract_only,
            tokens,
            weights=_PLAN,
            activations=outside,
            reconstruct=mxq.ReconstructionConfig(activation_aware=True),
            key=jax.random.key(0),
        )


def test_drift_needs_float_outputs(normed_model: _NormedModel, tokens: list[jax.Array]):
    with pytest.raises(ValueError, match="compares float outputs, but fn returns none"):
        mxq.quantize_ptq(
            normed_model,
            lambda model, x: jnp.argmax(_run(model, x), axis=-1),
            tokens,
            weights=_PLAIN_W4,
            measure_stage_drift=True,
        )


def test_reconstruct_takes_no_shorthand(normed_model: _NormedModel):
    with pytest.raises(TypeError, match="must be a ReconstructionConfig or None"):
        mxq.quantize_ptq(normed_model, weights=_PLAN, reconstruct=True)


def test_explains_the_model_with_and_without_a_trace(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    traced = mxq.explain_ptq(normed_model, _run, tokens[0])
    static = mxq.explain_ptq(normed_model)
    blocks = (("blocks.0", "blocks.1"),)
    assert traced.traced and not static.traced
    assert traced.sequential_trunks == static.sequential_trunks == blocks
    assert traced.windowed_paths == ("readout.weight",)
    assert traced.weight_site_count == static.weight_site_count == 5
    assert traced.activation_site_count == static.activation_site_count == 5
    # Only a trace shows where the output of a norm goes.
    assert [entry.upstream_path for entry in traced.bridges] == [
        "blocks.0.norm",
        "blocks.1.norm",
    ]
    assert static.bridges == ()

    selected = mxq.explain_ptq(normed_model, _run, tokens[0], weights=_PLAN)
    assert selected.weight_site_count == 4
    assert selected.windowed_paths == ()
    without_bias = random_module(partial(_NormedModel, use_bias=False), scale=0.3)
    for migration, reason in (("smoothquant", None), ("repq_ln", "shift_not_absorbed")):
        report = mxq.explain_ptq(without_bias, _run, tokens[0], migration=migration)
        assert {entry.skip_reason for entry in report.bridges} == {reason}
    with pytest.raises(ValueError, match="must be passed together"):
        mxq.explain_ptq(normed_model, _run)


class _Assorted(eqx.Module):
    """One weight for each common reason to stay in float, and one without."""

    embedding: eqx.nn.Embedding
    patches: eqx.nn.Conv2d
    plain: eqx.nn.Linear
    narrow: eqx.nn.Linear
    uneven: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    head: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        self.embedding = eqx.nn.Embedding(4, 64, key=key)
        self.patches = eqx.nn.Conv2d(64, 64, 2, key=key)
        self.plain = eqx.nn.Linear(64, 8, key=key)
        self.narrow = eqx.nn.Linear(32, 8, key=key)
        self.uneven = eqx.nn.Linear(96, 8, key=key)
        self.norm = eqx.nn.LayerNorm(64)
        self.head = eqx.nn.Linear(64, 8, key=key)


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "wrapped"])
def test_reports_say_why_weights_stay_in_float(wrapped: bool):
    model = random_module(_Assorted)
    if wrapped:
        model = mxq.prepare_activations(model, mxq.activation_plan(model, _A8_DYNAMIC))
    blocks_of_64 = lignax.presets.make_nf4(block_size=64)
    reasons = {
        "embedding.weight": "non_projection",
        "patches.weight": "conv_disabled",
        "narrow.weight": "min_in_features",
        "uneven.weight": "incompatible_layout",
        "head.weight": "head",
    }
    others = dict.fromkeys(reasons, "not_in_plan")
    counts = "conv_disabled=1, head=1, incompatible_layout=1, min_in_features=1"
    for weights, unselected, summary in (
        (blocks_of_64, reasons, f"5 ({counts}, non_projection=1)"),
        (mxq.weight_plan(model, blocks_of_64), others, "5 (not_in_plan=5)"),
    ):
        config = mxq.WeightPTQConfig(weights, method="rtn", bias_correction=False)
        _, report = mxq.quantize_ptq(model, weights=config)
        assert report.weight_ptq is not None
        assert tuple(report.weight_ptq.leaves) == ("plain.weight",)
        for topology in (report.topology, mxq.explain_ptq(model, weights=config)):
            assert topology.unselected_weights == unselected
            assert f"in float by the settings: {summary}" in topology.summary()
        assert f"in float by the settings: {summary}" in report.summary()


def test_filter_width_selection_reverses_depthwise_and_rgb_decisions():
    key = jax.random.key(42)
    model = {
        "depthwise": eqx.nn.Conv2d(128, 256, 3, groups=128, dilation=2, key=key),
        "rgb": eqx.nn.Conv2d(3, 32, 7, key=key),
        "grouped": eqx.nn.ConvTranspose2d(32, 32, 2, groups=2, stride=2, key=key),
    }
    config = mxq.WeightPTQConfig(
        _W4, method="rtn", allow_conv=True, min_filter_fan_in=64
    )
    result, report = mxq.quantize_ptq(model, weights=config)
    dry = mxq.explain_ptq(model, weights=config)
    assert dry.filter_dimensions == report.topology.filter_dimensions
    assert sorted(dry.filter_dimensions.values()) == [(3, 147), (32, 64), (128, 9)]
    assert list(dry.transpose_phase_support.values()) == [((1, 1), (1, 1))]
    assert list(dry.unselected_weights.values()) == ["min_filter_fan_in"]
    assert isinstance(result["rgb"].weight, lignax.QArray)
    assert isinstance(result["grouped"].weight, lignax.QArray)
    assert isinstance(result["depthwise"].weight, jax.Array)
    scores = mxq.score_sensitivity(
        model, {"w4": _W4}, metric="sse", allow_conv=True, min_filter_fan_in=64
    )
    assert {group.group_id for group in scores.groups} == {
        "rgb.weight",
        "grouped.weight",
    }
    old = mxq.explain_ptq(model, weights=mxq.WeightPTQConfig(_W4, allow_conv=True))
    assert list(old.unselected_weights.values()) == ["min_in_features"] * 2


def test_stacked_convolutions_keep_each_output_channel_scale():
    conv = eqx.nn.Conv2d(3, 8, 3, key=jax.random.key(42))
    stacked = jax.tree.map(lambda x: jnp.stack((x, 2 * x)), conv)
    result, _ = mxq.quantize_ptq(
        stacked,
        weights=mxq.WeightPTQConfig(
            _W4, method="rtn", allow_conv=True, min_filter_fan_in=27
        ),
    )
    expected = np.max(np.abs(stacked.weight), axis=(-3, -2, -1), keepdims=True) / 7
    np.testing.assert_allclose(result.weight.scale, expected, rtol=2e-7)


def test_errors_tell_how_to_pass_batches(
    normed_model: _NormedModel, tokens: list[jax.Array]
):
    models = {"text": normed_model, "image": normed_model}

    def _run_both(models: Any, x: jax.Array, image: jax.Array | None = None) -> Any:
        outputs = _run(models["text"], x)
        return outputs if image is None else (outputs, _run(models["image"], image))

    quantize = partial(
        mxq.quantize_ptq, models, _run_both, weights=ptq_config(spec=_W4)
    )
    x, image = tokens
    with pytest.raises(ValueError, match=r"image\.readout\.weight.* batch first"):
        quantize([(x,), (x, image)])
    quantize([(x, image), (x,)])
    sites = mxq.activation_plan(models, _A8_STATIC)
    calibrate = partial(mxq.calibrate_activations, models, sites, _run_both)
    for run in (quantize, calibrate):
        with pytest.raises(Exception) as error:
            run([[x, image]])
        assert "Use a tuple" in "".join(error.value.__notes__)


def _batched(call: Callable[..., Any], model: eqx.Module, *args: Any) -> Any:
    return jax.vmap(partial(call, model))(*args)


_STATIC = {"activations": _A8_STATIC}
_DYNAMIC = {"activations": lignax.presets.a8_dynamic_per_token}
_PROVENANCE_KEYS = {
    "schema_version",
    "stages_executed",
    "migration",
    "allocation",
    "weight_ptq",
    "reconstruction",
    "activation_calibration",
    "health_summary",
    "stage_drift",
}


_MODALITIES = {
    "vit": {"weights": _PLAIN_W4, "migration": "smoothquant", **_STATIC},
    "ast": {
        "weights": ptq_config(spec=_W4),
        "target": mxft.TargetSpec(include=("*.mlp.*",)),
        **_DYNAMIC,
    },
    "text_transformer_encoder": {
        "weights": ptq_config(spec=_W4, method="rtn"),
        "reconstruct": mxq.ReconstructionConfig(num_steps=2),
        "device": jax.devices()[0],
        **_STATIC,
    },
    # Its head is an attention layer over the labels.
    "tabpfn": {
        "weights": dataclasses.replace(_PLAIN_W4, include_head=True),
        "target": mxft.TargetSpec(include=("blocks.*.attn.*_proj*", "head.**")),
        "activations": mxq.ActivationPTQConfig(
            _A8_STATIC, include_head=True, include_qkv_inputs=True
        ),
    },
    # Some layers of T0 are not part of its features.
    "t0": {
        "weights": _PLAIN_W4,
        "activations": mxq.ActivationPTQConfig(_A8_STATIC, allow_unobserved=True),
    },
    "embeddinggemma2": {
        "weights": _PLAIN_W4,
        "target": mxft.TargetSpec(include=("*.blocks.0.attn.*",)),
        **_DYNAMIC,
    },
}


@pytest.mark.parametrize("name", _MODALITIES)
def test_quantized_models_of_every_modality_survive_a_checkpoint(
    name: str, tmp_path: Path
):
    model, call, args = random_model_case(name)
    model = eqx.nn.inference_mode(model)  # As it will be loaded.
    fn: Callable[..., Any] = eqx.filter_jit(call)
    if name != "t0":  # T0 takes whole batches.
        fn = eqx.filter_jit(partial(_batched, call))
        args = jax.tree.map(lambda x: jnp.stack([x, x]), args)
    quantized, report = mxq.quantize_ptq(model, fn, [args], **_MODALITIES[name])
    assert len(weight_formats(quantized)) == report.topology.weight_site_count > 0

    provenance = report.to_provenance_dict()
    assert provenance.keys() == _PROVENANCE_KEYS
    assert provenance["schema_version"] == 1
    full = report.to_dict()
    assert full.keys() ^ provenance.keys() == {"schema_version", "topology"}
    json.dumps(full, allow_nan=False)

    path = save_model(tmp_path / name, quantized, {}, provenance=provenance)
    assert inspect_checkpoint(path).provenance == provenance
    loaded = load_weights(model, path=path)
    assert_same_arrays(loaded, quantized)
    outputs = mxq.call_resolved(loaded, lambda m: fn(m, *args))
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(outputs))


def test_product_operands_are_quantized_in_every_stage(tmp_path: Path):
    model = random_module(AudioAttentions, scale=0.3)
    batches = [normal(3, 6, _DIM)]
    activations = mxq.ActivationPTQConfig(_A8_STATIC, include_qkv_inputs=True)
    quantized, report = mxq.quantize_ptq(
        model,
        _run,
        batches,
        weights=ptq_config(spec=_W4),
        activations=activations,
        reconstruct=mxq.ReconstructionConfig(num_steps=2, activation_aware=True),
        device=jax.devices()[0],
        key=jax.random.key(0),
    )
    assert report.stages_executed == ("weights", "reconstruction", "activations")
    sites = mxq.activation_plan(model, _A8_STATIC, include_qkv_inputs=True)
    weights_only = mxq.strip_activations(quantized)
    expected, _ = mxq.calibrate_activations(
        weights_only, sites, _run, batches, method="mse"
    )
    for k in range(2):
        path = f"blocks.{k}.relative_k_proj.output_quantizer.scale"
        np.testing.assert_allclose(
            node_at(quantized, path), node_at(expected, path), rtol=1e-5
        )

    path = save_model(tmp_path / "audio", quantized, {})
    assert_same_arrays(load_weights(model, path=path), quantized)


def test_transposed_convolutions_are_quantized_in_every_stage():
    host = jax.devices("cpu")[0]
    model = jax.device_put(random_module(partial(ScaleBlock, 4), scale=0.3), host)
    images = np.asarray(normal(8, 4, 5, 5))
    quantized, report = mxq.quantize_ptq(
        model,
        _run,
        [images],
        weights=ptq_config(spec=_W8, allow_conv=True, bias_correction=True),
        activations=mxq.ActivationPTQConfig(_A8_STATIC, method="minmax"),
        device=jax.devices()[0],
        measure_stage_drift=True,
    )
    assert report.weight_ptq is not None and report.stage_drift is not None
    methods = {
        path: entry.method_effective for path, entry in report.weight_ptq.leaves.items()
    }
    assert methods == {"conv1.weight": "gptq", "conv2.weight": "rtn"}

    # Calibration rounds the corrected bias, in the memory where the model is.
    layer, quantizer = quantized.conv1.layer, quantized.conv1.quantizer
    steps = np.asarray(quantizer.scale * layer.weight.scale).reshape(4, 1, 1)
    codes = np.asarray(layer.bias) / steps
    np.testing.assert_allclose(codes, np.rint(codes), rtol=1e-5)
    for leaf in jax.tree.leaves(mxq.strip_activations(quantized)):
        assert leaf.devices() == {host}

    # The drift is that of the returned model, whose layer reads quantized images.
    reference = _run(model, images)
    plain = lignax.resolve(mxq.strip_activations(quantized))
    upscaled = jax.nn.gelu(jax.vmap(plain.conv1)(quantizer(images)), approximate=False)
    upscaled = quantized.conv2.quantizer(upscaled)
    output = jax.vmap(lambda x: plain.norm(plain.conv2(x)))(upscaled)
    drift = np.linalg.norm(output - reference) / np.linalg.norm(reference)
    assert report.stage_drift["activations"] == pytest.approx(drift, rel=1e-3)
    assert drift < 0.05


def test_pipeline_imports_no_optional_package():
    script = """
import sys

import meristax
assert "lignax" not in sys.modules

import equinox as eqx
import jax
import lignax
import meristax.quantize as mxq

model = eqx.nn.MLP(8, 8, 8, 1, key=jax.random.key(0))
fn = lambda model, x: jax.vmap(model)(x)
batches = [jax.random.normal(jax.random.key(1), (4, 8))]
mxq.quantize_ptq(
    model,
    fn,
    batches,
    weights=mxq.WeightPTQConfig(
        lignax.presets.w4_per_channel,
        method="rtn",
        bias_correction=False,
        min_in_features=1,
    ),
    activations=lignax.presets.a8_static_per_tensor,
)
banned = ("optax", "auxinax", "jax2onnx", "meristax.onnx", "meristax.finetune")
loaded = [name for name in banned if name in sys.modules]
assert not loaded, loaded
"""
    assert_succeeds(start_python(script))


def test_ptq_pipeline_rejects_compute_layers(normed_model: _NormedModel):
    import lignax.compute as lc

    comp = mxq.prepare_compute(
        normed_model,
        mxq.compute_plan(
            normed_model,
            lc.presets.fp8_rowwise,
            min_in_features=1,
            min_out_features=1,
        ),
    )
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.explain_ptq(comp)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.quantize_ptq(comp, weights=_PLAIN_W4)
