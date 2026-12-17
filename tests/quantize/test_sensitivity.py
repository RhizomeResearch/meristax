"""Tests for sensitivity scores and the formats that budgets allow."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest
from lignax.allocate import (
    CandidateScore,
    GroupSensitivity,
    SensitivityTable,
    allocate_lp_hull,
    allocate_milp,
)

import meristax.quantize as mxq
from meristax.core.layers import ActQuantized
from meristax.quantize._input_stats import InputStatsBundle, collect_input_stats
from meristax.quantize._paths import node_at
from meristax.quantize._sensitivity import allocation_to_quant_plan, score_sensitivity
from support.jaxpr import primitive_names
from support.quantized import ptq_config, weight_formats
from support.random_models import normal, random_module

_DIM = 8
_W8 = lignax.presets.w8_per_channel
_W4 = lignax.presets.w4_per_channel
_W4_BLOCKS = dataclasses.replace(
    _W4,
    encoding=dataclasses.replace(
        _W4.encoding,
        scales=(
            dataclasses.replace(
                _W4.encoding.scales[0], granularity=lignax.Block(-1, 4, ())
            ),
        ),
    ),
)
_CANDIDATES = {"w4": _W4, "w8": _W8, "float": None}
# Multiply-accumulate operations per example: 4 output positions or tokens each.
_MACS = {
    "stem.weight": 4 * 8 * (2 * 2 * 2),
    **{
        f"blocks.{k}.{name}.weight": 4 * _DIM * _DIM
        for k in range(2)
        for name in ("q", "k", "proj")
    },
    "readout.weight": _DIM * 3,
}


class _Block(eqx.Module):
    q: eqx.nn.Linear
    k: eqx.nn.Linear
    proj: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        self.q, self.k, self.proj = (
            eqx.nn.Linear(_DIM, _DIM, use_bias=False, key=key) for _ in range(3)
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(self.proj)(jax.vmap(self.q)(x) * jax.vmap(self.k)(x))


class _Model(eqx.Module):
    """Convolution, two blocks and a linear readout, on ``(2, 4, 4)`` images."""

    stem: eqx.nn.Conv2d
    blocks: tuple[_Block, ...]
    readout: eqx.nn.Linear
    spare: eqx.nn.Linear | None

    def __init__(self, key: jax.Array, *, spare: bool = False):
        self.stem = eqx.nn.Conv2d(2, _DIM, 2, stride=2, use_bias=False, key=key)
        self.blocks = (_Block(key), _Block(key))
        self.readout = eqx.nn.Linear(_DIM, 3, use_bias=False, key=key)
        self.spare = eqx.nn.Linear(_DIM, _DIM, key=key) if spare else None

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.stem(x).reshape(_DIM, -1).T
        for block in self.blocks:
            x = block(x)
        return self.readout(jnp.mean(x, axis=0))


@pytest.fixture(scope="module")
def model() -> _Model:
    return random_module(_Model, scale=0.3)


@pytest.fixture(scope="module")
def batches() -> list[tuple[jax.Array, jax.Array]]:
    """Images and regression targets, in batches of different sizes."""
    return [
        (normal(size, 2, 4, 4, seed=size), normal(size, 3, seed=size + 50))
        for size in (3, 2)
    ]


@eqx.filter_jit
def _forward(model: _Model, x: jax.Array, y: jax.Array) -> jax.Array:
    return jax.vmap(model)(x)


@pytest.fixture(scope="module")
def diagonal_stats(model: _Model, batches: list[Any]) -> InputStatsBundle:
    return collect_input_stats(model, _forward, batches, stats=("hessian_diag",))


def _loss(model: _Model, x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.mean(jnp.sum((jax.vmap(model)(x) - y) ** 2, axis=-1))


def _rows(weight: Any) -> np.ndarray:
    return np.asarray(weight, dtype=np.float64).reshape(weight.shape[0], -1)


def _rounding_error(weight: jax.Array, choice: str) -> np.ndarray:
    """Round to a symmetric grid of 7 or 127 positive values per output channel."""
    rows = _rows(weight)
    scale = np.abs(rows).max(axis=1, keepdims=True) / {"w4": 7, "w8": 127}[choice]
    return np.round(rows / scale) * scale - rows


def _hessians(model: _Model, batches: list[Any]) -> dict[str, np.ndarray]:
    """Return the second moments of the vectors that each weight multiplies."""
    images = np.concatenate([np.asarray(x) for x, _ in batches]).astype(np.float64)
    patches = images.reshape(len(images), 2, 2, 2, 2, 2).transpose(0, 2, 4, 1, 3, 5)
    inputs = {"stem.weight": patches.reshape(-1, 8)}
    x = inputs["stem.weight"] @ _rows(model.stem.weight).T
    for k, block in enumerate(model.blocks):
        product = (x @ _rows(block.q.weight).T) * (x @ _rows(block.k.weight).T)
        inputs[f"blocks.{k}.q.weight"] = inputs[f"blocks.{k}.k.weight"] = x
        inputs[f"blocks.{k}.proj.weight"] = product
        x = x + product @ _rows(block.proj.weight).T
    inputs["readout.weight"] = x.reshape(len(images), 4, _DIM).mean(axis=1)
    return {path: x.T @ x / len(x) for path, x in inputs.items()}


def _damages(table: SensitivityTable) -> dict[tuple[str, str], float]:
    return {
        (group.group_id, score.choice_id): score.damage
        for group in table.groups
        for score in group.candidates
    }


def _score(model: Any, candidates: Any = None, **kwargs: Any) -> SensitivityTable:
    options = {"min_in_features": 1, "allow_conv": True, **kwargs}
    return score_sensitivity(model, candidates or _CANDIDATES, **options)


# --- Metrics --------------------------------------------------------------------------


def test_sse_scores_and_storage_need_no_data(model: _Model):
    table = _score(model, metric="sse")
    assert [group.members for group in table.groups] == [(path,) for path in _MACS]
    assert table.cost_units == {"storage_bits": "bits"}
    for group in table.groups:
        weight = node_at(model, group.group_id)
        assert group.sample_count is None
        assert [score.choice_id for score in group.candidates] == ["w4", "w8", "float"]
        for score, bits in zip(group.candidates[:2], (4, 8), strict=True):
            error = _rounding_error(weight, score.choice_id)
            np.testing.assert_allclose(score.damage, np.sum(error**2), rtol=1e-3)
            # One float32 scale for each output channel.
            storage = bits * weight.size + 32 * len(weight)
            assert score.costs == {"storage_bits": storage}
        assert group.candidates[2].damage == 0
        assert group.candidates[2].costs == {"storage_bits": 32 * weight.size}


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_sse_includes_the_rounding_of_the_deployed_weights(dtype: Any):
    linear = eqx.nn.Linear(64, 2, use_bias=False, key=jax.random.key(3))
    weight = jnp.arange(1, 65, dtype=dtype) / 64
    linear = eqx.tree_at(lambda m: m.weight, linear, jnp.stack([weight, -weight]))
    table = _score(linear, metric="sse")
    rows = _rows(linear.weight)
    for candidate, levels in zip(table.groups[0].candidates[:2], (7, 127), strict=True):
        scale = np.float32(1 / levels)
        decoded = (np.rint(rows.astype(np.float32) / scale) * scale).astype(dtype)
        expected = np.sum((rows - decoded.astype(np.float64)) ** 2)
        np.testing.assert_allclose(candidate.damage, expected, rtol=2e-6)


@pytest.mark.parametrize("source", ["batches", "block_stream", "full", "diagonal"])
def test_hessian_trace_is_the_output_error_of_each_layer(
    source: str, model: _Model, batches: list[Any], diagonal_stats: InputStatsBundle
):
    if source == "batches":
        table = _score(model, fn=_forward, batches=batches)
    elif source == "block_stream":
        device = jax.devices()[0]
        table = _score(model, fn=_forward, batches=batches, device=device)
    elif source == "full":
        stats = collect_input_stats(model, _forward, batches)
        table = _score(model, stats=stats)
    else:
        table = _score(model, stats=diagonal_stats)

    damages = _damages(table)
    for path, hessian in _hessians(model, batches).items():
        if source == "diagonal":
            hessian = np.diag(np.diag(hessian))
        for choice in ("w4", "w8"):
            error = _rounding_error(node_at(model, path), choice)
            expected = np.trace(error @ hessian @ error.T)
            np.testing.assert_allclose(damages[path, choice], expected, rtol=2e-3)
        assert damages[path, "float"] == 0

    assert table.cost_units == {"storage_bits": "bits", "weight_bitops": "bitops"}
    for group in table.groups:
        assert group.sample_count == (5 if group.group_id == "readout.weight" else 20)
        bitops = [score.costs["weight_bitops"] for score in group.candidates]
        assert bitops == [bits * _MACS[group.group_id] for bits in (4, 8, 32)]


@pytest.mark.parametrize("held_out", [False, True])
def test_scores_use_each_projections_actual_inputs_on_a_short_batch(held_out: bool):
    model = random_module(_Block)

    def forward(net, x):
        other = x if len(x) == _DIM else 4 * x
        return jax.vmap(net.q)(x) + jax.vmap(net.k)(other) + jax.vmap(net.proj)(x)

    def batch(prefix, x):
        return mxq.PTQBatch([f"{prefix}-{i}" for i in range(len(x))], x)

    # A diagonal second moment leaves GPTQ with no off-diagonal feedback.
    basis = jnp.eye(_DIM)
    rows = [batch("full", basis), batch("tail", basis[:3])]
    fitted = mxq.score_fitted(
        model,
        {"w4": _W4},
        forward,
        [batch("fit", basis)] if held_out else rows,
        score_batches=rows if held_out else None,
        min_in_features=1,
    )
    proxy = _score(model, {"w4": _W4}, fn=forward, batches=[r.inputs for r in rows])
    for path in ("q.weight", "k.weight", "proj.weight"):
        inputs = np.concatenate([basis, basis[:3] * (4 if path == "k.weight" else 1)])
        error = inputs @ _rounding_error(node_at(model, path), "w4").T
        expected = np.sum(error**2) / len(inputs)
        for table in (fitted, proxy):
            np.testing.assert_allclose(_damages(table)[path, "w4"], expected, rtol=2e-4)


def test_fitted_windows_keep_fit_and_scoring_rows_separate(
    model: _Model, batches: list[Any]
):
    # Every fitting input is zero, so the Hessian is dead and GPTQ must
    # fall back to rounding. Only the independent inputs determine damage.
    fit = mxq.PTQBatch(("a", "b", "c"), jax.tree.map(jnp.zeros_like, batches[0]))
    held = mxq.PTQBatch(("d", "e"), batches[1])
    with jax.default_matmul_precision("highest"):
        table = mxq.score_fitted(
            model,
            {"w4": _W4},
            _forward,
            [fit],
            score_batches=[held],
            min_in_features=1,
            device=jax.devices()[0],
            max_stats_device_bytes=1,
        )
    expected = _hessians(model, batches[1:])
    sites = {g.group_id for g in table.groups}
    assert sites == set(_MACS) - {"stem.weight"}
    for group in table.groups:
        path = group.group_id
        rows = 1 if path == "readout.weight" else 4
        assert table.metadata["fit_count"][path] == 3 * rows
        assert group.sample_count == 2 * rows
        assert table.metadata["rtn_fallbacks"][path] == ["w4"]
        err = _rounding_error(node_at(model, path), "w4")
        damage = np.trace(err @ expected[path] @ err.T)
        np.testing.assert_allclose(group.candidates[0].damage, damage, rtol=2e-4)


@jax.default_matmul_precision("highest")
def test_fisher_is_the_mean_squared_gradient_of_single_examples(
    model: _Model, batches: list[Any]
):
    gradients = [
        jax.tree.map(
            np.asarray, eqx.filter_grad(_loss)(model, x[i : i + 1], y[i : i + 1])
        )
        for x, y in batches
        for i in range(len(x))
    ]
    traces: list[tuple[int, int]] = []

    def _counting_loss(model: _Model, x: jax.Array, y: jax.Array) -> jax.Array:
        jaxpr = jax.make_jaxpr(lambda x: jax.vmap(model)(x))(x)
        traces.append((len(x), primitive_names(jaxpr).count("remat2")))
        return _loss(model, x, y)

    table = _score(
        model, metric="fisher_diagonal", loss_fn=_counting_loss, batches=iter(batches)
    )
    # After the analysis of a whole batch, each example runs alone, and the two blocks do
    # not keep their intermediate values for the backward pass.
    assert traces[0] == (3, 0)
    assert set(traces[1:]) == {(1, 2)}
    assert {group.sample_count for group in table.groups} == {5}
    assert (
        table.groups[0].candidates[0].costs["weight_bitops"] == 4 * _MACS["stem.weight"]
    )

    fisher = {
        path: jnp.asarray(
            np.mean([np.square(node_at(g, path)) for g in gradients], axis=0)
        )
        for path in _MACS
    }
    for (path, choice), damage in _damages(table).items():
        if choice != "float":
            error = _rounding_error(node_at(model, path), choice)
            expected = np.sum(_rows(fisher[path]) * error**2)
            np.testing.assert_allclose(damage, expected, rtol=2e-3)

    as_tree = eqx.tree_at(
        lambda tree: [node_at(tree, path) for path in fisher], model, [*fisher.values()]
    )
    for provided in (fisher, as_tree):
        same = _score(model, metric="fisher_diagonal", fisher=provided)
        assert _damages(same) == pytest.approx(_damages(table), rel=1e-5)
        assert same.cost_units == {"storage_bits": "bits"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda w: -w, "finite and non-negative"),
        (lambda w: w * jnp.inf, "finite and non-negative"),
        (lambda w: w[:1], "has shape"),
        (lambda w: None, "holds no array"),
    ],
    ids=["negative", "nonfinite", "wrong_shape", "missing"],
)
def test_rejects_an_invalid_fisher(change: Callable, message: str, model: _Model):
    fisher = {path: jnp.ones(node_at(model, path).shape) for path in _MACS}
    fisher["blocks.1.k.weight"] = change(fisher["blocks.1.k.weight"])
    with pytest.raises(ValueError, match=message):
        _score(model, metric="fisher_diagonal", fisher=fisher)


def test_rejects_nonfinite_gradients_and_unequal_example_axes(
    model: _Model, batches: list[Any]
):
    def _infinite_loss(model: _Model, x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.inf * _loss(model, x, y)

    options = {"metric": "fisher_diagonal"}
    with pytest.raises(ValueError, match="some gradients are NaN"):
        _score(model, loss_fn=_infinite_loss, batches=batches, **options)
    [(x, y), _] = batches
    with pytest.raises(ValueError, match="must count examples"):
        _score(
            model,
            loss_fn=lambda model, x, y: _loss(model, x, y[:1]),
            batches=[(x, y[:2])],
            **options,
        )


# --- Coverage -------------------------------------------------------------------------


def test_unused_weights_are_rejected_unless_zero_sensitivity_is_allowed(
    batches: list[Any],
):
    model = random_module(partial(_Model, spare=True), scale=0.3)
    with pytest.raises(ValueError, match=r"No candidate damages spare\.weight, "):
        _score(model, metric="fisher_diagonal", loss_fn=_loss, batches=batches)
    table = _score(model, fn=_forward, batches=batches, allow_zero_sensitivity=True)
    damages = _damages(table)
    assert [damages["spare.weight", choice] for choice in _CANDIDATES] == [0, 0, 0]
    assert damages["readout.weight", "w4"] > 0
    assert {s.costs["weight_bitops"] for s in table.groups[-1].candidates} == {0}


def test_activation_wrappers_change_neither_paths_nor_scores(
    model: _Model, diagonal_stats: InputStatsBundle
):
    wrapped = eqx.tree_at(
        lambda m: m.readout,
        model,
        ActQuantized(model.readout, eqx.nn.Lambda(jnp.zeros_like)),
    )
    scores = [_damages(_score(m, stats=diagonal_stats)) for m in (model, wrapped)]
    assert scores[0] == scores[1]


def test_rejects_statistics_of_other_weights(
    model: _Model, diagonal_stats: InputStatsBundle
):
    report = dataclasses.replace(diagonal_stats.report, sites={})
    partial = dataclasses.replace(diagonal_stats, sites={}, report=report)
    with pytest.raises(ValueError, match=r"stats does not cover stem\.weight, blocks"):
        _score(model, stats=partial)

    other = eqx.tree_at(lambda m: m.stem.weight, model, replace_fn=lambda w: 2 * w)
    with pytest.raises(ValueError, match="other values"):
        _score(other, stats=diagonal_stats)
    stale = _damages(_score(other, stats=diagonal_stats, allow_stale=True))
    fresh = _damages(_score(model, stats=diagonal_stats))
    # Twice the rounding error, with the same inputs.
    assert stale["stem.weight", "w4"] == pytest.approx(4 * fresh["stem.weight", "w4"])


class _GroupedModel(eqx.Module):
    depthwise: eqx.nn.Conv1d
    pointwise: eqx.nn.Conv1d
    upsample: eqx.nn.ConvTranspose1d

    def __init__(self, key: jax.Array):
        self.depthwise = eqx.nn.Conv1d(4, 4, 3, groups=4, key=key)
        self.pointwise = eqx.nn.Conv1d(4, 4, 1, key=key)
        self.upsample = eqx.nn.ConvTranspose1d(4, 4, 2, stride=2, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.upsample(self.pointwise(self.depthwise(x)))


def test_grouped_convolutions_are_left_out_of_hessian_scores(log_messages: list[str]):
    model = random_module(_GroupedModel, scale=0.3)
    table = _score(
        model, fn=lambda model, x: jax.vmap(model)(x), batches=[normal(2, 4, 5)]
    )
    groups = [group.group_id for group in table.groups]
    assert groups == ["pointwise.weight", "upsample.weight"]
    assert table.metadata == {"skipped": {"depthwise.weight": "grouped_conv"}}
    assert "depthwise.weight" in log_messages[0]
    assert len(_score(model, metric="sse").groups) == 3


def test_shifted_inputs_have_no_diagonal_hessian(
    model: _Model, diagonal_stats: InputStatsBundle
):
    path = "readout.weight"
    shifted = mxq.transport_input_stats(
        diagonal_stats, {path: (jnp.ones(_DIM), jnp.ones(_DIM))}, new_model_digest=""
    )
    with pytest.raises(ValueError, match="'readout.weight' were shifted.*hessian_full"):
        _score(model, stats=shifted, allow_stale=True)


# --- Candidates -----------------------------------------------------------------------


def test_each_weight_keeps_the_candidates_that_fit_and_pass_the_filter(model: _Model):
    seen = {}

    def _no_w8_in_blocks(
        path: str, layer: eqx.Module, spec: lignax.QSpec | None
    ) -> bool:
        seen.setdefault(path, (layer, []))[1].append(spec)
        return not (path.startswith("blocks") and spec == _W8)

    candidates = {"blocks": _W4_BLOCKS, "w8": _W8, "float": None}
    table = _score(model, candidates, metric="sse", candidate_filter=_no_w8_in_blocks)
    choices = {
        group.group_id: [score.choice_id for score in group.candidates]
        for group in table.groups
    }
    assert choices["stem.weight"] == ["w8", "float"]
    assert choices["blocks.0.q.weight"] == ["blocks", "float"]
    assert choices["readout.weight"] == ["blocks", "w8", "float"]
    layer, (conv_spec, _) = seen["stem.weight"]
    assert layer is model.stem
    assert conv_spec.encoding.scales[0].granularity == lignax.Channel((-3, -2, -1))

    with pytest.raises(ValueError, match=r"No candidate fits 'stem\.weight'"):
        _score(model, {"blocks": _W4_BLOCKS}, metric="sse")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metric": "trace"}, "metric must be one of"),
        ({}, "needs fn and batches, or stats"),
        ({"fn": _forward}, "Pass batches together"),
        ({"metric": "sse", "batches": []}, "Pass batches together"),
        ({"metric": "fisher_diagonal"}, "exactly one of loss_fn and fisher"),
        ({"metric": "sse", "fisher": {}}, "uses neither loss_fn nor fisher"),
    ],
)
def test_rejects_missing_or_unused_sources(
    kwargs: dict[str, Any], message: str, model: _Model
):
    with pytest.raises(ValueError, match=message):
        _score(model, **kwargs)


# --- Allocation -----------------------------------------------------------------------


def _cost(table: SensitivityTable, choices: tuple[int, ...], unit: str) -> float:
    picked = zip(table.groups, choices, strict=True)
    if unit == "damage":
        return sum(group.candidates[index].damage for group, index in picked)
    return sum(group.candidates[index].costs[unit] for group, index in picked)


def test_allocated_formats_quantize_convolutions_and_linear_layers(model: _Model):
    table = _score(model, metric="sse")
    table = SensitivityTable.from_json(table.to_json())
    limit = 16.0 * sum(node_at(model, path).size for path in _MACS)
    alloc = allocate_lp_hull(table, budget=limit)
    used = sum(
        score.costs["storage_bits"]
        for group in table.groups
        for score in group.candidates
        if score.choice_id == alloc.choices[group.group_id]
    )
    assert used <= limit

    choices = dict.fromkeys(_MACS, "w8") | {
        "stem.weight": "w4",
        "readout.weight": "float",
    }
    alloc = dataclasses.replace(alloc, choices=choices)
    wrapped = eqx.tree_at(
        lambda m: m.stem,
        model,
        ActQuantized(model.stem, eqx.nn.Lambda(lambda x: x)),
    )
    plan = allocation_to_quant_plan(model, alloc, table, _CANDIDATES)
    assert allocation_to_quant_plan(wrapped, alloc, table, _CANDIDATES) == plan
    quantized, _ = lignax.ptq.quantize_plan(model, plan, method="rtn")
    assert quantized.stem.weight.encoding.format.name == "int4_narrow"
    assert quantized.stem.weight.scale.shape == (_DIM, 1, 1, 1)
    assert quantized.blocks[1].proj.weight.encoding == _W8.encoding
    assert isinstance(quantized.readout.weight, jax.Array)

    # Reusing a name can invalidate either the budget or the score at equal bytes.
    full_range = dataclasses.replace(
        _W4,
        encoding=dataclasses.replace(_W4.encoding, format=lignax.formats.get("int4")),
    )
    for replacement in (_W8, full_range, dataclasses.replace(_W4, eps=0.1)):
        with pytest.raises(ValueError, match=r"stem\.weight.*w4"):
            allocation_to_quant_plan(
                model, alloc, table, _CANDIDATES | {"w4": replacement}
            )

    with pytest.raises(ValueError, match=r"holds no weight at readout\.weight"):
        allocation_to_quant_plan(
            eqx.tree_at(lambda m: m.readout, model, eqx.nn.Identity()),
            alloc,
            table,
            _CANDIDATES,
        )


def test_external_group_budget_covers_every_member_including_float(model: _Model):
    # The external solver has no Meristax layout metadata. Charge two 8 x 8
    # W4 matrices with one FP32 scale per output channel.
    bits = 2 * (_DIM * _DIM * 4 + _DIM * 32)
    group = GroupSensitivity(
        "attention",
        ("blocks.0.q.weight", "blocks.0.k.weight"),
        (CandidateScore("selected", 1.0, {"storage_bits": bits}),),
    )
    table = SensitivityTable(groups=(group,), metric="external")
    choice = allocate_lp_hull(table, budget=bits)
    allocation_to_quant_plan(model, choice, table, {"selected": _W4})
    for replacement in (_W8, None):
        with pytest.raises(ValueError, match="attention.*selected.*bits"):
            allocation_to_quant_plan(model, choice, table, {"selected": replacement})


def test_milp_allocation_is_optimal_under_two_budgets(
    model: _Model, batches: list[Any]
):
    pytest.importorskip("scipy")
    candidates = {"w4": _W4, "w8": _W8}
    table = _score(model, candidates, metric="sse", fn=_forward, batches=batches)
    units = ("storage_bits", "weight_bitops")
    everything = [*itertools.product(range(2), repeat=len(table.groups))]
    budgets = {
        unit: (_cost(table, everything[0], unit) + _cost(table, everything[-1], unit))
        * 0.5
        for unit in units
    }
    best = min(
        _cost(table, choices, "damage")
        for choices in everything
        if all(_cost(table, choices, unit) <= budgets[unit] for unit in units)
    )
    alloc = allocate_milp(table, budgets=budgets)
    chosen = tuple(
        [*candidates].index(alloc.choices[group.group_id]) for group in table.groups
    )
    assert all(_cost(table, chosen, unit) <= budgets[unit] for unit in units)
    assert _cost(table, chosen, "damage") == pytest.approx(best, rel=1e-3)


def test_budgets_limit_the_costs_that_they_name(model: _Model, batches: list[Any]):
    weight_config = ptq_config(allow_conv=True, method="rtn", bias_correction=False)
    # Storage of 4-bit weights with one float32 scale for each output channel.
    smallest = sum(
        4 * node_at(model, path).size + 32 * len(node_at(model, path)) for path in _MACS
    )
    for limit, bits in (
        ({"max_bytes": smallest // 8}, 4),
        ({"budgets": {"bytes": smallest / 8}}, 4),
        ({"budgets": {"storage_bits": smallest}}, 4),
        ({"budgets": {"weight_bitops": 8 * sum(_MACS.values())}}, 8),
    ):
        candidates = {"w4": _W4, "w8": _W8} if bits == 4 else {"w8": _W8, "float": None}
        weights = mxq.MixedPrecisionConfig(
            candidates=candidates, metric="sse", weight_config=weight_config, **limit
        )
        # One pass over the first batch counts operations, and nothing else reads data.
        data = (_forward, iter(batches)) if "weight_bitops" in str(limit) else ()
        quantized, report = mxq.quantize_ptq(model, *data, weights=weights)
        assert set(weight_formats(quantized).values()) == {f"int{bits}_narrow"}
        assert len(weight_formats(quantized)) == len(_MACS)
        assert report.allocation is not None
        assert report.to_dict()["allocation"] == report.allocation.to_dict()

    count = sum(node_at(model, path).size for path in _MACS)
    weights = partial(
        mxq.MixedPrecisionConfig, _CANDIDATES, metric="sse", weight_config=weight_config
    )
    with pytest.raises(ValueError, match="The least possible avg_bits is") as error:
        mxq.quantize_ptq(model, weights=weights(avg_bits=4))
    least = float(str(error.value).rpartition(" ")[-1].rstrip("."))
    assert smallest / count <= least <= smallest / count + 1e-3
    with pytest.raises(ValueError, match=r"No choice .* as low as .*storage_bits"):
        mxq.quantize_ptq(model, weights=weights(max_bytes=smallest // 8 - 1))
    with pytest.raises(ValueError, match="lets every weight stay in float"):
        mxq.quantize_ptq(model, weights=weights(avg_bits=33))


def test_budget_covers_weights_without_a_score():
    """Grouped convolutions have no Hessian, and take the widest quantized candidate."""
    model = random_module(_GroupedModel, scale=0.3)
    batches = [normal(2, 4, 5)]
    # At 3 positions, the 4 depthwise filters of 3 weights, a 4 by 4 matrix, and one for
    # each of 2 outputs.
    least = 3 * (8 * 4 * 3 + 4 * 4 * 4 + 4 * 4 * 4 * 2)
    quantize = partial(
        mxq.quantize_ptq, model, lambda model, x: jax.vmap(model)(x), batches
    )
    weights = partial(
        mxq.MixedPrecisionConfig, _CANDIDATES, weight_config=ptq_config(allow_conv=True)
    )
    quantized, report = quantize(weights=weights(budgets={"weight_bitops": least}))
    assert weight_formats(quantized) == {
        "depthwise.weight": "int8_narrow",
        "pointwise.weight": "int4_narrow",
        "upsample.weight": "int4_narrow",
    }
    # One scale per output channel.
    assert quantized.upsample.weight.scale.shape == (4, 1, 1)
    assert report.weight_ptq is not None and report.allocation is not None
    entry = report.weight_ptq.leaves["depthwise.weight"]
    assert (entry.method_effective, entry.fallback_reason) == ("rtn", "grouped_conv")
    assert report.allocation.choice_histogram == {"w8": 1, "w4": 2}
    with pytest.raises(ValueError, match="No choice of candidates"):
        quantize(weights=weights(budgets={"weight_bitops": least - 1}))


def test_given_fisher_information_weights_the_scores(model: _Model):
    """The damage ``sum(F * E**2)`` makes a weight with a large ``F`` the most sensitive."""
    paths = [path for path in _MACS if path != "stem.weight"]
    fisher = {path: jnp.ones_like(node_at(model, path)) for path in paths}
    favored = "blocks.1.proj.weight"
    fisher[favored] *= 1e6
    sizes = {path: node_at(model, path).size for path in paths}
    quantized, _ = mxq.quantize_ptq(
        model,
        weights=mxq.MixedPrecisionConfig(
            candidates={"w4": _W4, "w8": _W8},
            metric="fisher_diagonal",
            # Enough for 8 bits in a single weight, after the scales of all.
            budgets={
                "storage_bits": 4 * sum(sizes.values())
                + 32 * sum(len(node_at(model, path)) for path in paths)
                + 4 * sizes[favored]
            },
            weight_config=ptq_config(method="rtn"),
        ),
        fisher=fisher,
    )
    expected = dict.fromkeys(paths, "int4_narrow") | {favored: "int8_narrow"}
    assert weight_formats(quantized) == expected
