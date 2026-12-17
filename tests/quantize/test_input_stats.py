"""Tests for the statistics of weight inputs (meristax.quantize._input_stats)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

from meristax.core.layers import ActQuantized
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers._quantize import _apply_act_quant
from meristax.multimodal.models.embeddinggemma2.audio import ClippableLinear
from meristax.quantize._collector_rt import u64_to_int
from meristax.quantize._input_stats import (
    ObservedSite,
    SiteInputStats,
    collect_input_stats,
    require_matching_model,
    trace_first_batch,
    visit_input_stats,
)
from meristax.quantize._input_sums import InputReducer, PatchLayout
from meristax.quantize._paths import node_at
from support.deq import affine_deq
from support.quantized import forward_between
from support.random_models import normal, random_module
from support.subprocesses import assert_succeeds, start_hosts, start_python

_ALL_STATS = ("hessian_full", "hessian_diag", "act_abs_max", "act_minmax")
_DIM = 8


class _Block(eqx.Module):
    """Residual block whose first two projections share their input."""

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    proj: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        self.q, self.k, self.proj = (
            eqx.nn.Linear(_DIM, _DIM, key=key) for _ in range(3)
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(self.proj)(jax.vmap(self.q)(x) * jax.vmap(self.k)(x))


class _Model(eqx.Module):
    """Two stacks of two blocks around a projection, on ``(tokens, _DIM)`` inputs."""

    first: tuple[_Block, ...]
    middle: eqx.nn.Linear
    second: tuple[_Block, ...]

    def __init__(self, key: jax.Array):
        self.first = (_Block(key), _Block(key))
        self.middle = eqx.nn.Linear(_DIM, _DIM, key=key)
        self.second = (_Block(key), _Block(key))

    def __call__(self, x: jax.Array, *, between: Callable = lambda x: x) -> jax.Array:
        for block in self.first:
            x = between(block(x))
        x = jax.vmap(self.middle)(x)
        for block in self.second:
            x = between(block(x))
        return x


@eqx.filter_jit
def _forward(model: eqx.Module, x: jax.Array) -> Any:
    return jax.vmap(model)(x)


def _dense_inputs(model: _Model, batches: list[jax.Array]) -> dict[str, np.ndarray]:
    """Return every input vector of every weight of *model*."""

    def _apply(layer: Any, x: np.ndarray) -> np.ndarray:
        weight = layer.weight
        if isinstance(weight, lignax.QArray):
            weight = weight.dequantize()
        return x @ np.asarray(weight).T + np.asarray(layer.bias)

    inputs = {}
    x = np.concatenate([np.asarray(batch).reshape(-1, _DIM) for batch in batches])
    for name in ("first", "middle", "second"):
        if name == "middle":
            inputs["middle.weight"] = x
            x = _apply(model.middle, x)
            continue
        for index, block in enumerate(getattr(model, name)):
            product = _apply(block.q, x) * _apply(block.k, x)
            inputs[f"{name}.{index}.q.weight"] = x
            inputs[f"{name}.{index}.k.weight"] = x
            inputs[f"{name}.{index}.proj.weight"] = product
            x = x + _apply(block.proj, product)
    return inputs


def _assert_describes(stats: SiteInputStats, x: np.ndarray, rtol: float = 1e-4) -> None:
    """Check every statistic against its definition on the rows of *x*."""
    x = x.astype(np.float64)
    full = stats.input_stats
    tolerance = {"rtol": rtol, "atol": 1e-5 * np.square(x).mean()}
    assert (int(full.sample_count_hi) << 32) | int(full.sample_count_lo) == len(x)
    np.testing.assert_allclose(full.hessian(), x.T @ x / len(x), **tolerance)
    np.testing.assert_allclose(full.mean(), x.mean(0), **tolerance)
    np.testing.assert_allclose(full.act_abs_mean(), np.abs(x).mean(0), **tolerance)
    np.testing.assert_allclose(stats.hessian_diag, (x * x).mean(0), **tolerance)
    np.testing.assert_allclose(stats.act_abs_max, np.abs(x).max(0), **tolerance)
    np.testing.assert_allclose(stats.act_min, x.min(0), **tolerance)
    np.testing.assert_allclose(stats.act_max, x.max(0), **tolerance)


@pytest.fixture(scope="module")
def model() -> _Model:
    return random_module(_Model, scale=0.25)


@pytest.fixture(scope="module")
def batches() -> list[jax.Array]:
    return [normal(3, 5, _DIM, seed=seed) for seed in range(2)]


# --- Whole models ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "num_waves"),
    [
        ({}, 1),
        # Nine groups of weights, each with one matrix, six vectors and six counters.
        ({"max_stats_device_bytes": 4 * (6 * 8 + 4 * _DIM * (_DIM + 6))}, 3),
        # One wave for each of the four blocks, and one for the projection between them.
        ({"device": jax.devices()[0]}, 5),
        # The two groups of each block no longer fit together.
        ({"device": jax.devices()[0], "max_stats_device_bytes": 1}, 9),
        ({"conv_chunk_bytes": 4 * _DIM * 4}, 1),
    ],
    ids=["one_pass", "waves", "blocks", "waves_in_blocks", "chunks"],
)
@jax.default_matmul_precision("highest")
def test_statistics_match_their_definition_however_they_are_collected(
    kwargs: dict[str, Any],
    num_waves: int,
    model: _Model,
    batches: list[jax.Array],
):
    bundle = collect_input_stats(model, _forward, batches, stats=_ALL_STATS, **kwargs)
    expected = _dense_inputs(model, batches)
    assert bundle.sites.keys() == expected.keys()
    for path, stats in bundle.sites.items():
        _assert_describes(stats, expected[path])
    assert bundle.report.num_waves == num_waves

    assert ("first.0.q.weight", "first.0.k.weight") in bundle.shared_groups
    assert len(bundle.shared_groups) == 4
    assert bundle.sites["first.0.q.weight"] is bundle.sites["first.0.k.weight"]
    for site in bundle.report.sites.values():
        assert site.sample_count == 30
        assert site.macs_per_example == 5 * _DIM * _DIM
    json.dumps(bundle.report.to_dict(), allow_nan=False)
    assert f"13 of 13 weights observed in {num_waves} waves" in bundle.report.summary()


@jax.default_matmul_precision("highest")
def test_only_requested_statistics_of_planned_weights_are_returned(
    model: _Model, batches: list[jax.Array]
):
    rule = lignax.Rule("first.1.proj.weight", spec=lignax.presets.w8_per_channel)
    plan = lignax.QuantPlan(rules=(rule,))
    bundle = collect_input_stats(
        model, _forward, batches, plan=plan, stats=("hessian_diag",)
    )
    ((path, stats),) = bundle.sites.items()
    x = _dense_inputs(model, batches)[path]
    np.testing.assert_allclose(stats.hessian_diag, (x * x).mean(0), rtol=1e-4)
    assert (stats.input_stats, stats.act_abs_max, stats.act_min, stats.act_max) == (
        (None,) * 4
    )
    assert bundle.stats_requested == {"hessian_diag"}


@jax.default_matmul_precision("highest")
def test_activation_wrappers_change_neither_paths_nor_statistics(
    model: _Model, batches: list[jax.Array]
):
    wrapped = eqx.tree_at(
        lambda m: m.middle,
        model,
        ActQuantized(model.middle, eqx.nn.Lambda(jnp.zeros_like)),
    )
    bundle = collect_input_stats(wrapped, _forward, batches, stats=_ALL_STATS)
    for path, x in _dense_inputs(model, batches).items():
        _assert_describes(bundle.sites[path], x)
    reports = bundle.report.sites
    assert reports["middle.weight"].physical_path == "middle.layer.weight"
    assert reports["first.0.q.weight"].physical_path is None


def test_statistics_are_bound_to_the_values_of_the_model(
    model: _Model, batches: list[jax.Array]
):
    bundle = collect_input_stats(model, _forward, batches, stats=("act_abs_max",))
    changed = eqx.tree_at(lambda m: m.middle.bias, model, replace_fn=lambda b: b + 1)
    require_matching_model(bundle, model, allow_stale=False)
    require_matching_model(bundle, changed, allow_stale=True)
    with pytest.raises(ValueError, match="allow_stale=True"):
        require_matching_model(bundle, changed, allow_stale=False)


# --- Projections ------------------------------------------------------------------------


class _Convs(eqx.Module):
    """Convolutions with two input channels and as many outputs as patch entries."""

    layers: tuple[eqx.nn.Conv | eqx.nn.ConvTranspose, ...]

    def __call__(self, xs: tuple[jax.Array, ...]) -> list[jax.Array]:
        return [layer(x) for layer, x in zip(self.layers, xs, strict=True)]


def test_conv_statistics_relate_folded_weights_to_outputs():
    """``E[y yᵀ] = W H Wᵀ`` for the outputs ``y``, where ``W`` has full column rank."""
    conv, transposed = eqx.nn.Conv, eqx.nn.ConvTranspose
    sizes, layers = [], []
    for layer_type, size, kernel_size, kwargs in (
        (conv, (5, 4), (1, 1), {}),
        (conv, (7,), (3,), {"stride": 2, "padding": [(2, 0)], "dilation": 2}),
        (conv, (6, 5), (3, 2), {"stride": (2, 1), "padding": [(1, 0), (0, 2)]}),
        (conv, (5, 6), (2, 2), {"padding": "SAME", "dilation": (2, 1)}),
        (conv, (4, 3, 4), (2, 1, 3), {"stride": (1, 2, 1), "padding": (1, 0, 1)}),
        (transposed, (5, 4), (1, 1), {}),
        (transposed, (4, 3), (2, 2), {"stride": 2}),
        (transposed, (4, 3), (3, 2), {"stride": (2, 3), "output_padding": (1, 2)}),
        (transposed, (5,), (3,), {"stride": 2, "padding": [(1, 3)], "dilation": 2}),
        (transposed, (4, 5), (3, 2), {"stride": (2, 1), "padding": "SAME_LOWER"}),
        # The kernel is shorter than the stride, and the padding crops the input.
        (transposed, (6,), (2,), {"stride": 3, "padding": "SAME"}),
        (transposed, (6,), (2,), {"stride": 2, "padding": 3}),
    ):
        features = 2 * math.prod(kernel_size)
        sizes.append(size)
        layers.append(
            random_module(
                partial(
                    layer_type,
                    len(size),
                    2,
                    features,
                    kernel_size,
                    use_bias=False,
                    **kwargs,
                )
            )
        )
    model = _Convs(tuple(layers))
    xs = tuple(normal(3, 2, *size) + 0.5 for size in sizes)
    bundle = collect_input_stats(
        # Chunks of two to 25 vectors. The smallest ones cannot hold all three examples.
        model,
        _forward,
        [(xs,)],
        stats=("hessian_full", "hessian_diag"),
        conv_chunk_bytes=200,
    )
    for index, (layer, outputs) in enumerate(
        zip(layers, _forward(model, xs), strict=True)
    ):
        features = layer.out_channels
        stats = bundle.sites[f"layers.{index}.weight"]
        y = np.moveaxis(np.asarray(outputs, dtype=np.float64), 1, -1)
        y = y.reshape(-1, features)
        weight, _, _ = lignax.ptq.fold_weight_2d(
            layer.weight,
            lignax.Encoding(
                lignax.IntFormat(8), (lignax.ScaleLevel(lignax.Tensor(), "float32"),)
            ),
        )
        weight = np.asarray(weight, dtype=np.float64)
        assert np.linalg.matrix_rank(weight) == features
        hessian = np.asarray(stats.input_stats.hessian())
        if (
            isinstance(layer, transposed)
            and layer.kernel_size == (2, 2)
            and layer.stride == (2, 2)
        ):
            # Zero insertion leaves each output phase with one tap per
            # channel. Pooling all four phases recovers a full-rank Gram.
            assert np.linalg.matrix_rank(hessian) == features
            assert np.isfinite(np.linalg.cond(hessian))
            off_phase = (
                np.arange(features)[:, None] % 4 != np.arange(features)[None, :] % 4
            )
            np.testing.assert_array_equal(hessian[off_phase], 0)
        np.testing.assert_allclose(
            weight @ hessian @ weight.T, y.T @ y / len(y), atol=1e-5, err_msg=str(layer)
        )
        np.testing.assert_allclose(
            weight @ stats.input_stats.mean(), y.mean(0), atol=1e-5
        )
        np.testing.assert_allclose(stats.hessian_diag, np.diag(hessian), rtol=1e-5)
        site = bundle.report.sites[f"layers.{index}.weight"]
        assert site.sample_count == len(y)
        # A plain layer uses its kernel once per output position, a transposed one once
        # per input position.
        positions = len(y) / 3
        if isinstance(layer, transposed):
            positions = math.prod(sizes[index])
        assert site.macs_per_example == positions * features * features


def test_convolutions_without_a_folded_hessian_are_skipped():
    layers = eqx.nn.Sequential(
        [
            random_module(partial(eqx.nn.Conv1d, 4, 4, 3, groups=2)),
            random_module(
                partial(eqx.nn.Conv1d, 4, 4, 3, padding=1, padding_mode="CIRCULAR")
            ),
            random_module(partial(eqx.nn.Conv1d, 4, 4, 1)),
        ]
    )
    batches = [normal(2, 4, 9)]
    bundle = collect_input_stats(layers, _forward, batches)
    grouped, circular, pointwise = (f"layers.{index}.weight" for index in range(3))
    assert bundle.sites.keys() == {pointwise}
    reasons = {p: site.skip_reason for p, site in bundle.report.sites.items()}
    assert reasons == {
        grouped: "grouped_conv",
        circular: "non_zero_padding_conv",
        pointwise: None,
    }
    assert bundle.report.sites[grouped].macs_per_example == 7 * 4 * 2 * 3
    topology, _ = trace_first_batch(layers, _forward, batches, weight_paths=[circular])
    with pytest.raises(ValueError, match="non_zero_padding_conv"):
        visit_input_stats(
            layers,
            _forward,
            batches,
            lambda *_: {},
            paths=[circular],
            topology=topology,
        )


def test_clamped_projections_are_observed_behind_the_clamp():
    layer = eqx.tree_at(
        lambda m: (m.input_min, m.input_max),
        random_module(partial(ClippableLinear, 4, 3)),
        (jnp.asarray(-0.5), jnp.asarray(0.25)),
    )
    x = normal(16, 4)
    bundle = collect_input_stats(layer, _forward, [x], stats=_ALL_STATS)
    _assert_describes(bundle.sites["linear.weight"], np.clip(np.asarray(x), -0.5, 0.25))


class _Windows(eqx.Module):
    """Project tokens under one ``vmap`` over windows and one over tokens."""

    proj: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.vmap(jax.vmap(self.proj), in_axes=1, out_axes=1)(x)


def test_nested_vmaps_observe_every_vector_once():
    model = _Windows(random_module(partial(eqx.nn.Linear, 4, 3)))
    x = normal(2, 3, 5, 4)
    bundle = collect_input_stats(
        model, _forward, [x], stats=_ALL_STATS, conv_chunk_bytes=100
    )
    _assert_describes(bundle.sites["proj.weight"], np.asarray(x).reshape(-1, 4))
    assert bundle.report.sites["proj.weight"].macs_per_example == 15 * 12


def test_shared_statistics_account_for_repeated_inputs(model: _Model):
    def forward(block, x, y):
        return block.proj(
            block.q(x) + block.q(y) + block.q(x) + block.k(y) + block.k(x) + block.k(y)
        )

    x, y = normal(3, _DIM), normal(3, _DIM, seed=2)
    bundle = collect_input_stats(
        model.first[0],
        jax.vmap(forward, in_axes=(None, 0, 0)),
        [(x, y)],
        stats=_ALL_STATS,
    )
    _assert_describes(bundle.sites["q.weight"], np.concatenate([x, y, x]))
    _assert_describes(bundle.sites["k.weight"], np.concatenate([y, x, y]))


class _Masked(eqx.Module):
    """Hide padding tokens from whatever observes the input of the projection."""

    proj: Any

    def __call__(self, x: jax.Array, valid: jax.Array) -> jax.Array:
        if isinstance(self.proj, ActQuantized):
            _apply_act_quant(self.proj.quantizer, x, valid_mask=valid)
            return jax.vmap(self.proj.layer)(x)
        return jax.vmap(self.proj)(x)


@pytest.mark.parametrize("lengths", [(4, 2), (6, 6)])
def test_masked_tokens_are_left_out(lengths):
    model = _Masked(random_module(partial(eqx.nn.Linear, 4, 3)))
    x = np.array(normal(2, 6, 4))
    valid = np.arange(6) < np.asarray(lengths)[:, None]
    x[:, 0] = 0
    x[~valid] = np.nan
    bundle = collect_input_stats(
        model,
        lambda model, x, valid: jax.vmap(model)(x, valid[..., None]),
        [(jnp.asarray(x), jnp.asarray(valid))],
        stats=_ALL_STATS,
    )
    _assert_describes(bundle.sites["proj.weight"], x[valid])
    report = bundle.report.sites["proj.weight"]
    assert report.valid_mask_active
    assert report.excluded_rows == (~valid).sum()
    assert report.zero_row_fraction == pytest.approx(2 / valid.sum())


@pytest.mark.parametrize("sharing", ["always", "never", "first_batch"])
@pytest.mark.parametrize("batched", [True, False])
def test_shared_inputs_must_use_the_same_valid_tokens(sharing: str, batched: bool):
    model = tuple(
        _Masked(random_module(partial(eqx.nn.Linear, 4, 3))) for _ in range(2)
    )
    x = normal(6, 4)
    valid = jnp.arange(6) < 3

    def forward(pair, x, valid):
        shared = sharing == "always" or (sharing == "first_batch" and len(x) == 6)
        other = valid if shared else ~valid
        if batched:
            return _apply_linear(
                pair[0].proj, x, valid_mask=valid[:, None]
            ) + _apply_linear(pair[1].proj, x, valid_mask=other[:, None])
        return pair[0](x, valid[:, None]) + pair[1](x, other[:, None])

    batches = [(x, valid), (x[2:5], valid[2:5])]
    bundle = collect_input_stats(model, forward, batches, stats=_ALL_STATS)
    a, b = bundle.sites.values()
    assert (a is b) == (sharing == "always")
    _assert_describes(a, np.concatenate([x[:3], x[2:3]]))
    first = x[3:] if sharing == "never" else x[:3]
    last = x[2:3] if sharing == "always" else x[3:5]
    _assert_describes(b, np.concatenate([first, last]))

    if sharing == "first_batch":
        source = iter(batches) if batched else lambda: batches
        with pytest.raises(ValueError, match="Shared inputs.*list or tuple"):
            collect_input_stats(model, forward, source)


def test_patches_that_cover_a_masked_position_are_left_out():
    conv = random_module(partial(eqx.nn.Conv1d, 1, 1, 2, padding=[(1, 0)]))
    reducer = InputReducer(
        2, frozenset({"hessian_full"}), 1 << 20, PatchLayout.of(conv)
    )
    x = jnp.asarray([[[1.0, 2.0, 3.0, 4.0]]])
    sums = reducer.observe(x, jnp.asarray([[True, True, False, True]]))
    # Patches are (0, 1), (1, 2), (2, 3) and (3, 4).
    np.testing.assert_array_equal(sums.gram, [[1, 2], [2, 5]])
    np.testing.assert_array_equal(u64_to_int(sums.counts), [2, 0, 0, 2, 2, 0])


def test_deq_cells_are_observed_at_their_fixed_point():
    """The solution of ``z = (z + x) / 2`` is ``x``, so the weight receives ``2 x``."""
    block = affine_deq(gain=0.5, max_steps=60)
    x = normal(6, 4)

    def _solve(model: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(lambda x: model(x, inference=True)[0])(x)

    bundle = collect_input_stats(block, _solve, [x], stats=_ALL_STATS)
    (stats,) = bundle.sites.values()
    _assert_describes(stats, 2 * np.asarray(x), rtol=1e-3)
    (solves,) = bundle.deq_stats.values()
    assert (solves.total_examples, solves.non_converged_count) == (6, 0)


# --- Invalid inputs -------------------------------------------------------------------------


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_inputs_are_rejected(value: float):
    linear = random_module(partial(eqx.nn.Linear, 4, 2))
    x = jnp.ones((3, 4)).at[1, 2].set(value)
    with pytest.raises(ValueError, match="1 input vectors of 'weight' are not finite"):
        collect_input_stats(linear, _forward, [x])


@pytest.mark.parametrize("statistic", ["hessian_full", "hessian_diag"])
def test_finite_inputs_can_overflow_their_second_moments(statistic: str):
    linear = random_module(partial(eqx.nn.Linear, 4, 2))
    x = jnp.full((4, 4), 1e19, dtype=jnp.float32)
    with pytest.raises(ValueError, match="moments of 'weight' overflow float32"):
        collect_input_stats(linear, _forward, [x], stats=(statistic,))


def test_padding_is_suspected_if_many_vectors_are_zero(log_messages: list[str]):
    linear = random_module(partial(eqx.nn.Linear, 4, 2))
    x = jnp.ones((10, 4)).at[:4].set(0)
    bundle = collect_input_stats(linear, _forward, [x])
    assert bundle.report.sites["weight"].zero_row_fraction == pytest.approx(0.4)
    assert "40% of the input vectors of 'weight'" in "".join(log_messages)


def test_weights_that_never_run_are_left_out_only_if_allowed():
    layers = [random_module(partial(eqx.nn.Linear, 4, 4))] * 2

    def _run_first(layers: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(layers[0])(x)

    batches = [jnp.ones((2, 4))]
    with pytest.raises(ValueError, match=r"1\.weight.*allow_unobserved=True"):
        collect_input_stats(layers, _run_first, batches)
    bundle = collect_input_stats(layers, _run_first, batches, allow_unobserved=True)
    assert bundle.sites.keys() == {"0.weight"}
    assert bundle.report.sites["1.weight"].skip_reason == "unobserved"


def test_single_use_batches_suffice_for_one_pass_only(
    model: _Model, batches: list[jax.Array]
):
    batches = [batches[0], batches[1][:2]]
    bundle = collect_input_stats(model, _forward, iter(batches), stats=("act_abs_max",))
    assert bundle.report.sites["middle.weight"].sample_count == 25
    for kwargs in ({"max_stats_device_bytes": 1}, {"device": jax.devices()[0]}):
        with pytest.raises(ValueError, match="single-use iterator"):
            collect_input_stats(model, _forward, iter(batches), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stats": ()}, "stats must name"),
        ({"stats": ("gram",)}, "stats must name"),
        ({"conv_chunk_bytes": 0}, "conv_chunk_bytes must be an int >= 1"),
        ({"max_stats_device_bytes": 1.5}, "max_stats_device_bytes must be an int >= 1"),
    ],
)
def test_invalid_settings_are_rejected(
    kwargs: dict[str, Any], message: str, model: _Model
):
    with pytest.raises(ValueError, match=message):
        collect_input_stats(model, _forward, [], **kwargs)


# --- Visitor ------------------------------------------------------------------------------


def _visit(
    model: _Model,
    batches: list[jax.Array],
    visit: Callable[[Any, Mapping[str, ObservedSite]], Mapping[str, Any]],
    *,
    fn: Callable[..., Any] = _forward,
    paths: Any = None,
    **kwargs: Any,
) -> tuple[_Model, dict[str, ObservedSite], list[set[str]]]:
    """Visit *model*, and also return the observed sites and how they were grouped."""
    paths = list(_dense_inputs(model, batches)) if paths is None else paths
    topology, _ = trace_first_batch(model, fn, batches, weight_paths=paths)
    observed: dict[str, ObservedSite] = {}
    calls = []

    def _record(sites: Mapping[str, ObservedSite]) -> Mapping[str, Any]:
        observed.update(sites)
        calls.append(set(sites))
        return visit(model, sites)

    model, _, _ = visit_input_stats(
        model,
        fn,
        batches,
        _record,
        paths=paths,
        topology=topology,
        stats=_ALL_STATS,
        **kwargs,
    )
    return model, observed, calls


def _quantize(model: _Model, sites: Mapping[str, ObservedSite]) -> dict[str, Any]:
    """Round the visited weights coarsely enough to change later inputs."""
    spec = dataclasses.replace(lignax.presets.w4_per_channel, range=lignax.AbsMax())
    return {path: lignax.quantize(node_at(model, path), spec) for path in sites}


@jax.default_matmul_precision("highest")
def test_later_statistics_include_the_effect_of_new_values(
    model: _Model, batches: list[jax.Array]
):
    # The per-stream second moments cannot reveal a row permutation,
    # but the cross moments must still pair the same observations.
    class ShufflingBatches(list):
        reverse_rows = False

        def __iter__(self):
            self.reverse_rows = not self.reverse_rows
            for batch in super().__iter__():
                yield batch[::-1] if self.reverse_rows else batch

    quantized, observed, calls = _visit(
        model, ShufflingBatches(batches), _quantize, dual_stream=True
    )
    # Two streams are compared again after each layer of a block, in execution order.
    assert calls == [
        {f"{stack}.{k}.{layer}.weight" for layer in layers}
        for stack in ("first", "second")
        for k in range(2)
        for layers in (("q", "k"), ("proj",))
    ] + [{"middle.weight"}]

    original = _dense_inputs(model, batches)
    current = model
    for paths in map(sorted, calls):
        dense = _dense_inputs(current, batches)
        for path in paths:
            site, x, reference = observed[path], dense[path], original[path]
            _assert_describes(site.stats, x, rtol=1e-3)
            if path == "middle.weight":
                assert site.execution_mode == "dag_symmetric_fallback"
                assert "not in a stack" in site.fallback_reason
                assert site.cross_cov is None
                continue
            assert site.execution_mode == "block_streamed"
            assert site.fallback_reason is None
            np.testing.assert_allclose(
                site.cross_cov,
                x.T @ (reference - x) / len(x),
                atol=1e-5 * np.square(x).sum(1).mean(),
            )
            np.testing.assert_allclose(site.float_mean, reference.mean(0), atol=1e-4)
        assert all(
            isinstance(node_at(quantized, path), lignax.QArray) for path in paths
        )
        current = eqx.tree_at(
            lambda m, paths=paths: [node_at(m, path) for path in paths],
            current,
            [node_at(quantized, path) for path in paths],
        )
    # Errors of the first block reach the following ones.
    assert np.abs(observed["first.0.q.weight"].cross_cov).max() < 1e-5
    assert np.abs(observed["first.1.q.weight"].cross_cov).max() > 1e-3


@pytest.mark.parametrize(
    ("kwargs", "mode", "reason"),
    [
        ({"fn": forward_between}, "windowed_full_model", "not in a stack"),
        ({"max_host_cache_bytes": 100}, "windowed_full_model", "the limit of 100"),
        ({"stream_blocks": False}, "windowed_full_model", None),
    ],
    ids=["not_a_trunk", "cache_too_small", "disabled"],
)
@jax.default_matmul_precision("highest")
def test_weights_outside_of_streamed_blocks_use_the_whole_model(
    kwargs: dict[str, Any],
    mode: str,
    reason: str | None,
    model: _Model,
    batches: list[jax.Array],
):
    paths = ["first.1.q.weight", "first.1.k.weight", "second.0.proj.weight"]
    # One window for each group, so the second one sees the new values of the first.
    quantized, observed, calls = _visit(
        model, batches, _quantize, paths=paths, max_stats_device_bytes=1, **kwargs
    )
    assert calls == [set(paths[:2]), set(paths[2:])]
    for site in observed.values():
        assert site.execution_mode == mode
        assert (site.fallback_reason is None) == (reason is None)
        assert reason is None or reason in site.fallback_reason
    _assert_describes(
        observed[paths[0]].stats, _dense_inputs(model, batches)[paths[0]], rtol=1e-3
    )
    # The weight of the last window does not affect its own inputs.
    _assert_describes(
        observed[paths[2]].stats, _dense_inputs(quantized, batches)[paths[2]], rtol=1e-3
    )


def test_visitors_may_only_change_what_is_not_fixed_yet(
    model: _Model, batches: list[jax.Array]
):
    def _change_middle(model: _Model, sites: Any) -> dict[str, Any]:
        return {"middle.weight": 2 * model.middle.weight}

    paths = ["first.0.q.weight"]
    with pytest.raises(ValueError, match=r"'middle.weight' is outside of the visited"):
        _visit(model, batches, _change_middle, paths=paths)
    with pytest.raises(ValueError, match="read-only"):
        _visit(
            model,
            batches,
            _change_middle,
            paths=paths,
            stream_blocks=False,
            read_only=True,
        )


def test_paired_streams_are_compared_chunk_by_chunk():
    """Vectors that are missing in either stream count in neither."""
    rng = np.random.default_rng(0)
    x, reference = rng.normal(size=(2, 23, 5)).astype(np.float32)
    valid = np.arange(23) % 4 != 1
    reducer = InputReducer(5, frozenset({"hessian_full"}), chunk_bytes=4 * 5 * 7)
    sums = reducer.observe(*map(jnp.asarray, (x, valid, reference, valid)))
    used, others = x[valid], reference[valid]
    np.testing.assert_allclose(sums.gram, used.T @ used, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(sums.cross, used.T @ (others - used), atol=1e-4)
    np.testing.assert_allclose(sums.reference_sum, others.sum(0), atol=1e-5)
    np.testing.assert_array_equal(u64_to_int(sums.counts), [17, 0, 0, 6, 17, 0])
    different = valid.copy()
    different[-2:] = ~different[-2:]
    mismatched = reducer.observe(*map(jnp.asarray, (x, valid, reference, different)))
    assert u64_to_int(mismatched.counts)[-1] == 2


# --- Several devices and processes -----------------------------------------------------------

_MULTIDEVICE = """
import sys
import jax
if len(sys.argv) > 1:
    port, host = sys.argv[1], int(sys.argv[2])
    jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=2, process_id=host)
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from meristax.quantize._input_stats import collect_input_stats

class Block(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    def __call__(self, x):
        return x + self.fc2(self.fc1(x))

class Model(eqx.Module):
    blocks: tuple[Block, ...]
    def __call__(self, x):
        for block in self.blocks:
            x = block(x)
        return x

rng = np.random.default_rng(0)
linear = eqx.filter_eval_shape(eqx.nn.Linear, 4, 4, key=jax.random.key(0))
layers = [
    jax.tree.map(lambda leaf: jnp.asarray(rng.normal(size=leaf.shape), "float32"), linear)
    for _ in range(4)
]
model = Model((Block(*layers[:2]), Block(*layers[2:])))
fn = eqx.filter_jit(lambda model, x: jax.vmap(model)(x))
x = rng.normal(size=(16, 4)).astype(np.float32)

if jax.process_count() > 1:
    # The hosts see a different number of examples.
    batch = jnp.asarray(x[:6] if host == 0 else x[6:])
    runs = [(fn, None), (fn, jax.local_devices()[0])]

    def routed(block, x):
        other = x if len(x) < 8 else 2 * x
        return jax.vmap(block.fc1)(x) + jax.vmap(block.fc2)(other)

    # Different routing would leave one host waiting for a second reduction.
    for data, message in (
        ([batch], "routing differs"),
        ([batch] if host else [], "failed on host 0" if host else "batches is empty"),
    ):
        try:
            collect_input_stats(model.blocks[0], routed, data)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)
else:
    assert jax.device_count() == 4
    mesh = jax.make_mesh((4,), ("data",))
    batch = jax.device_put(x, NamedSharding(mesh, P("data")))

    # The scan processes one example at a time even with an explicit data
    # axis. The gradient at the last output is exactly the example itself.
    from meristax.quantize._reconstruct import _output_fishers
    from meristax.quantize._topology import trace_trunk

    with jax.set_mesh(mesh):
        replica = jax.device_put(model, NamedSharding(mesh, P()))
        trunk = trace_trunk(replica, fn, batch, "blocks")
        fisher = _output_fishers(
            replica, lambda m, x: jnp.sum(fn(m, x) * x), [batch], trunk.calls, rank=4
        )["blocks.1"]
        dense = x.T @ x
        actual = np.diag(fisher.diagonal) + np.asarray(fisher.factor @ fisher.factor.T)
        np.testing.assert_allclose(actual, dense / np.diag(dense).mean(), atol=1e-5)

    @eqx.filter_jit
    def mapped(model, x):
        return jax.shard_map(
            lambda x: jax.vmap(model)(x), mesh=mesh, out_specs=P("data")
        )(x)

    runs = [(fn, None), (fn, NamedSharding(mesh, P())), (mapped, None)]

for fn, device in runs:
    bundle = collect_input_stats(
        model, fn, [batch, batch], stats=("hessian_full", "act_minmax"),
        conv_chunk_bytes=80, device=device,
    )
    assert bundle.report.num_waves == (1 if device is None else 2)
    inputs = x
    for name, layer in zip(("0.fc1", "0.fc2", "1.fc1", "1.fc2"), layers):
        stats = bundle.sites[f"blocks.{name}.weight"]
        assert bundle.report.sites[f"blocks.{name}.weight"].sample_count == 32
        np.testing.assert_allclose(
            stats.input_stats.hessian(), inputs.T @ inputs / 16, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(stats.act_min, inputs.min(0), atol=1e-6)
        np.testing.assert_allclose(stats.act_max, inputs.max(0), atol=1e-6)
        outputs = inputs @ np.asarray(layer.weight).T + np.asarray(layer.bias)
        if name.endswith("fc1"):
            block_inputs, inputs = inputs, outputs
        else:
            inputs = block_inputs + outputs
"""


def test_multidevice_and_multihost_statistics_cover_all_examples():
    processes = [start_python(_MULTIDEVICE, devices=4), *start_hosts(_MULTIDEVICE)]
    for process in processes:
        assert_succeeds(process)
