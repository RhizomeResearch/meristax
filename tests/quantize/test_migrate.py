"""Tests for cross-layer scale migration (meristax.quantize._migrate)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

from meristax.core.layers import (
    ActQuantized,
    Attention,
    AttentionActQuant,
    SwiGlu,
    SwiGluFused,
)
from meristax.core.layers.norm import LayerNorm2d, SimpleNorm2d
from meristax.quantize._configs import MigrationConfig
from meristax.quantize._input_stats import InputStatsBundle, collect_input_stats
from meristax.quantize._migrate import migrate_scales, transport_input_stats
from meristax.quantize._plan import exact_path_plan
from meristax.vision.layers.attention import MaskedKeyAttention
from support.random_models import normal, random_module

_ALL_STATS = ("hessian_full", "hessian_diag", "act_abs_max", "act_minmax")
_W4 = replace(lignax.presets.w4_per_channel, range=lignax.absmax)


def _channel_scales(size: int, seed: int) -> jax.Array:
    return jnp.exp(normal(size, seed=seed))


class _Mixed(eqx.Module):
    """Norms with and without bias in front of linear layers and convolutions.

    ``mlp.w12`` ends one bridge and starts another.
    """

    norm: eqx.nn.LayerNorm
    mlp: SwiGluFused
    rms: eqx.nn.RMSNorm
    linear: eqx.nn.Linear
    image_norm: LayerNorm2d
    conv: eqx.nn.Conv2d
    simple_norm: SimpleNorm2d
    padded_conv: eqx.nn.Conv2d

    def __init__(self, key: jax.Array):
        self.norm = eqx.nn.LayerNorm(8)
        self.mlp = SwiGluFused(8, hidden_dim=24, key=key)
        self.rms = eqx.nn.RMSNorm(8)
        self.linear = eqx.nn.Linear(8, 16, key=key)
        self.image_norm = LayerNorm2d(4)
        self.conv = eqx.nn.Conv2d(4, 4, (2, 3), key=key)
        self.simple_norm = SimpleNorm2d(4)
        self.padded_conv = eqx.nn.Conv2d(4, 2, 3, padding=1, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.mlp(jax.vmap(self.norm)(x), inference=True)
        x = jax.vmap(lambda x: self.linear(self.rms(x)))(x)
        x = self.conv(self.image_norm(x.reshape(4, 4, -1)))
        return self.padded_conv(self.simple_norm(x))


_MIXED_BRIDGES = {
    "norm": ("mlp.w12",),
    "rms": ("linear",),
    "image_norm": ("conv",),
    "simple_norm": ("padded_conv",),
    "mlp.w12": ("mlp.w3",),
}
_MIXED_WEIGHTS = [f"{path}.weight" for [path] in _MIXED_BRIDGES.values()]


@eqx.filter_jit
def _run(model: eqx.Module, *args: Any) -> Any:
    return jax.vmap(model)(*args)


@eqx.filter_jit
def _run_inference(model: eqx.Module, x: jax.Array) -> jax.Array:
    return jax.vmap(lambda x: model(x, inference=True))(x)


def _with_granularity(spec: lignax.QSpec, granularity: Any) -> lignax.QSpec:
    level = replace(spec.encoding.scales[0], granularity=granularity)
    return replace(spec, encoding=replace(spec.encoding, scales=(level,)))


_W4_PER_TENSOR = _with_granularity(_W4, lignax.Tensor())
_W4_CONV = _with_granularity(_W4, lignax.Channel((-3, -2, -1)))
_MIXED_PLAN = exact_path_plan(
    (path, _W4_CONV if "conv" in path else _W4) for path in _MIXED_WEIGHTS
)


@pytest.fixture(scope="module")
@jax.default_matmul_precision("highest")
def mixed() -> tuple[_Mixed, list[jax.Array], InputStatsBundle]:
    """A model with uneven channels, batches, and all their input statistics."""
    model = eqx.tree_at(
        lambda m: (
            m.norm.weight,
            m.norm.bias,
            m.rms.weight,
            m.rms.bias,
            m.image_norm.weight,
            m.image_norm.bias,
            m.simple_norm.weight,
        ),
        # With this seed, AWQ rescales the channels of every bridge.
        random_module(_Mixed, seed=4),
        (
            _channel_scales(8, 0),
            normal(8, seed=1),
            _channel_scales(8, 2),
            normal(8, seed=3),
            _channel_scales(4, 4),
            normal(4, seed=5),
            _channel_scales(4, 6),
        ),
    )
    batches = [normal(4, 6, 8, seed=seed) for seed in (7, 8)]
    stats = collect_input_stats(model, _run, batches, stats=_ALL_STATS)
    return model, batches, stats


def _statuses(report: Any) -> dict[str, str]:
    return {
        entry.upstream_path: entry.skip_reason or entry.status
        for entry in report.bridges
    }


@pytest.mark.parametrize(
    ("method", "migrated"),
    [
        ("smoothquant", set(_MIXED_BRIDGES)),
        ("awq", set(_MIXED_BRIDGES)),
        ("repq_ln", {"norm", "rms", "image_norm"}),
    ],
)
@jax.default_matmul_precision("highest")
def test_migration_keeps_the_function_and_predicts_the_new_statistics(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
    method: Any,
    migrated: set[str],
):
    model, batches, stats = mixed
    plan = _MIXED_PLAN if method == "awq" else None
    rescaled, new_stats, report = migrate_scales(model, stats, config=method, plan=plan)
    assert {e.upstream_path: e.downstream_paths for e in report.bridges} == (
        _MIXED_BRIDGES
    )
    assert migrated == {
        entry.upstream_path for entry in report.bridges if entry.status == "migrated"
    }
    for entry in report.bridges:
        if entry.status == "migrated":
            assert entry.scale_max > 1.2 * entry.scale_min
            assert entry.shift_folded is (method == "repq_ln")
    # Small outputs are sums of terms as large as the largest outputs, and have their
    # rounding errors, which depend on the kernels that XLA chooses in each GPU process.
    outputs = _run(model, batches[0])
    np.testing.assert_allclose(
        _run(rescaled, batches[0]), outputs, rtol=0, atol=4e-6 * jnp.max(abs(outputs))
    )

    observed = collect_input_stats(rescaled, _run, batches, stats=_ALL_STATS)
    assert new_stats.model_digest == observed.model_digest == report.model_digest_after
    assert report.model_digest_before == stats.model_digest
    for path, site in new_stats.sites.items():
        expected = observed.sites[path]
        moved = method == "repq_ln" and path.rpartition(".")[0] in {
            downstream
            for upstream in migrated
            for downstream in _MIXED_BRIDGES[upstream]
        }
        if moved:
            # A shift moves the magnitudes in ways their old mean and extrema do not tell.
            assert not site.act_abs_mean_valid
            assert site.act_abs_max is site.act_min is site.act_max is None
            assert not np.any(site.input_stats.act_abs_sum)
            expected = replace(
                expected,
                input_stats=replace(
                    expected.input_stats, act_abs_sum=site.input_stats.act_abs_sum
                ),
                act_abs_max=None,
                act_min=None,
                act_max=None,
                act_abs_mean_valid=False,
            )
        jax.tree.map(
            lambda actual, wanted: np.testing.assert_allclose(
                actual, wanted, rtol=1e-4, atol=2e-5 * (1 + np.max(np.abs(wanted)))
            ),
            site,
            expected,
        )


def test_low_precision_parameters_are_rounded_once(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    _, _, stats = mixed

    def cast(model: _Mixed, dtype: Any) -> _Mixed:
        return jax.tree.map(
            lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, model
        )

    low = cast(mixed[0], jnp.bfloat16)
    from_low, _, _ = migrate_scales(low, stats, allow_stale=True)
    from_high, _, _ = migrate_scales(cast(low, jnp.float32), stats, allow_stale=True)
    assert eqx.tree_equal(from_low, cast(from_high, jnp.bfloat16))


def _observed_inputs(x: Any) -> np.ndarray:
    return np.asarray(x, np.float64).reshape(-1, np.shape(x)[-1])


class _Normed(eqx.Module):
    """The sum of two projections of a normalized input."""

    norm: eqx.Module
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.norm(x)
        return self.first(x) + self.second(x)


def _normed(norm: eqx.Module) -> _Normed:
    build = partial(eqx.nn.Linear, 8, 8)
    return _Normed(norm, *(random_module(build, seed=seed) for seed in (1, 2)))


def _uneven_normed() -> _Normed:
    norm = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        eqx.nn.LayerNorm(8),
        (_channel_scales(8, 20), normal(8, seed=21)),
    )
    return _normed(norm)


def test_smoothquant_balances_the_largest_inputs_and_weights_of_each_channel():
    model = _uneven_normed()
    # One channel is always zero, and one is so large that its scale is clamped.
    model = eqx.tree_at(
        lambda m: (m.norm.weight, m.norm.bias),
        model,
        (
            model.norm.weight.at[:2].set(jnp.array([0.0, 1e4])),
            model.norm.bias.at[0].set(0.0),
        ),
    )
    # A channel can be active even when all downstream weights ignore it.
    model = eqx.tree_at(
        lambda m: (m.first.weight, m.second.weight),
        model,
        replace_fn=lambda w: w.at[:, 2].set(0),
    )
    batch = normal(16, 8, seed=22)
    rescaled, stats, report = migrate_scales(
        model, _run, [batch], config=MigrationConfig(alpha=0.6, scale_max=50.0)
    )
    assert stats is None

    act_max = np.abs(_observed_inputs(_run(model.norm, batch))).max(axis=0)
    weights = np.concatenate([model.first.weight, model.second.weight])
    width = np.abs(weights).max(axis=0)
    scale = np.divide(
        act_max**0.6, width**0.4, where=width > 0, out=np.ones_like(width)
    )
    scale[0] = 1.0
    assert scale[1] > 50
    scale[1] = 50.0
    np.testing.assert_allclose(
        rescaled.norm.weight, model.norm.weight / scale, rtol=1e-5
    )
    np.testing.assert_allclose(rescaled.norm.bias, model.norm.bias / scale, rtol=1e-5)
    for old, new in (
        (model.first, rescaled.first),
        (model.second, rescaled.second),
    ):
        np.testing.assert_allclose(new.weight, old.weight * scale, rtol=1e-5)
        np.testing.assert_array_equal(new.bias, old.bias)
    [entry] = report.bridges
    assert entry.num_clamped_channels == 1
    np.testing.assert_allclose(
        [entry.scale_min, entry.scale_max, entry.scale_p99],
        [scale.min(), 50.0, np.percentile(scale, 99)],
        rtol=1e-5,
    )


def test_bridges_between_projections_rescale_the_weights_that_norm_bridges_left(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, _, stats = mixed
    rescaled, _, _ = migrate_scales(model, stats)

    def scale_of(path: str, weight: np.ndarray) -> np.ndarray:
        act_max = np.asarray(stats.sites[f"{path}.weight"].act_abs_max)
        return np.sqrt(act_max / np.abs(weight).max(axis=0))

    w12, w3 = np.asarray(model.mlp.w12.weight), np.asarray(model.mlp.w3.weight)
    hidden = w3.shape[1]
    first, second = scale_of("mlp.w12", w12), scale_of("mlp.w3", w3)
    expected = w12 * first
    expected[hidden:] /= second[:, None]
    np.testing.assert_allclose(rescaled.mlp.w12.weight, expected, rtol=1e-5)
    np.testing.assert_allclose(rescaled.mlp.w3.weight, w3 * second, rtol=1e-5)
    np.testing.assert_allclose(
        rescaled.mlp.w12.bias[hidden:], model.mlp.w12.bias[hidden:] / second, rtol=1e-5
    )


def test_repq_ln_matches_its_published_reparameterization():
    model = _uneven_normed()
    model = eqx.tree_at(lambda m: m.norm.bias, model, 0.1 * model.norm.bias)
    batch = normal(32, 8, seed=23)
    rescaled, _, report = migrate_scales(model, _run, [batch], config="repq_ln")

    x = _observed_inputs(_run(model.norm, batch))
    low, high = x.min(axis=0), x.max(axis=0)
    assert np.all(low < 0) and np.all(high > 0)
    # Channel-wise and layer-wise 8-bit quantizers, and the variation factors (Eq. 5).
    s, z = (high - low) / 255, -low / ((high - low) / 255)
    r1, r2 = s / s.mean(), z - z.mean()
    norm = model.norm
    np.testing.assert_allclose(rescaled.norm.weight, norm.weight / r1, rtol=1e-5)
    np.testing.assert_allclose(
        rescaled.norm.bias, (norm.bias + s * r2) / r1, rtol=1e-4, atol=1e-5
    )
    for old, new in ((model.first, rescaled.first), (model.second, rescaled.second)):
        np.testing.assert_allclose(new.weight, old.weight * r1, rtol=1e-5)
        np.testing.assert_allclose(
            new.bias, old.bias - old.weight @ (s * r2), rtol=1e-4, atol=1e-5
        )

    # One scale and zero point now fit every channel exactly.
    y = _observed_inputs(_run(rescaled.norm, batch))
    np.testing.assert_allclose(y.min(axis=0), -z.mean() * s.mean(), rtol=1e-4)
    np.testing.assert_allclose(y.max(axis=0), (255 - z.mean()) * s.mean(), rtol=1e-4)
    assert report.bridges[0].shift_folded


@jax.default_matmul_precision("highest")
def test_repq_ln_keeps_channels_without_spread_from_moving_the_others():
    model = _uneven_normed()
    model = eqx.tree_at(
        lambda m: (m.norm.weight, m.norm.bias),
        model,
        (
            model.norm.weight.at[:2].set(jnp.array([0.0, 1e-5])),
            model.norm.bias.at[:2].set(jnp.array([0.0, 3.0])),
        ),
    )
    batch = normal(32, 8, seed=24)
    rescaled, _, _ = migrate_scales(model, _run, [batch], config="repq_ln")
    np.testing.assert_allclose(
        _run(rescaled, batch), _run(model, batch), rtol=1e-5, atol=1e-5
    )
    old, new = (np.abs(_run(m.norm, batch)) for m in (model, rescaled))
    assert new.max() <= old.max()


def _quantize_w4(weight: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Round to 15 symmetric levels, with one range along *axis* or for all."""
    step = np.abs(weight).max(axis=axis, keepdims=True) / 7
    return np.round(weight / step) * step


@pytest.mark.parametrize("quantize_upstream", [False, True])
def test_awq_picks_the_scale_with_the_least_output_error(quantize_upstream: bool):
    layer = random_module(partial(SwiGlu, 8, hidden_dim=48))
    # Uneven hidden channels, whose scale depends on which weights are quantized.
    layer = eqx.tree_at(
        lambda m: m.w2.weight,
        layer,
        layer.w2.weight * _channel_scales(layer.w2.out_features, 25)[:, None] ** 2,
    )
    batch = normal(16, 4, 8, seed=26)
    specs = [("w3.weight", _W4)]
    if quantize_upstream:
        # With one range per row, rescaling rows would not change their relative error.
        specs.append(("w2.weight", _W4_PER_TENSOR))
    rescaled, _, _ = migrate_scales(
        layer,
        _run_inference,
        [batch],
        config=MigrationConfig(method="awq", num_grid=11),
        plan=exact_path_plan(specs),
    )

    x = _observed_inputs(batch)
    w2, w3 = (np.asarray(w.weight, np.float64) for w in (layer.w2, layer.w3))
    gate = np.asarray(jax.nn.silu(x @ layer.w1.weight.T + layer.w1.bias))
    hidden = gate * (x @ w2.T + np.asarray(layer.w2.bias))
    magnitude = np.abs(hidden).mean(axis=0)

    def errors(scale: np.ndarray) -> tuple[float, float]:
        """Return the errors due to ``w3`` alone, and to both weights."""
        delta = _quantize_w4(w3 * scale, axis=1) / scale - w3
        downstream = np.sum((hidden @ delta.T) ** 2)
        delta = _quantize_w4(w2 / scale[:, None]) * scale[:, None] - w2
        upstream = np.sum((x @ delta.T) ** 2 * np.sum(w3**2, axis=0))
        return downstream, downstream + upstream

    candidates = [
        magnitude**gamma / np.exp(np.mean(np.log(magnitude**gamma)))
        for gamma in np.linspace(0, 1, 11)
    ]
    choices = np.argmin([errors(scale) for scale in candidates], axis=0)
    assert 0 < choices[0] != choices[1] > 0
    best = choices[int(quantize_upstream)]
    np.testing.assert_allclose(rescaled.w3.weight, w3 * candidates[best], rtol=1e-4)


def test_awq_rejects_an_overflowing_search_objective():
    model = eqx.tree_at(
        lambda m: m.first.weight, _uneven_normed(), replace_fn=lambda w: w * 1e22
    )
    plan = exact_path_plan([("first.weight", _W4), ("second.weight", _W4)])
    with pytest.raises(ValueError, match="AWQ output errors are not finite at 'norm'"):
        migrate_scales(model, _run, [normal(8, 8)], config="awq", plan=plan)


def test_awq_skips_rows_that_share_their_weight_scale_with_others():
    model = random_module(partial(SwiGluFused, 8, hidden_dim=24))
    plan = exact_path_plan(
        (name, _W4_PER_TENSOR) for name in ("w12.weight", "w3.weight")
    )
    batch = normal(2, 4, 8, seed=27)
    same, _, report = migrate_scales(
        model, _run_inference, [batch], config="awq", plan=plan, allow_empty=True
    )
    assert _statuses(report) == {"w12": "upstream_rows_share_scale"}
    assert eqx.tree_equal(same, model)
    assert report.model_digest_before == report.model_digest_after


def test_norm_with_an_extra_consumer_on_the_last_batch_cannot_move():
    model = _uneven_normed()

    def forward(net, x):
        normalized = jax.vmap(net.norm)(x)
        y = jax.vmap(net.first)(normalized) + jax.vmap(net.second)(normalized)
        return y if len(x) == 4 else y + normalized

    same, _, report = migrate_scales(
        model, forward, [normal(4, 8), normal(2, 8)], allow_empty=True
    )
    assert _statuses(report) == {"norm": "batch_dependent_bridge"}
    assert eqx.tree_equal(same, model)


def test_plans_without_observable_weights_are_an_error_unless_allowed():
    model = _uneven_normed()
    batches = [normal(2, 8, seed=32)]
    plan = lignax.QuantPlan(rules=())
    migrate = partial(migrate_scales, model, _run, batches, config="awq", plan=plan)
    with pytest.raises(ValueError, match="'awq' can migrate no bridge"):
        migrate()
    same, _, report = migrate(allow_empty=True)
    assert eqx.tree_equal(same, model)
    assert report.bridges == ()
    assert report.model_digest_before == report.model_digest_after


class _NormedAttention(eqx.Module):
    norm: eqx.nn.LayerNorm
    attn: Attention

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.attn(jax.vmap(self.norm)(x), inference=True)


def _normed_attention(attention: type[Attention]) -> _NormedAttention:
    attn = random_module(partial(attention, 8, 2))
    return _NormedAttention(eqx.nn.LayerNorm(8), attn)


@pytest.mark.parametrize("site", ["q", "v", "probs"])
def test_value_bridge_is_skipped_if_the_attended_values_are_quantized(site: str):
    """A quantizer between two projections has a range that fits the old channels."""
    model = eqx.tree_at(
        lambda m: m.attn.act_quant,
        _normed_attention(Attention),
        AttentionActQuant(**{site: eqx.nn.Identity()}),
        is_leaf=lambda node: node is None,
    )
    _, _, report = migrate_scales(model, _run, [normal(2, 4, 8, seed=30)])
    statuses = _statuses(report)
    assert statuses["norm"] == "migrated"
    assert statuses["attn.qkv"] == ("migrated" if site == "q" else "already_quantized")


def _without_bias() -> _Normed:
    linear = random_module(partial(eqx.nn.Linear, 8, 8, use_bias=False))
    return eqx.tree_at(lambda m: m.first, _uneven_normed(), linear)


@pytest.mark.parametrize(
    ("make_model", "shape", "skipped"),
    [
        (partial(_normed_attention, MaskedKeyAttention), (2, 4, 8), 2),
        (_without_bias, (2, 8), 1),
    ],
    ids=["masked_key_bias", "without_bias"],
)
def test_repq_ln_needs_biases_that_every_output_uses(
    make_model: Callable[[], eqx.Module], shape: tuple[int, ...], skipped: int
):
    with pytest.raises(
        ValueError, match=f"shift_not_absorbed={skipped}.*'smoothquant' or 'awq'"
    ):
        migrate_scales(make_model(), _run, [normal(*shape, seed=28)], config="repq_ln")


def test_bridges_of_layers_wrapped_after_collection_are_skipped(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, _, stats = mixed
    wrapped = eqx.tree_at(
        lambda m: m.mlp.w12, model, ActQuantized(model.mlp.w12, eqx.nn.Identity())
    )
    rescaled, _, report = migrate_scales(wrapped, stats)
    statuses = _statuses(report)
    assert statuses["norm"] == statuses["mlp.w12"] == "already_quantized"
    assert statuses["rms"] == "migrated"
    assert eqx.tree_equal(rescaled.mlp, wrapped.mlp)
    [entry] = [e for e in report.bridges if e.upstream_path == "mlp.w12"]
    assert entry.physical_path == "mlp.w12.layer"


def test_only_bridges_into_planned_weights_are_used(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, _, stats = mixed
    plan = exact_path_plan([("linear.weight", _W4)])
    _, _, report = migrate_scales(model, stats, plan=plan)
    assert [k for k, v in _statuses(report).items() if v == "migrated"] == ["rms"]


def test_migration_rejects_statistics_that_do_not_fit(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, batches, stats = mixed
    changed = eqx.tree_at(lambda m: m.linear.bias, model, replace_fn=lambda b: b + 1)
    with pytest.raises(ValueError, match="model with other values"):
        migrate_scales(changed, stats)
    with pytest.raises(ValueError, match="needs the statistic 'act_abs_max'"):
        only_hessian = {
            path: replace(site, act_abs_max=None) for path, site in stats.sites.items()
        }
        migrate_scales(model, replace(stats, sites=only_hessian))

    # A shift makes the mean magnitudes that AWQ starts from unknown.
    shifted, new_stats, _ = migrate_scales(model, stats, config="repq_ln")
    with pytest.raises(ValueError, match="needs the statistic 'hessian_full'"):
        migrate_scales(shifted, new_stats, config="awq", plan=_MIXED_PLAN)

    with pytest.raises(ValueError, match="needs their lignax.QSpec"):
        migrate_scales(model, stats, config="awq")
    with pytest.raises(ValueError, match="batches are only used with a function"):
        migrate_scales(model, stats, batches)
    with pytest.raises(ValueError, match="needs batches"):
        migrate_scales(model, _run)


def test_migration_report_is_json_serializable(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, _, stats = mixed
    _, _, report = migrate_scales(model, stats, config="repq_ln")
    decoded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert decoded["method"] == "repq_ln"
    assert {bridge["status"] for bridge in decoded["bridges"]} == {
        "migrated",
        "skipped",
    }
    assert report.summary().startswith("repq_ln: migrated 3 of 5 bridges")
    assert "simple_norm -> padded_conv: shift_not_absorbed" in report.summary()


def test_transport_warns_when_a_shift_dwarfs_the_spread_of_the_inputs():
    model = _normed(eqx.nn.Identity())
    stats = collect_input_stats(model, _run, [normal(64, 8, seed=30)])
    ones = np.ones(8, np.float32)
    # Eight independent channels of unit variance have a spread of about 2.8.
    moved = transport_input_stats(
        stats,
        {"first.weight": (ones, 20 * ones), "second.weight": (ones, ones)},
        new_model_digest="sha256:new",
    )
    assert moved.model_digest == "sha256:new"
    assert moved.report.sites["first.weight"].shift_cancellation_warning
    assert not moved.report.sites["second.weight"].shift_cancellation_warning
    # The two weights no longer read the same vectors.
    assert stats.shared_groups == (("first.weight", "second.weight"),)
    assert moved.shared_groups == ()


def test_transport_rounds_only_after_scaling_shifted_moments():
    model = _normed(eqx.nn.Identity())
    x = normal(64, 8, seed=30)
    stats = collect_input_stats(
        model, _run, [x], stats=("hessian_full", "hessian_diag")
    )
    # The unscaled sum of squared shifts is too large to represent in float32.
    scale = np.full(8, 2.0**80, np.float32)
    shift = np.arange(8, dtype=np.float32) * scale
    moved = transport_input_stats(
        stats, {"first.weight": (scale, shift)}, new_model_digest="sha256:new"
    ).sites["first.weight"]
    expected = (np.asarray(x, dtype=np.float64) - shift) / scale
    np.testing.assert_allclose(
        moved.input_stats.xxt, (expected.T @ expected).astype(np.float32), rtol=2e-6
    )
    np.testing.assert_allclose(
        moved.hessian_diag, np.mean(expected**2, axis=0).astype(np.float32), rtol=2e-6
    )
    np.testing.assert_allclose(moved.input_stats.x_sum, expected.sum(axis=0), rtol=2e-6)


def test_transport_rejects_transforms_that_do_not_fit():
    layers = [random_module(partial(eqx.nn.Linear, 8, 8))] * 2
    stats = collect_input_stats(
        layers,
        lambda layers, x: jax.vmap(layers[0])(x),
        [normal(4, 8, seed=31)],
        allow_unobserved=True,
    )
    ones = np.ones(8, np.float32)
    transport = partial(transport_input_stats, stats, new_model_digest="sha256:new")
    with pytest.raises(ValueError, match="no input statistics for '1.weight'"):
        transport({"1.weight": (ones, None)})
    for scale in (ones[:4], -ones, ones * np.inf):
        with pytest.raises(ValueError, match="scale of '0.weight' must hold"):
            transport({"0.weight": (scale, None)})
    with pytest.raises(ValueError, match="shift of '0.weight' must hold"):
        transport({"0.weight": (ones, ones * np.nan)})
    with pytest.raises(ValueError, match="transformed statistics.*float32"):
        transport({"0.weight": (ones * 1e-21, None)})
    with pytest.raises(ValueError, match="model with other values"):
        transport({}, expected_model_digest="sha256:other")
    transport({}, expected_model_digest="sha256:other", allow_stale=True)


@jax.default_matmul_precision("highest")
def test_staged_migration_from_batches_matches_given_statistics(
    mixed: tuple[_Mixed, list[jax.Array], InputStatsBundle],
):
    model, batches, stats = mixed
    expected, _, _ = migrate_scales(model, stats)
    actual, new_stats, _ = migrate_scales(model, _run, batches, device=jax.devices()[0])
    assert new_stats is None
    assert eqx.tree_equal(actual, expected, rtol=1e-5, atol=1e-6)
