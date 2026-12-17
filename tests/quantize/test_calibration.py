"""Tests for streaming activation calibration (meristax.quantize.calibrate_activations)."""

from __future__ import annotations

import dataclasses
import json
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
import meristax.quantize._calibrate as calibrate
from meristax.core.layers import ActQuantized, AttentionActQuant
from meristax.core.layers.attention import Attention, chunked_attention
from meristax.multimodal.models.embeddinggemma2.text import (
    _block_local_sliding_attention,
)
from meristax.quantize._collector_rt import Accumulator, u64_to_int
from support.quantized import AudioAttentions
from support.random_models import normal, random_module

_STATIC = lignax.presets.a8_static_per_tensor
_LEARNED = lignax.presets.a8_learned_per_tensor


def _spec(granularity, *, symmetric: bool = True) -> lignax.QSpec:
    level = lignax.ScaleLevel(granularity, "float32", symmetric)
    encoding = lignax.Encoding(
        format=lignax.IntFormat(bits=8, signed=True), scales=(level,)
    )
    return lignax.QSpec(encoding=encoding, range=lignax.fixed)


def _linear(in_features, out_features, *, seed=0):
    return random_module(
        partial(eqx.nn.Linear, in_features, out_features), scale=0.3, seed=seed
    )


_ATTENTION = random_module(partial(Attention, 8, 2), scale=0.3)


@eqx.filter_jit
def _forward(model, x):
    return jax.vmap(model)(x)


def _calibrate_inputs(x, spec=_STATIC, **kwargs):
    """Calibrate the input site of a linear layer on the rows of *x*."""
    linear = _linear(np.shape(x)[-1], 4)
    plan = mxq.activation_plan(linear, spec, asymmetry="from_spec")
    batch = jnp.asarray(x, dtype=jnp.float32)
    model, report = mxq.calibrate_activations(linear, plan, _forward, [batch], **kwargs)
    return model.quantizer, report


# --- Reports and quantizers -----------------------------------------------------------


def test_minmax_report_is_finite_json_with_stable_keys():
    quantizer, report = _calibrate_inputs([[-2.0, 1.0], [0.0, 0.0], [0.5, -1.0]])
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False)) == {
        "mode": "static",
        "method": "minmax",
        "batches_processed": 1,
        "sites": [
            {
                "path": "quantizer",
                "observed": True,
                "sample_count": 6,
                "min_val": -2.0,
                "max_val": 1.0,
                "scale": float(np.float32(2.0) / np.float32(127.0)),
                "zero_point": None,
                "eps_clamped": False,
                "clip_min": -2.0,
                "clip_max": 1.0,
                "clipping_fraction": 0.0,
                "valid_mask_active": False,
                "excluded_elements": 0,
                "zero_row_fraction": pytest.approx(1 / 3),
            }
        ],
        "deq_stats": {},
    }
    assert isinstance(quantizer, lignax.StaticQuantizer)
    assert float(quantizer.scale) == report.sites[0].scale


def test_model_is_calibrated_in_one_pass_through_jit_vmap_and_remat():
    plan = mxq.activation_plan(_ATTENTION, _STATIC)
    tokens = normal(2, 6, 5, 8)

    @eqx.filter_jit
    def forward(model, batch):
        example = jax.checkpoint(lambda x: model(x, inference=True))
        return jax.vmap(example)(batch)

    calibrated, report = mxq.calibrate_activations(
        _ATTENTION, plan, forward, (batch for batch in tokens)
    )
    assert report.batches_processed == 2
    assert [site.path for site in report.sites] == [site.path for site in plan.sites]
    [stats] = [site for site in report.sites if site.path == "qkv.quantizer"]
    assert stats.sample_count == tokens.size
    assert (stats.min_val, stats.max_val) == (tokens.min(), tokens.max())
    scale = calibrated.qkv.quantizer.scale
    np.testing.assert_allclose(scale, jnp.abs(tokens).max() / 127, rtol=1e-6)


@pytest.mark.parametrize("symmetric", [True, False], ids=["symmetric", "asymmetric"])
@pytest.mark.parametrize(
    "site_range",
    [lignax.fixed, lignax.Learned(zero_init_scale=0.5)],
    ids=["fixed", "learned"],
)
def test_mode_decides_the_quantizer_whatever_range_the_spec_declares(
    symmetric, site_range
):
    spec = dataclasses.replace(
        _spec(lignax.Tensor(), symmetric=symmetric), range=site_range
    )
    x = np.linspace(-1, 3, 32).reshape(2, 16)
    # int8: the largest magnitude maps to 127, or the span of 4 covers 255 steps.
    scale = 3 / 127 if symmetric else 4 / 255
    zero_point = None if symmetric else round(-128 + 1 / scale)

    static, report = _calibrate_inputs(x, spec, mode="static")
    assert isinstance(static, lignax.StaticQuantizer)
    assert static.spec.range == lignax.fixed
    assert report.sites[0].scale == pytest.approx(scale, rel=1e-6)
    assert report.sites[0].zero_point == zero_point

    learned, report = _calibrate_inputs(x, spec, mode="learned")
    assert isinstance(learned, lignax.LearnedQuantizer)
    default = lignax.Learned(init="absmax" if symmetric else "minmax")
    expected = site_range if isinstance(site_range, lignax.Learned) else default
    assert learned.spec.range == expected
    assert report.sites[0].scale == pytest.approx(scale, rel=1e-6)
    assert report.sites[0].zero_point == zero_point


def test_tiny_ranges_are_raised_to_eps_and_zero_ranges_fall_back():
    tiny, report = _calibrate_inputs(np.full((2, 16), 1e-10))
    assert report.sites[0].eps_clamped is True
    assert float(tiny.scale) == pytest.approx(_STATIC.eps)
    assert "scale raised to eps: quantizer" in report.summary()

    zero, report = _calibrate_inputs(np.zeros((2, 16)))
    assert report.sites[0].eps_clamped is False
    assert float(zero.scale) == 1.0

    learned, _ = _calibrate_inputs(np.zeros((2, 16)), _LEARNED, mode="learned")
    assert float(learned.base_scale) == pytest.approx(
        _LEARNED.range.zero_init_scale / 127
    )


# --- Histogram methods ------------------------------------------------------------------


def _uniform_with_outlier() -> np.ndarray:
    """10,000 values evenly spread over [-1, 1] and one outlier at 50."""
    values = np.linspace(-1, 1, 10_000, dtype=np.float32)
    return np.append(values, [50.0] + [0.0] * 15).reshape(-1, 16)


def test_percentile_clips_the_outlier_tail():
    x = _uniform_with_outlier()
    _, report = _calibrate_inputs(x, method="percentile", percentile=99.0)
    (site,) = report.sites
    assert (site.min_val, site.max_val) == (-1.0, 50.0)
    # |x| is uniform on [0, 1], up to one histogram bin (a 1/32 relative width).
    assert site.clip_max == pytest.approx(0.99, rel=1 / 32)
    assert site.clip_min == -site.clip_max
    assert site.scale == pytest.approx(site.clip_max / 127, rel=1e-6)
    assert site.clipping_fraction == pytest.approx(0.01, abs=2e-3)
    assert "(percentile): 1 of 1 sites observed over 1 batches" in report.summary()


def test_full_percentile_keeps_the_minmax_range():
    x = _uniform_with_outlier()
    _, full = _calibrate_inputs(x, method="percentile", percentile=100.0)
    assert full.sites[0].scale == pytest.approx(50 / 127, rel=1e-6)


@pytest.mark.parametrize("method", ["percentile", "mse"])
def test_rare_nonzero_values_are_not_clipped_to_an_empty_range(log_messages, method):
    x = np.zeros((4000, 16))
    x[7, 3] = 0.45
    quantizer, report = _calibrate_inputs(x, method=method, percentile=99.0)
    (site,) = report.sites
    assert site.scale == pytest.approx(0.45 / 127, rel=1 / 32)
    assert site.clip_max == pytest.approx(0.45, rel=1 / 32)
    assert float(quantizer(jnp.asarray(0.45))) == pytest.approx(0.45, rel=1 / 32)
    warned = any("clip all the others" in message for message in log_messages)
    assert warned == (method == "percentile")


def test_mse_finds_the_range_with_the_smallest_quantization_error():
    x = np.random.default_rng(0).laplace(size=(4096, 16)).astype(np.float32)

    def error(bound: float) -> float:
        scale = bound / 127
        quantized = np.clip(np.rint(x / scale), -128, 127) * scale
        return float(np.mean((x - quantized) ** 2))

    _, report = _calibrate_inputs(x, method="mse")
    (site,) = report.sites
    peak = np.abs(x).max()
    best = min(error(bound) for bound in np.linspace(0.2 * peak, peak, 400))
    assert error(site.clip_max) <= 1.02 * best
    assert error(site.clip_max) < error(peak)
    assert site.clip_max < peak


@pytest.mark.parametrize("method", ["minmax", "percentile", "mse"])
def test_conv_channels_are_calibrated_separately(method):
    conv = random_module(partial(eqx.nn.Conv2d, 4, 6, 3, padding=1))
    spec = _spec(lignax.Channel((-2, -1)))
    plan = mxq.activation_plan(conv, spec, asymmetry="from_spec")
    image = jnp.broadcast_to(jnp.arange(1.0, 5.0)[:, None, None], (4, 4, 4))
    calibrated, report = mxq.calibrate_activations(
        conv, plan, _forward, [image[None]], method=method
    )
    assert calibrated.quantizer.scale.shape == (4, 1, 1)
    assert report.sites[0].max_val == [1.0, 2.0, 3.0, 4.0]
    # Constant channels leave nothing to clip.
    np.testing.assert_allclose(report.sites[0].scale, np.arange(1, 5) / 127, rtol=0.02)


def test_site_with_too_many_histograms_is_rejected():
    spec = _spec(lignax.Channel((-1,)))
    linear = _linear(8, 4)
    plan = mxq.activation_plan(linear, spec, asymmetry="from_spec")

    def calibrate_tokens(limit):
        return mxq.calibrate_activations(
            linear,
            plan,
            lambda model, x: model._call_batched(x),
            [normal(5, 8)],
            method="mse",
            max_histogram_channels=limit,
        )

    with pytest.raises(ValueError, match=r"'quantizer' needs 5 histograms.*=4"):
        calibrate_tokens(4)
    _, report = calibrate_tokens(5)
    assert len(report.sites[0].scale) == 5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "dynamic"}, "mode must be"),
        ({"method": "histogram"}, "method must be"),
        ({"method": "percentile", "percentile": 50.0}, "percentile must be"),
        ({"method": "mse", "num_candidates": 1}, "num_candidates must be"),
        ({"method": "mse", "max_histogram_channels": 0}, "max_histogram_channels"),
        (
            {"spec": dataclasses.replace(_STATIC, rounding="stochastic")},
            "Stochastic activation rounding",
        ),
        ({"spec": _spec(lignax.Block(-1, 2, ()))}, "does not support Block"),
    ],
)
def test_invalid_settings_are_rejected_before_any_batch_runs(kwargs, message):
    settings = {"spec": _STATIC} | kwargs
    site = mxq.ActivationSite("quantizer", "input", settings.pop("spec"), "")
    plan = mxq.ActivationPlan((site,), "from_spec")

    def forward(model, x):
        pytest.fail("the model ran")

    with pytest.raises(ValueError, match=message):
        mxq.calibrate_activations(
            _linear(4, 4), plan, forward, [jnp.ones(4)], **settings
        )


# --- What a site observes ---------------------------------------------------------------


def test_conv_result_site_is_calibrated_on_the_float_result():
    conv = random_module(partial(eqx.nn.Conv2d, 4, 6, 3, padding=1))
    plan = mxq.activation_plan(conv, _STATIC, include_conv_outputs=True)
    noise = normal(2, 4, 4, 4)
    calibrated, report = mxq.calibrate_activations(
        conv, plan, lambda model, x: model(x), list(noise)
    )
    stats = {site.path: site for site in report.sites}
    assert set(stats) == {"quantizer", "output_quantizer"}
    result = jax.vmap(conv)(noise)
    output = stats["output_quantizer"]
    assert output.min_val == pytest.approx(float(result.min()), rel=1e-5)
    assert output.max_val == pytest.approx(float(result.max()), rel=1e-5)
    assert output.sample_count == result.size
    assert output.scale == pytest.approx(float(jnp.abs(result).max()) / 127, rel=1e-5)
    expected = calibrated.output_quantizer(conv(calibrated.quantizer(noise[0])))
    np.testing.assert_allclose(calibrated(noise[0]), expected, atol=1e-6)


_Q, _K, _V = normal(3, 2, 5, 4)
_KEY_VALID = jnp.array([True, True, True, False, False])


@pytest.mark.parametrize(
    ("attend", "valid_pairs"),
    [
        (
            lambda probe: chunked_attention(
                _Q,
                _K,
                _V,
                allowed=_KEY_VALID[None, None],
                chunk_size=5,
                inference=True,
                act_quant=probe,
            ),
            5 * 3,
        ),
        (
            lambda probe: chunked_attention(
                _Q,
                _K,
                _V,
                allowed=_KEY_VALID[None, None],
                chunk_size=3,
                inference=True,
                act_quant=probe,
            ),
            5 * 3,
        ),
        (
            # Self-attention keeps only queries 0, 1, 2 reaching {0,1}, {0,1,2}, {1,2}.
            lambda probe: _block_local_sliding_attention(
                _Q,
                _K,
                _V,
                _KEY_VALID,
                sliding_window=1,
                block_size=3,
                inference=True,
                act_quant=probe,
            ),
            7,
        ),
    ],
    ids=["one_chunk", "padded_chunks", "sliding_window"],
)
def test_masked_attention_probabilities_are_not_observed(attend, valid_pairs):
    reducer = calibrate._RangeReducer(None, -1, None)
    accumulator = Accumulator("probs", reducer)
    probe = calibrate._RangeProbe("probs", reducer, accumulator.update)
    attend(AttentionActQuant(probs=probe))
    jax.effects_barrier()
    heads = 2
    assert u64_to_int(accumulator.value.sample_count) == heads * valid_pairs
    assert accumulator.value.min_val > 0


def test_masked_sites_are_flagged_in_the_report():
    plan = mxq.activation_plan(_ATTENTION, _STATIC)
    mask = jnp.broadcast_to(_KEY_VALID, (5, 5))
    _, report = mxq.calibrate_activations(
        _ATTENTION,
        plan,
        lambda model, x: model(x, mask=mask, inference=True),
        [normal(5, 8)],
    )
    masked = {site.path for site in report.sites if site.valid_mask_active}
    assert masked == {"act_quant.probs"}


@pytest.mark.parametrize(
    ("layer", "x", "fraction"),
    [
        # Two of four tokens are padding.
        (
            _linear(8, 4),
            jnp.ones((4, 8)).at[2:].set(0.0),
            0.5,
        ),
        # A channel that is zero everywhere is not padding, but blank pixels are.
        (
            random_module(partial(eqx.nn.Conv1d, 2, 4, 1)),
            jnp.ones((1, 2, 10)).at[:, 0].set(0.0).at[:, 1, :3].set(0.0),
            0.3,
        ),
        (
            random_module(partial(eqx.nn.ConvTranspose1d, 2, 4, 1)),
            jnp.ones((1, 2, 10)).at[:, 0].set(0.0).at[:, 1, :3].set(0.0),
            0.3,
        ),
        (
            random_module(partial(eqx.nn.Conv1d, 2, 4, 1)),
            jnp.ones((1, 2, 10)).at[:, 0].set(0.0),
            0.0,
        ),
    ],
    ids=["tokens", "pixels", "transposed_pixels", "dead_channel"],
)
def test_all_zero_feature_vectors_suggest_padding(log_messages, layer, x, fraction):
    plan = mxq.activation_plan(layer, _STATIC)
    _, report = mxq.calibrate_activations(layer, plan, _forward, [x])
    assert report.sites[0].zero_row_fraction == pytest.approx(fraction)
    warned = any("exactly zero" in message for message in log_messages)
    assert warned == (fraction > 0.25)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("method", ["minmax", "mse"])
def test_nonfinite_activations_are_rejected(value, method):
    x = np.ones((2, 4))
    x[0, 0] = value
    with pytest.raises(ValueError, match=r"non-finite.*quantizer"):
        _calibrate_inputs(x, method=method)


def test_missing_key_error_suggests_inference_mode():
    class _Dropped(eqx.Module):
        linear: eqx.nn.Linear
        dropout: eqx.nn.Dropout

        def __call__(self, x):
            return self.dropout(self.linear(x))

    model = _Dropped(_linear(4, 4), eqx.nn.Dropout(0.5))
    plan = mxq.activation_plan(model, _STATIC)
    with pytest.raises(RuntimeError, match="inference=True inside fn"):
        mxq.calibrate_activations(model, plan, lambda m, x: m(x), [jnp.ones(4)])


class _Branches(eqx.Module):
    a: eqx.nn.Linear
    b: eqx.nn.Linear

    def __call__(self, x, flag):
        return jax.lax.cond(flag, lambda y: self.a(y), lambda y: self.b(y), x)


def test_unvisited_sites_stay_float_only_when_allowed():
    model = _Branches(_linear(8, 8, seed=0), _linear(8, 8, seed=1))
    plan = mxq.activation_plan(model, _STATIC)
    x = normal(8)

    def forward(model, x, flag):
        return model(x, flag)

    with pytest.raises(ValueError, match=r"did not observe.*b\.quantizer"):
        mxq.calibrate_activations(model, plan, forward, [(x, True)])

    partial, report = mxq.calibrate_activations(
        model, plan, forward, [(x, True)], allow_unobserved=True
    )
    assert hasattr(partial.a, "_is_act_quant_wrapper")
    assert eqx.tree_equal(partial.b, model.b)
    (missing,) = [site for site in report.sites if not site.observed]
    assert missing == mxq.SiteCalibrationStats(
        "b.quantizer", False, 0, None, None, None, None, eps_clamped=False
    )
    assert "not observed: b.quantizer" in report.summary()

    _, report = mxq.calibrate_activations(model, plan, forward, [(x, True), (x, False)])
    assert all(site.observed for site in report.sites)


class _Tied(eqx.Module):
    encoder: eqx.nn.Linear
    middle: eqx.nn.Linear

    def __call__(self, x):
        return self.encoder.weight.T @ self.middle(self.encoder(x))


def test_reading_a_quantized_weight_outside_its_layer_is_explained():
    model = _Tied(_linear(8, 8, seed=0), _linear(8, 8, seed=1))
    weights = mxq.weight_plan(model, lignax.presets.w8_per_channel, min_in_features=1)
    model = lignax.convert(lignax.prepare(model, weights))
    plan = mxq.activation_plan(model, _STATIC)
    [site] = [site for site in plan.sites if site.path == "middle.quantizer"]
    plan = dataclasses.replace(plan, sites=(site,))
    with pytest.raises(AttributeError, match=r"reads 'weight' of .* 'encoder'"):
        mxq.calibrate_activations(model, plan, _forward, [jnp.ones((2, 8))])


# --- Calibration on a device ------------------------------------------------------------


class _Block(eqx.Module):
    """Two layers under integer keys, which ``lignax`` spells in another way in paths."""

    layers: dict[int, eqx.nn.Linear]

    def __call__(self, x):
        return x + self.layers[1](jnp.tanh(self.layers[0](x)))


class _Stack(eqx.Module):
    blocks: tuple[_Block, ...]
    readout: eqx.nn.Linear

    def __call__(self, x):
        for block in self.blocks:
            x = block(x)
        return self.readout(x)


def _stack():
    layers = [_linear(8, 8, seed=seed) for seed in range(4)]
    blocks = tuple(_Block(dict(enumerate(pair))) for pair in (layers[:2], layers[2:]))
    return _Stack(blocks, _linear(8, 4, seed=4))


def _transformed_between_blocks(model, x):
    def run(x):
        for block in model.blocks:
            x = block(2 * x)
        return model.readout(x)

    return jax.vmap(run)(x)


@pytest.mark.parametrize(
    ("build", "forward", "outside"),
    [
        (_stack, _forward, {"readout.quantizer"}),
        (_stack, _transformed_between_blocks, None),
        # All of its sites are in blocks, also those of masked probabilities and of
        # projections that give an operand of a product.
        (partial(random_module, AudioAttentions, scale=0.3), _forward, set()),
    ],
    ids=["stack", "not_a_stack", "product_operands"],
)
@pytest.mark.parametrize("method", ["minmax", "mse"])
@jax.default_matmul_precision("highest")
def test_calibration_on_a_device_matches_the_whole_model(
    build, forward, outside, method, monkeypatch
):
    model = build()
    plan = mxq.activation_plan(model, _STATIC, include_qkv_inputs=True)
    batches = list(normal(2, 6, 8) if build is _stack else normal(2, 3, 6, 8))
    expected_model, expected = mxq.calibrate_activations(
        model, plan, forward, batches, method=method
    )

    whole_model_sites = []
    install = calibrate._install_probes

    def _install(model, accumulators, *, use_callbacks=True):
        if use_callbacks:
            whole_model_sites.append({site.path for site in accumulators})
        return install(model, accumulators, use_callbacks=use_callbacks)

    monkeypatch.setattr(calibrate, "_install_probes", _install)
    calibrated, report = mxq.calibrate_activations(
        model, plan, forward, batches, method=method, device=jax.devices()[0]
    )
    # The first installation only checks the model.
    _, *observed = whole_model_sites
    if outside is None:
        outside = {site.path for site in plan.sites}
    assert observed == ([outside] if outside else [])
    assert report.batches_processed == expected.batches_processed == 2
    for site, reference in zip(report.sites, expected.sites, strict=True):
        assert site.sample_count == reference.sample_count
        assert site.valid_mask_active == reference.valid_mask_active
        assert site.scale == pytest.approx(reference.scale, rel=1e-5)
    assert jax.tree.structure(calibrated) == jax.tree.structure(expected_model)


def test_calibration_on_a_device_needs_batches_that_can_be_read_again():
    model = _stack()
    plan = mxq.activation_plan(model, _STATIC)
    with pytest.raises(ValueError, match="single-use iterator"):
        mxq.calibrate_activations(
            model, plan, _forward, iter([jnp.ones((2, 8))]), device=jax.devices()[0]
        )


# --- Batches ----------------------------------------------------------------------------


def test_convolutions_accept_batches_without_positions():
    conv = random_module(partial(eqx.nn.Conv1d, 3, 2, 1))
    plan = mxq.activation_plan(
        conv, _spec(lignax.Channel((-1,))), asymmetry="from_spec"
    )
    batches = [jnp.ones((2, 3, 4)), jnp.ones((2, 3, 0))]
    _, report = mxq.calibrate_activations(conv, plan, _forward, batches, method="mse")
    assert report.sites[0].sample_count == 24


@pytest.mark.parametrize("method", ["minmax", "mse"])
def test_batches_may_differ_in_size_and_be_empty(method):
    linear = _linear(8, 8)
    plan = mxq.activation_plan(linear, _STATIC)
    batches = [jnp.zeros((0, 8)), jnp.ones((2, 8)), -2 * jnp.ones((5, 8))]
    _, report = mxq.calibrate_activations(
        linear, plan, _forward, batches, method=method
    )
    (site,) = report.sites
    assert (site.sample_count, site.min_val, site.max_val) == (56, -2.0, 1.0)


# --- Bias alignment ---------------------------------------------------------------------


class _BiasedStack(eqx.Module):
    conv: eqx.nn.Conv2d
    up: eqx.nn.ConvTranspose2d
    plain: eqx.nn.Conv2d
    fc: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        ks = jr.split(key, 4)
        self.conv = eqx.nn.Conv2d(3, 8, 3, padding=1, key=ks[0])
        self.up = eqx.nn.ConvTranspose2d(8, 8, 2, stride=2, key=ks[1])
        self.plain = eqx.nn.Conv2d(8, 8, 1, use_bias=False, key=ks[2])
        self.fc = eqx.nn.Linear(8, 5, key=ks[3])

    def __call__(self, x: jax.Array) -> jax.Array:
        y = self.plain(jax.nn.relu(self.up(jax.nn.relu(self.conv(x)))))
        return jax.vmap(self.fc)(y.reshape(8, -1).T)


def _biased_stack_forward(m: _BiasedStack, x: jax.Array) -> jax.Array:
    return jax.vmap(m)(x)


def _accumulator_steps(wrapped: Any) -> np.ndarray:
    """Return ``bias / (input scale * weight scale)`` of an ``ActQuantized`` layer."""
    bias = np.asarray(wrapped.layer.bias, dtype=np.float64)
    weight_scale = np.asarray(wrapped.layer.weight.scale, dtype=np.float64)
    step = float(np.asarray(wrapped.quantizer.scale)) * weight_scale.reshape(bias.shape)
    return bias / step


def test_align_biases_rounds_biases_to_the_accumulator_grid():
    model = _BiasedStack(jr.PRNGKey(70))
    w8 = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model, lignax.presets.w8_per_channel, min_in_features=1, allow_conv=True
            ),
        )
    )
    plan = mxq.activation_plan(w8, lignax.presets.a8_static_per_tensor)
    batches = [(jr.normal(jr.PRNGKey(71), (4, 3, 6, 6)),)]
    as_calibrated, _ = mxq.calibrate_activations(
        w8, plan, _biased_stack_forward, batches, mode="static", align_biases=False
    )
    aligned = mxq.align_biases(as_calibrated)

    for name in ("conv", "up", "fc"):
        float_bias = np.asarray(getattr(model, name).bias)
        before, after = getattr(as_calibrated, name), getattr(aligned, name)
        assert np.array_equal(np.asarray(before.layer.bias), float_bias)
        # Random biases are nowhere near the grid.
        off_grid = _accumulator_steps(before)
        assert np.abs(off_grid - np.rint(off_grid)).max() > 0.05
        on_grid = _accumulator_steps(after)
        assert np.all(np.abs(on_grid - np.rint(on_grid)) <= 1e-6 * np.abs(on_grid))
        # Each bias moves to the nearest multiple, half a step away at most.
        assert np.array_equal(np.rint(on_grid), np.rint(off_grid))
        assert after.layer.bias.dtype == before.layer.bias.dtype
        assert after.layer.bias.shape == before.layer.bias.shape
    assert aligned.plain.layer.bias is None

    again = mxq.align_biases(aligned)
    by_default, _ = mxq.calibrate_activations(
        w8, plan, _biased_stack_forward, batches, mode="static"
    )
    for name in ("conv", "up", "fc"):
        expected = np.asarray(getattr(aligned, name).layer.bias)
        assert np.array_equal(np.asarray(getattr(again, name).layer.bias), expected)
        assert np.array_equal(
            np.asarray(getattr(by_default, name).layer.bias), expected
        )


def test_bias_alignment_requires_a_representable_integer_grid():
    bias = jnp.array([0.125, 0.375, 0.625, -0.375])
    linear = _linear(8, 4)
    integer = lignax.IntFormat(bits=8)

    def aligned(weight_format=integer, input_format=integer, scale=0.5):
        def encoding(fmt):
            return lignax.Encoding(fmt, (lignax.ScaleLevel(lignax.Tensor()),))

        enc = encoding(weight_format)
        shape = linear.weight.shape
        weight = lignax.QArray.from_parts(
            jnp.zeros(shape, dtype=weight_format.native_dtype),
            jnp.full(enc.layout(shape, "float32").scale.shape, scale),
            enc,
        )
        layer = eqx.tree_at(lambda m: (m.weight, m.bias), linear, (weight, bias))
        quantizer = lignax.StaticQuantizer(
            spec=lignax.QSpec(encoding(input_format), lignax.fixed),
            scale=jnp.asarray(scale),
            zero_point=None,
            global_scale=None,
        )
        return mxq.align_biases(ActQuantized(layer, quantizer)).layer.bias

    np.testing.assert_array_equal(aligned(), [0.0, 0.5, 0.5, -0.5])
    np.testing.assert_array_equal(
        aligned(weight_format=lignax.formats.get("nf4")), bias
    )
    np.testing.assert_array_equal(
        aligned(input_format=lignax.formats.get("fp8_e4m3fn")), bias
    )
    for scale in (1e20, 1e-8, 1e-25):
        np.testing.assert_array_equal(aligned(scale=scale), bias)


def test_align_biases_keeps_layers_without_a_fixed_accumulator_grid():
    model = _BiasedStack(jr.PRNGKey(72))
    w8 = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model, lignax.presets.w8_per_channel, min_in_features=1, allow_conv=True
            ),
        )
    )
    batches = [(jr.normal(jr.PRNGKey(73), (4, 3, 6, 6)),)]
    static_plan = mxq.activation_plan(model, lignax.presets.a8_static_per_tensor)

    def biases(tree: Any) -> list[np.ndarray]:
        return [np.asarray(getattr(tree, n).layer.bias) for n in ("conv", "up", "fc")]

    float_biases = [np.asarray(getattr(model, n).bias) for n in ("conv", "up", "fc")]
    # Float kernels: the weights were not converted.
    float_weights, _ = mxq.calibrate_activations(
        model, static_plan, _biased_stack_forward, batches, mode="static"
    )
    # Input scales that follow each input.
    dynamic = mxq.prepare_activations(
        w8, mxq.activation_plan(w8, lignax.presets.a8_dynamic_per_token)
    )
    # Scales that training still moves.
    learned, _ = mxq.calibrate_activations(
        w8,
        mxq.activation_plan(w8, lignax.presets.a8_static_per_tensor),
        _biased_stack_forward,
        batches,
        mode="learned",
    )
    for kept in (float_weights, dynamic, learned):
        for bias, expected in zip(biases(kept), float_biases, strict=True):
            assert np.array_equal(bias, expected)
        for bias, expected in zip(
            biases(mxq.align_biases(kept)), float_biases, strict=True
        ):
            assert np.array_equal(bias, expected)
    assert eqx.tree_equal(mxq.align_biases(model), model)


def test_causal_padding_filters_observers_without_changing_visibility():
    from meristax.language.models import CausalTextTransformer

    model = CausalTextTransformer(8, 2, 1, 2, 16, 5, out_dim=6, key=jr.key(1))
    ids = jnp.array([[0, 3, 5, 6, 8], [0, 2, 0, 0, 0], [1, 1, 1, 1, 1]])
    padding = jnp.arange(5) >= jnp.array([3, 2, 0])[:, None]

    def forward(net, tokens, pad):
        return jax.vmap(net)(tokens, pad)

    np.testing.assert_array_equal(
        forward(model, ids, padding), forward(model, ids, jnp.zeros_like(padding))
    )
    batches = [(ids[:1], padding[:1]), (ids[1:], padding[1:])]
    plan = mxq.activation_plan(model, _STATIC, include_qkv_inputs=True)
    _, report = mxq.calibrate_activations(
        model, plan, forward, batches, method="percentile"
    )
    sites = {s.path.split(".")[-1]: s for s in report.sites}
    # Each head contributes a triangle per example, including the real token with ID zero.
    assert sites["probs"].sample_count == (6 + 3) * 2
    assert sites["probs"].excluded_elements == 3 * 2 * 25 - 18
    for name in ("q", "k", "v"):
        assert sites[name].sample_count == 5 * 8
    for site in report.sites:
        if site.path.endswith("quantizer"):
            assert site.excluded_elements == 2 * site.sample_count

    stats = mxq.collect_input_stats(model, forward, batches)
    assert len(stats.sites) >= 4
    for entry in stats.report.sites.values():
        assert entry.sample_count == 5 and entry.excluded_rows == 10
    empty = [(ids, jnp.ones_like(padding))]
    with pytest.raises(ValueError, match="observ|sample"):
        mxq.calibrate_activations(model, plan, forward, empty)
    _, skipped = mxq.calibrate_activations(
        model, plan, forward, empty, allow_unobserved=True
    )
    probs = next(site for site in skipped.sites if site.path.endswith(".probs"))
    assert not probs.observed and probs.valid_mask_active
    assert probs.sample_count == 0 and probs.excluded_elements == 3 * 2 * 25
    missing = mxq.collect_input_stats(model, forward, empty, allow_unobserved=True)
    assert not missing.sites
    for entry in missing.report.sites.values():
        assert entry.valid_mask_active and entry.excluded_rows == ids.size
