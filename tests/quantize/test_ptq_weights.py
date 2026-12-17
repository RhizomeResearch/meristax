"""Tests for closed-form weight quantization (meristax.quantize._ptq)."""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections.abc import Callable
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

from meristax.core.layers import ActQuantized
from meristax.core.layers.generic import WindowedSequence
from meristax.quantize._act_plan import (
    activation_plan,
    prepare_activations,
    strip_activations,
)
from meristax.quantize._configs import WeightPTQConfig
from meristax.quantize._input_stats import collect_input_stats
from meristax.quantize._paths import node_at
from meristax.quantize._plan import weight_plan
from meristax.quantize._ptq import quantize_weights, solve_gptq
from meristax.quantize._resolve import call_resolved
from meristax.vision.layers.attention import MaskedKeyAttention
from meristax.vision.models import PMT, PMTConfig, VisionTransformer
from meristax.vision.models.pmd import PMTMaskState
from support.quantized import forward_between
from support.random_models import normal, random_model_case, random_module
from support.subprocesses import assert_succeeds, start_hosts, start_python

_DIM = 6
_W4 = dataclasses.replace(lignax.presets.w4_per_channel, range=lignax.AbsMax())
_LEVELS = 7  # Largest code of the symmetric 4-bit format.


class _Block(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        self.fc1, self.fc2 = (eqx.nn.Linear(_DIM, _DIM, key=key) for _ in range(2))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(self.fc2)(jnp.tanh(jax.vmap(self.fc1)(x)))


class _Model(eqx.Module):
    blocks: tuple[_Block, ...]
    proj: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        self.blocks = (_Block(key), _Block(key))
        self.proj = eqx.nn.Linear(_DIM, _DIM, use_bias=False, key=key)

    def __call__(self, x: jax.Array, *, between: Callable = lambda x: x) -> jax.Array:
        for block in self.blocks:
            x = between(block(x))
        return jax.vmap(self.proj)(x)


@eqx.filter_jit
def _forward(model: Any, x: jax.Array) -> Any:
    return jax.vmap(model)(x)


def _plan(model: Any, spec: lignax.QSpec = _W4, **kwargs: Any) -> lignax.QuantPlan:
    return weight_plan(model, spec, min_in_features=1, include_head=True, **kwargs)


@pytest.fixture(scope="module")
def model() -> _Model:
    return random_module(_Model, scale=0.4)


@pytest.fixture(scope="module")
def batches() -> list[jax.Array]:
    """Correlated tokens with a nonzero mean, which make every correction matter."""
    mixing = normal(_DIM, _DIM, seed=7) + jnp.eye(_DIM)
    return [0.5 * normal(3, 10, _DIM, seed=seed) @ mixing + 0.4 for seed in range(2)]


@pytest.fixture(scope="module")
def plain_gptq(model: _Model, batches: list[jax.Array]) -> tuple[_Model, Any]:
    """The result of the default settings."""
    return quantize_weights(model, _plan(model), fn=_forward, batches=batches)


# --- Reference equations ------------------------------------------------------------------


def _round(weight: np.ndarray) -> np.ndarray:
    scale = np.abs(weight).max(axis=1, keepdims=True) / _LEVELS
    return np.clip(np.rint(weight / scale), -_LEVELS, _LEVELS) * scale


def _damp(hessian: np.ndarray, percdamp: float) -> np.ndarray:
    return hessian + percdamp * np.diag(hessian).mean() * np.eye(len(hessian))


def _gptq(weight: np.ndarray, hessian: np.ndarray, config: Any) -> np.ndarray:
    """Optimal Brain Quantization: fix one column, and move the others to make up for it."""
    inverse = np.linalg.inv(_damp(hessian, config.percdamp))
    scale = np.abs(weight).max(axis=1) / _LEVELS
    columns = range(len(hessian))
    if config.actorder:
        columns = np.argsort(-np.diag(hessian), kind="stable")
    weight = weight.copy()
    for column in columns:
        codes = np.clip(np.rint(weight[:, column] / scale), -_LEVELS, _LEVELS)
        error = weight[:, column] - codes * scale
        row = inverse[column] / inverse[column, column]
        weight -= np.outer(error, row)
        inverse -= np.outer(inverse[:, column], row)
    return weight


def _magr(weight: np.ndarray, hessian: np.ndarray, alpha: float) -> np.ndarray:
    """Minimize ``tr(D H Dᵀ) / 2 + alpha * sum_i max_j |W_ij|`` by proximal gradients."""
    hessian = hessian + 1e-4 * np.eye(len(hessian))
    step = 1 / np.linalg.eigvalsh(hessian)[-1]
    reduced = weight
    for _ in range(3000):
        moved = reduced - step * (reduced - weight) @ hessian
        # Clip each row at the level where the removed magnitudes add up to the penalty.
        magnitudes = np.sort(np.abs(moved), axis=1)[:, ::-1]
        counts = np.arange(1, magnitudes.shape[1] + 1)
        levels = (np.cumsum(magnitudes, axis=1) - step * alpha) / counts
        level = np.maximum(levels.max(axis=1, keepdims=True), 0)
        reduced = np.clip(moved, -level, level)
    return reduced


@dataclasses.dataclass
class _Reference:
    """Expected result for one layer, and its output for later layers."""

    weight: np.ndarray
    bias: np.ndarray | None
    rtn_error: float
    error: float
    linf: tuple[float, float] | None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T + (0 if self.bias is None else self.bias)


def _quantize_layer(
    layer: Any,
    x: np.ndarray,
    float_x: np.ndarray,
    config: WeightPTQConfig,
    *,
    correct_bias: bool,
) -> _Reference:
    """Quantize *layer* for inputs *x*, where the original model has *float_x*."""
    original = np.asarray(layer.weight, dtype=np.float64)
    hessian = x.T @ x / len(x)
    cross = x.T @ (float_x - x) / len(x)
    target = original
    if config.error_prop_alpha:
        inverse = np.linalg.inv(_damp(hessian, config.percdamp))
        target = original + config.error_prop_alpha * original @ cross.T @ inverse
    source, linf = target, None
    if config.magr:
        source = _magr(target, hessian, config.magr_alpha)
        linf = (np.abs(target).max(), np.abs(source).max())
    new = _gptq(source, hessian, config) if config.method == "gptq" else _round(source)

    bias = None if layer.bias is None else np.asarray(layer.bias, dtype=np.float64)
    if correct_bias and bias is not None:
        bias = bias + original @ float_x.mean(0) - new @ x.mean(0)

    def _error(weight: np.ndarray) -> float:
        return np.square(x @ (weight - target).T).sum(1).mean()

    return _Reference(new, bias, _error(_round(original)), _error(new), linf)


def _quantize_model(
    model: _Model,
    batches: list[jax.Array],
    config: WeightPTQConfig,
    *,
    block_by_block: bool = True,
    correct_bias: bool = False,
) -> dict[str, _Reference]:
    """Quantize *model*, whose blocks see what the quantized blocks before produce.

    Error propagation makes up for the difference to the original model, so then each
    layer also sees the effect of the earlier ones in its block.

    Without *block_by_block*, all weights see the inputs of the original model.
    """

    def _apply(layer: Any, x: np.ndarray) -> np.ndarray:
        return x @ np.asarray(layer.weight).T + np.asarray(layer.bias)

    references = {}
    x = np.concatenate([np.asarray(batch).reshape(-1, _DIM) for batch in batches])
    float_x = x = x.astype(np.float64)
    for index, block in enumerate(model.blocks):
        hidden, float_hidden = (np.tanh(_apply(block.fc1, v)) for v in (x, float_x))
        own = float_x if config.error_prop_alpha or not block_by_block else x
        own_hidden = (
            float_hidden if config.error_prop_alpha or not block_by_block else hidden
        )
        fc1 = _quantize_layer(block.fc1, x, own, config, correct_bias=correct_bias)
        if config.error_prop_alpha:
            hidden = np.tanh(fc1(x))
        fc2 = _quantize_layer(
            block.fc2, hidden, own_hidden, config, correct_bias=correct_bias
        )
        references |= {
            f"blocks.{index}.fc1.weight": fc1,
            f"blocks.{index}.fc2.weight": fc2,
        }
        float_x = float_x + _apply(block.fc2, float_hidden)
        x = x + fc2(np.tanh(fc1(x))) if block_by_block else float_x
    # The last projection is not in a block, so its upstream errors are not known.
    config = dataclasses.replace(config, error_prop_alpha=0.0)
    references["proj.weight"] = _quantize_layer(
        model.proj, x, x, config, correct_bias=correct_bias
    )
    return references


def _assert_quantized(
    quantized: _Model, report: Any, references: dict[str, _Reference]
) -> None:
    assert report.leaves.keys() == references.keys()
    for path, reference in references.items():
        layer = node_at(quantized, path.removesuffix(".weight"))
        entry = report.leaves[path]
        # The closest other code is at least 1 / 7 of a row's maximum away.
        np.testing.assert_allclose(
            layer.weight.dequantize(), reference.weight, atol=1e-3, err_msg=path
        )
        if reference.bias is not None:
            np.testing.assert_allclose(
                layer.bias, reference.bias, atol=1e-4, err_msg=path
            )
        assert entry.rtn_proxy_mse == pytest.approx(reference.rtn_error, rel=1e-2)
        assert entry.ptq_proxy_mse == pytest.approx(reference.error, rel=1e-2)
        if reference.linf is not None:
            assert entry.magr_linf_before == pytest.approx(reference.linf[0], rel=1e-3)
            assert entry.magr_linf_after == pytest.approx(reference.linf[1], rel=1e-3)


# --- Equations ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "correct_bias"),
    [
        (WeightPTQConfig(), False),
        (WeightPTQConfig(actorder=False, percdamp=0.1, bias_correction=True), True),
        (WeightPTQConfig(error_prop_alpha=0.5), True),
        (
            WeightPTQConfig(
                error_prop_alpha=1.0, magr=True, magr_alpha=0.05, magr_iters=3000
            ),
            True,
        ),
        (WeightPTQConfig(method="rtn"), True),
        (
            WeightPTQConfig(
                method="rtn",
                magr=True,
                magr_alpha=0.05,
                magr_iters=3000,
                bias_correction=False,
            ),
            False,
        ),
    ],
    ids=["gptq", "gptq_bias", "error_prop", "error_prop_magr", "rtn_bias", "rtn_magr"],
)
@jax.default_matmul_precision("highest")
def test_streamed_blocks_match_the_reference_equations(
    config: WeightPTQConfig,
    correct_bias: bool,
    model: _Model,
    batches: list[jax.Array],
):
    quantized, report = quantize_weights(
        model, _plan(model), fn=_forward, batches=batches, config=config
    )
    references = _quantize_model(model, batches, config, correct_bias=correct_bias)
    _assert_quantized(quantized, report, references)
    for path, entry in report.leaves.items():
        in_block = path.startswith("blocks")
        assert entry.execution_mode == (
            "block_streamed"
            if in_block
            else "dag_symmetric_fallback"
            if config.error_prop_alpha
            else "windowed_full_model"
        )
        assert (entry.fallback_reason is None) == in_block
        assert entry.method_effective == config.method
        assert entry.error_prop_alpha_effective == in_block * config.error_prop_alpha
        assert entry.sample_to_dim_ratio == 60 / _DIM
        assert entry.bias_correction_applied == (correct_bias and in_block)
        assert entry.bias_correction_skip_reason == (
            "no_bias" if correct_bias and not in_block else None
        )
    assert report.health_summary["per_leaf"].keys() == report.leaves.keys()
    json.dumps(report.to_dict(), allow_nan=False)


def test_whole_model_passes_and_collected_statistics_use_the_same_inputs(
    model: _Model, batches: list[jax.Array]
):
    config = WeightPTQConfig()
    references = _quantize_model(model, batches, config, block_by_block=False)
    windowed, report = quantize_weights(
        model, _plan(model), fn=forward_between, batches=batches
    )
    _assert_quantized(windowed, report, references)
    for entry in report.leaves.values():
        assert entry.execution_mode == "windowed_full_model"
        assert "not in a stack of blocks" in entry.fallback_reason

    stats = collect_input_stats(model, _forward, batches)
    collected, report = quantize_weights(model, _plan(model), stats=stats)
    _assert_quantized(collected, report, references)
    assert all(entry.execution_mode is None for entry in report.leaves.values())

    moved = eqx.tree_at(lambda m: m.proj.weight, model, replace_fn=lambda w: 2 * w)
    with pytest.raises(ValueError, match="allow_stale=True"):
        quantize_weights(moved, _plan(moved), stats=stats)
    quantize_weights(moved, _plan(moved), stats=stats, allow_stale=True)


def test_restoring_a_group_matches_a_fresh_fixed_input_fit(model: _Model, batches):
    from benchmarks.ptq_comparison import restore_group

    stats = collect_input_stats(model, _forward, batches)
    config = WeightPTQConfig(bias_correction=True)
    full, report = quantize_weights(model, _plan(model), stats=stats, config=config)
    # Restore a group with two corrected biases and one bias-free projection.
    members = ("blocks.0.fc1.weight", "blocks.0.fc2.weight", "proj.weight")
    restored = restore_group(model, full, report, members)
    partial_plan = lignax.QuantPlan(rules=(lignax.Rule("blocks.1.*.weight", spec=_W4),))
    rebuilt, _ = quantize_weights(model, partial_plan, stats=stats, config=config)

    assert not np.array_equal(full.blocks[0].fc1.bias, model.blocks[0].fc1.bias)
    assert eqx.tree_equal(restored, rebuilt)
    x = normal(2, 4, _DIM, seed=913)
    np.testing.assert_array_equal(
        call_resolved(restored, lambda m: _forward(m, x)),
        call_resolved(rebuilt, lambda m: _forward(m, x)),
    )


def test_staging_on_a_device_does_not_change_results(
    model: _Model, batches: list[jax.Array], plain_gptq: tuple[_Model, Any]
):
    staged, _ = quantize_weights(
        model, _plan(model), fn=_forward, batches=batches, device=jax.devices()[0]
    )
    assert eqx.tree_equal(staged, plain_gptq[0], rtol=1e-5, atol=1e-6)


def test_conv_matches_gptq_on_its_patches():
    conv = random_module(partial(eqx.nn.Conv2d, 1, 6, (3, 2), padding=((1, 0), (0, 1))))
    x = normal(8, 1, 5, 4) + 0.5
    config = WeightPTQConfig(bias_correction=True)
    quantized, report = quantize_weights(
        conv, _plan(conv, allow_conv=True), fn=_forward, batches=[x], config=config
    )

    padded = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (0, 0), (1, 0), (0, 1)))
    patches = np.stack(
        [
            padded[:, :, row : row + 3, column : column + 2].reshape(8, -1)
            for row, column in itertools.product(range(4), range(4))
        ]
    ).reshape(-1, _DIM)
    flat = eqx.tree_at(
        lambda c: (c.weight, c.bias),
        conv,
        (conv.weight.reshape(_DIM, _DIM), conv.bias.reshape(_DIM)),
    )
    reference = _quantize_layer(flat, patches, patches, config, correct_bias=True)
    np.testing.assert_allclose(
        quantized.weight.dequantize(),
        reference.weight.reshape(_DIM, 1, 3, 2),
        atol=1e-3,
    )
    assert quantized.bias.shape == (_DIM, 1, 1)
    np.testing.assert_allclose(quantized.bias[:, 0, 0], reference.bias, atol=1e-4)
    (entry,) = report.leaves.values()
    assert entry.ptq_proxy_mse == pytest.approx(reference.error, rel=1e-2)
    assert entry.sample_to_dim_ratio == len(patches) / _DIM


def test_masked_key_biases_are_not_corrected():
    dim = 4
    model = random_module(partial(MaskedKeyAttention, dim, 2, qkv_bias=True))
    x = normal(4, 6, dim) + 0.5

    def _quantize(model: Any) -> Any:
        return quantize_weights(
            model,
            _plan(model),
            fn=lambda model, x: jax.vmap(lambda x: model(x, inference=True))(x),
            batches=[x],
            config=WeightPTQConfig(method="rtn"),
        )[0]

    quantized = _quantize(model)
    change = np.asarray(model.qkv.weight - quantized.qkv.weight.dequantize())
    expected = change @ np.asarray(x).reshape(-1, dim).mean(0)
    assert np.abs(expected[dim : 2 * dim]).min() > 1e-3
    expected[dim : 2 * dim] = 0
    np.testing.assert_allclose(quantized.qkv.bias, model.qkv.bias + expected, atol=1e-6)

    # Quantized attention probabilities would change the inputs of the last projection.
    sites = activation_plan(model, lignax.presets.a8_per_tensor, min_in_features=1)
    prepared = prepare_activations(model, sites)
    assert prepared.act_quant is not None
    from_prepared = _quantize(prepared)
    assert eqx.tree_equal(from_prepared.act_quant, prepared.act_quant)
    assert eqx.tree_equal(strip_activations(from_prepared), quantized)


def test_bias_and_reported_errors_describe_the_weight_in_its_compute_dtype():
    """At 8 bits, the rounding of a dequantized weight to bfloat16 is a large error."""
    linear = jax.tree.map(
        lambda w: w.astype(jnp.bfloat16), random_module(partial(eqx.nn.Linear, 8, 6))
    )
    x = (0.3 * normal(64, 8) + 2).astype(jnp.bfloat16)
    quantized, report = quantize_weights(
        linear,
        _plan(linear, lignax.presets.w8_per_channel),
        fn=_forward,
        batches=[x],
        config=WeightPTQConfig(method="rtn"),
    )
    deployed = quantized.weight.dequantize()
    assert deployed.dtype == jnp.bfloat16
    weight, deployed, bias, x = (
        np.asarray(a, np.float64) for a in (linear.weight, deployed, linear.bias, x)
    )
    expected_bias = bias + (weight - deployed) @ x.mean(0)
    np.testing.assert_array_equal(
        quantized.bias, jnp.asarray(expected_bias, jnp.float32).astype(jnp.bfloat16)
    )
    error = np.square(x @ (weight - deployed).T).sum(1).mean()
    assert report.leaves["weight"].ptq_proxy_mse == pytest.approx(error, rel=1e-3)


def test_bias_correction_checks_the_stored_dtype_for_overflow():
    layer = eqx.nn.Linear(2, 1, key=jax.random.key(0))
    # RTN drops 0.07. The original output is finite, but adding the resulting
    # mean error to a bias at the FP16 limit would overflow the stored bias.
    layer = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        layer,
        (jnp.asarray([[1.0, 0.07]]), jnp.asarray([65504.0], jnp.float16)),
    )
    with pytest.raises(ValueError, match="bias.*float16"):
        quantize_weights(
            layer,
            _plan(layer),
            fn=_forward,
            batches=[jnp.asarray([[-50.0, 500.0]])],
            config=WeightPTQConfig(method="rtn", bias_correction=True),
        )


@pytest.mark.parametrize("shape", [(12, 8), (16, 64)])
@pytest.mark.parametrize("method", ["gptq", "rtn", "mse"])
def test_ptq_keeps_the_2_bit_codes_of_small_weights(
    shape: tuple[int, int], method: Any
):
    """One program for rounding and packing gives wrong codes on CUDA, or crashes."""
    encoding = dataclasses.replace(_W4.encoding, format=lignax.formats.get("int2"))
    spec = dataclasses.replace(_W4, encoding=encoding)
    weight, x = normal(*shape), normal(256, shape[1], seed=1)
    if method == "gptq":
        factor = lignax.ptq.factor_hessian(
            x.T @ x / len(x), percdamp=0.01, actorder=True
        )
        # As in a quantized model, where the solver also gets factors without this claim.
        factor = dataclasses.replace(factor, is_permuted=None)
        actual, _ = solve_gptq("weight", weight, factor, spec, compute_dtype="float32")
        expected = lignax.ptq.gptq(weight, factor, spec, compute_dtype="float32")
    else:
        layer = eqx.nn.Linear(shape[1], shape[0], key=jax.random.key(42))
        layer = eqx.tree_at(lambda m: m.weight, layer, weight)
        q, _ = quantize_weights(
            layer, _plan(layer, spec), config=WeightPTQConfig(method=method)
        )
        actual = q.weight
        calibrate = (
            lignax.calibrate.mse
            if method == "mse"
            else lignax.calibrate.estimate_scales
        )
        expected = calibrate(weight, spec).quantize(weight, spec)
    np.testing.assert_array_equal(
        actual.unpack().values.astype(jnp.int8),
        expected.unpack().values.astype(jnp.int8),
    )


# --- Models without data ----------------------------------------------------------------------


def test_mse_shrinks_scales_where_this_lowers_the_error(model: _Model):
    errors = []
    for method in ("rtn", "mse"):
        quantized, report = quantize_weights(
            model, _plan(model), config=WeightPTQConfig(method=method)
        )
        weights = {path: node_at(model, path) for path in report.leaves}
        errors.append(
            [
                float(jnp.sum((node_at(quantized, p).dequantize() - w) ** 2))
                for p, w in weights.items()
            ]
        )
        if method == "rtn":
            for path, weight in weights.items():
                np.testing.assert_allclose(
                    node_at(quantized, path).dequantize(),
                    _round(np.asarray(weight)),
                    atol=1e-6,
                )
        for entry in report.leaves.values():
            assert entry.method_effective == method
            assert entry.execution_mode is entry.fallback_reason is None
            assert entry.ptq_proxy_mse is None
            assert not entry.bias_correction_applied
        assert eqx.tree_equal(quantized.blocks[0].fc1.bias, model.blocks[0].fc1.bias)
    rtn, mse = np.asarray(errors)
    assert np.all(mse <= rtn * (1 + 1e-5))
    assert np.any(mse < 0.95 * rtn)


# --- Weights without statistics -----------------------------------------------------------------


class _Convs(eqx.Module):
    """A grouped, a circular and a plain convolution, and one that never runs."""

    grouped: eqx.nn.Conv1d
    circular: eqx.nn.Conv1d
    plain: eqx.nn.Conv1d
    unused: eqx.nn.Conv1d

    def __init__(self, key: jax.Array):
        self.grouped = eqx.nn.Conv1d(4, 4, 3, groups=2, key=key)
        self.circular = eqx.nn.Conv1d(
            4, 4, 3, padding=1, padding_mode="CIRCULAR", key=key
        )
        self.plain = eqx.nn.Conv1d(4, 4, 1, key=key)
        self.unused = eqx.nn.Conv1d(4, 4, 1, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.plain(self.circular(self.grouped(x)))


@pytest.fixture(scope="module")
def convs() -> _Convs:
    return random_module(_Convs, scale=0.4)


def _quantize_convs(convs: _Convs, **config: Any) -> tuple[_Convs, Any]:
    return quantize_weights(
        convs,
        _plan(convs, allow_conv=True),
        fn=_forward,
        batches=[normal(4, 4, 9)],
        config=WeightPTQConfig(**config),
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({}, r"circular\.weight \(non_zero_padding_conv\)"),
        ({"method": "rtn", "magr": True}, r"circular\.weight \(non_zero_padding_conv"),
    ],
)
def test_weights_without_a_hessian_are_rejected_if_the_method_needs_one(
    config: dict[str, Any], message: str, convs: _Convs
):
    with pytest.raises(ValueError, match=message) as error:
        _quantize_convs(convs, **config)
    assert "grouped" not in str(error.value)


def test_weights_that_never_run_are_rejected():
    layers = [random_module(partial(eqx.nn.Linear, 4, 4)) for i in range(2)]
    with pytest.raises(ValueError, match=r"weights 1\.weight \(unobserved\)"):
        quantize_weights(
            layers,
            _plan(layers),
            fn=lambda layers, x: jax.vmap(layers[0])(x),
            batches=[normal(8, 4)],
        )


@pytest.mark.parametrize(
    ("config", "methods"),
    [
        (
            {"unobserved_weights": "skip"},
            {"grouped": "rtn", "plain": "gptq"},
        ),
        (
            {"unobserved_weights": "rtn"},
            {"grouped": "rtn", "circular": "rtn", "plain": "gptq", "unused": "rtn"},
        ),
        ({"method": "mse"}, dict.fromkeys(_Convs.__dataclass_fields__, "mse")),
    ],
)
def test_weights_without_a_hessian_are_skipped_or_rounded(
    config: dict[str, Any], methods: dict[str, str], convs: _Convs
):
    quantized, report = _quantize_convs(convs, bias_correction=True, **config)
    reasons = {
        "grouped": "grouped_conv",
        "circular": "non_zero_padding_conv",
        "unused": "unobserved",
    }
    skipped = [name for name in reasons if name not in methods]
    assert report.skipped_unobserved_paths == tuple(f"{n}.weight" for n in skipped)
    for name in skipped:
        assert getattr(quantized, name) is not None
        assert eqx.tree_equal(getattr(quantized, name), getattr(convs, name))
    for name, method in methods.items():
        entry = report.leaves[f"{name}.weight"]
        assert isinstance(getattr(quantized, name).weight, lignax.QArray)
        assert entry.method_effective == method
        if name == "plain":
            assert entry.bias_correction_applied
            continue
        assert entry.fallback_reason == reasons[name]
        assert entry.bias_correction_skip_reason == "no_input_statistics"
        assert entry.execution_mode is None
    assert all(f"{n}.weight: kept in float" in report.summary() for n in skipped)
    call_resolved(quantized, lambda convs: _forward(convs, normal(1, 4, 9)))


class _TiedLinears(eqx.Module):
    shared: eqx.nn.Shared
    head: eqx.nn.Linear

    def __init__(self, *, key: jax.Array):
        layers = tuple(eqx.nn.Linear(4, 4, key=key) for _ in range(2))
        self.shared = eqx.nn.Shared(
            layers, where=lambda pair: pair[1].weight, get=lambda pair: pair[0].weight
        )
        self.head = eqx.nn.Linear(4, 4, key=key)

    def __call__(self, x: jax.Array) -> jax.Array:
        first, second = self.shared()
        return self.head(second(jnp.tanh(first(x))))


def test_tied_weights_are_reported_and_do_not_prevent_calibration_of_others():
    model = random_module(_TiedLinears, scale=0.4)
    quantize = partial(
        quantize_weights, model, _plan(model), fn=_forward, batches=[normal(16, 4)]
    )
    with pytest.raises(ValueError, match=r"weights shared\.pytree\.0\.weight "):
        quantize()
    quantized, report = quantize(config=WeightPTQConfig(unobserved_weights="rtn"))
    methods = {path: leaf.method_effective for path, leaf in report.leaves.items()}
    assert methods == {"shared.pytree.0.weight": "rtn", "head.weight": "gptq"}
    call_resolved(quantized, lambda model: _forward(model, normal(1, 4)))


def test_inputs_that_are_always_zero_fall_back_to_rounding():
    linear = random_module(partial(eqx.nn.Linear, 4, 2))
    quantized, report = quantize_weights(
        linear, _plan(linear), fn=_forward, batches=[jnp.zeros((2, 4))]
    )
    np.testing.assert_allclose(
        quantized.weight.dequantize(), _round(np.asarray(linear.weight)), atol=1e-6
    )
    (entry,) = report.leaves.values()
    assert entry.method_effective == "rtn"
    assert entry.fallback_reason.endswith("all_inputs_zero")


# --- Models and plans ---------------------------------------------------------------------------


class _WindowBlock(eqx.Module):
    conv: eqx.nn.Conv2d

    def __init__(self, in_channels: int, *, key: jax.Array, **_: Any):
        self.conv = eqx.nn.Conv2d(in_channels, in_channels, 1, key=key)

    def __call__(self, x: jax.Array, **_: Any) -> jax.Array:
        return x + self.conv(x)


def _windowed_sequence() -> tuple[Any, Callable[..., Any], jax.Array]:
    model = random_module(
        partial(WindowedSequence, 4, 2, _WindowBlock, block_kwargs={})
    )
    return model, lambda model, x: model(x, inference=True), normal(4, 16, 16)


def _masked_transformer() -> tuple[Any, Callable[..., Any], jax.Array]:
    model, call, (x,) = random_model_case("eomt")
    return model, call, x


def _stateful_decoder() -> tuple[Any, Callable[..., Any], jax.Array]:
    """A decoder with the author's ``BatchNorm`` layers, and frozen running statistics."""
    backbone = random_module(
        partial(
            VisionTransformer,
            img_size=16,
            in_channels=3,
            dim=8,
            patch_size=8,
            num_heads=2,
            depths=[1],
            num_classes=0,
            dynamic_img_size=True,
        )
    )
    config = PMTConfig.small(
        dim=8,
        num_heads=2,
        hidden_dim=8,
        taps=(0,),
        num_blocks=1,
        num_queries=2,
        norm_layer="batchnorm",
    )
    build = eqx.nn.make_with_state(PMT)
    model, state = random_module(
        partial(build, backbone, 3, config=config, backbone_id="tiny")
    )
    state = jax.tree.map(jnp.abs, state)  # Variances are not negative.

    def _call(model: PMT, x: jax.Array) -> Any:
        mask_state = PMTMaskState(jnp.zeros(1))
        return model(
            x, state, inference=True, mask_state=mask_state, key=jax.random.key(0)
        )

    return model, _call, normal(3, 16, 16)


@pytest.mark.parametrize(
    ("make_case", "pattern", "reason"),
    [
        (_windowed_sequence, "blocks.*.conv.weight", "not in a stack of blocks"),
        (_masked_transformer, "**.attn.qkv.weight", "not in a stack of blocks"),
        (_stateful_decoder, "**.attn.qkv.weight", "stateful layers"),
    ],
)
def test_library_models_that_cannot_be_streamed_are_observed_as_a_whole(
    make_case: Callable[[], Any], pattern: str, reason: str
):
    model, call, x = make_case()
    fn = eqx.filter_jit(
        lambda model, x: jax.vmap(partial(call, model), axis_name="pmt_batch")(x)
    )
    plan = lignax.QuantPlan(rules=(lignax.Rule(pattern, spec=_W4),))
    batches = [jnp.stack([x, 2 * x])]
    config = WeightPTQConfig(method="rtn")
    _, report = quantize_weights(model, plan, fn=fn, batches=batches, config=config)
    assert report.leaves
    for entry in report.leaves.values():
        assert entry.execution_mode == "windowed_full_model"
        assert reason in entry.fallback_reason


def test_missing_keys_are_explained_before_and_while_running(log_messages: list[str]):
    model = eqx.nn.Sequential(
        [random_module(partial(eqx.nn.Linear, 4, 4)), eqx.nn.Dropout(0.5)]
    )
    with pytest.raises(RuntimeError) as error:
        quantize_weights(model, _plan(model), fn=_forward, batches=[normal(2, 4)])
    assert "inference=True" in "".join(error.value.__notes__)
    assert "Dropout or stochastic depth is active" in log_messages[0]


def test_activation_quantizers_do_not_matter_for_plans_or_results(
    model: _Model, batches: list[jax.Array], plain_gptq: tuple[_Model, Any]
):
    wrapped = prepare_activations(
        model,
        activation_plan(
            model, lignax.presets.a8_per_tensor, min_in_features=1, include_head=True
        ),
    )
    quantized, report = quantize_weights(
        wrapped, _plan(model), fn=_forward, batches=batches
    )
    assert isinstance(quantized.proj, ActQuantized)
    assert eqx.tree_equal(quantized.proj.quantizer, wrapped.proj.quantizer)
    assert eqx.tree_equal(quantized.proj.layer.weight, plain_gptq[0].proj.weight)
    assert report.leaves["proj.weight"].physical_path == "proj.layer.weight"

    by_plan = [
        quantize_weights(wrapped, plan, config=WeightPTQConfig(method="rtn"))[0]
        for plan in (_plan(model), _plan(wrapped))
    ]
    assert eqx.tree_equal(*by_plan)


def test_shifted_targets_keep_the_compute_dtype(
    model: _Model, batches: list[jax.Array]
):
    half = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_array(leaf) else leaf, model
    )
    batches = [batch.astype(jnp.bfloat16) for batch in batches]
    quantized, _ = quantize_weights(
        half,
        _plan(half),
        fn=_forward,
        batches=batches,
        config=WeightPTQConfig(error_prop_alpha=0.5),
    )
    for block in quantized.blocks:
        assert block.fc1.weight.compute_dtype == "bfloat16"
        assert block.fc1.bias.dtype == jnp.bfloat16
    single, _ = quantize_weights(
        half,
        _plan(half),
        config=WeightPTQConfig(method="rtn"),
        compute_dtype=jnp.float32,
    )
    assert single.proj.weight.compute_dtype == "float32"


@pytest.mark.parametrize(
    ("config", "inputs", "message"),
    [
        ({}, (), "need calibration data"),
        ({"method": "rtn", "magr": True}, (), "need calibration data"),
        ({}, ("diagonal",), 'stats=\\("hessian_full",\\)'),
        ({"method": "rtn", "bias_correction": True}, (), "bias_correction=True"),
        (
            {"method": "rtn", "bias_correction": True},
            ("diagonal",),
            "bias_correction=True",
        ),
        ({"error_prop_alpha": 0.5}, ("stats",), "needs fn and batches"),
        ({}, ("stats", "fn", "batches"), "not both"),
        ({}, ("fn",), "passed together"),
        ({"spec": _W4}, ("fn", "batches"), "config.spec must be None"),
        ({"allow_conv": True}, ("fn", "batches"), "allow_conv would be ignored"),
    ],
)
def test_contradictory_or_missing_inputs_are_rejected(
    config: dict[str, Any], inputs: tuple[str, ...], message: str
):
    linear = random_module(partial(eqx.nn.Linear, 4, 3))
    batches = [normal(8, 4)]
    arguments = {}
    for name in inputs:
        if name == "fn":
            arguments["fn"] = _forward
        elif name == "batches":
            arguments["batches"] = batches
        else:
            kind = "hessian_diag" if name == "diagonal" else "hessian_full"
            arguments["stats"] = collect_input_stats(
                linear, _forward, batches, stats=(kind,)
            )
    with pytest.raises(ValueError, match=message):
        quantize_weights(
            linear, _plan(linear), **arguments, config=WeightPTQConfig(**config)
        )


def test_diagonal_statistics_leave_biases_alone():
    linear = random_module(partial(eqx.nn.Linear, 4, 3))
    stats = collect_input_stats(
        linear, _forward, [normal(8, 4)], stats=("hessian_diag",)
    )
    quantized, report = quantize_weights(
        linear, _plan(linear), stats=stats, config=WeightPTQConfig(method="rtn")
    )
    assert eqx.tree_equal(quantized.bias, linear.bias)
    assert not report.leaves["weight"].bias_correction_applied


def test_invalid_specs_are_rejected_before_any_pass(convs: _Convs):
    def _never(*_: Any) -> None:
        raise AssertionError("The model must not run.")

    rule = lignax.Rule("plain.weight", spec=_W4)
    stochastic = dataclasses.replace(_W4, rounding="stochastic")
    for plan, message in (
        # One scale for each output and input channel, instead of for each output.
        (lignax.QuantPlan(rules=(rule,)), r"cannot quantize 'plain\.weight'"),
        (_plan(convs, stochastic, allow_conv=True), "stochastic rounding"),
    ):
        with pytest.raises(ValueError, match=message):
            quantize_weights(
                convs,
                plan,
                fn=_never,
                batches=[normal(1, 4, 9)],
                config=WeightPTQConfig(unobserved_weights="rtn"),
            )


@pytest.mark.parametrize("method", ["gptq", "mse", "rtn"])
def test_weights_that_are_not_finite_are_named(
    method: Any, model: _Model, batches: list[jax.Array]
):
    # The last layer, so that the inputs of all weights stay finite.
    weight = model.proj.weight.at[0, 0].set(jnp.nan)
    broken = eqx.tree_at(lambda m: m.proj.weight, model, weight)
    config = WeightPTQConfig(method=method)
    with pytest.raises(ValueError, match=r"proj\.weight"):
        quantize_weights(
            broken, _plan(model), fn=_forward, batches=batches, config=config
        )


@pytest.mark.parametrize("method", ["rtn", "mse"])
@pytest.mark.parametrize(
    ("value", "dtype", "message"),
    [
        (jnp.inf, jnp.float32, "in float32"),
        (2.0**18, jnp.float16, "when decoded in float16"),
    ],
)
def test_data_free_ptq_rejects_nonfinite_source_or_decoded_weight(
    method: Any, value: float, dtype: Any, message: str
):
    model = {"proj": eqx.nn.Linear(32, 4, key=jax.random.key(0))}
    model = eqx.tree_at(
        lambda m: m["proj"].weight, model, replace_fn=lambda w: w.at[0, 0].set(value)
    )
    with pytest.raises(ValueError, match=rf"proj\.weight.*not finite {message}"):
        quantize_weights(
            model,
            _plan(model, lignax.presets.mxfp4),
            config=WeightPTQConfig(method=method),
            compute_dtype=dtype,
        )


# --- Several devices ------------------------------------------------------------------------------

_MULTIDEVICE = """
import dataclasses
import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from meristax.quantize import activation_plan, calibrate_activations
from meristax.quantize._configs import WeightPTQConfig
from meristax.quantize._plan import weight_plan
from meristax.quantize._ptq import quantize_weights

class Block(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    def __call__(self, x):
        return x + self.fc2(jnp.tanh(self.fc1(x)))

class Model(eqx.Module):
    blocks: tuple[Block, ...]
    def __call__(self, x):
        for block in self.blocks:
            x = block(x)
        return x

layers = [eqx.nn.Linear(8, 8, key=key) for key in jax.random.split(jax.random.key(0), 4)]
model = Model((Block(*layers[:2]), Block(*layers[2:])))
fn = eqx.filter_jit(lambda model, x: jax.vmap(model)(x))
x = np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32) + 0.3
spec = dataclasses.replace(lignax.presets.w4_per_channel, range=lignax.AbsMax())
plan = weight_plan(model, spec, min_in_features=1, include_head=True)
assert jax.device_count() == 4

config = WeightPTQConfig(error_prop_alpha=0.5)
expected, _ = quantize_weights(model, plan, fn=fn, batches=[x], config=config)

def place(tree, spec):
    # Biases are split if outputs are.
    return jax.tree.map(
        lambda leaf: jax.device_put(leaf, NamedSharding(mesh, P(*spec[:leaf.ndim]))),
        tree,
    )

# Either all outputs are split, over a mesh whose axes are part of the array types, or the
# hidden features are, which are the outputs of one layer and the summed inputs of the next.
for axis_type, specs in (
    (AxisType.Explicit, {"fc1": P("model", None), "fc2": P("model", None)}),
    (AxisType.Auto, {"fc1": P("model", None), "fc2": P(None, "model")}),
):
    mesh = jax.make_mesh((2, 2), ("data", "model"), axis_types=(axis_type,) * 2)
    batch = jax.device_put(x, NamedSharding(mesh, P("data")))
    sharded = Model(
        tuple(
            Block(**{n: place(getattr(block, n), spec) for n, spec in specs.items()})
            for block in model.blocks
        )
    )
    with jax.set_mesh(mesh):
        quantized, _ = quantize_weights(
            sharded, plan, fn=fn, batches=[batch], config=config
        )
        assert jax.sharding.get_abstract_mesh() == mesh.abstract_mesh
    for block, other in zip(quantized.blocks, expected.blocks):
        for name in specs:
            new, old = getattr(block, name), getattr(other, name)
            np.testing.assert_array_equal(new.weight.values, old.weight.values)
            np.testing.assert_allclose(new.weight.scale, old.weight.scale, rtol=1e-4)
            np.testing.assert_allclose(new.bias, old.bias, atol=1e-5)
            placement = getattr(sharded.blocks[0], name).weight.sharding
            assert new.weight.values.sharding == placement

    sites = activation_plan(quantized, lignax.presets.a8_static_per_tensor)
    aligned, _ = calibrate_activations(quantized, sites, fn, [batch])
    for block, old in zip(aligned.blocks, quantized.blocks):
        for name in specs:
            bias, before = getattr(block, name).layer.bias, getattr(old, name).bias
            assert np.any(bias != before)
            assert bias.sharding == before.sharding
"""


def test_gspmd_sharded_weights_and_examples_match_one_device():
    assert_succeeds(start_python(_MULTIDEVICE, devices=4))


_TWO_PROCESSES = """
import sys
import jax
port, host = sys.argv[1], int(sys.argv[2])
jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=2, process_id=host)
import equinox as eqx
import lignax
import numpy as np
from jax.experimental.multihost_utils import process_allgather
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import meristax.finetune as mxft
import meristax.quantize as mxq

mesh = Mesh(np.asarray(jax.devices()), ("model",))
sharding = NamedSharding(mesh, P("model"))
local = eqx.nn.MLP(8, 8, 16, 1, key=jax.random.key(0))
spread = jax.tree.map(
    lambda leaf: jax.device_put(leaf, sharding) if eqx.is_array(leaf) else leaf, local
)
fn = eqx.filter_jit(lambda model, x: jax.vmap(model)(x))
x = np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32)
batches = [jax.device_put(x, NamedSharding(mesh, P()))]
w4 = lignax.presets.w4_per_channel
plan = mxq.weight_plan(local, w4, min_in_features=1, include_head=True)

def gather(array):
    if array.is_fully_addressable:
        return np.asarray(array)
    return np.asarray(process_allgather(array, tiled=True))

# Activations are calibrated on the whole model, which may be too large for one process.
rounded = lignax.convert(lignax.prepare(spread, plan))
sites = mxq.activation_plan(rounded, lignax.presets.a8_static_per_tensor, include_head=True)
calibrated, _ = mxq.calibrate_activations(rounded, sites, fn, batches)
for layer, before in zip(calibrated.layers, local.layers):
    bias, weight = layer.layer.bias, layer.layer.weight
    assert bias.sharding == spread.layers[0].bias.sharding
    step = gather(layer.quantizer.scale) * gather(weight.scale).reshape(-1)
    codes = gather(bias) / step
    np.testing.assert_allclose(codes, np.rint(codes), atol=1e-2)
    np.testing.assert_allclose(codes, before.bias / step, atol=0.51)
    assert np.any(gather(bias) != before.bias)

lora = mxft.LoRAConfig(rank=2, alpha=2.0, target=mxft.TargetSpec(include=("*",)))
config = mxq.WeightPTQConfig(spec=w4, min_in_features=1, include_head=True)
inputs = {"fn": fn, "batches": batches}
for method in (
    lambda: mxq.quantize_weights(spread, plan, **inputs),
    lambda: mxq.quantize_ptq(spread, fn, batches, weights=config),
    lambda: mxq.score_sensitivity(spread, {"w4": w4}, min_in_features=1, **inputs),
    lambda: mxq.apply_cloq(spread, plan, lora, key=jax.random.key(1), **inputs),
):
    try:
        method()
    except ValueError as exc:
        assert "are spread over several JAX processes" in str(exc), exc
    else:
        raise AssertionError("A model spread over two processes was accepted.")

# Statistics that were collected before are on the host, and can be used with any weight.
stats = mxq.collect_input_stats(spread, fn, batches, plan=plan)
quantized, _ = mxq.quantize_weights(spread, plan, stats=stats)
expected, _ = mxq.quantize_weights(local, plan, stats=stats)
adapted, _ = mxq.apply_cloq(spread, plan, lora, stats=stats, key=jax.random.key(1))
for new, old, wrapped in zip(quantized.layers, expected.layers, adapted.layers):
    np.testing.assert_array_equal(gather(new.weight.values), old.weight.values)
    np.testing.assert_array_equal(gather(wrapped.base.weight.values), old.weight.values)
scores, expected_scores = (
    mxq.score_sensitivity(model, {"w4": w4}, min_in_features=1, stats=stats)
    for model in (spread, local)
)
for score, expected_score in zip(scores.groups, expected_scores.groups):
    [new], [old] = score.candidates, expected_score.candidates
    np.testing.assert_allclose(new.damage, old.damage, rtol=1e-4)
"""


def test_weights_spread_over_two_processes_need_statistics_from_the_host():
    for process in start_hosts(_TWO_PROCESSES):
        assert_succeeds(process)
