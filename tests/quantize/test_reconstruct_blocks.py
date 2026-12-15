"""Tests for learned rounding, block by block (meristax.quantize._reconstruct)."""

from __future__ import annotations

import dataclasses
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

import meristax.quantize as mxq
from meristax.core._quantize import has_quantized_activations
from meristax.core.layers import ActQuantized, Attention
from meristax.quantize import _reconstruct
from meristax.quantize._adaround_math import FisherSketch, adam_init
from meristax.quantize._block_stream import BlockInputs
from meristax.quantize._configs import ReconstructionConfig
from meristax.quantize._paths import node_at
from meristax.quantize._plan import round_to_nearest
from meristax.quantize._reconstruct import (
    _batch_examples,
    _finish_rounding,
    _join,
    _output_fishers,
    _qdrop_quantizer,
    _run_steps,
    _start_rounding,
    _TrainingSettings,
    reconstruct_blocks,
)
from meristax.quantize._topology import trace_trunk
from support.quantized import AudioAttentions
from support.random_models import normal, random_module

_DIM = 8
_SPEC = lignax.presets.w4_per_channel


def _linear(in_features: int, out_features: int, seed: int) -> eqx.nn.Linear:
    build = partial(eqx.nn.Linear, in_features, out_features)
    return random_module(build, scale=in_features**-0.5, seed=seed)


class _Block(eqx.Module):
    up: eqx.nn.Linear
    down: eqx.nn.Linear
    activation: Callable = eqx.field(static=True, default=jnp.tanh)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + jax.vmap(lambda v: self.down(self.activation(self.up(v))))(x)


class _Model(eqx.Module):
    """Blocks on ``(tokens, _DIM)`` inputs, followed by a projection."""

    blocks: tuple[_Block, ...]
    head: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x)
        return jax.vmap(self.head)(x)


def _build(**kwargs: Any) -> _Model:
    blocks = tuple(
        _Block(_linear(_DIM, 16, 10 * k), _linear(16, _DIM, 10 * k + 5), **kwargs)
        for k in range(2)
    )
    return _Model(blocks, _linear(_DIM, 3, 100))


@eqx.filter_jit
def _forward(model: eqx.Module, *args: jax.Array) -> Any:
    return jax.vmap(model)(*args)


def _correlated(count: int, seed: int) -> jax.Array:
    """Draw tokens that vary along two directions, plus a little noise."""
    directions = normal(2, _DIM, seed=1000)
    tokens = normal(count, 5, 2, seed=seed) @ directions
    return tokens + 0.05 * normal(count, 5, _DIM, seed=seed + 1)


def _plan(model: eqx.Module, pattern: str | None = None) -> lignax.QuantPlan:
    if pattern is None:
        return mxq.weight_plan(model, _SPEC, min_in_features=1, include_head=True)
    return lignax.QuantPlan(rules=(lignax.Rule(pattern, spec=_SPEC),))


@jax.jit
def _nearest(weight: jax.Array) -> lignax.QArray:
    return lignax.calibrate.estimate_scales(weight, _SPEC).quantize(weight, _SPEC)


@jax.jit
def _nearest_8bit(weight: jax.Array) -> lignax.QArray:
    return lignax.quantize(weight, lignax.presets.w8_per_channel)


def _with_weights(model: _Model, quantize: Callable[[jax.Array], Any]) -> _Model:
    """Replace the weights of the blocks."""
    return eqx.tree_at(
        lambda m: [w for b in m.blocks for w in (b.up.weight, b.down.weight)],
        model,
        replace_fn=quantize,
    )


def _codes(model: _Model) -> list[np.ndarray]:
    return [
        np.asarray(layer.weight.values, np.int32)
        for block in model.blocks
        for layer in (block.up, block.down)
    ]


@pytest.fixture(scope="module")
def model() -> _Model:
    return _build()


@pytest.fixture(scope="module")
def batches() -> list[jax.Array]:
    # The last batch is smaller, as at the end of a dataset.
    return [_correlated(16, 0), _correlated(16, 2), _correlated(5, 4)]


# Chunks of one size, so that most tests share one compilation.
_CONFIG = ReconstructionConfig(num_steps=600, lr=2e-2, reg_weight=0.05, scan_chunk=20)
# Too short to change the side of any weight.
_SHORT = dataclasses.replace(_CONFIG, num_steps=20, lr=1e-4)


# --- Optimization -----------------------------------------------------------------------


def test_steps_follow_the_adaround_objective_and_adam():
    """Compare with the equations of Nagel et al. (2020) and Kingma and Ba (2015)."""
    layer = _linear(4, 3, 7)
    x, y = (np.asarray(normal(6, dim, seed=dim)) for dim in (4, 3))
    initial = _nearest(layer.weight)
    variable, brackets = _start_rounding(layer.weight, initial, layer.weight)
    inputs = BlockInputs((jnp.asarray(x),), {}, (0,), (0,), ())
    variables, _ = _run_steps(
        {"weight": variable},
        adam_init({"weight": variable}),
        layer,
        {"weight": brackets},
        _batch_examples(inputs, jnp.asarray(y)),
        None,
        (),
        _TrainingSettings(*map(jnp.asarray, (10.0, 0.1, 0.5))),
        first_step=jnp.asarray(0.0),
        chunk=10,
        size=6,
        key=jax.random.key(0),
    )

    w, bias = np.asarray(layer.weight, np.float64), np.asarray(layer.bias)
    scale = np.abs(w).max(1, keepdims=True) / 7
    low, high = scale * np.floor(w / scale), scale * np.floor(w / scale + 1)
    # The largest weight of each row is on the grid, up to rounding errors.
    extreme = np.abs(w) == np.abs(w).max(1, keepdims=True)
    low, high = np.where(extreme, w, low), np.where(extreme, w, high)
    fraction = np.where(extreme, 0.5, (w - low) / np.where(extreme, 1, high - low))
    v = np.log((fraction + 0.1) / (1.1 - fraction))
    np.testing.assert_allclose(
        np.where(extreme, 0, variable), np.where(extreme, 0, v), atol=1e-4
    )
    mean, square = np.zeros_like(v), np.zeros_like(v)
    for step in range(10):
        sigmoid = 1 / (1 + np.exp(-v))
        unclipped = 1.2 * sigmoid - 0.1
        h = np.clip(unclipped, 0, 1)
        slope = 1.2 * sigmoid * (1 - sigmoid) * (h == unclipped)
        error = x @ (low + h * (high - low)).T + bias - y
        gradient = 2 / error.size * error.T @ x * (high - low) * slope
        if step >= 2:
            beta = 20 - 18 * (step - 2) / 8
            side = 2 * h - 1
            gradient -= (
                0.5 / v.size * beta * np.abs(side) ** (beta - 1) * np.sign(side)
            ) * (2 * slope)
        mean = 0.9 * mean + 0.1 * gradient
        square = 0.999 * square + 0.001 * gradient**2
        v -= (
            0.1
            * (mean / (1 - 0.9 ** (step + 1)))
            / (np.sqrt(square / (1 - 0.999 ** (step + 1))) + 1e-8)
        )
    np.testing.assert_allclose(
        np.where(extreme, 0, variables["weight"]), np.where(extreme, 0, v), atol=2e-3
    )


@pytest.mark.parametrize("shape", [(12, 8), (16, 64)])
def test_the_sign_of_a_variable_decides_the_2_bit_code(shape: tuple[int, int]):
    """One program for rounding and counting gives wrong codes on CUDA."""
    encoding = dataclasses.replace(_SPEC.encoding, format=lignax.formats.get("int2"))
    weight = normal(*shape)
    initial = round_to_nearest(weight, dataclasses.replace(_SPEC, encoding=encoding))
    _, brackets = _start_rounding(weight, initial, weight)
    variable = normal(*shape, seed=1)
    rounded = _finish_rounding(
        {"weight": variable}, {"weight": brackets}, {"weight": initial}
    )
    np.testing.assert_array_equal(
        rounded["weight"].values.astype(jnp.int8),
        np.where(variable >= 0, brackets.q_hi, brackets.q_lo),
    )


def test_learned_rounding_beats_nearest_on_unseen_correlated_inputs(
    model: _Model, batches: list[jax.Array]
):
    plan = _plan(model, "blocks.*.*.weight")
    before = jax.tree.map(np.asarray, eqx.filter(model, eqx.is_array))
    quantized, report = reconstruct_blocks(model, plan, _forward, batches)

    assert [entry.block_path for entry in report.blocks] == ["blocks.0", "blocks.1"]
    for entry in report.blocks:
        assert entry.status == "reconstructed"
        assert entry.final_hard_loss < 0.5 * entry.initial_loss
        assert entry.fraction_near_binary > 0.8
        assert entry.hard_rounding_gap == entry.final_hard_loss - entry.final_soft_loss
    json.dumps(report.to_dict(), allow_nan=False)
    assert "2 blocks reconstructed, 0 rolled back" in report.summary()

    test_inputs = _correlated(64, 50)
    nearest = _with_weights(model, _nearest)
    learned_error, nearest_error = (
        jnp.mean(
            jnp.square(
                mxq.call_resolved(m, lambda m: _forward(m, test_inputs))
                - _forward(model, test_inputs)
            )
        )
        for m in (quantized, nearest)
    )
    assert learned_error < 0.7 * nearest_error

    # Only the choice between the two neighbors of each weight was learned.
    for block, original, reference in zip(
        quantized.blocks, model.blocks, nearest.blocks, strict=True
    ):
        for name in ("up", "down"):
            q, r = getattr(block, name).weight, getattr(reference, name).weight
            assert isinstance(q, lignax.QArray)
            assert not q.packed
            np.testing.assert_array_equal(q.scale, r.scale)
            distance = np.abs(q.dequantize() - getattr(original, name).weight)
            assert np.all(distance <= np.asarray(q.scale) * (1 + 1e-5))
    unchanged = _with_weights(quantized, lambda q: None)
    expected = _with_weights(model, lambda w: None)
    assert eqx.tree_equal(unchanged, expected)
    after = jax.tree.map(np.asarray, eqx.filter(model, eqx.is_array))
    assert eqx.tree_equal(before, after)


def test_blocks_of_the_same_structure_are_compiled_once(
    model: _Model, batches: list[jax.Array], monkeypatch: pytest.MonkeyPatch
):
    num_traces = 0
    schedule = _reconstruct.regularizer_schedule

    def _count(*args: Any) -> Any:
        nonlocal num_traces
        num_traces += 1
        return schedule(*args)

    monkeypatch.setattr(_reconstruct, "regularizer_schedule", _count)
    # A setting that no other test uses, so that nothing is compiled yet.
    config = ReconstructionConfig(num_steps=6, scan_chunk=3)
    reconstruct_blocks(
        model, _plan(model, "blocks.0.*.weight"), _forward, batches, config=config
    )
    traces_of_first_block = num_traces
    assert traces_of_first_block > 0
    reconstruct_blocks(
        model, _plan(model, "blocks.*.*.weight"), _forward, batches, config=config
    )
    assert num_traces == traces_of_first_block


def _nan_gradient(x: jax.Array) -> jax.Array:
    """Return ``sqrt(|x - x|)``, which is 0 but has no derivative."""
    return jnp.tanh(x) + jnp.sqrt(jnp.abs(x - jax.lax.stop_gradient(x)))


@pytest.mark.parametrize(
    ("activation", "lr"), [(jnp.tanh, 1e4), (_nan_gradient, 1e-3)], ids=["worse", "nan"]
)
def test_blocks_that_get_worse_keep_their_initial_rounding(
    activation: Callable, lr: float, batches: list[jax.Array]
):
    model = _build(activation=activation)
    config = dataclasses.replace(_SHORT, lr=lr)
    quantized, report = reconstruct_blocks(
        model, _plan(model, "blocks.*.*.weight"), _forward, batches, config=config
    )
    assert [entry.status for entry in report.blocks] == ["rolled_back"] * 2
    for codes, expected in zip(
        _codes(quantized), _codes(_with_weights(model, _nearest)), strict=True
    ):
        np.testing.assert_array_equal(codes, expected)
    json.dumps(report.to_dict(), allow_nan=False)
    assert "0 blocks reconstructed, 2 rolled back" in report.summary()


# --- Warm start --------------------------------------------------------------------------


@jax.jit
def _round_down(weight: jax.Array) -> lignax.QArray:
    """Quantize with a smaller range than usual, and round toward minus infinity."""
    scale = 0.8 * jnp.max(jnp.abs(weight), axis=1, keepdims=True) / 7
    codes = jnp.clip(jnp.floor(weight / scale), -7, 7).astype(jnp.int4)
    return lignax.QArray.from_parts(codes, scale, _SPEC.encoding)


def test_warm_start_gives_the_grid_and_the_initial_rounding(
    model: _Model, batches: list[jax.Array]
):
    warm_start = _with_weights(model, lambda w: _round_down(w).pack())
    quantized, report = reconstruct_blocks(
        model,
        _plan(model, "blocks.*.*.weight"),
        _forward,
        batches,
        config=_SHORT,
        warm_start=warm_start,
    )
    for codes, expected in zip(
        _codes(quantized), _codes(_with_weights(model, _round_down)), strict=True
    ):
        np.testing.assert_array_equal(codes, expected)
    for block, warm_block in zip(quantized.blocks, warm_start.blocks, strict=True):
        scale, given = block.up.weight.scale, warm_block.up.weight.scale
        np.testing.assert_array_equal(scale, given)
        assert scale.unsafe_buffer_pointer() != given.unsafe_buffer_pointer()

    first = model.blocks[0]
    rounded = _with_weights(model, _round_down).blocks[0]
    errors = [
        np.square(
            _forward(first, x)
            - mxq.call_resolved(rounded, lambda block, x=x: _forward(block, x))
        )
        for x in batches
    ]
    # The targets are those of the float model, not of the warm start.
    np.testing.assert_allclose(
        report.blocks[0].initial_loss, np.concatenate(errors).mean(), rtol=1e-4
    )


def test_warm_start_must_fit_the_plan(model: _Model, batches: list[jax.Array]):
    plan = _plan(model, "blocks.*.*.weight")
    other = _with_weights(model, _nearest_8bit)
    for warm_start, message in ((other, "does not fit"), (model, "no quantized value")):
        with pytest.raises(ValueError, match=message):
            reconstruct_blocks(
                model, plan, _forward, batches, config=_SHORT, warm_start=warm_start
            )


# --- Activation quantization ----------------------------------------------------------------


class _Attentions(eqx.Module):
    blocks: tuple[Attention, ...]
    mask: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        for block in self.blocks:
            x = block(x, mask=self.mask, inference=True)
        return x


@pytest.mark.parametrize("has_product_operands", [False, True])
def test_activation_aware_loss_includes_every_activation_quantizer(
    has_product_operands: bool, batches: list[jax.Array]
):
    if has_product_operands:
        model = random_module(AudioAttentions, scale=0.3)
        model = eqx.tree_at(lambda m: m.blocks, model, model.blocks[:1])
        layers = ("q.linear", "k.linear", "v.linear", "proj.linear", "relative_k_proj")
        kinds = {"input", "output", "q", "k", "v", "probs"}
    else:
        block = random_module(partial(Attention, _DIM, 2), scale=0.3)
        model = _Attentions((block,), jnp.tril(jnp.ones((5, 5), dtype=bool)))
        layers, kinds = ("qkv", "proj"), {"input", "probs"}
    plan = _plan(model, "blocks.0.**.weight")
    _sites = partial(
        mxq.activation_plan, model, include_qkv_inputs=has_product_operands
    )
    quantized, report = reconstruct_blocks(
        model,
        plan,
        _forward,
        batches,
        config=dataclasses.replace(_SHORT, activation_aware=True),
        # Static ranges are unknown here, so each input gives its own.
        activation_plan=_sites(lignax.presets.a8_static_per_tensor),
        key=jax.random.key(1),
    )
    assert not has_quantized_activations(quantized)

    nearest = eqx.tree_at(
        lambda m: [node_at(m, f"blocks.0.{name}.weight") for name in layers],
        model,
        replace_fn=_nearest,
    )
    sites = _sites(lignax.presets.a8_per_tensor)
    assert {site.kind for site in sites.sites} == kinds
    deployed = mxq.prepare_activations(nearest, sites)
    errors = [
        np.square(
            mxq.call_resolved(deployed, lambda m, x=x: _forward(m, x))
            - _forward(model, x)
        )
        for x in batches
    ]
    np.testing.assert_allclose(
        report.blocks[0].initial_loss, np.concatenate(errors).mean(), rtol=1e-4
    )


@pytest.mark.parametrize(
    ("symmetric", "expected"), [(True, lignax.AbsMax()), (False, lignax.MinMax())]
)
@pytest.mark.parametrize("activation_range", [lignax.fixed, lignax.learned()])
def test_dropped_quantizers_compute_static_ranges_from_each_input(
    symmetric: bool, expected: Any, activation_range: Any
):
    level = lignax.ScaleLevel(lignax.Tensor(), "float32", symmetric)
    encoding = lignax.Encoding(lignax.formats.get("int4"), (level,))
    spec = lignax.QSpec(encoding, range=activation_range)
    site = mxq.ActivationSite("fc.quantizer", "input", spec, "two_sided")
    x = jnp.asarray([0.2, 1.0, 7.0])
    quantizer = _qdrop_quantizer(site, jnp.asarray(True))
    assert quantizer.quantizer.spec.range == expected
    assert quantizer(x)[0] != x[0]
    np.testing.assert_array_equal(_qdrop_quantizer(site, jnp.asarray(False))(x), x)


def test_activation_wrappers_of_the_model_are_ignored_but_kept(
    model: _Model, batches: list[jax.Array]
):
    wrapped = eqx.tree_at(
        lambda m: m.blocks[0].up,
        model,
        ActQuantized(model.blocks[0].up, eqx.nn.Lambda(jnp.zeros_like)),
    )
    plan = _plan(model, "blocks.*.*.weight")
    quantized, report = reconstruct_blocks(
        wrapped, plan, _forward, batches, config=_SHORT
    )
    expected, expected_report = reconstruct_blocks(
        model, plan, _forward, batches, config=_SHORT
    )
    assert isinstance(quantized.blocks[0].up, ActQuantized)
    np.testing.assert_array_equal(
        quantized.blocks[0].up.layer.weight.values, expected.blocks[0].up.weight.values
    )
    assert report.blocks[0].initial_loss == expected_report.blocks[0].initial_loss


# --- Fisher information -------------------------------------------------------------------------


def _dense(sketch: FisherSketch) -> np.ndarray:
    fisher = sketch.fisher(channels_first=False)
    factor = np.asarray(fisher.factor)
    return np.diag(fisher.diagonal) + factor @ factor.T


def test_fisher_sketch_approximates_the_dense_matrix():
    gradients = normal(40, 3, seed=0) @ normal(3, 6, seed=1) + 0.1 * normal(40, 6)
    gradients = np.asarray(gradients)
    dense = gradients.T @ gradients
    dense /= np.trace(dense) / 6

    exact = FisherSketch(6, rank=8)
    exact.update(gradients.reshape(4, 10, 6))
    np.testing.assert_allclose(_dense(exact), dense, atol=1e-5)

    sketch = FisherSketch(6, rank=3)
    for start in (30, 0, 20, 10):
        sketch.update(1e3 * gradients[start : start + 10])
    fisher = sketch.fisher(channels_first=False)
    assert fisher.factor.shape == (6, 3)
    np.testing.assert_allclose(np.diag(_dense(sketch)), np.diag(dense), rtol=1e-4)
    low_rank = np.asarray(fisher.factor) @ np.asarray(fisher.factor).T
    assert np.linalg.eigvalsh(dense - low_rank).min() > -1e-4
    diagonal_only = np.linalg.norm(dense - np.diag(np.diag(dense)))
    assert np.linalg.norm(dense - _dense(sketch)) < 0.2 * diagonal_only


class _Image(eqx.Module):
    first: eqx.nn.Conv2d
    second: eqx.nn.Conv2d

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.tanh(self.second(jnp.tanh(self.first(x))))


class _FlattenedImage(eqx.Module):
    """Takes an image, but applies linear layers to its pixels."""

    first: eqx.nn.Linear
    second: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        pixels = jax.vmap(self.first)(x.reshape(x.shape[0], -1).T)
        return jnp.tanh(jax.vmap(self.second)(jnp.tanh(pixels)).T.reshape(x.shape))


class _Pair(eqx.Module):
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    def __call__(self, x: jax.Array, total: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _apply(layer: eqx.nn.Linear, x: jax.Array) -> jax.Array:
            return jnp.vectorize(layer, signature="(n)->(m)")(x)

        x = jnp.tanh(_apply(self.first, x))
        return x, total + _apply(self.second, x)


class _Stack(eqx.Module):
    blocks: tuple[Any, ...]

    def __call__(self, x: jax.Array) -> jax.Array:
        state = (x, x) if isinstance(self.blocks[0], _Pair) else (x,)
        for block in self.blocks:
            output = block(*state)
            state = output if isinstance(output, tuple) else (output,)
        return sum(state)


@pytest.mark.parametrize("kind", ["tokens", "windows", "image", "flattened"])
def test_gradients_at_block_outputs_give_their_fisher_information(kind: str):
    shape, block_type = {
        "tokens": ((3, 4, 3), _Pair),
        "windows": ((3, 2, 4, 3), _Pair),
        "image": ((3, 3, 4, 5), _Image),
        "flattened": ((3, 3, 4, 5), _FlattenedImage),
    }[kind]
    is_image = block_type is not _Pair
    x = normal(*shape)
    build = partial(eqx.nn.Linear, 3, 3)
    if kind == "image":
        build = partial(eqx.nn.Conv2d, 3, 3, 3, padding=1, use_bias=False)
    layers = [random_module(build, seed=seed) for seed in range(4)]
    model = _Stack((block_type(*layers[:2]), block_type(*layers[2:])))

    def loss_fn(model: eqx.Module, x: jax.Array) -> jax.Array:
        return jnp.mean(jnp.sin(jax.vmap(model)(x)))

    trunk = trace_trunk(model, _forward, x, "blocks")
    # Examples count the same in batches of any size, although this is a mean over them.
    batches = [x[:2], x[2:]]
    fishers = _output_fishers(model, loss_fn, batches, trunk.calls, rank=4)

    # The gradient at the output of the first block, from the rest of the model.
    def _rest(y: jax.Array, state: Any) -> jax.Array:
        output = jax.vmap(model.blocks[1])(y, *state)
        output = sum(output) if isinstance(output, tuple) else output
        return jnp.sum(jnp.sin(output))

    arguments = (x,) if is_image else (x, x)
    output = _forward(model.blocks[0], *arguments)
    y, *state = output if isinstance(output, tuple) else (output,)
    gradients = jax.jit(jax.grad(_rest))(y, state)
    if is_image:
        gradients = jnp.moveaxis(gradients, 1, -1)
    gradients = np.asarray(gradients).reshape(-1, 3)
    dense = gradients.T @ gradients
    fisher = fishers["blocks.0"]
    actual = np.diag(fisher.diagonal) + fisher.factor @ fisher.factor.T
    np.testing.assert_allclose(actual, dense / (np.trace(dense) / 3), atol=1e-4)
    assert fisher.channels_first is is_image

    with pytest.raises(ValueError, match=r"all zero at the output of 'blocks\.0'"):
        _output_fishers(
            model, lambda m, x: 0 * loss_fn(m, x), batches, trunk.calls, rank=4
        )


def test_fisher_loss_measures_errors_along_the_direction_that_the_task_reads(
    model: _Model, batches: list[jax.Array]
):
    def loss_fn(model: _Model, x: jax.Array) -> jax.Array:
        return jnp.sum(jnp.square(_forward(model, x)[..., 0]))

    quantized, report = reconstruct_blocks(
        model,
        _plan(model, "blocks.1.*.weight"),
        _forward,
        batches,
        config=dataclasses.replace(_CONFIG, loss="fim", reg_weight=0.1, fim_rank=2),
        loss_fn=loss_fn,
    )
    [entry] = report.blocks
    assert (entry.loss_kind, entry.status) == ("fim", "reconstructed")

    nearest = eqx.tree_at(
        lambda m: m.blocks[1], model, _with_weights(model, _nearest).blocks[1]
    )
    direction = model.head.weight[0] / jnp.linalg.norm(model.head.weight[0])

    def _errors(candidate: _Model, x: jax.Array) -> np.ndarray:
        without_head = eqx.tree_at(lambda m: m.head, candidate, eqx.nn.Identity())
        reference = eqx.tree_at(lambda m: m.head, model, eqx.nn.Identity())
        outputs = mxq.call_resolved(without_head, lambda m: _forward(m, x))
        return np.square((outputs - _forward(reference, x)) @ direction)

    initial = np.concatenate([_errors(nearest, x) for x in batches]).mean()
    np.testing.assert_allclose(entry.initial_loss, initial, rtol=1e-3)
    unseen = _correlated(64, 60)
    assert _errors(quantized, unseen).mean() < 0.5 * _errors(nearest, unseen).mean()


# --- Examples ------------------------------------------------------------------------------------


def _inputs(x: jax.Array, shared: float, *, mapped: bool = True) -> BlockInputs:
    axes = (0, None) if mapped else (None, None)
    return BlockInputs((x, jnp.asarray(shared)), {}, axes, axes[:1], ())


def test_batches_are_joined_only_if_their_examples_are_interchangeable():
    calls = [
        (normal(3, 5, 2), 1.0),
        (normal(2, 5, 2), 1.0),
        (normal(2, 4, 2), 1.0),
        (normal(2, 5, 2), 2.0),
    ]
    examples = [_batch_examples(_inputs(x, s), x) for x, s in calls]
    assert [group.count for group in _join(examples)] == [5, 2, 2]

    whole = [_batch_examples(_inputs(x, s, mapped=False), x) for x, s in calls]
    groups = _join(whole)
    # Without jax.vmap, a batch is one example, with all of its inputs.
    assert [group.count for group in groups] == [1, 2, 1]
    np.testing.assert_array_equal(groups[1].inputs.args[1], [1.0, 2.0])
    assert groups[1].micro_batch_size(_SHORT) == 1


def test_models_that_take_whole_batches_are_reconstructed(
    model: _Model, batches: list[jax.Array]
):
    def fn(model: _Model, x: jax.Array) -> jax.Array:
        return model(x)

    # Examples count the same in the reported losses, also in a short batch.
    inputs = [batches[0][0], batches[1][0], 5 * batches[2][0, :2]]
    _, report = reconstruct_blocks(
        model, _plan(model, "blocks.0.*.weight"), fn, inputs, config=_SHORT
    )
    nearest = _with_weights(model, _nearest).blocks[0]
    errors = [
        np.square(
            mxq.call_resolved(nearest, lambda block, x=x: _forward(block, x[None])[0])
            - _forward(model.blocks[0], x[None])[0]
        )
        for x in inputs
    ]
    np.testing.assert_allclose(
        report.blocks[0].initial_loss, np.concatenate(errors).mean(), rtol=1e-4
    )


# --- What is reconstructed ---------------------------------------------------------------------------


def test_weights_outside_of_blocks_follow_the_configured_policy(
    model: _Model, batches: list[jax.Array]
):
    plan = _plan(model)

    def _run(config: ReconstructionConfig, **kwargs: Any) -> Any:
        return reconstruct_blocks(
            model, plan, _forward, batches, config=config, **kwargs
        )

    skipped, report = _run(_SHORT)
    assert skipped.head.weight is model.head.weight
    assert skipped.blocks[0].up.weight.compute_dtype == "float32"
    assert report.non_sequential_paths == ("head.weight",)
    quantized, _ = _run(
        dataclasses.replace(_SHORT, non_sequential="rtn"), compute_dtype="bfloat16"
    )
    np.testing.assert_array_equal(
        quantized.head.weight.values, _nearest(model.head.weight).values
    )
    for layer in (quantized.head, quantized.blocks[0].up):
        assert layer.weight.compute_dtype == "bfloat16"
    with pytest.raises(ValueError, match=r"outside of the blocks .* head\.weight"):
        _run(dataclasses.replace(_SHORT, non_sequential="error"))


def test_weights_that_are_not_finite_are_rejected_outside_of_blocks_too(
    model: _Model, batches: list[jax.Array]
):
    broken = eqx.tree_at(
        lambda m: m.head.weight, model, model.head.weight.at[0, 0].set(jnp.nan)
    )
    config = dataclasses.replace(_SHORT, non_sequential="rtn")
    with pytest.raises(ValueError, match=r"scales of head\.weight are not finite"):
        reconstruct_blocks(broken, _plan(broken), _forward, batches, config=config)


def test_plans_without_blocks_are_an_error_unless_allowed(
    model: _Model, batches: list[jax.Array]
):
    plan = _plan(model, "head.weight")
    with pytest.raises(ValueError, match="allow_empty=True"):
        reconstruct_blocks(model, plan, _forward, batches)
    config = ReconstructionConfig(allow_empty=True)
    unchanged, report = reconstruct_blocks(
        model, plan, _forward, batches, config=config
    )
    assert report.blocks == ()
    assert eqx.tree_equal(unchanged, model)


def test_stateful_models_are_rejected_before_running(model: _Model):
    def fn(*_: Any) -> None:
        raise AssertionError("the model ran")

    norm = eqx.nn.BatchNorm(_DIM, "batch", mode="ema")
    stateful = eqx.tree_at(
        lambda m: m.blocks, model, (*model.blocks, eqx.nn.Sequential([norm]))
    )
    with pytest.raises(ValueError, match=r"stateful layers: blocks\.2\.layers\.0"):
        reconstruct_blocks(
            stateful, _plan(model, "blocks.*.up.weight"), fn, [jnp.ones(3)]
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"config": ReconstructionConfig(loss="fim")}, "needs loss_fn"),
        ({"loss_fn": lambda *_: 0.0}, "loss_fn would be ignored"),
        (
            {"config": ReconstructionConfig(activation_aware=True)},
            "needs activation_plan",
        ),
        (
            {"activation_plan": lignax.presets.a8_per_tensor},
            "activation_plan would be ignored",
        ),
        (
            {
                "config": ReconstructionConfig(activation_aware=True),
                "activation_plan": lignax.presets.a8_per_tensor,
            },
            "needs key",
        ),
        ({"batches": iter([])}, "single-use iterator"),
    ],
)
def test_contradictory_arguments_are_rejected(
    kwargs: dict[str, Any], message: str, model: _Model
):
    arguments = {"batches": []} | kwargs
    with pytest.raises(ValueError, match=message):
        reconstruct_blocks(model, _plan(model), _forward, **arguments)


def test_the_model_must_be_float(model: _Model, batches: list[jax.Array]):
    with pytest.raises(ValueError, match="needs the float model"):
        reconstruct_blocks(
            _with_weights(model, _nearest), _plan(model), _forward, batches
        )
