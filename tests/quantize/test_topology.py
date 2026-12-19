"""Tests for the analysis of a model (meristax.quantize._topology and _dataflow)."""

from __future__ import annotations

import json
import operator
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
from meristax.core.layers import (
    ActQuantized,
    Attention,
    AttentionActQuant,
    CrossAttention,
    SwiGlu,
    SwiGluFused,
)
from meristax.core.layers.norm import LayerNorm2d
from meristax.core.paths import named_arrays
from meristax.multimodal.models.embeddinggemma2.audio import ClippableLinear
from meristax.multimodal.models.embeddinggemma2.text import TextMLP
from meristax.multimodal.models.embeddinggemma2.vision import VisionMLP
from meristax.quantize._dataflow import trace_marked
from meristax.quantize._paths import node_at
from meristax.quantize._topology import (
    ScaleBridge,
    TracedTopology,
    static_topology,
    trace_topology,
)
from meristax.serialization import _signature
from meristax.training.peft.lora import LoRALinear
from meristax.training.peft.prefix import PrefixAttention
from meristax.vision.layers.attention import MaskedKeyAttention
from meristax.vision.models.pmd import PMDAttention, ReferenceBatchNorm
from meristax.vision.models.sam3.detector import GeometryBlock
from support.random_models import normal, random_model_case, random_module

# --- Bridge and masked-bias declarations of individual layers ---

_DIM = 16


def _self_inputs() -> tuple[jax.Array, ...]:
    return (normal(5, _DIM, seed=1),)


def _cross_inputs() -> tuple[jax.Array, ...]:
    """Queries and contexts of different lengths."""
    return (normal(5, _DIM, seed=1), normal(7, _DIM, seed=2))


def _scale_upstream(
    linear: eqx.nn.Linear, rows: slice, scale: jax.Array
) -> eqx.nn.Linear:
    """Divide the output channels in *rows* by *scale*."""
    linear = eqx.tree_at(
        lambda m: m.weight, linear, linear.weight.at[rows].divide(scale[:, None])
    )
    if linear.bias is None:
        return linear
    return eqx.tree_at(lambda m: m.bias, linear, linear.bias.at[rows].divide(scale))


@pytest.mark.parametrize(
    ("build", "make_inputs"),
    [
        (partial(Attention, _DIM, 4, qk_norm=True), _self_inputs),
        (partial(MaskedKeyAttention, _DIM, 4), _self_inputs),
        (partial(CrossAttention, _DIM, 4, internal_dim=8), _cross_inputs),
        (partial(SwiGlu, _DIM, hidden_dim=40), _self_inputs),
        (partial(SwiGluFused, _DIM, hidden_dim=40), _self_inputs),
        (partial(TextMLP, _DIM, 24), _self_inputs),
        (partial(VisionMLP, _DIM, 24), _self_inputs),
    ],
    ids=lambda value: value.func.__name__ if isinstance(value, partial) else "",
)
def test_declared_bridges_trade_scale_without_changing_outputs(
    build: Callable[..., Any], make_inputs: Callable[[], tuple[jax.Array, ...]]
):
    module, inputs = random_module(build), make_inputs()
    [(upstream, downstreams, rows)] = module._quant_scale_bridges()

    up = operator.attrgetter(upstream)
    row_slice = slice(None) if rows is None else slice(*rows)
    width = up(module).weight[row_slice].shape[0]
    scale = jnp.exp(normal(width, seed=3))

    # This tests the channel declarations. Near cancellation, FP32 rounding
    # in the two contractions can dominate the difference between outputs.
    with jax.enable_x64():
        module, inputs, scale = jax.tree.map(
            lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x,
            (module, inputs, scale),
        )
        scaled = eqx.tree_at(up, module, _scale_upstream(up(module), row_slice, scale))
        for name in downstreams:
            down_weight = operator.attrgetter(f"{name}.weight")
            scaled = eqx.tree_at(down_weight, scaled, down_weight(scaled) * scale)

        np.testing.assert_allclose(
            scaled(*inputs, inference=True),
            module(*inputs, inference=True),
            rtol=1e-12,
            atol=1e-12,
        )
        assert _signature(named_arrays(scaled)) == _signature(named_arrays(module))


@pytest.mark.parametrize("attention", [Attention, CrossAttention])
@pytest.mark.parametrize(
    ("site", "has_bridge"), [("q", True), ("k", True), ("v", False), ("probs", False)]
)
def test_attention_bridge_requires_unquantized_attended_values(
    attention: type[eqx.Module], site: str, has_bridge: bool
):
    module = eqx.tree_at(
        lambda m: m.act_quant,
        random_module(partial(attention, _DIM, 4)),
        AttentionActQuant(**{site: eqx.nn.Identity()}),
        is_leaf=lambda node: node is None,
    )
    assert bool(module._quant_scale_bridges()) is has_bridge


def test_fused_swiglu_bridge_reads_width_through_projection_wrappers():
    module = random_module(partial(SwiGluFused, _DIM, hidden_dim=40))
    wrapped = eqx.tree_at(
        lambda m: m.w12, module, ActQuantized(module.w12, eqx.nn.Identity())
    )
    assert wrapped._quant_scale_bridges() == module._quant_scale_bridges()


def test_pmd_attention_declares_no_bridge_past_its_separate_value_bias():
    module = random_module(partial(PMDAttention, _DIM, 4))
    assert module._quant_scale_bridges() == ()


def test_masked_bias_slice_covers_exactly_the_ignored_bias_entries():
    module = random_module(partial(MaskedKeyAttention, _DIM, 4))
    [(name, start, stop)] = module._quant_masked_bias_slices()

    def output(qkv_bias: jax.Array) -> jax.Array:
        return eqx.tree_at(lambda m: getattr(m, name).bias, module, qkv_bias)(
            *_self_inputs(), inference=True
        )

    sensitivity = jax.jacfwd(output)(getattr(module, name).bias)
    ignored = np.all(np.asarray(sensitivity) == 0, axis=(0, 1))
    np.testing.assert_array_equal(np.flatnonzero(ignored), np.arange(start, stop))


# --- Analysis of a traced forward pass ---


def _linear_weights(model: eqx.Module) -> list[str]:
    """Names of the weights of every linear and convolution layer."""
    return [
        f"{path}.weight"
        for path in {name.rpartition(".")[0] for name in named_arrays(model)}
        if isinstance(node_at(model, path), (eqx.nn.Linear, eqx.nn.Conv))
    ]


def _by_upstream(topology: TracedTopology) -> dict[str, ScaleBridge]:
    return {bridge.upstream_path: bridge for bridge in topology.bridges}


class _Wired(eqx.Module):
    """A norm and two projections, connected by *wiring*."""

    norm: eqx.nn.LayerNorm
    first: eqx.nn.Linear
    second: eqx.nn.Linear
    wiring: Callable[..., Any] = eqx.field(static=True)

    def __call__(self, x: jax.Array) -> Any:
        return self.wiring(self, x)


_LINEAR = random_module(partial(eqx.nn.Linear, 8, 8))


def _wired(wiring: Callable[..., Any], *, elementwise: bool = True) -> _Wired:
    norm = eqx.nn.LayerNorm(8, use_weight=elementwise, use_bias=elementwise)
    return _Wired(norm, _LINEAR, _LINEAR, wiring)


def _vmapped(model: eqx.Module, *args: Any) -> Any:
    return jax.vmap(model)(*args)


def _trace_wired(wiring: Callable[..., Any], **kwargs: Any) -> TracedTopology:
    model = _wired(wiring, **kwargs)
    return trace_topology(
        model,
        _vmapped,
        jnp.ones((3, 8)),
        weight_paths=["first.weight", "second.weight"],
    )


@pytest.mark.parametrize(
    ("wiring", "downstream", "kind"),
    [
        (lambda m, x: m.first(m.norm(x)), ("first",), "affine"),
        (
            lambda m, x: m.first(m.norm(x)) * m.second(m.norm(x)),
            ("first", "second"),
            "affine",
        ),
        (
            lambda m, x: jax.vmap(m.first)(m.norm(x)[None].repeat(2, 0)),
            ("first",),
            "affine",
        ),
        (lambda m, x: m.first(m.norm(x) * x), ("first",), "multiplicative"),
        (lambda m, x: m.first(m.norm(x) / (1 + x**2)), ("first",), "multiplicative"),
        (lambda m, x: m.first(x=m.norm(x)), ("first",), "affine"),
    ],
    ids=[
        "direct",
        "two_projections",
        "broadcast_tokens",
        "gated",
        "divided",
        "keyword",
    ],
)
def test_norm_bridges_to_the_projections_that_consume_all_its_output(
    wiring: Callable[..., Any], downstream: tuple[str, ...], kind: str
):
    [bridge] = _trace_wired(wiring).bridges
    assert bridge.entry().status == "eligible"
    assert (bridge.upstream_path, bridge.downstream_paths) == ("norm", downstream)
    assert bridge.entry().kind == kind


@pytest.mark.parametrize(
    ("wiring", "reason"),
    [
        (lambda m, x: (n := m.norm(x)) + m.first(n), "open_consumer_fanout"),
        (lambda m, x: (n := m.norm(x), m.first(n)), "open_consumer_fanout"),
        (lambda m, x: m.first(n := m.norm(x)) * jnp.sum(n), "open_consumer_fanout"),
        (
            lambda m, x: (n := m.norm(x), m.first(n) + m.second(jax.nn.gelu(n)))[1],
            "open_consumer_fanout",
        ),
        (
            lambda m, x: (n := m.norm(x), m.first(n) + m.second(n[::-1]))[1],
            "open_consumer_fanout",
        ),
        (
            lambda m, x: (
                n := m.norm(x),
                m.first(n) + m.second(n.reshape(2, 4).T.reshape(8)),
            )[1],
            "open_consumer_fanout",
        ),
        (
            lambda m, x: (n := m.norm(x), m.first(n) + m.second(n * n))[1],
            "open_consumer_fanout",
        ),
        (lambda m, x: m.first(m.norm(x) * m.norm(x + 1)), "open_consumer_fanout"),
        (lambda m, x: m.first(m.norm(x)) + m.first(x), "other_downstream_input"),
        (
            lambda m, x: m.first(m.norm(x)) @ m.first.weight,
            "parameter_read_elsewhere",
        ),
        (lambda m, x: m.first(m.norm(x)) * m.norm.weight, "parameter_read_elsewhere"),
    ],
    ids=[
        "residual",
        "returned",
        "reduced",
        "activation",
        "reversed_channels",
        "mixed_channels",
        "squared",
        "product_of_two_calls",
        "second_input",
        "tied_weight",
        "tied_scale",
    ],
)
def test_norm_bridge_is_skipped_when_a_rescale_would_leak(
    wiring: Callable[..., Any], reason: str
):
    [bridge] = _trace_wired(wiring).bridges
    assert (bridge.entry().status, bridge.skip_reason) == ("skipped", reason)


class _ScaledNorm(eqx.nn.LayerNorm):
    def __call__(self, x: jax.Array, **kwargs: Any) -> jax.Array:
        return super().__call__(x, **kwargs) * self.weight


@pytest.mark.parametrize(
    "norm",
    [eqx.nn.GroupNorm(2, 8), _ScaledNorm(8)],
    ids=["group_norm", "overriding_subclass"],
)
def test_norms_that_do_more_than_scale_channels_have_no_bridge(norm: eqx.Module):
    model = _wired(lambda m, x: m.first(m.norm(x)))
    model = eqx.tree_at(lambda m: m.norm, model, norm)
    topology = trace_topology(
        model, _vmapped, jnp.ones((3, 8)), weight_paths=["first.weight"]
    )
    assert topology.bridges == ()


class _StandardizedLinear(eqx.nn.Linear):
    """Linear layer that normalizes its weight, so that rescaling it has no effect."""

    def __call__(self, x: jax.Array, *, key: Any = None) -> jax.Array:
        return self.weight @ x / jnp.linalg.norm(self.weight)


def test_projections_with_their_own_forward_pass_have_no_bridge():
    model = _wired(lambda m, x: m.first(m.norm(x)))
    linear = random_module(partial(_StandardizedLinear, 8, 8))
    model = eqx.tree_at(lambda m: m.first, model, linear)
    topology = trace_topology(
        model, _vmapped, jnp.ones((3, 8)), weight_paths=["first.weight"]
    )
    assert topology.bridges == ()


def test_norm_without_parameters_has_no_usable_bridge():
    [bridge] = _trace_wired(lambda m, x: m.first(m.norm(x)), elementwise=False).bridges
    assert bridge.skip_reason == "weightless_norm"


def test_bridge_is_skipped_unless_every_downstream_weight_is_targeted():
    model = _wired(lambda m, x: m.first(m.norm(x)) + m.second(m.norm(x)))
    topology = trace_topology(
        model, _vmapped, jnp.ones((3, 8)), weight_paths=["first.weight"]
    )
    assert topology.bridges[0].skip_reason == "untargeted_downstream"


class _PeftWrapped(eqx.Module):
    _is_peft_wrapper: ClassVar[bool] = True
    layer: eqx.nn.Linear

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.layer(x)


def _clipped(linear: eqx.nn.Linear, input_max: float = 1.0) -> ClippableLinear:
    layer = random_module(partial(ClippableLinear, 8, 8))
    return eqx.tree_at(
        lambda m: (m.linear.weight, m.input_max),
        layer,
        (linear.weight, jnp.asarray(input_max)),
    )


def _weight_quantized(linear: eqx.nn.Linear) -> eqx.nn.Linear:
    spec = lignax.presets.w8_per_channel
    plan = mxq.weight_plan(linear, spec, min_in_features=1)
    return lignax.convert(lignax.prepare(linear, plan))


@pytest.mark.parametrize(
    ("replace_layer", "reason"),
    [
        (lambda layer: ActQuantized(layer, eqx.nn.Identity()), "already_quantized"),
        (_weight_quantized, "already_quantized"),
        (_clipped, "finite_clippable_bounds"),
        (_PeftWrapped, "peft_wrapped"),
    ],
    ids=["activation", "weight", "clipped", "peft"],
)
def test_bridge_is_skipped_if_the_downstream_layer_cannot_be_rescaled(
    replace_layer: Callable[[eqx.nn.Linear], eqx.Module], reason: str
):
    model = _wired(lambda m, x: m.first(m.norm(x)))
    model = eqx.tree_at(lambda m: m.first, model, replace_layer(model.first))
    paths = ["first.weight", "first.linear.weight"]
    topology = trace_topology(model, _vmapped, jnp.ones((3, 8)), weight_paths=paths)
    assert topology.bridges[0].skip_reason == reason


def test_layers_inside_of_peft_wrappers_are_reported_as_such():
    model = _wired(lambda m, x: m.first(jax.vmap(m.norm)(x), inference=True))
    attention = random_module(partial(Attention, 8, 2))
    attention = PrefixAttention(attention, jnp.zeros((2, 2, 3, 4)))
    model = eqx.tree_at(lambda m: m.first, model, attention)
    topology = trace_topology(
        model,
        _vmapped,
        jnp.ones((2, 4, 8)),
        weight_paths=["first.base.qkv.weight", "first.base.proj.weight"],
    )
    assert {bridge.skip_reason for bridge in topology.bridges} == {"peft_wrapped"}


class _NormConv(eqx.Module):
    norm: LayerNorm2d
    conv: eqx.nn.Conv2d | eqx.nn.ConvTranspose2d

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.conv(self.norm(x))


@pytest.mark.parametrize("layer", [eqx.nn.Conv2d, eqx.nn.ConvTranspose2d])
def test_bridge_into_a_grouped_convolution_is_skipped(layer: type):
    conv = random_module(partial(layer, 4, 4, 1, groups=4))
    model = _NormConv(LayerNorm2d(4), conv)
    topology = trace_topology(
        model, _vmapped, jnp.ones((2, 4, 3, 3)), weight_paths=["conv.weight"]
    )
    assert topology.bridges[0].skip_reason == "grouped_conv"


@pytest.mark.parametrize(
    ("make_conv", "allow_shift"),
    [
        (partial(eqx.nn.Conv2d, 4, 4, 3), True),
        (partial(eqx.nn.Conv2d, 4, 4, 3, use_bias=False), False),
        (partial(eqx.nn.Conv2d, 4, 4, 3, padding=1), False),
        (
            partial(eqx.nn.Conv2d, 4, 4, 3, padding=1, padding_mode="REFLECT"),
            True,
        ),
        # Unlike that of a plain convolution, this padding removes zeros at the border.
        (partial(eqx.nn.ConvTranspose2d, 4, 4, 3, padding=2), True),
        (partial(eqx.nn.ConvTranspose2d, 4, 4, 3), False),
        (partial(eqx.nn.ConvTranspose2d, 4, 4, 2, stride=2, padding=1), False),
    ],
    ids=[
        "unpadded",
        "without_bias",
        "zero_padded",
        "reflected",
        "transposed_unpadded",
        "transposed_zero_padded",
        "transposed_with_inserted_zeros",
    ],
)
def test_shift_needs_a_bias_that_can_absorb_it_everywhere(
    make_conv: Callable[..., eqx.nn.Conv2d | eqx.nn.ConvTranspose2d], allow_shift: bool
):
    model = _NormConv(LayerNorm2d(4), random_module(make_conv))
    topology = trace_topology(
        model, _vmapped, jnp.ones((2, 4, 5, 5)), weight_paths=["conv.weight"]
    )
    [bridge] = topology.bridges
    assert (bridge.skip_reason, bridge.allow_shift) == (None, allow_shift)


def _stacked_linears(count: int) -> eqx.nn.Linear:
    """Return linear layers whose arrays are stacked along a new first axis."""
    return jax.tree.map(
        lambda leaf: jnp.stack([leaf] * count) if eqx.is_array(leaf) else leaf, _LINEAR
    )


def _stacked_heads(m: _Wired, x: jax.Array) -> jax.Array:
    """Run each of the linear layers stacked in ``m.first``."""
    h = m.norm(x)
    return eqx.filter_vmap(lambda head: head(h))(m.first)


def test_stacked_projections_are_not_rescaled_and_cost_one_call_each():
    model = _wired(_stacked_heads)
    model = eqx.tree_at(lambda m: m.first, model, _stacked_linears(4))
    topology = trace_topology(
        model, _vmapped, jnp.ones((3, 8)), weight_paths=["first.weight"]
    )
    assert topology.bridges[0].skip_reason == "stacked_weight"
    assert topology.macs_per_example == {"first.weight": 4 * 64.0}


# --- Declared bridges in a traced model ---


class _Parent(eqx.Module):
    """Model around a layer that declares a bridge between its projections."""

    layer: eqx.Module
    wiring: Callable[..., Any] = eqx.field(static=True)

    def __call__(self, x: jax.Array) -> Any:
        return self.wiring(self.layer, x)


class _NormalizedValues(Attention):
    """Attention whose projection of the values is not used linearly."""

    def __call__(self, x: jax.Array, **kwargs: Any) -> jax.Array:
        return super().__call__(x / jnp.linalg.norm(self.qkv.weight), **kwargs)


_SWIGLU = random_module(partial(SwiGlu, 8, hidden_dim=24))


@pytest.mark.parametrize(
    ("layer", "wiring", "reasons"),
    [
        (
            _SWIGLU,
            lambda m, x: m(x, inference=True),
            {"w2": None},
        ),
        (
            _SWIGLU,
            lambda m, x: (m(x, inference=True), m.w2(x[0])),
            {"w2": "parameter_read_elsewhere"},
        ),
        (
            random_module(partial(Attention, 8, 2)),
            lambda m, x: m(x, inference=True) @ m.proj.weight,
            {"qkv": "parameter_read_elsewhere"},
        ),
        (
            random_module(partial(MaskedKeyAttention, 8, 2)),
            lambda m, x: m(x, inference=True),
            {"qkv": None},
        ),
        (
            random_module(partial(_NormalizedValues, 8, 2)),
            lambda m, x: m(x, inference=True),
            {},
        ),
        (
            eqx.tree_at(
                lambda m: m.w3,
                _SWIGLU,
                replace_fn=lambda w3: eqx.nn.Sequential([w3, eqx.nn.Identity()]),
            ),
            lambda m, x: m(x, inference=True),
            {},
        ),
    ],
    ids=[
        "own_call",
        "upstream_called",
        "downstream_tied",
        "bias_masked_inside",
        "overriding_subclass",
        "replaced_projection",
    ],
)
def test_declared_bridges_hold_only_for_the_forward_pass_of_their_class(
    layer: eqx.Module, wiring: Callable[..., Any], reasons: dict[str, str | None]
):
    model = _Parent(layer, wiring)
    paths = _linear_weights(model)
    topology = trace_topology(model, _vmapped, jnp.ones((2, 5, 8)), weight_paths=paths)
    assert {b.upstream_path: b.skip_reason for b in topology.bridges} == {
        f"layer.{name}": reason for name, reason in reasons.items()
    }


# --- Shared inputs and costs ---


@pytest.mark.parametrize(
    ("wiring", "groups"),
    [
        (lambda m, x: m.first(x) + m.second(x), (("first.weight", "second.weight"),)),
        (
            lambda m, x: m.first(x) + m.second(x.reshape(1, 8)[0]),
            (("first.weight", "second.weight"),),
        ),
        (lambda m, x: m.first(x) + m.second(x + 1), ()),
        (lambda m, x: m.first(x) + m.second(x) + m.second(x + 1), ()),
        (lambda m, x: m.first(x) + m.second(x.astype(jnp.bfloat16)), ()),
        (
            lambda m, x: (
                m.first(x) + jax.vmap(m.second)(jnp.broadcast_to(x, (2, 8))).sum(0)
            ),
            (),
        ),
        (
            lambda m, x: (
                m.first(x)
                + jax.lax.scan(lambda c, _: (c, m.second(x)), None, None, length=2)[
                    1
                ].sum(0)
            ),
            (),
        ),
        (lambda m, x: m.second(m.first(x)), ()),
        (
            lambda m, x: jax.lax.cond(
                x.sum() > 0, lambda y: m.first(y), lambda y: m.second(y), x
            ),
            (),
        ),
    ],
    ids=[
        "same",
        "view",
        "shifted",
        "extra_call",
        "rounded",
        "broadcast",
        "scan",
        "chained",
        "exclusive_branches",
    ],
)
def test_weights_share_a_group_only_if_they_always_see_the_same_vectors(
    wiring: Callable[..., Any], groups: tuple[tuple[str, ...], ...]
):
    assert _trace_wired(wiring).shared_groups == groups


@pytest.mark.parametrize(("input_max", "is_shared"), [(1.0, True), (2.0, False)])
def test_clipped_layers_share_statistics_only_if_they_clip_alike(
    input_max: float, is_shared: bool
):
    model = _wired(lambda m, x: m.first(x) + m.second(x))
    model = eqx.tree_at(
        lambda m: (m.first, m.second),
        model,
        (_clipped(model.first), _clipped(model.second, input_max)),
    )
    paths = ("first.linear.weight", "second.linear.weight")
    topology = trace_topology(model, _vmapped, jnp.ones((3, 8)), weight_paths=paths)
    assert topology.shared_groups == ((paths,) if is_shared else ())


def test_convolutions_along_different_axes_do_not_share_statistics():
    class Planes(eqx.Module):
        first: eqx.nn.Conv1d
        second: eqx.nn.Conv1d

        def __call__(self, x: jax.Array) -> jax.Array:
            rows = jax.vmap(self.first, in_axes=1)(x)
            return rows + jax.vmap(self.second, in_axes=2)(x)

    conv = random_module(partial(eqx.nn.Conv1d, 2, 2, 1))
    model = Planes(conv, conv)
    topology = trace_topology(
        model,
        _vmapped,
        jnp.ones((3, 2, 6, 6)),
        weight_paths=["first.weight", "second.weight"],
    )
    assert topology.shared_groups == ()


def test_a_transposed_convolution_shares_no_statistics_with_a_plain_one():
    class Upsampled(eqx.Module):
        layers: tuple[eqx.nn.Conv1d, eqx.nn.ConvTranspose1d, eqx.nn.ConvTranspose1d]

        def __call__(self, x: jax.Array) -> list[jax.Array]:
            return [layer(x) for layer in self.layers]

    plain, transposed = (
        random_module(partial(layer, 2, 2, 2, stride=2))
        for layer in (eqx.nn.Conv1d, eqx.nn.ConvTranspose1d)
    )
    paths = [f"layers.{index}.weight" for index in range(3)]
    topology = trace_topology(
        Upsampled((plain, transposed, transposed)),
        _vmapped,
        jnp.ones((3, 2, 6)),
        weight_paths=paths,
    )
    assert topology.shared_groups == (tuple(paths[1:]),)


def test_convolutions_of_transposed_images_do_not_share_statistics():
    class TwoConvs(eqx.Module):
        first: eqx.nn.Conv2d
        second: eqx.nn.Conv2d
        transpose: bool = eqx.field(static=True)

        def __call__(self, x: jax.Array) -> jax.Array:
            other = x.transpose(0, 2, 1) if self.transpose else x
            return self.first(x) + self.second(other)

    conv = random_module(partial(eqx.nn.Conv2d, 2, 2, 3))
    paths = ["first.weight", "second.weight"]
    groups = [
        trace_topology(
            TwoConvs(conv, conv, transpose=transpose),
            _vmapped,
            jnp.ones((3, 2, 6, 6)),
            weight_paths=paths,
        ).shared_groups
        for transpose in (False, True)
    ]
    assert groups == [(tuple(paths),), ()]


def test_macs_count_each_example_once():
    topology = _trace_wired(lambda m, x: m.first(x) + jax.vmap(m.second)(x[None])[0])
    assert topology.macs_per_example == {"first.weight": 64.0, "second.weight": 64.0}


def test_macs_include_every_iteration_of_a_scan():
    def wiring(m: _Wired, x: jax.Array) -> jax.Array:
        return jax.lax.scan(lambda h, _: (m.first(h), None), x, length=5)[0]

    assert _trace_wired(wiring).macs_per_example == {"first.weight": 5 * 64.0}


def test_macs_of_layers_stacked_for_a_scan_count_each_layer_once():
    def wiring(m: _Wired, x: jax.Array) -> jax.Array:
        arrays, static = eqx.partition(m.first, eqx.is_array)

        def step(h: jax.Array, layer: Any) -> tuple[jax.Array, None]:
            return eqx.combine(layer, static)(h), None

        return jax.lax.scan(step, x, arrays)[0]

    model = eqx.tree_at(lambda m: m.first, _wired(wiring), _stacked_linears(5))
    topology = trace_topology(
        model, _vmapped, jnp.ones((3, 8)), weight_paths=["first.weight"]
    )
    assert topology.macs_per_example == {"first.weight": 5 * 64.0}


def test_analysis_explains_a_function_that_reads_concrete_values():
    model = _wired(lambda m, x: m.first(x) if x.sum() > 0 else x)
    with pytest.raises(jax.errors.ConcretizationTypeError) as info:
        trace_marked(model, lambda m, x: m(x), jnp.ones(8), paths=["first"])
    assert any("must not branch" in note for note in info.value.__notes__)


def test_static_analysis_finds_declared_bridges_only():
    attention = random_module(partial(Attention, _DIM, 4))
    topology = static_topology(attention, weight_paths=["qkv.weight", "proj.weight"])
    [bridge] = topology.bridges
    assert (bridge.upstream_path, bridge.downstream_paths) == ("qkv", ("proj",))
    assert bridge.rows == (2 * _DIM, 3 * _DIM)
    assert topology.trunks == () and topology.windowed_paths == ()


def test_static_report_lists_stacks_and_says_what_is_unknown():
    model = {
        "blocks": tuple(random_module(partial(Attention, _DIM, 4)) for _ in range(2))
    }
    topology = static_topology(model, weight_paths=_linear_weights(model))
    report = topology.report(
        weight_site_count=4, activation_site_count=0, unselected_weights={}
    )
    assert not report.traced
    assert report.sequential_trunks == (("blocks.0", "blocks.1"),)
    assert "needs a function and a sample batch" in report.summary()
    assert "shared-input groups" not in report.summary()


def test_lora_layers_are_planned_by_the_path_of_their_base_weight():
    def add_lora(linear: eqx.nn.Linear) -> LoRALinear:
        return LoRALinear(
            linear,
            rank=2,
            alpha=2.0,
            scaling="alpha_over_r",
            dropout=0.0,
            train_base=False,
            mergeable=True,
            key=jax.random.key(0),
        )

    def fn(model: dict[str, Any], x: jax.Array) -> jax.Array:
        first, second = model["blocks"]
        return jax.vmap(lambda x: second(first(x)))(x)

    blocks = tuple(_wired(lambda m, x: m.second(m.first(x))) for _ in range(2))
    model = eqx.tree_at(
        lambda m: [b.first for b in m["blocks"]],
        {"blocks": blocks},
        replace_fn=add_lora,
    )
    paths = [
        f"blocks.{i}.{name}.weight"
        for i in range(2)
        for name in ("first.base", "second")
    ]
    topology = trace_topology(model, fn, jnp.ones((3, 8)), weight_paths=paths)
    [trunk] = topology.trunks
    assert trunk.block_paths == ("blocks.0", "blocks.1")
    assert topology.windowed_paths == ()
    assert topology.macs_per_example == dict.fromkeys(paths, 64.0)


def test_self_attention_keys_with_positions_do_not_share_the_input_of_values():
    block = random_module(partial(GeometryBlock, 8, 2, 16))
    args = (jnp.ones((4, 8)), jnp.ones(4, bool), jnp.ones((9, 8)), jnp.ones((9, 8)))
    paths = _linear_weights(block)
    topology = trace_topology(block, lambda m, *a: m(*a), args, weight_paths=paths)
    assert [set(group) for group in topology.shared_groups] == [
        {"attn.q.weight", "attn.k.weight", "attn.v.weight"}
    ]
    assert set(_by_upstream(topology)["norm1"].downstream_paths) == {
        "attn.q",
        "attn.k",
        "attn.v",
    }


def test_stateful_layers_disable_block_by_block_execution():
    class Stateful(eqx.Module):
        blocks: tuple[_Wired, ...]
        norm: ReferenceBatchNorm

        def __call__(self, x: jax.Array) -> jax.Array:
            for block in self.blocks:
                x = block(x)
            return x

    blocks = tuple(_wired(lambda m, x: m.second(m.first(x))) for _ in range(2))
    norm, _ = eqx.nn.make_with_state(ReferenceBatchNorm)(8)
    model = Stateful(blocks, norm)
    paths = [
        f"blocks.{i}.{name}.weight" for i in range(2) for name in ("first", "second")
    ]
    topology = trace_topology(model, _vmapped, jnp.ones((3, 8)), weight_paths=paths)
    assert topology.trunks == ()
    assert topology.windowed_paths == tuple(paths)
    assert topology.state_index_paths == (
        "norm.mean_index",
        "norm.variance_index",
        "norm.count_index",
    )


# --- Analysis of real models ---


def _traced_case(name: str) -> tuple[eqx.Module, Callable[..., Any], Any, Any]:
    model, call, args = random_model_case(name)

    def fn(model: eqx.Module, *args: Any) -> Any:
        return jax.vmap(partial(call, model))(*args)

    batch = jax.tree.map(lambda x: jnp.stack([x, x]), args)
    topology = trace_topology(model, fn, batch, weight_paths=_linear_weights(model))
    return model, fn, batch, topology


def _rescaled(model: eqx.Module, bridge: ScaleBridge, seed: int) -> eqx.Module:
    """Move a random scale, and a shift if allowed, across *bridge*."""

    def parameter(path: str, name: str) -> Callable[[Any], Any]:
        return lambda m: getattr(node_at(m, path), name)

    def update(model: eqx.Module, where: Any, value: jax.Array) -> eqx.Module:
        return eqx.tree_at(where, model, value)

    upstream = parameter(bridge.upstream_path, bridge.scale_attr)
    rows = slice(None) if bridge.rows is None else slice(*bridge.rows)
    old_scale = upstream(model)
    num_channels = old_scale[rows].shape[0]
    scale = jnp.exp(0.5 * normal(num_channels, seed=seed))
    per_row = scale.reshape(-1, *(1,) * (old_scale.ndim - 1))
    model = update(model, upstream, old_scale.at[rows].divide(per_row))
    for path in bridge.downstream_paths:
        weight = parameter(path, "weight")
        columns = scale.reshape(1, -1, *(1,) * (weight(model).ndim - 2))
        model = update(model, weight, weight(model) * columns)

    if bridge.bias_attr is None:
        return model
    upstream_bias = parameter(bridge.upstream_path, bridge.bias_attr)
    if upstream_bias(model) is None:
        return model
    bias = upstream_bias(model)
    bias = bias.at[rows].divide(scale.reshape(bias[rows].shape))
    layers = [node_at(model, p) for p in bridge.downstream_paths]
    if bridge.allow_shift and all(
        isinstance(layer, eqx.nn.Linear) and layer.bias is not None for layer in layers
    ):
        shift = normal(*bias.shape, seed=seed + 100)
        bias = bias - shift
        for path, layer in zip(bridge.downstream_paths, layers, strict=True):
            model = update(
                model, parameter(path, "bias"), layer.bias + layer.weight @ shift
            )
    return update(model, upstream_bias, bias)


@pytest.mark.parametrize(
    ("name", "bridges"),
    [
        (
            "vit",
            {
                "blocks.0.blocks.0.prenorm": ("blocks.0.blocks.0.attn.qkv",),
                "blocks.0.blocks.0.norm": ("blocks.0.blocks.0.mlp.fc1",),
                "blocks.0.blocks.0.attn.qkv": ("blocks.0.blocks.0.attn.proj",),
            },
        ),
        (
            "convnext",
            {"blocks.0.blocks.0.norm": ("blocks.0.blocks.0.pwconv1",)},
        ),
        (
            "embeddinggemma2_vision_tower",
            {
                f"blocks.{i}.{upstream}": tuple(f"blocks.{i}.{d}" for d in downstream)
                for i in range(2)
                for upstream, downstream in {
                    "norm1": ("attn.q", "attn.k", "attn.v"),
                    "norm2": ("mlp.gate", "mlp.up"),
                    "mlp.up": ("mlp.down",),
                }.items()
            },
        ),
    ],
)
@jax.default_matmul_precision("highest")
def test_eligible_bridges_of_real_models_preserve_the_output(
    name: str, bridges: dict[str, tuple[str, ...]]
):
    model, fn, batch, topology = _traced_case(name)
    eligible = [b for b in topology.bridges if b.skip_reason is None]
    assert {b.upstream_path: b.downstream_paths for b in eligible} == bridges

    rescaled = model
    for seed, bridge in enumerate(eligible):
        rescaled = _rescaled(rescaled, bridge, seed)
    forward = eqx.filter_jit(fn)
    for actual, expected in zip(
        jax.tree.leaves(forward(rescaled, *batch)),
        jax.tree.leaves(forward(model, *batch)),
        strict=True,
    ):
        assert expected.size == 0 or jnp.max(jnp.abs(expected)) > 0.01
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=2e-5)


def test_every_targeted_weight_has_one_execution_route():
    model, _, _, topology = _traced_case("deq")
    streamed = [path for trunk in topology.trunks for path in trunk.block_paths]
    assert streamed == []
    assert sorted(topology.deq_paths + topology.windowed_paths) == sorted(
        _linear_weights(model)
    )
    assert all(".cell." in path for path in topology.deq_paths)


def test_topology_report_is_json_serializable():
    topology = _trace_wired(lambda m, x: (n := m.norm(x)) + m.first(n))
    report = topology.report(
        weight_site_count=2, activation_site_count=0, unselected_weights={}
    )
    decoded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert decoded["weight_site_count"] == 2
    assert decoded["windowed_paths"] == ["first.weight", "second.weight"]
    [bridge] = decoded["bridges"]
    assert (bridge["status"], bridge["skip_reason"]) == (
        "skipped",
        "open_consumer_fanout",
    )
    assert "norm -> first: open_consumer_fanout" in report.summary()
