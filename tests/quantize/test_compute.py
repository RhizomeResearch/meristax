"""Tests for low-precision hardware compute layers, key binding, planning, and PEFT."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.compute as lc
import ml_dtypes
import numpy as np
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core._prng import site_key
from meristax.core._quantize import (
    bind_compute_keys,
    canonical_compute_descriptor,
    clear_compute_keys,
    extract_quantization_fingerprint,
    has_compute_layers,
    has_quantized_nodes,
    has_unwrapped_quantized_weights,
    is_compute_layer,
    is_compute_linear,
    is_linear_module,
    logical_param_count,
    require_no_compute_layers,
    resolve_unwrapped,
)
from meristax.core.implicit import (
    DEQBlock,
    get_injector,
    get_stabilizer,
    get_strategy,
)
from meristax.core.layers import ActQuantized, ComputeLinear
from meristax.core.layers._apply import (
    _apply_linear,
    _apply_module_last_dim,
    wants_batched_dispatch,
)
from meristax.core.parameters import buffer_mask, trainable_mask, weight_decay_mask
from meristax.quantize import prepare_fixed_codes
from meristax.utils import cost_analysis, count_params
from meristax.vision._encoder_identity import encoder_array_digest
from meristax.vision.layers.attention import MaskedKeyAttention


class _TwoLayerBlock(eqx.Module):
    fc1: eqx.nn.Linear | ComputeLinear
    fc2: eqx.nn.Linear | ComputeLinear

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        h = _apply_linear(self.fc1, x, key=key, inference=inference, site=0)
        h = jax.nn.gelu(h)
        return _apply_linear(self.fc2, h, key=key, inference=inference, site=1)


class _DualEncoder(eqx.Module):
    enc_a: _TwoLayerBlock
    enc_b: _TwoLayerBlock

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.enc_a(x, inference=True), self.enc_b(x, inference=True)


def _rand(
    seed: int,
    shape: tuple[int, ...],
    *,
    dtype: jnp.dtype = jnp.bfloat16,
    scale: float = 1.0,
) -> jax.Array:
    arr = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32) * scale
    return jnp.asarray(arr, dtype=dtype)


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    use_bias: bool = True,
    dtype: jnp.dtype = jnp.bfloat16,
    seed: int = 0,
) -> eqx.nn.Linear:
    template = eqx.filter_eval_shape(
        eqx.nn.Linear, in_features, out_features, use_bias=use_bias, key=jr.PRNGKey(0)
    )
    rng = np.random.default_rng(seed)
    scale = float(1.0 / np.sqrt(in_features))
    weight = jnp.asarray(
        rng.uniform(-scale, scale, size=(out_features, in_features)).astype(np.float32),
        dtype=dtype,
    )
    bias = (
        jnp.asarray(
            rng.uniform(-scale, scale, size=(out_features,)).astype(np.float32),
            dtype=dtype,
        )
        if use_bias
        else None
    )
    return eqx.tree_at(
        lambda m: (m.weight, m.bias),
        template,
        (weight, bias),
        is_leaf=lambda x: x is None,
    )


@jax.jit
def _quantize_nvfp4_2d(w: jax.Array) -> lignax.QArray:
    return lignax.quantize(w, lignax.presets.nvfp4_2d, compute_dtype=jnp.bfloat16)


def _make_nvfp4_qweight(
    out_features: int, in_features: int, *, seed: int = 0
) -> lignax.QArray:
    return _quantize_nvfp4_2d(_rand(seed, (out_features, in_features)))


def _make_dora(
    base: eqx.nn.Linear | ComputeLinear,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    norm_impl: str = "dense",
    seed: int = 72,
    lora_b_scale: float | None = None,
    merged: bool = False,
    **extra: object,
) -> mxft.DoRALinear:
    cls = mxft.DoRAMergedLinear if merged else mxft.DoRALinear
    layer = cls(
        base,
        rank=rank,
        alpha=alpha,
        scaling="alpha_over_r",
        dropout=0.0,
        eps=1e-6,
        norm_impl=norm_impl,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(seed),
        **extra,
    )
    if lora_b_scale is not None:
        layer = eqx.tree_at(
            lambda m: m.lora_B,
            layer,
            _rand(
                seed + 1000,
                layer.lora_B.shape,
                dtype=layer.lora_B.dtype,
                scale=lora_b_scale,
            ),
        )
    return layer


# ---------------------------------------------------------------------------
# ComputeLinear core layer, validation, predicates, and key binding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("use_bias", [True, False])
def test_compute_linear_1d_2d_3d_parity(ndim: int, use_bias: bool) -> None:
    in_f, out_f = 32, 48
    lin = _make_linear(in_f, out_f, use_bias=use_bias, dtype=jnp.float32, seed=1)
    hp_policy = lc.Policy(
        fprop=lc.HIGH_PRECISION, grad_lhs=lc.HIGH_PRECISION, grad_rhs=lc.HIGH_PRECISION
    )
    comp_hp = ComputeLinear.from_linear(lin, hp_policy, backend="native")
    comp_fp8 = ComputeLinear.from_linear(
        lin, lc.presets.fp8_rowwise, backend="emulated"
    )

    shape = {1: (in_f,), 2: (6, in_f), 3: (2, 5, in_f)}[ndim]
    x = _rand(2, shape, dtype=jnp.float32)

    expected_hp = x @ lin.weight.T + (lin.bias if lin.bias is not None else 0.0)
    y_hp_call, y_hp_apply, y_hp_last, y_fp8, expected_fp8 = eqx.filter_jit(
        lambda ch, cf, li, inp: (
            ch(inp),
            _apply_linear(ch, inp),
            _apply_module_last_dim(ch, inp),
            cf(inp),
            lc.linear(
                inp,
                li.weight,
                li.bias,
                policy=lc.presets.fp8_rowwise,
                backend="emulated",
            ),
        )
    )(comp_hp, comp_fp8, lin, x)

    assert y_hp_call.shape == (*shape[:-1], out_f)
    assert y_hp_apply.shape == y_hp_call.shape
    assert y_hp_last.shape == y_hp_call.shape
    np.testing.assert_allclose(y_hp_call, expected_hp, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_hp_apply, y_hp_call, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(y_hp_last, y_hp_call, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(y_fp8, expected_fp8, rtol=0.0, atol=0.0)


def test_compute_linear_abstract_construction_and_qarray_sds() -> None:
    w_sds = jax.ShapeDtypeStruct((32, 64), jnp.bfloat16)
    b_sds = jax.ShapeDtypeStruct((32,), jnp.bfloat16)
    layer = ComputeLinear(w_sds, b_sds, policy=lc.presets.mxfp8)
    assert layer.in_features == 64
    assert layer.out_features == 32
    assert layer.use_bias is True
    assert layer.quant_key is None
    assert is_compute_layer(layer)
    assert is_compute_linear(layer)
    assert is_linear_module(layer)
    assert wants_batched_dispatch(layer)
    assert layer._auxinax_layer_kind == "linear"
    assert layer._needs_key is False

    # QArray with ShapeDtypeStruct leaves
    layout = lignax.presets.nvfp4_2d.encoding.layout((32, 64), "bfloat16", packed=False)
    q_sds = lignax.QArray(
        values=layout.values,
        scale=layout.scale,
        zero_point=layout.zero_point,
        global_scale=layout.global_scale,
        encoding=lignax.presets.nvfp4_2d.encoding,
        compute_dtype="bfloat16",
        packed=False,
        pad_last=0,
    )
    q_layer = ComputeLinear(q_sds, None, policy=lc.presets.nvfp4)
    assert q_layer.in_features == 64
    assert q_layer.out_features == 32
    assert q_layer.use_bias is False

    # Also via eqx.filter_eval_shape
    traced = eqx.filter_eval_shape(
        ComputeLinear, w_sds, b_sds, policy=lc.presets.fp8_rowwise
    )
    assert isinstance(traced, ComputeLinear)
    assert traced.weight.shape == (32, 64)


def test_compute_linear_validation_allowlist_and_errors() -> None:
    w = jnp.ones((32, 32), dtype=jnp.bfloat16)
    b = jnp.zeros((32,), dtype=jnp.bfloat16)

    # Disallowed dtypes: float64, int32, bool, complex64, raw float8, raw float4
    for bad_dtype in (
        np.float64,
        jnp.int32,
        jnp.bool_,
        jnp.complex64,
        ml_dtypes.float8_e4m3fn,
        ml_dtypes.float4_e2m1fn,
    ):
        with pytest.raises(ValueError, match="dtype"):
            ComputeLinear(
                jax.ShapeDtypeStruct((32, 32), bad_dtype),
                policy=lc.presets.fp8_rowwise,
            )

    with pytest.raises(ValueError, match="bias dtype"):
        ComputeLinear(
            w,
            jax.ShapeDtypeStruct((32,), np.float64),
            policy=lc.presets.fp8_rowwise,
        )

    # Disallowed weight containers
    fq = lignax.FakeQuantized(
        weight=w,
        quantizer=lignax.DynamicQuantizer(lignax.presets.w8_per_channel),
    )
    with pytest.raises(TypeError, match="FakeQuantized"):
        ComputeLinear(fq, policy=lc.presets.fp8_rowwise)

    lin_q = _make_linear(32, 32, use_bias=False, dtype=jnp.float32)
    q_int8 = lignax.quantize(lin_q.weight, lignax.presets.w8_per_channel)
    lin_q = eqx.tree_at(lambda m: m.weight, lin_q, q_int8)
    fixed = prepare_fixed_codes(lin_q)
    with pytest.raises(TypeError, match="ComputeLinear does not accept"):
        ComputeLinear(fixed.weight, policy=lc.presets.fp8_rowwise)

    with pytest.raises(TypeError, match="weight must be"):
        ComputeLinear(
            np.ones((32, 32), dtype=np.float32), policy=lc.presets.fp8_rowwise
        )

    # Packed QArray rejected with ValueError
    packed_q = _make_nvfp4_qweight(32, 32).pack()
    with pytest.raises(ValueError, match="Packed QArray"):
        ComputeLinear(packed_q, policy=lc.presets.nvfp4)

    # Rank-1 weight or bad bias shape
    with pytest.raises(ValueError, match="2D weight"):
        ComputeLinear(jnp.ones((32,), dtype=jnp.float32), policy=lc.presets.fp8_rowwise)
    with pytest.raises(ValueError, match="bias shape"):
        ComputeLinear(
            w, jnp.zeros((16,), dtype=jnp.bfloat16), policy=lc.presets.fp8_rowwise
        )

    # Non-Policy (including QSpec)
    with pytest.raises(TypeError, match="Policy"):
        ComputeLinear(w, policy=lignax.presets.nvfp4)

    # Invalid runtime options
    with pytest.raises(ValueError, match="backend"):
        ComputeLinear(w, policy=lc.presets.fp8_rowwise, backend="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vmap_axes"):
        ComputeLinear(w, policy=lc.presets.fp8_rowwise, vmap_axes="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="require_hardware=True"):
        ComputeLinear(
            w, policy=lc.presets.fp8_rowwise, backend="emulated", require_hardware=True
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        ComputeLinear(
            w,
            policy=lc.presets.fp8_rowwise,
            shard_axes=lc.ShardAxes.column_parallel(tp=("tp",)),
            out_feature_axis="tp",
        )
    for bad_axis in ("", ("tp", ""), ("tp", "tp"), ["tp"], 1):
        with pytest.raises(ValueError, match="out_feature_axis"):
            ComputeLinear(
                w,
                policy=lc.presets.fp8_rowwise,
                out_feature_axis=bad_axis,  # type: ignore[arg-type]
            )
    with pytest.raises(TypeError, match="eqx.nn.Linear"):
        ComputeLinear.from_linear(
            ComputeLinear(w, b, policy=lc.presets.fp8_rowwise),  # type: ignore[arg-type]
            lc.presets.fp8_rowwise,
        )


def test_compute_linear_zero_copy_conversions_and_without_bias() -> None:
    # Concrete float
    lin = _make_linear(32, 48, use_bias=True, dtype=jnp.bfloat16, seed=3)
    comp = ComputeLinear.from_linear(lin, lc.presets.fp8_rowwise)
    assert comp.weight is lin.weight
    assert comp.bias is lin.bias

    restored = comp.to_linear()
    assert isinstance(restored, eqx.nn.Linear)
    assert restored.weight is lin.weight
    assert restored.bias is lin.bias
    assert restored.in_features == 32
    assert restored.out_features == 48
    assert restored.use_bias is True

    # QArray zero-copy round-trip
    q_w = _make_nvfp4_qweight(32, 64)
    q_comp = ComputeLinear(q_w, None, policy=lc.presets.nvfp4)
    q_lin = q_comp.to_linear()
    assert isinstance(q_lin, eqx.nn.Linear)
    assert isinstance(q_lin.weight, lignax.QArray)
    assert q_lin.weight.values is q_w.values
    assert q_lin.weight.scale is q_w.scale
    assert q_lin.weight.global_scale is q_w.global_scale
    assert q_lin.bias is None
    assert q_lin.use_bias is False

    # ShapeDtypeStruct zero-copy round-trip
    sds_w = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    sds_comp = ComputeLinear(sds_w, None, policy=lc.presets.mxfp8)
    sds_lin = sds_comp.to_linear()
    assert sds_lin.weight is sds_w

    # without_bias preserves bound quant_key and is no-op when already bias-free
    assert q_comp.without_bias() is q_comp
    bound = bind_compute_keys(
        ComputeLinear(lin.weight, lin.bias, policy=lc.presets.nvfp4),
        jr.PRNGKey(7),
    )
    assert bound.quant_key is not None
    no_bias = bound.without_bias()
    assert no_bias.bias is None
    assert no_bias.use_bias is False
    assert no_bias.weight is bound.weight
    assert no_bias.quant_key is bound.quant_key


def test_compute_linear_pytreedef_block_uniformity() -> None:
    b0 = _TwoLayerBlock(
        ComputeLinear.from_linear(_make_linear(32, 64, seed=1), lc.presets.mxfp8),
        ComputeLinear.from_linear(_make_linear(64, 32, seed=2), lc.presets.mxfp8),
    )
    b1 = _TwoLayerBlock(
        ComputeLinear.from_linear(_make_linear(32, 64, seed=3), lc.presets.mxfp8),
        ComputeLinear.from_linear(_make_linear(64, 32, seed=4), lc.presets.mxfp8),
    )
    assert jtu.tree_structure(b0) == jtu.tree_structure(b1)

    # Stacking identical PyTreeDefs into a single scan-compatible block works
    stacked = jtu.tree_map(lambda *xs: jnp.stack(xs), b0, b1)
    assert stacked.fc1.weight.shape == (2, 64, 32)


def test_compute_linear_explicit_mesh_right_padded_partition_spec() -> None:
    devices = np.array(jax.devices()[:1])
    mesh = jax.sharding.Mesh(
        devices, ("dp",), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    lin = _make_linear(32, 32, use_bias=True, dtype=jnp.float32, seed=5)
    col_layer = ComputeLinear.from_linear(
        lin,
        lc.presets.fp8_rowwise,
        backend="emulated",
        out_feature_axis="dp",
    )
    row_layer = ComputeLinear.from_linear(
        lin,
        lc.presets.fp8_rowwise,
        backend="emulated",
        out_feature_axis=(),
    )

    with jax.set_mesh(mesh):
        # 1D input with empty PartitionSpec() (length 0 < ndim 1)
        x1 = jax.device_put(
            jnp.ones((32,), dtype=jnp.float32),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        )
        y1_col = col_layer(x1)
        y1_row = row_layer(x1)
        assert y1_col.shape == (32,)
        assert y1_row.shape == (32,)

        # 3D input with short PartitionSpec("dp") (length 1 < ndim 3)
        x3 = jax.device_put(
            jnp.ones((2, 4, 32), dtype=jnp.float32),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("dp")),
        )
        y3_row = row_layer(x3)
        assert y3_row.shape == (2, 4, 32)
        assert jax.typeof(y3_row).sharding.spec == jax.sharding.PartitionSpec(
            "dp", None, None
        )


def test_bind_compute_keys_uniqueness_inference_and_clear() -> None:
    dual = _DualEncoder(
        enc_a=_TwoLayerBlock(
            ComputeLinear.from_linear(_make_linear(32, 32, seed=1), lc.presets.nvfp4),
            ComputeLinear.from_linear(
                _make_linear(32, 32, seed=2), lc.presets.fp8_rowwise
            ),
        ),
        enc_b=_TwoLayerBlock(
            ComputeLinear.from_linear(_make_linear(32, 32, seed=3), lc.presets.nvfp4),
            ComputeLinear.from_linear(_make_linear(32, 32, seed=4), lc.presets.nvfp4),
        ),
    )

    with pytest.raises(ValueError, match="non-None PRNG key"):
        bind_compute_keys(dual, None)

    bound = bind_compute_keys(dual, jr.PRNGKey(42))
    assert bound.enc_a.fc1.quant_key is not None
    assert bound.enc_a.fc2.quant_key is None  # deterministic policy
    assert bound.enc_b.fc1.quant_key is not None
    assert bound.enc_b.fc2.quant_key is not None

    # Distinct keys across dual backbones and across layers
    k_a1 = jax.random.key_data(bound.enc_a.fc1.quant_key)
    k_b1 = jax.random.key_data(bound.enc_b.fc1.quant_key)
    k_b2 = jax.random.key_data(bound.enc_b.fc2.quant_key)
    assert not np.array_equal(k_a1, k_b1)
    assert not np.array_equal(k_b1, k_b2)

    # Matches lignax.paths.derive_leaf_key(..., partition_axes=None)
    expected_k = jax.random.key_data(
        lignax.paths.derive_leaf_key(jr.PRNGKey(42), "enc_a.fc1", partition_axes=None)
    )
    np.testing.assert_array_equal(k_a1, expected_k)

    # Buffer / trainable / weight_decay masks exclude quant_key
    bmask = buffer_mask(bound)
    tmask = trainable_mask(bound)
    wdmask = weight_decay_mask(bound)
    assert bmask.enc_a.fc1.quant_key is True
    assert tmask.enc_a.fc1.quant_key is False
    assert wdmask.enc_a.fc1.quant_key is False
    assert tmask.enc_a.fc1.weight is True
    assert wdmask.enc_a.fc1.weight is True
    assert wdmask.enc_a.fc1.bias is False

    # Under inference=True, stochastic backward SR stays distinct across layers
    x = _rand(99, (4, 32))

    def _loss(m: _DualEncoder) -> jax.Array:
        ya, yb = m(x)
        return jnp.sum(ya) + jnp.sum(yb)

    grads = eqx.filter_jit(eqx.filter_grad(_loss))(bound)
    assert grads.enc_a.fc1.quant_key is None

    # clear_compute_keys restores None on all layers
    cleared = clear_compute_keys(bound)
    assert cleared.enc_a.fc1.quant_key is None
    assert cleared.enc_b.fc1.quant_key is None
    assert cleared.enc_b.fc2.quant_key is None


def test_bind_compute_keys_pure_float_skips_lignax_import() -> None:
    code = (
        "import sys, equinox as eqx, jax.random as jr\n"
        "from meristax.core._quantize import bind_compute_keys\n"
        "lin = eqx.nn.Linear(16, 16, key=jr.PRNGKey(0))\n"
        "out = bind_compute_keys(lin, jr.PRNGKey(1))\n"
        "assert out is lin\n"
        "assert 'lignax' not in sys.modules, sorted(k for k in sys.modules if 'lignax' in k)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_resolve_unwrapped_hybrid_qarray_isolation() -> None:
    q_comp = ComputeLinear(
        _make_nvfp4_qweight(32, 32, seed=1),
        None,
        policy=lc.presets.nvfp4,
        backend="emulated",
    )
    plain_q = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(32, 32, use_bias=False, dtype=jnp.bfloat16, seed=2),
        _make_nvfp4_qweight(32, 32, seed=2),
    )

    # Pure compute QArray is self-resolving
    assert has_compute_layers(q_comp) is True
    assert has_quantized_nodes(q_comp) is True
    assert has_unwrapped_quantized_weights(q_comp) is False
    assert resolve_unwrapped(q_comp) is q_comp

    # Hybrid model: compute QArray stays QArray, plain QArray resolves to dense Array
    hybrid = _TwoLayerBlock(fc1=q_comp, fc2=plain_q)
    assert has_unwrapped_quantized_weights(hybrid) is True
    resolved = resolve_unwrapped(hybrid)
    assert isinstance(resolved.fc1, ComputeLinear)
    assert isinstance(resolved.fc1.weight, lignax.QArray)
    assert isinstance(resolved.fc2, eqx.nn.Linear)
    assert isinstance(resolved.fc2.weight, jax.Array)


def test_logical_param_count_and_quantization_fingerprint() -> None:
    lin = _make_linear(32, 48, use_bias=True, dtype=jnp.bfloat16, seed=1)
    comp = ComputeLinear.from_linear(lin, lc.presets.nvfp4)
    bound = bind_compute_keys(comp, jr.PRNGKey(0))

    expected_count = 32 * 48 + 48
    assert logical_param_count(comp) == expected_count
    assert logical_param_count(bound) == expected_count
    assert logical_param_count(bound, inexact_only=True) == expected_count
    assert count_params(bound) == pytest.approx(expected_count / 1_000_000)

    # Float compute layer does not contribute to quantization_fingerprint
    assert extract_quantization_fingerprint(lin) is None
    assert extract_quantization_fingerprint(comp) is None
    assert extract_quantization_fingerprint(bound) is None

    # QArray compute layer preserves QArray quantization_fingerprint and logical count
    q_w = _make_nvfp4_qweight(48, 32, seed=2)
    q_comp = ComputeLinear(q_w, lin.bias, policy=lc.presets.nvfp4)
    q_bound = bind_compute_keys(q_comp, jr.PRNGKey(1))
    q_lin = q_comp.to_linear()
    assert logical_param_count(q_bound) == expected_count
    assert logical_param_count(q_bound, inexact_only=True) == expected_count
    assert extract_quantization_fingerprint(q_comp) == extract_quantization_fingerprint(
        q_lin
    )
    assert extract_quantization_fingerprint(
        q_bound
    ) == extract_quantization_fingerprint(q_lin)


def test_act_quantized_and_require_no_compute_layers_reject_compute() -> None:
    comp = ComputeLinear.from_linear(
        _make_linear(32, 32, seed=1), lc.presets.fp8_rowwise
    )
    act_q = lignax.DynamicQuantizer(lignax.presets.a8_per_tensor)
    with pytest.raises(ValueError, match="strip_compute"):
        ActQuantized(comp, act_q)

    with pytest.raises(ValueError, match="my_api.*ComputeLinear.*strip_compute"):
        require_no_compute_layers(comp, "my_api")

    desc = canonical_compute_descriptor(comp)
    assert desc["kind"] == "linear"
    assert desc["backend"] == "native"
    assert desc["policy"] == lc.presets.fp8_rowwise.fingerprint()


def test_compute_linear_enriches_compatibility_error() -> None:
    comp = ComputeLinear.from_linear(
        _make_linear(32, 32, seed=1),
        lc.presets.nvfp4,
        backend="native",
        require_hardware=True,
    )
    x = jnp.ones((4, 32), dtype=jnp.bfloat16)
    with pytest.raises(lignax.ComputeCompatibilityError) as exc_info:
        comp(x)
    msg = str(exc_info.value)
    assert "M=4" in msg
    assert "K=32" in msg
    assert "N=32" in msg
    assert "backend='native'" in msg
    assert "device_kind=" in msg


# ---------------------------------------------------------------------------
# ComputePlan, explain/prepare/strip, with_compute_backend,
# coalesced AD, DEQ, cost_analysis, encoder_array_digest, and PTQ guards
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _CustomNonSerializableQuantizer:
    """Custom OperandQuantizer that intentionally fails Policy.to_dict() with TypeError."""

    scale_bias: float = 1.0
    encoding: lignax.Encoding = lc.presets.fp8_tensorwise.fprop.lhs.encoding
    requires_key: bool = False
    contracting_multiple: int = 1

    def quantize_operand(self, x_canon, *, key, ctx):
        del key
        return lc.QSpecQuantizer(lignax.QSpec(self.encoding)).quantize_operand(
            x_canon * self.scale_bias, key=None, ctx=ctx
        )


class _MixedAttentionMLP(eqx.Module):
    blocks: tuple[_TwoLayerBlock, ...]
    head: eqx.nn.Linear
    token_embed: eqx.nn.Embedding
    conv: eqx.nn.Conv2d
    narrow_in: eqx.nn.Linear
    narrow_out: eqx.nn.Linear

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        for blk in self.blocks:
            x = blk(x, key=key, inference=inference)
        return _apply_linear(self.head, x, key=key, inference=inference, site=2)


def _make_mixed_model(*, width: int = 256, seed: int = 10) -> _MixedAttentionMLP:
    return _MixedAttentionMLP(
        blocks=(
            _TwoLayerBlock(
                _make_linear(width, width, seed=seed),
                _make_linear(width, width, seed=seed + 1),
            ),
            _TwoLayerBlock(
                _make_linear(width, width, seed=seed + 2),
                _make_linear(width, width, seed=seed + 3),
            ),
        ),
        head=_make_linear(width, width, seed=seed + 4),
        token_embed=eqx.nn.Embedding(16, width, key=jr.PRNGKey(seed + 5)),
        conv=eqx.nn.Conv2d(4, 4, 3, key=jr.PRNGKey(seed + 6)),
        narrow_in=_make_linear(32, width, seed=seed + 7),
        narrow_out=_make_linear(width, 32, seed=seed + 8),
    )


def test_compute_plan_merge_explain_prepare_strip_and_backend() -> None:
    model = _make_mixed_model(width=256)

    # Reject QSpec with actionable TypeError pointing to lignax.compute.presets
    with pytest.raises(TypeError, match="lignax.compute.presets"):
        mxq.compute_plan(model, lignax.presets.nvfp4)

    # Default min_in_features=256, min_out_features=256 selects only the 4 block linears
    plan = mxq.compute_plan(model, lc.presets.fp8_rowwise)
    paths = [s.path for s in plan.sites]
    assert paths == [
        "blocks.0.fc1",
        "blocks.0.fc2",
        "blocks.1.fc1",
        "blocks.1.fc2",
    ]
    assert all(s.weight_storage == "float" for s in plan.sites)

    # explain_compute with bare policy reports skipped reasons and zero GPU probes
    report = mxq.explain_compute(model, lc.presets.fp8_rowwise)
    assert tuple(report.matched) == plan.sites
    assert report.skipped["head"] == "head"
    assert report.skipped["token_embed"] == "embedding"
    assert report.skipped["conv"] == "non_projection"
    assert report.skipped["narrow_in"] == "below_min_in_features"
    assert report.skipped["narrow_out"] == "below_min_out_features"
    for p in paths:
        assert report.explanations[p]["fprop"]["hardware_native"] is None
    assert "ComputePlanReport: matched=4" in report.summary()
    json.dumps(report.to_dict(), allow_nan=False)

    # explain_compute with prebuilt plan returns skipped={}
    plan_report = mxq.explain_compute(model, plan, sample_tokens=64)
    assert plan_report.skipped == {}
    assert plan_report.matched == plan.sites

    # ComputePlan.merge: dedup, conflict error, conflict override, mismatch error
    p_b0 = mxq.compute_plan(
        model,
        lc.presets.mxfp8,
        target=mxft.TargetSpec(include=("blocks.0.*",)),
    )
    p_b1 = mxq.compute_plan(
        model,
        lc.presets.nvfp4,
        target=mxft.TargetSpec(include=("blocks.1.*",)),
    )
    merged = mxq.ComputePlan.merge(p_b0, p_b1)
    assert [s.path for s in merged.sites] == paths
    assert merged.sites[0].policy == lc.presets.mxfp8
    assert merged.sites[2].policy == lc.presets.nvfp4

    # Identical sites deduplicate
    assert mxq.ComputePlan.merge(p_b0, p_b0) == p_b0

    # Conflicting overlapping policies
    p_b0_alt = mxq.compute_plan(
        model,
        lc.presets.fp8_rowwise,
        target=mxft.TargetSpec(include=("blocks.0.*",)),
    )
    with pytest.raises(ValueError, match="Conflicting compute policies"):
        mxq.ComputePlan.merge(p_b0, p_b0_alt, conflict="error")
    overridden = mxq.ComputePlan.merge(p_b0, p_b0_alt, conflict="override")
    assert all(s.policy == lc.presets.fp8_rowwise for s in overridden.sites)

    # Empty merge, invalid conflict, mismatched site metadata
    with pytest.raises(ValueError, match="at least one"):
        mxq.ComputePlan.merge()
    with pytest.raises(ValueError, match="conflict"):
        mxq.ComputePlan.merge(p_b0, conflict="keep")  # type: ignore[arg-type]
    mismatched_site = dataclasses.replace(p_b0.sites[0], weight_storage="qarray")
    with pytest.raises(ValueError, match="mismatch"):
        mxq.ComputePlan.merge(p_b0, mxq.ComputePlan(sites=(mismatched_site,)))

    # Non-serializable custom OperandQuantizer works in ComputePlanReport.to_dict()
    custom_q = _CustomNonSerializableQuantizer(scale_bias=1.25)
    custom_policy = lc.Policy(
        fprop=lc.GemmSpec(custom_q, custom_q),
        grad_lhs=lc.HIGH_PRECISION,
        grad_rhs=lc.HIGH_PRECISION,
    )
    custom_report = mxq.explain_compute(model, custom_policy, backend="emulated")
    assert len(custom_report.matched) == 4
    serialized_custom = json.dumps(custom_report.to_dict(), allow_nan=False)
    assert "_CustomNonSerializableQuantizer" in serialized_custom

    # prepare_compute with callable out_feature_axis, strip_compute, and with_compute_backend
    seen_paths: list[str] = []

    def _axis_selector(path: str, _layer: eqx.nn.Linear) -> str | tuple[str, ...]:
        seen_paths.append(path)
        return "tp" if path.endswith("fc1") else ()

    prepared = mxq.prepare_compute(
        model,
        merged,
        backend="emulated",
        out_feature_axis=_axis_selector,
    )
    assert seen_paths == paths
    assert isinstance(prepared.blocks[0].fc1, ComputeLinear)
    assert prepared.blocks[0].fc1.out_feature_axis == "tp"
    assert prepared.blocks[0].fc2.out_feature_axis == ()
    assert isinstance(prepared.head, eqx.nn.Linear)

    # with_compute_backend updates runtime settings without copying weights
    switched = mxq.with_compute_backend(
        prepared,
        "native",
        out_feature_axis=None,
        shard_axes=lambda p, _m: (
            lc.ShardAxes.column_parallel(tp=("tp",))
            if p.endswith("fc1")
            else lc.ShardAxes.row_parallel(tp=("tp",))
        ),
        vmap_axes="independent",
    )
    assert switched.blocks[0].fc1.backend == "native"
    assert switched.blocks[0].fc1.vmap_axes == "independent"
    assert switched.blocks[0].fc1.out_feature_axis is None
    assert switched.blocks[0].fc1.shard_axes == lc.ShardAxes.column_parallel(tp=("tp",))
    assert switched.blocks[0].fc1.weight is model.blocks[0].fc1.weight

    # Mutual exclusion enforced on resulting pair in with_compute_backend
    with pytest.raises(ValueError, match="mutually exclusive"):
        mxq.with_compute_backend(
            prepared, shard_axes=lc.ShardAxes.data_parallel(("dp",))
        )

    # with_compute_backend fails on model with 0 compute layers
    with pytest.raises(ValueError, match="at least one compute layer"):
        mxq.with_compute_backend(model, "emulated")

    # strip_compute restores eqx.nn.Linear zero-copy
    stripped = mxq.strip_compute(switched)
    assert not has_compute_layers(stripped)
    assert isinstance(stripped.blocks[0].fc1, eqx.nn.Linear)
    assert stripped.blocks[0].fc1.weight is model.blocks[0].fc1.weight
    assert stripped.blocks[0].fc1.bias is model.blocks[0].fc1.bias

    # Bare Policy one-liner and root linear support
    bare_lin = _make_linear(256, 256, seed=99)
    root_comp = mxq.prepare_compute(bare_lin, lc.presets.fp8_rowwise)
    assert isinstance(root_comp, ComputeLinear)
    assert isinstance(mxq.strip_compute(root_comp), eqx.nn.Linear)

    # prepare_compute validation errors on mismatched plan
    with pytest.raises(ValueError, match="already a compute layer"):
        mxq.prepare_compute(prepared, merged)
    bad_path_site = dataclasses.replace(merged.sites[0], path="does.not.exist")
    with pytest.raises(ValueError, match="does not exist"):
        mxq.prepare_compute(model, mxq.ComputePlan(sites=(bad_path_site,)))
    bad_shape_site = dataclasses.replace(merged.sites[0], in_features=128)
    with pytest.raises(ValueError, match="weight shape"):
        mxq.prepare_compute(model, mxq.ComputePlan(sites=(bad_shape_site,)))


def test_explain_compute_ordered_skip_reasons_and_qarray_checks() -> None:
    # Build layers covering every skip reason:
    # already_compute, act_quant_conflict, reads_base_weight_unsupported,
    # fake_quantized_weight, fixed_code_weight, packed_qarray_weight,
    # in_features_not_divisible, out_features_not_divisible_for_dgrad,
    # incompatible_qarray_encoding, unsupported_native_policy, peft_adapter.
    lin_ok = _make_linear(64, 64, seed=1)
    lin_already = ComputeLinear.from_linear(
        _make_linear(64, 64, seed=2), lc.presets.fp8_rowwise
    )
    lin_act = ActQuantized(
        _make_linear(64, 64, seed=3),
        lignax.DynamicQuantizer(lignax.presets.a8_per_tensor),
    )
    lin_oft = mxft.OrthogonalLinear(
        _make_linear(64, 64, seed=4),
        side="input",
        parameterization="cayley",
        block_size=16,
        num_factors=1,
        eps=1e-6,
        train_base=False,
        mergeable=True,
    )
    lin_fq = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(64, 64, seed=5),
        lignax.FakeQuantized(
            weight=_make_linear(64, 64, seed=5).weight,
            quantizer=lignax.DynamicQuantizer(lignax.presets.w8_per_channel),
        ),
    )
    lin_fixed = prepare_fixed_codes(
        eqx.tree_at(
            lambda m: m.weight,
            _make_linear(64, 64, use_bias=False, dtype=jnp.float32, seed=6),
            lignax.quantize(
                _make_linear(64, 64, use_bias=False, dtype=jnp.float32, seed=6).weight,
                lignax.presets.w8_per_channel,
            ),
        )
    )
    lin_packed = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(64, 64, use_bias=False, seed=7),
        _make_nvfp4_qweight(64, 64, seed=7).pack(),
    )
    # 1D-block nvfp4 QArray with qarray_bwd="error" -> incompatible_qarray_encoding
    q_1d = lignax.quantize(
        jr.normal(jr.PRNGKey(8), (64, 64), dtype=jnp.bfloat16),
        lignax.presets.nvfp4,
        compute_dtype=jnp.bfloat16,
    )
    lin_q_incompat = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(64, 64, use_bias=False, seed=8),
        q_1d,
    )
    # Valid 2D nvfp4 QArray
    lin_q_ok = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(64, 64, use_bias=False, seed=9),
        _make_nvfp4_qweight(64, 64, seed=9),
    )
    # Non-divisible in_features (pad_contracting=False) and out_features (dgrad)
    lin_bad_in = _make_linear(50, 64, seed=10)
    lin_bad_out = _make_linear(64, 50, seed=11)

    # PEFT wrapper with non-.base inner linear (SerialAdapterBlock -> BottleneckAdapter.down/up)
    adapter_blk = mxft.SerialAdapterBlock(
        _TwoLayerBlock(_make_linear(64, 64, seed=12), _make_linear(64, 64, seed=13)),
        (mxft.BottleneckAdapter(64, 16, key=jr.PRNGKey(14)),),
        ("default",),
        "default",
        None,
        train_base=False,
    )

    class _SkipBag(eqx.Module):
        ok: eqx.nn.Linear
        already: ComputeLinear
        act: ActQuantized
        oft: mxft.OrthogonalLinear
        fq: eqx.nn.Linear
        fixed: eqx.nn.Linear
        packed: eqx.nn.Linear
        q_incompat: eqx.nn.Linear
        q_ok: eqx.nn.Linear
        bad_in: eqx.nn.Linear
        bad_out: eqx.nn.Linear
        adapter_blk: eqx.Module

    bag = _SkipBag(
        ok=lin_ok,
        already=lin_already,
        act=lin_act,
        oft=lin_oft,
        fq=lin_fq,
        fixed=lin_fixed,
        packed=lin_packed,
        q_incompat=lin_q_incompat,
        q_ok=lin_q_ok,
        bad_in=lin_bad_in,
        bad_out=lin_bad_out,
        adapter_blk=adapter_blk,
    )

    strict_nvfp4 = dataclasses.replace(lc.presets.nvfp4, pad_contracting=False)
    matched, skipped, _ = mxq._compute._evaluate_compute_plan(
        bag,
        strict_nvfp4,
        target=None,
        min_in_features=16,
        min_out_features=16,
        include_head=False,
        include_embeddings=False,
        backend="native",
        tagger=None,
        sample_tokens=128,
        capabilities=None,
    )
    matched_paths = {s.path for s in matched}
    assert "ok" in matched_paths
    assert "q_ok" in matched_paths
    assert skipped["already"] == "already_compute"
    assert skipped["act.layer"] == "act_quant_conflict"
    assert skipped["oft.base"] == "reads_base_weight_unsupported"
    assert skipped["fq"] == "fake_quantized_weight"
    assert skipped["fixed"] == "fixed_code_weight"
    assert skipped["packed"] == "packed_qarray_weight"
    assert skipped["q_incompat"] == "incompatible_qarray_encoding"
    assert skipped["bad_in"] == "in_features_not_divisible"
    assert skipped["bad_out"] == "out_features_not_divisible_for_dgrad"
    assert any(
        p.startswith("adapter_blk.") and reason == "peft_adapter"
        for p, reason in skipped.items()
    )

    # Capabilities-rejected native policy maps to unsupported_native_policy
    cpu_caps = lc.Capabilities(
        platform="cpu",
        device_kind="cpu",
        compute_capability=None,
        jax_version=jax.__version__,
        ml_dtypes_version=ml_dtypes.__version__,
        native_fp8=False,
        native_scaled_matmul_mxfp8=False,
        native_scaled_matmul_nvfp4=False,
        native_scaled_matmul_mxfp4=False,
    )
    cap_report = mxq.explain_compute(
        _make_linear(256, 256, seed=1),
        lc.presets.nvfp4,
        backend="native",
        capabilities=cpu_caps,
    )
    assert cap_report.matched == ()
    assert cap_report.skipped[""] == "unsupported_native_policy"

    # 0 matches in compute_plan raises ValueError with skip counts
    with pytest.raises(ValueError, match="matched 0 layers"):
        mxq.compute_plan(_make_linear(32, 32, seed=1), lc.presets.fp8_rowwise)


def test_coalesced_vmap_checkpoint_per_example_grad_block2d_deq_and_ad_guards() -> None:
    # Coalesced grad(vmap) and grad(vmap(checkpoint)) with non-divisible T=19 (Block2D padding)
    block = _TwoLayerBlock(
        _make_linear(32, 32, seed=21),
        _make_linear(32, 32, seed=22),
    )
    plan = mxq.compute_plan(
        block, lc.presets.nvfp4, min_in_features=16, min_out_features=16
    )
    comp = mxq.prepare_compute(block, plan, backend="emulated", vmap_axes="coalesce")
    bound = mxq.bind_compute_keys(comp, jr.PRNGKey(23))

    x_batch = _rand(24, (3, 19, 32))

    def _loss_vmap(m: _TwoLayerBlock) -> jax.Array:
        ys = jax.vmap(lambda xi: m(xi, inference=True))(x_batch)
        return jnp.mean(ys.astype(jnp.float32) ** 2)

    def _loss_vmap_ckpt(m: _TwoLayerBlock) -> jax.Array:
        ys = jax.vmap(jax.checkpoint(lambda xi: m(xi, inference=True)))(x_batch)
        return jnp.mean(ys.astype(jnp.float32) ** 2)

    val_a, grads_a = eqx.filter_jit(eqx.filter_value_and_grad(_loss_vmap))(bound)
    val_b, grads_b = eqx.filter_jit(eqx.filter_value_and_grad(_loss_vmap_ckpt))(bound)
    assert jnp.isfinite(val_a)
    np.testing.assert_allclose(val_a, val_b, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        grads_a.fc1.weight, grads_b.fc1.weight, rtol=1e-3, atol=1e-3
    )

    # Per-example vmap(grad) matches single-example grad lane-by-lane
    comp_fp8 = mxq.prepare_compute(
        block,
        mxq.compute_plan(
            block, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
        ),
        backend="emulated",
        vmap_axes="coalesce",
    )

    def _single_loss(m: _TwoLayerBlock, xi: jax.Array) -> jax.Array:
        return jnp.mean(m(xi, inference=True).astype(jnp.float32) ** 2)

    per_ex_grads = eqx.filter_jit(
        lambda m, xb: jax.vmap(lambda xi: eqx.filter_grad(_single_loss)(m, xi))(xb)
    )(comp_fp8, x_batch)
    ref_g0 = eqx.filter_jit(eqx.filter_grad(_single_loss))(comp_fp8, x_batch[0])
    np.testing.assert_allclose(
        per_ex_grads.fc1.weight[0], ref_g0.fc1.weight, rtol=1e-3, atol=1e-3
    )

    # Fail-closed forward-mode jvp (TypeError) and second-order grad(grad) (NotImplementedError)
    single_x = x_batch[0]
    with pytest.raises(TypeError):
        jax.jvp(lambda z: comp_fp8.fc1(z), (single_x,), (jnp.ones_like(single_x),))
    with pytest.raises(NotImplementedError):
        jax.grad(
            lambda z: jnp.sum(jax.grad(lambda u: jnp.sum(comp_fp8.fc1(u) ** 2))(z))
        )(single_x)

    # DEQBlock with ComputeLinear runs forward & reverse-mode NeumannPhantom adjoint cleanly
    class _SmallDEQCell(eqx.Module):
        proj: eqx.nn.Linear | ComputeLinear

        def __call__(self, z: jax.Array, *args, **kwargs) -> jax.Array:
            del args, kwargs
            return 0.05 * jnp.tanh(_apply_linear(self.proj, z, inference=True))

    deq_lin = _make_linear(32, 32, use_bias=False, dtype=jnp.float32, seed=25)
    deq_lin = eqx.tree_at(lambda m: m.weight, deq_lin, deq_lin.weight * 0.1)
    deq = DEQBlock(
        channels=32,
        depth=1,
        module=lambda **kw: _SmallDEQCell(proj=deq_lin),
        module_kwargs={},
        injector=get_injector("add")(),
        stabilizer=get_stabilizer("identity")(),
        strategy=get_strategy("entry")(),
        tol=1e-4,
        max_steps=4,
        key=jr.PRNGKey(26),
    )
    deq_plan = mxq.compute_plan(
        deq, lc.presets.nvfp4, min_in_features=16, min_out_features=16
    )
    deq_comp = mxq.bind_compute_keys(
        mxq.prepare_compute(deq, deq_plan, backend="emulated"),
        jr.PRNGKey(27),
    )
    z_in = _rand(28, (4, 32), dtype=jnp.float32)

    def _deq_loss(m: DEQBlock) -> jax.Array:
        out, _ = m(z_in, key=jr.PRNGKey(29), inference=True)
        return jnp.sum(out**2)

    deq_val, deq_grads = eqx.filter_jit(eqx.filter_value_and_grad(_deq_loss))(deq_comp)
    assert jnp.isfinite(deq_val)
    assert jnp.all(jnp.isfinite(deq_grads.cell.blocks[0].proj.weight))


def test_cost_analysis_and_encoder_array_digest_on_compute_models() -> None:
    block = _TwoLayerBlock(
        _make_linear(32, 32, seed=31),
        _make_linear(32, 32, seed=32),
    )
    stoch_fprop_policy = lc.Policy(
        fprop=lc.GemmSpec(
            dataclasses.replace(lignax.presets.nvfp4, rounding="stochastic"),
            lignax.presets.nvfp4_2d,
        ),
        grad_lhs=lc.HIGH_PRECISION,
        grad_rhs=lc.HIGH_PRECISION,
    )
    plan_fp8 = mxq.compute_plan(
        block, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
    )
    plan_stoch = mxq.compute_plan(
        block, stoch_fprop_policy, min_in_features=16, min_out_features=16
    )
    comp_fp8_nat = mxq.prepare_compute(block, plan_fp8, backend="native")
    comp_fp8_emu = mxq.prepare_compute(block, plan_fp8, backend="emulated")
    comp_stoch = mxq.prepare_compute(block, plan_stoch, backend="emulated")

    # cost_analysis succeeds even with stochastic fprop (binds keys internally)
    ca = cost_analysis(comp_stoch, jnp.ones((4, 32), dtype=jnp.bfloat16))
    assert ca["gflops"] > 0
    assert ca["mparams"] == pytest.approx(count_params(block))

    # encoder_array_digest distinguishes float vs FP8 vs stochastic vs native vs emulated,
    # ignores ephemeral bound quant_key, and handles QArray + custom non-serializable quantizers
    d_float = encoder_array_digest(block)
    d_fp8_nat = encoder_array_digest(comp_fp8_nat)
    d_fp8_emu = encoder_array_digest(comp_fp8_emu)
    d_stoch = encoder_array_digest(comp_stoch)
    d_stoch_bound = encoder_array_digest(
        mxq.bind_compute_keys(comp_stoch, jr.PRNGKey(0))
    )

    assert len({d_float, d_fp8_nat, d_fp8_emu, d_stoch}) == 4
    assert d_stoch == d_stoch_bound

    # QArray compute encoder digest also skips bound quant_key
    q_lin = eqx.tree_at(
        lambda m: m.weight,
        _make_linear(32, 32, use_bias=False, seed=33),
        _make_nvfp4_qweight(32, 32, seed=33),
    )
    q_comp = ComputeLinear.from_linear(q_lin, lc.presets.nvfp4, backend="emulated")
    assert encoder_array_digest(q_comp) == encoder_array_digest(
        mxq.bind_compute_keys(q_comp, jr.PRNGKey(9))
    )
    assert encoder_array_digest(q_comp) != encoder_array_digest(q_lin)

    # Custom non-serializable OperandQuantizer distinguishes different field values
    c1 = ComputeLinear.from_linear(
        block.fc1,
        lc.Policy(
            fprop=lc.GemmSpec(
                _CustomNonSerializableQuantizer(1.0),
                _CustomNonSerializableQuantizer(1.0),
            ),
            grad_lhs=lc.HIGH_PRECISION,
            grad_rhs=lc.HIGH_PRECISION,
        ),
        backend="emulated",
    )
    c2 = ComputeLinear.from_linear(
        block.fc1,
        lc.Policy(
            fprop=lc.GemmSpec(
                _CustomNonSerializableQuantizer(2.0),
                _CustomNonSerializableQuantizer(2.0),
            ),
            grad_lhs=lc.HIGH_PRECISION,
            grad_rhs=lc.HIGH_PRECISION,
        ),
        backend="emulated",
    )
    assert encoder_array_digest(c1) != encoder_array_digest(c2)


def test_designs_03_05_quantize_guards_reject_compute_models() -> None:
    block = _TwoLayerBlock(
        _make_linear(32, 32, seed=41),
        _make_linear(32, 32, seed=42),
    )
    comp = mxq.prepare_compute(
        block,
        mxq.compute_plan(
            block, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
        ),
    )
    w_plan = mxq.weight_plan(block, lignax.presets.w4_per_channel, min_in_features=16)
    a_plan = mxq.activation_plan(block, lignax.presets.a8_dynamic_per_token)
    lora_cfg = mxft.LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",)))
    dummy_fn = lambda m, x: m(x, inference=True)
    dummy_batches = [jnp.ones((4, 32), dtype=jnp.bfloat16)]

    with pytest.raises(ValueError, match="strip_compute"):
        mxq.prepare_fixed_codes(comp)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.freeze_codes(comp)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.collect_input_stats(comp, dummy_fn, dummy_batches)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.migrate_scales(comp, dummy_fn, dummy_batches)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.quantize_weights(comp, w_plan)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.apply_loftq(comp, w_plan, lora_cfg, key=jr.PRNGKey(0))
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.apply_cloq(comp, w_plan, lora_cfg, fn=dummy_fn, batches=dummy_batches)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.apply_cloq(
            block,
            w_plan,
            lora_cfg,
            fn=dummy_fn,
            batches=dummy_batches,
            quantized_base=comp,
        )
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.reconstruct_blocks(comp, w_plan, dummy_fn, dummy_batches)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.reconstruct_blocks(block, w_plan, dummy_fn, dummy_batches, warm_start=comp)
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.score_sensitivity(comp, {"w4": lignax.presets.w4_per_channel}, metric="sse")
    with pytest.raises(ValueError, match="strip_compute"):
        mxq.calibrate_activations(comp, a_plan, dummy_fn, dummy_batches)


# ---------------------------------------------------------------------------
# PEFT composition, native QDoRA, block/model wrappers, and MaskedKeyAttention
# ---------------------------------------------------------------------------


def test_batched_peft_mixin_all_eight_wrappers_site_key_and_guards() -> None:
    lin = _make_linear(32, 32, use_bias=True, dtype=jnp.bfloat16, seed=51)
    comp = ComputeLinear.from_linear(lin, lc.presets.fp8_rowwise, backend="emulated")
    x2 = _rand(52, (6, 32))
    x3 = _rand(53, (2, 6, 32))

    @eqx.filter_jit
    def _eval_last_dim(mod, inp, *, key=None, inference=True, site=0):
        return _apply_module_last_dim(mod, inp, key=key, inference=inference, site=site)

    @eqx.filter_jit
    def _eval_vmap_1d(mod, inp):
        return jax.vmap(lambda xi: mod(xi, inference=True))(inp)

    # Pure-float wrappers keep wants_batched_dispatch == False
    plain_lora = mxft.LoRALinear(
        lin,
        rank=4,
        alpha=8.0,
        scaling="alpha_over_r",
        dropout=0.5,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(1),
    )
    assert wants_batched_dispatch(plain_lora) is False

    # 1) LoRALinear + distinct site_key dropout masks across site=0 vs site=1
    lora_comp = mxft.LoRALinear(
        comp,
        rank=4,
        alpha=8.0,
        scaling="alpha_over_r",
        dropout=0.5,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(1),
    )
    lora_comp = eqx.tree_at(
        lambda m: m.lora_B,
        lora_comp,
        _rand(2, lora_comp.lora_B.shape, scale=0.1),
    )
    assert wants_batched_dispatch(lora_comp) is True
    y_s0 = _eval_last_dim(lora_comp, x2, key=jr.PRNGKey(7), inference=False, site=0)
    y_s1 = _eval_last_dim(lora_comp, x2, key=jr.PRNGKey(7), inference=False, site=1)
    assert y_s0.shape == (6, 32)
    assert not np.allclose(y_s0, y_s1)
    # 3D input parity against per-batch vmap
    y3_lora = _eval_last_dim(lora_comp, x3, inference=True)
    y3_ref = eqx.filter_jit(
        lambda m, xb: jax.vmap(
            lambda xi: _apply_module_last_dim(m, xi, inference=True)
        )(xb)
    )(lora_comp, x3)
    np.testing.assert_allclose(y3_lora, y3_ref, rtol=1e-2, atol=1e-2)

    # Stacked ScaleShiftWrapper(LoRALinear(ComputeLinear, dropout=0.5)) does NOT double-fold site_key
    ssf_over_lora = mxft.ScaleShiftWrapper(
        lora_comp,
        mxft.ScaleShift(
            32, scale_init=1.1, shift_init=0.25, axis="channel", key=jr.PRNGKey(3)
        ),
    )
    assert wants_batched_dispatch(ssf_over_lora) is True
    y_stacked_dispatch = _eval_last_dim(
        ssf_over_lora, x2, key=jr.PRNGKey(9), inference=False, site=1
    )
    # Direct manual call with single site_key fold must match exactly
    folded_key = site_key(jr.PRNGKey(9), 1, inference=False)
    y_stacked_expected = eqx.filter_jit(
        lambda m, ss, inp, k: (
            m(inp, key=k, inference=False) * ss.scale + ss.shift
        ).astype(inp.dtype)
    )(lora_comp, ssf_over_lora.scale_shift, x2, folded_key)
    np.testing.assert_allclose(
        y_stacked_dispatch, y_stacked_expected, rtol=1e-3, atol=1e-3
    )

    # 2) LoRAMergedLinear
    lora_merged = mxft.LoRAMergedLinear(
        comp,
        rank=4,
        alpha=8.0,
        scaling="alpha_over_r",
        dropout=0.0,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(10),
    )
    lora_merged = eqx.tree_at(
        lambda m: m.lora_B,
        lora_merged,
        _rand(11, lora_merged.lora_B.shape, scale=0.1),
    )
    assert wants_batched_dispatch(lora_merged) is True
    assert _eval_last_dim(lora_merged, x2, inference=True).shape == (6, 32)

    # 3) LoRAFALinear: both custom_vjp=True (frozen_A and corrected_v3) and custom_vjp=False ND paths
    @eqx.filter_jit
    def _lfa_nd_and_1d(m, inp):
        v_nd, g_nd = eqx.filter_value_and_grad(
            lambda mod: jnp.mean(
                _apply_module_last_dim(mod, inp, inference=True).astype(jnp.float32)
                ** 2
            )
        )(m)
        v_1d, g_1d = eqx.filter_value_and_grad(
            lambda mod: jnp.mean(
                jax.vmap(lambda xi: mod(xi, inference=True))(inp).astype(jnp.float32)
                ** 2
            )
        )(m)
        return v_nd, g_nd.lora_fa_B, v_1d, g_1d.lora_fa_B

    for grad_mode in ("frozen_A", "corrected_v3"):
        for use_cvjp in (True, False):
            lfa = mxft.LoRAFALinear(
                comp,
                rank=4,
                alpha=8.0,
                scaling="alpha_over_r",
                A_init="gaussian",
                gradient_mode=grad_mode,
                gram_ridge=1e-4,
                custom_vjp=use_cvjp,
                train_base=False,
                mergeable=True,
                key=jr.PRNGKey(12),
            )
            lfa = eqx.tree_at(
                lambda m: m.lora_fa_B,
                lfa,
                _rand(13, lfa.lora_fa_B.shape, scale=0.1),
            )
            assert wants_batched_dispatch(lfa) is True
            val_nd, gb_nd, val_1d, gb_1d = _lfa_nd_and_1d(lfa, x2)
            np.testing.assert_allclose(val_nd, val_1d, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(gb_nd, gb_1d, rtol=2e-2, atol=2e-2)

    # 4) RandLoRALinear
    rand_lora = mxft.RandLoRALinear(
        comp,
        rank=4,
        basis_count=2,
        alpha=8.0,
        scaling="alpha_over_r",
        init_scale=0.1,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(14),
    )
    rand_lora = eqx.tree_at(
        lambda m: m.basis_scales,
        rand_lora,
        jnp.full_like(rand_lora.basis_scales, 0.2),
    )
    assert wants_batched_dispatch(rand_lora) is True
    assert _eval_last_dim(rand_lora, x2, inference=True).shape == (6, 32)

    # 5) FourierFTLinear
    fft_mod = mxft.FourierFTLinear(
        comp,
        frequency_indices=jnp.arange(8, dtype=jnp.int32),
        coefficient_dtype="float32",
        reconstruction="real_projection",
        frequency_selection="low_frequency",
        seed=0,
        scale=1.0,
        train_base=False,
        mergeable=True,
    )
    fft_mod = eqx.tree_at(
        lambda m: m.coefficients_real,
        fft_mod,
        jnp.ones_like(fft_mod.coefficients_real) * 0.05,
    )
    assert wants_batched_dispatch(fft_mod) is True
    np.testing.assert_allclose(
        _eval_last_dim(fft_mod, x2, inference=True),
        _eval_vmap_1d(fft_mod, x2),
        rtol=1e-2,
        atol=1e-2,
    )

    # 6) AdaLoRAModule
    adalora = mxft.AdaLoRAModule(comp, rank=4, alpha=8.0, key=jr.PRNGKey(15))
    adalora = eqx.tree_at(
        lambda m: m.singular,
        adalora,
        jnp.ones_like(adalora.singular) * 0.1,
    )
    assert wants_batched_dispatch(adalora) is True
    np.testing.assert_allclose(
        _eval_last_dim(adalora, x2, inference=True),
        _eval_vmap_1d(adalora, x2),
        rtol=1e-2,
        atol=1e-2,
    )

    # 7) IA3Linear
    ia3_blk = mxft.apply_ia3(
        _TwoLayerBlock(comp, _make_linear(32, 32, seed=54)),
        mxft.IA3Config(target=mxft.TargetSpec(include=("fc1.weight",))),
    )
    assert isinstance(ia3_blk.fc1, mxft.IA3Linear)
    assert wants_batched_dispatch(ia3_blk.fc1) is True
    ia3_blk = eqx.tree_at(lambda m: m.fc1.ia3, ia3_blk, jnp.full((32,), 1.25))
    y_ia3 = _eval_last_dim(ia3_blk.fc1, x2, inference=True)
    assert y_ia3.shape == (6, 32) and jnp.all(jnp.isfinite(y_ia3))

    # 8) VeRALinear
    vera_blk = mxft.apply_vera(
        _TwoLayerBlock(comp, _make_linear(32, 32, seed=55)),
        mxft.VeRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(16),
    )
    assert isinstance(vera_blk.fc1, mxft.VeRALinear)
    assert wants_batched_dispatch(vera_blk.fc1) is True
    vera_blk = eqx.tree_at(
        lambda m: m.fc1.vera_output_scale,
        vera_blk,
        jnp.full_like(vera_blk.fc1.vera_output_scale, 0.2),
    )
    np.testing.assert_allclose(
        _eval_last_dim(vera_blk.fc1, x2, inference=True),
        _eval_vmap_1d(vera_blk.fc1, x2),
        rtol=1e-2,
        atol=1e-2,
    )

    # 9) ScaleShiftWrapper with axis="channel" (paper_lian2022_vit) on 2D (T, D) tokens
    ssf_blk = mxft.apply_scale_shift(
        _TwoLayerBlock(comp, _make_linear(32, 32, seed=56)),
        mxft.ScaleShiftConfig(
            axis="channel",
            scale_init=1.2,
            shift_init=-0.1,
            target=mxft.TargetSpec(include=("fc1.weight",)),
        ),
    )
    assert isinstance(ssf_blk.fc1, mxft.ScaleShiftWrapper)
    assert wants_batched_dispatch(ssf_blk.fc1) is True
    y_ssf = _eval_last_dim(ssf_blk.fc1, x2, inference=True)
    y_ssf_ref = eqx.filter_jit(
        lambda c, s, inp: (c(inp) * s.scale + s.shift).astype(inp.dtype)
    )(comp, ssf_blk.fc1.scale_shift, x2)
    np.testing.assert_allclose(y_ssf, y_ssf_ref, rtol=1e-4, atol=1e-4)

    # ActQuantized(LoRALinear(ComputeLinear)) rejected
    with pytest.raises(ValueError, match="strip_compute"):
        ActQuantized(lora_comp, lignax.DynamicQuantizer(lignax.presets.a8_per_tensor))

    # OrthogonalLinear fails closed across constructor, apply, and _orthogonal_from_state
    with pytest.raises(ValueError, match="strip_compute"):
        mxft.OrthogonalLinear(
            comp,
            side="input",
            parameterization="cayley",
            block_size=16,
            num_factors=1,
            eps=1e-6,
            train_base=False,
            mergeable=True,
        )
    with pytest.raises(ValueError, match="strip_compute"):
        mxft.apply_orthogonal_adapters(
            _TwoLayerBlock(comp, _make_linear(32, 32, seed=57)),
            mxft.OrthogonalAdapterConfig(
                target=mxft.TargetSpec(include=("fc1.weight",))
            ),
        )
    from meristax.finetune.peft.adapters import _orthogonal_from_state

    with pytest.raises(ValueError, match="strip_compute"):
        _orthogonal_from_state(
            comp,
            {
                "side": "input",
                "parameterization": "cayley",
                "block_size": 16,
                "num_factors": 1,
                "eps": 1e-6,
                "train_base": False,
                "mergeable": True,
                "skew": jnp.zeros((2, 16, 16), dtype=jnp.bfloat16),
            },
        )


def test_compute_linear_merge_unwrap_float_vs_qarray() -> None:
    lin = _make_linear(32, 32, use_bias=True, dtype=jnp.float32, seed=61)
    comp_float = ComputeLinear.from_linear(
        lin, lc.presets.fp8_rowwise, backend="emulated"
    )
    q_comp = ComputeLinear(
        _make_nvfp4_qweight(32, 32, seed=62),
        lin.bias.astype(jnp.bfloat16),
        policy=lc.presets.nvfp4,
        backend="emulated",
    )

    # Float ComputeLinear merges and unwraps cleanly across LoRA, IA3, VeRA, ScaleShift, DoRA
    blk = _TwoLayerBlock(comp_float, _make_linear(32, 32, dtype=jnp.float32, seed=63))
    x = jr.normal(jr.PRNGKey(64), (4, 32), dtype=jnp.float32)

    lora_m = mxft.apply_lora(
        blk,
        mxft.LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(1),
    )
    lora_m = eqx.tree_at(
        lambda m: m.fc1.lora_B,
        lora_m,
        jr.normal(jr.PRNGKey(2), lora_m.fc1.lora_B.shape) * 0.05,
    )
    merged_lora = mxft.merge_lora(lora_m, unwrap=True)
    assert isinstance(merged_lora.fc1, ComputeLinear)

    ssf_m = mxft.apply_scale_shift(
        blk,
        mxft.ScaleShiftConfig(
            scale_init=1.1,
            shift_init=0.05,
            target=mxft.TargetSpec(include=("fc1.weight",)),
        ),
    )
    merged_ssf = mxft.merge_scale_shift(ssf_m)
    assert isinstance(merged_ssf.fc1, ComputeLinear)
    np.testing.assert_allclose(
        merged_ssf.fc1(x),
        _apply_module_last_dim(ssf_m.fc1, x, inference=True),
        rtol=5e-2,
        atol=5e-2,
    )

    # QArray ComputeLinear rejects merge via require_linear_base
    q_blk = _TwoLayerBlock(q_comp, _make_linear(32, 32, seed=65))
    q_lora = mxft.apply_lora(
        q_blk,
        mxft.LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(3),
    )
    with pytest.raises(ValueError, match="Cannot merge"):
        mxft.merge_lora(q_lora, unwrap=True)
    q_dora = mxft.apply_dora(
        q_blk,
        mxft.DoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(4),
    )
    with pytest.raises(ValueError, match="Cannot merge"):
        mxft.merge_dora(q_dora)


def test_native_dora_qdora_compute_linear_and_zero_dequant_residuals() -> None:
    x = _rand(70, (6, 32))

    # 1) Float ComputeLinear (biased & bias-free): parity against dense DoRALinear
    @eqx.filter_jit
    def _dora_ref_vg(m, inp):
        return eqx.filter_value_and_grad(
            lambda mod: jnp.mean(
                jax.vmap(lambda xi: mod(xi, inference=True))(inp).astype(jnp.float32)
                ** 2
            )
        )(m)

    @eqx.filter_jit
    def _dora_comp_vg(m, inp):
        return eqx.filter_value_and_grad(
            lambda mod: jnp.mean(
                _apply_module_last_dim(mod, inp, inference=True).astype(jnp.float32)
                ** 2
            )
        )(m)

    for use_bias in (False, True):
        lin = _make_linear(32, 32, use_bias=use_bias, dtype=jnp.bfloat16, seed=71)
        comp = ComputeLinear.from_linear(
            lin, lc.presets.fp8_rowwise, backend="emulated"
        )
        dora_ref = _make_dora(lin, seed=72, lora_b_scale=0.1)
        dora_comp = _make_dora(
            comp,
            seed=72,
            lora_A=dora_ref.lora_A,
            lora_B=dora_ref.lora_B,
            magnitude=dora_ref.magnitude,
        )
        assert wants_batched_dispatch(dora_comp) is True
        val_ref, g_ref = _dora_ref_vg(dora_ref, x)
        val_comp, g_comp = _dora_comp_vg(dora_comp, x)
        np.testing.assert_allclose(val_comp, val_ref, rtol=5e-2, atol=5e-2)
        np.testing.assert_allclose(g_comp.lora_B, g_ref.lora_B, rtol=1e-1, atol=5e-2)
        np.testing.assert_allclose(
            g_comp.magnitude, g_ref.magnitude, rtol=1e-1, atol=5e-2
        )

    # 2) Frozen QArray ComputeLinear (biased & bias-free, stochastic NVFP4 key preserved via without_bias)
    q_w = _make_nvfp4_qweight(32, 32, seed=74)
    for use_bias in (False, True):
        bias = _rand(75, (32,), scale=0.1) if use_bias else None
        q_comp = ComputeLinear(q_w, bias, policy=lc.presets.nvfp4, backend="emulated")
        # norm_impl="dense" rejected on QArray base
        with pytest.raises(ValueError, match="norm_impl='dense'"):
            _make_dora(q_comp, norm_impl="dense", seed=76)
        qdora = bind_compute_keys(
            _make_dora(q_comp, norm_impl="factored", seed=76, lora_b_scale=0.1),
            jr.PRNGKey(78),
        )
        assert qdora.base.quant_key is not None
        assert qdora.base.without_bias().quant_key is qdora.base.quant_key

        trainable = eqx.tree_at(
            lambda m: (m.lora_A, m.lora_B, m.magnitude),
            jtu.tree_map(lambda _: False, qdora),
            (True, True, True),
        )
        diff, static = eqx.partition(qdora, trainable)

        @jax.jit
        def _qdora_vg(d, _static=static):
            def _qdora_loss(p):
                m = eqx.combine(p, _static)
                return jnp.mean(
                    _apply_module_last_dim(m, x, inference=True).astype(jnp.float32)
                    ** 2
                )

            return jax.value_and_grad(_qdora_loss)(d)

        val_q, g_q = _qdora_vg(diff)
        assert jnp.isfinite(val_q)
        assert jnp.all(jnp.isfinite(g_q.lora_A))
        assert jnp.all(jnp.isfinite(g_q.lora_B))
        assert jnp.all(jnp.isfinite(g_q.magnitude))

    # 3) Zero cross-layer dequantized QDoRA residuals: 2-layer stack VJP residuals
    # must NOT contain any (64, 64) float weight tensor saved across layers.
    q1 = ComputeLinear(
        _make_nvfp4_qweight(64, 64, seed=80),
        None,
        policy=lc.presets.nvfp4,
        backend="emulated",
    )
    q2 = ComputeLinear(
        _make_nvfp4_qweight(64, 64, seed=81),
        None,
        policy=lc.presets.nvfp4,
        backend="emulated",
    )
    d1 = _make_dora(q1, norm_impl="factored", seed=82)
    d2 = _make_dora(q2, norm_impl="factored", seed=83)
    stack = bind_compute_keys(_TwoLayerBlock(d1, d2), jr.PRNGKey(84))
    x64 = _rand(85, (8, 64))

    def _adapter_params(m):
        return (
            m.fc1.lora_A,
            m.fc1.lora_B,
            m.fc1.magnitude,
            m.fc2.lora_A,
            m.fc2.lora_B,
            m.fc2.magnitude,
        )

    def _run_stack(params):
        a1, b1, m1, a2, b2, m2 = params
        m = eqx.tree_at(_adapter_params, stack, (a1, b1, m1, a2, b2, m2))
        return m(x64, inference=True)

    _, vjp_fn = jax.vjp(_run_stack, _adapter_params(stack))
    residual_leaves = jtu.tree_leaves(vjp_fn)
    full_weight_residuals = [
        leaf
        for leaf in residual_leaves
        if eqx.is_array(leaf)
        and leaf.shape == (64, 64)
        and jnp.issubdtype(leaf.dtype, jnp.floating)
        and leaf.dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
    ]
    assert full_weight_residuals == []


def test_masked_key_attention_zero_probe_skips_compute_linear(monkeypatch) -> None:
    attn_base = MaskedKeyAttention(32, 4, key=jr.PRNGKey(90))
    attn_base = eqx.tree_at(
        lambda m: (m.qkv.weight, m.qkv.bias, m.proj.weight, m.proj.bias),
        attn_base,
        (
            attn_base.qkv.weight.astype(jnp.bfloat16),
            _rand(91, attn_base.qkv.bias.shape, scale=0.2),
            attn_base.proj.weight.astype(jnp.bfloat16),
            attn_base.proj.bias.astype(jnp.bfloat16),
        ),
    )
    x = _rand(92, (8, 32))
    comp_qkv = ComputeLinear.from_linear(
        attn_base.qkv, lc.presets.fp8_rowwise, backend="emulated"
    )
    q_comp_qkv = ComputeLinear(
        _make_nvfp4_qweight(96, 32, seed=93),
        attn_base.qkv.bias,
        policy=lc.presets.nvfp4,
        backend="emulated",
    )

    dora_float = _make_dora(comp_qkv, seed=94, lora_b_scale=0.05, merged=True)
    ssf_over_dora = mxft.ScaleShiftWrapper(
        dora_float,
        mxft.ScaleShift(
            96, scale_init=1.15, shift_init=0.3, axis="channel", key=jr.PRNGKey(96)
        ),
    )
    ia3_over_ssf = eqx.tree_at(
        lambda m: m.base,
        mxft.IA3Linear(comp_qkv, ia3=jnp.full((96,), 0.9, dtype=jnp.bfloat16)),
        mxft.ScaleShiftWrapper(
            comp_qkv,
            mxft.ScaleShift(
                96, scale_init=1.1, shift_init=0.25, axis="channel", key=jr.PRNGKey(97)
            ),
        ),
    )
    dora_qarray = bind_compute_keys(
        _make_dora(q_comp_qkv, norm_impl="factored", seed=98, merged=True),
        jr.PRNGKey(99),
    )

    call_count = 0
    orig_call_batched = ComputeLinear._call_batched

    def _counting_call_batched(self, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_call_batched(self, *args, **kwargs)

    monkeypatch.setattr(ComputeLinear, "_call_batched", _counting_call_batched)

    for wrapped_qkv in (dora_float, ssf_over_dora, ia3_over_ssf, dora_qarray):
        attn = eqx.tree_at(lambda m: m.qkv, attn_base, wrapped_qkv)
        project = eqx.filter_jit(lambda m, inp: m._project_qkv(inp, inference=True))
        call_count = 0
        qkv_out = project(attn, x)
        # Exactly 1 ComputeLinear call for x; 0 calls for the synthetic zero probe!
        assert call_count == 1
        assert qkv_out.shape == (8, 96) and jnp.all(jnp.isfinite(qkv_out))
        # Verify zero input yields zero keys after bias/constant subtraction
        qkv_zero = project(attn, jnp.zeros_like(x))
        np.testing.assert_allclose(qkv_zero[:, 32:64], 0.0, atol=1e-3)


def test_block_and_model_peft_wrappers_and_heads_on_compute_models() -> None:
    from meristax.finetune.heads import LinearHead, MLPHead
    from meristax.vision.models import VisionTransformer

    vit = VisionTransformer(
        img_size=32,
        patch_size=16,
        in_channels=3,
        dim=32,
        depths=[1],
        num_heads=[4],
        num_classes=4,
        key=jr.PRNGKey(101),
    )
    plan = mxq.compute_plan(
        vit, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
    )
    vit_comp = mxq.prepare_compute(vit, plan, backend="emulated")
    img = _rand(102, (3, 32, 32), dtype=jnp.float32)

    @eqx.filter_jit
    def _eval_vit(m, x):
        return m(x, inference=True)

    # 1-4) SerialAdapterBlock, OutputAdapterModule, ParallelAdapterBlock, AdaptFormerBlock
    for cfg in (
        mxft.AdapterConfig(bottleneck=8, placement="after_mlp"),
        mxft.ParallelAdapterConfig(bottleneck=8),
    ):
        wrapped = mxft.apply_adapters(vit_comp, cfg, key=jr.PRNGKey(103))
        out = _eval_vit(wrapped, img)
        assert out.shape == (4,) and jnp.all(jnp.isfinite(out))

    wrapped_af = mxft.apply_adaptformer(
        vit_comp, mxft.AdaptFormerConfig(bottleneck=8), key=jr.PRNGKey(104)
    )
    assert jnp.all(jnp.isfinite(_eval_vit(wrapped_af, img)))

    # 5) PrefixTunedModel / PrefixAttention
    prefixed = mxft.apply_prefixes(
        vit_comp, mxft.PrefixConfig(num_prefix_tokens=4), key=jr.PRNGKey(105)
    )
    assert jnp.all(jnp.isfinite(_eval_vit(prefixed, img)))

    # 6) PromptedModel
    prompted = mxft.apply_prompts(
        vit_comp, mxft.SoftPromptConfig(num_tokens=4), key=jr.PRNGKey(106)
    )
    assert jnp.all(jnp.isfinite(_eval_vit(prompted, img)))

    # 7) Heads with ComputeLinear inside (_BatchedQuantHeadMixin + _call_head)
    lin_head = LinearHead(32, 32, key=jr.PRNGKey(107))
    mlp_head = MLPHead(32, 32, hidden_dim=32, key=jr.PRNGKey(108))
    x_seq = _rand(109, (5, 32), dtype=jnp.float32)
    for head in (lin_head, mlp_head):
        assert head._is_batched_dispatch is False
        h_plan = mxq.compute_plan(
            head,
            lc.presets.fp8_rowwise,
            min_in_features=16,
            min_out_features=16,
            include_head=True,
        )
        h_comp = mxq.prepare_compute(head, h_plan, backend="emulated")
        assert h_comp._is_batched_dispatch is True
        y_h = eqx.filter_jit(lambda h, inp: _apply_linear(h, inp, inference=True))(
            h_comp, x_seq
        )
        assert y_h.shape == (5, 32) and jnp.all(jnp.isfinite(y_h))


# ---------------------------------------------------------------------------
# Multi-device CPU sharding (GSPMD AxisType.Auto, AxisType.Explicit, shard_map)
# ---------------------------------------------------------------------------


def test_multidevice_cpu_gspmd_auto_explicit_and_shard_map() -> None:
    if len(jax.devices()) < 4:
        pytest.skip("requires XLA_FLAGS=--xla_force_host_platform_device_count=4")

    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    devs = np.array(jax.devices()[:4]).reshape(2, 2)
    fc1 = _make_linear(32, 32, use_bias=False, dtype=jnp.bfloat16, seed=120)
    fc2 = _make_linear(32, 32, use_bias=False, dtype=jnp.bfloat16, seed=121)
    blk = _TwoLayerBlock(fc1=fc1, fc2=fc2)
    plan = mxq.compute_plan(
        blk, lc.presets.fp8_rowwise, min_in_features=16, min_out_features=16
    )
    ref_blk = mxq.prepare_compute(blk, plan, backend="emulated")
    x_host = jr.normal(jr.PRNGKey(122), (4, 8, 32), dtype=jnp.bfloat16)

    def _loss(m: _TwoLayerBlock, inp: jax.Array) -> jax.Array:
        ys = jax.vmap(lambda xi: m(xi, inference=True))(inp)
        return jnp.mean(ys.astype(jnp.float32) ** 2)

    val_ref, g_ref = eqx.filter_jit(eqx.filter_value_and_grad(_loss))(ref_blk, x_host)

    def _shard_inputs(
        mesh: Mesh, template: _TwoLayerBlock
    ) -> tuple[_TwoLayerBlock, jax.Array, jax.Array, jax.Array]:
        w1 = jax.device_put(fc1.weight, NamedSharding(mesh, PartitionSpec("tp", None)))
        w2 = jax.device_put(fc2.weight, NamedSharding(mesh, PartitionSpec(None, "tp")))
        sharded_blk = eqx.tree_at(
            lambda m: (m.fc1.weight, m.fc2.weight), template, (w1, w2)
        )
        x_sh = jax.device_put(
            x_host, NamedSharding(mesh, PartitionSpec("dp", None, None))
        )
        return sharded_blk, w1, w2, x_sh

    # 1) GSPMD AxisType.Auto on 2x2 (dp, tp) mesh
    mesh_auto = Mesh(devs, ("dp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))
    with jax.set_mesh(mesh_auto):
        m_auto, _, _, x_auto = _shard_inputs(mesh_auto, ref_blk)
        val_auto, g_auto = eqx.filter_jit(eqx.filter_value_and_grad(_loss))(
            m_auto, x_auto
        )
        np.testing.assert_allclose(
            float(val_auto), float(val_ref), rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            np.asarray(g_auto.fc1.weight, dtype=np.float32),
            np.asarray(g_ref.fc1.weight, dtype=np.float32),
            rtol=5e-2,
            atol=5e-2,
        )

    # 2) GSPMD AxisType.Explicit (column-parallel out_feature_axis="tp", row-parallel out_feature_axis=())
    mesh_exp = Mesh(
        devs, ("dp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit)
    )
    m_exp_base = mxq.prepare_compute(
        blk,
        plan,
        backend="emulated",
        out_feature_axis=lambda p, _l: "tp" if p == "fc1" else (),
    )
    with jax.set_mesh(mesh_exp):
        m_exp, _, _, x_exp = _shard_inputs(mesh_exp, m_exp_base)
        # Verify forward output shardings preserve leading "dp" and trailing "tp"/None
        y_fc1 = jax.jit(
            lambda m, inp: jax.vmap(
                lambda xi: _apply_linear(m.fc1, xi, inference=True)
            )(inp)
        )(m_exp, x_exp)
        assert jax.typeof(y_fc1).sharding.spec == PartitionSpec("dp", None, "tp")
        y_fc2 = jax.jit(
            lambda m, inp: jax.vmap(
                lambda xi: _apply_linear(m.fc2, xi, inference=True)
            )(inp)
        )(m_exp, y_fc1)
        assert jax.typeof(y_fc2).sharding.spec == PartitionSpec("dp", None, None)

        val_exp, g_exp = eqx.filter_jit(eqx.filter_value_and_grad(_loss))(m_exp, x_exp)
        np.testing.assert_allclose(float(val_exp), float(val_ref), rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(
            np.asarray(g_exp.fc1.weight, dtype=np.float32),
            np.asarray(g_ref.fc1.weight, dtype=np.float32),
            rtol=5e-2,
            atol=5e-2,
        )

    # 3) Explicit 2D shard_map with ShardAxes.column_parallel and ShardAxes.row_parallel
    m_sm_base = mxq.prepare_compute(
        blk,
        plan,
        backend="emulated",
        shard_axes=lambda p, _l: (
            lc.ShardAxes.column_parallel(tp=("tp",))
            if p == "fc1"
            else lc.ShardAxes.row_parallel(tp=("tp",))
        ),
    )
    with jax.set_mesh(mesh_auto):
        _, w1, w2, x_sm = _shard_inputs(mesh_auto, m_sm_base)

        @jax.jit
        def _run_shard_map(w1_arr, w2_arr, x_arr):
            def _body(w1_s, w2_s, x_s):
                def _local_loss(w1_l, w2_l):
                    ml = eqx.tree_at(
                        lambda m: (m.fc1.weight, m.fc2.weight), m_sm_base, (w1_l, w2_l)
                    )
                    h = jax.vmap(lambda xi: _apply_linear(ml.fc1, xi, inference=True))(
                        x_s
                    )
                    h = jax.nn.gelu(h)
                    y = jax.vmap(lambda xi: _apply_linear(ml.fc2, xi, inference=True))(
                        h
                    )
                    y = jax.lax.psum(y, "tp")
                    return jax.lax.pmean(jnp.mean(y.astype(jnp.float32) ** 2), "dp")

                l_val, (gw1, gw2) = jax.value_and_grad(_local_loss, argnums=(0, 1))(
                    w1_s, w2_s
                )
                return l_val, gw1, gw2

            return jax.shard_map(
                _body,
                mesh=mesh_auto,
                in_specs=(
                    PartitionSpec("tp", None),
                    PartitionSpec(None, "tp"),
                    PartitionSpec("dp", None, None),
                ),
                out_specs=(
                    PartitionSpec(),
                    PartitionSpec("tp", None),
                    PartitionSpec(None, "tp"),
                ),
            )(w1_arr, w2_arr, x_arr)

        val_sm, gw1_sm, _ = _run_shard_map(w1, w2, x_sm)
        np.testing.assert_allclose(float(val_sm), float(val_ref), rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(
            np.asarray(gw1_sm, dtype=np.float32),
            np.asarray(g_ref.fc1.weight, dtype=np.float32),
            rtol=5e-2,
            atol=5e-2,
        )
