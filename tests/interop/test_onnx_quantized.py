"""Tests for lazy meristax.onnx (mxonnx) validation, quantized export, and dual-pass verification."""

from __future__ import annotations

import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnx_ir = pytest.importorskip("onnx_ir")
jax2onnx = pytest.importorskip("jax2onnx")
ort = pytest.importorskip("onnxruntime")

import lignax
import lignax.export_ops
from onnx import TensorProto, helper

import meristax.finetune as mxft
import meristax.onnx as mxonnx
import meristax.quantize as mxq
from meristax.core._quantize import resolve_unwrapped
from meristax.core.layers import Attention, with_attention_implementation
from meristax.core.layers._quantize import ActQuantized
from meristax.finetune.peft.lora import LoRAConfig, apply_lora
from meristax.multimodal.models import EmbeddingGemma2
from meristax.multimodal.models.embeddinggemma2.audio import (
    AudioAttention,
    AudioRelPositionalEncoding,
)
from meristax.multimodal.models.embeddinggemma2.vision import (
    EmbeddingGemma2VisionTower,
)
from meristax.onnx._export import (
    _insert_zeros,
    _integer_transposed_convolutions,
    _unsigned_weight_codes,
)
from meristax.onnx._rounding import shift_rounding_boundaries
from meristax.quantize._paths import node_at
from meristax.serialization import load_weights, save_model
from meristax.tabular.layers.attention import InContextAttention
from meristax.tabular.layers.decoder import AttentionDecoder
from meristax.vision.layers.attention import (
    MMSA,
    SHMA,
    SHSA,
    SQA,
    ConvAttention,
    WindowedAttention,
)
from meristax.vision.layers.squeeze_excite import SEModule
from meristax.vision.models import ConvNeXt
from support.quantized import weight_formats
from support.random_models import random_model_case

_QDQ_PRIMITIVES = ("lignax.dequantize_linear", "lignax.quantize_dequantize_linear")


def _jax2onnx_lowers_qdq() -> bool:
    from jax2onnx.plugins import plugin_system

    plugin_system.import_all_plugins()
    return all(name in plugin_system.PLUGIN_REGISTRY for name in _QDQ_PRIMITIVES)


requires_qdq_plugins = pytest.mark.skipif(
    not _jax2onnx_lowers_qdq(),
    reason="the installed jax2onnx has no lignax Q/DQ plugins",
)


class _TinyLinearBlock(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        k1, k2 = jr.split(key)
        self.fc1 = eqx.nn.Linear(16, 16, key=k1)
        self.fc2 = eqx.nn.Linear(16, 8, key=k2)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.gelu(self.fc1(x)))


def _w8a8(
    model: eqx.Module,
    fn: Any,
    cal_x: jax.Array,
    *,
    min_in_features: int,
    allow_conv: bool = False,
) -> Any:
    """Quantize weights per output channel and activations with static 8-bit scales."""
    w8_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.absmax,
    )
    q_model = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model,
                w8_spec,
                min_in_features=min_in_features,
                allow_conv=allow_conv,
            ),
        )
    )
    a_plan = mxq.activation_plan(
        q_model, lignax.presets.a8_static_per_tensor, asymmetry="auto"
    )
    w8a8, _ = mxq.calibrate_activations(q_model, a_plan, fn, [(cal_x,)], mode="static")
    return w8a8


def test_onnx_lazy_import_firewall_and_pure_float_lignax_isolation():
    # 1. `import meristax.onnx` must NOT load jax2onnx, onnx, onnx_ir, onnxruntime, or lignax.
    probe_import = """
import sys
import meristax.onnx as mxonnx
for banned in ("jax2onnx", "onnx", "onnx_ir", "onnxruntime", "lignax"):
    assert banned not in sys.modules, f"{banned} eagerly imported on import meristax.onnx"
assert hasattr(mxonnx, "export_onnx")
assert "lignax" not in sys.modules
"""
    res = subprocess.run(
        [sys.executable, "-c", probe_import],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    # 2. Pure-float export_onnx AND verify_onnx must NOT import lignax or meristax.quantize.
    probe_float = """
import sys
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import meristax.onnx as mxonnx

lin = eqx.nn.Linear(8, 4, key=jr.PRNGKey(0))
proto = mxonnx.export_onnx(
    lin,
    lambda m, x: jax.vmap(m)(x),
    inputs=[jax.ShapeDtypeStruct((2, 8), jnp.float32)],
    opset=18,
    input_names=["x"],
    output_names=["y"],
)
report = mxonnx.verify_onnx(
    proto,
    lin,
    lambda m, x: jax.vmap(m)(x),
    [(np.ones((2, 8), dtype=np.float32),)],
)
assert report.batches_tested == 1
assert "lignax" not in sys.modules, "lignax imported during pure-float export/verify"
assert "meristax.quantize" not in sys.modules, "meristax.quantize imported during pure-float export/verify"
"""
    res_f = subprocess.run(
        [sys.executable, "-c", probe_float], capture_output=True, text=True, check=False
    )
    assert res_f.returncode == 0, res_f.stdout + res_f.stderr


def test_validate_onnx_profile_matrix_and_allow_unconverted():
    k = jr.PRNGKey(1)
    model = _TinyLinearBlock(k)

    # 1. Pure float model passes plain_onnx, onnx_qdq, ort_cpu at opset 18; rejects opset < 18
    for prof in ("plain_onnx", "onnx_qdq", "ort_cpu"):
        rep = mxonnx.validate_onnx_profile(model, prof, opset=18)
        assert rep.ok, rep.issues
    rep_low = mxonnx.validate_onnx_profile(model, "plain_onnx", opset=17)
    assert not rep_low.ok and rep_low.issues[0].code == "opset_too_low"
    with pytest.raises(ValueError, match="opset_too_low"):
        rep_low.raise_for_issues()

    # 2. cuDNN attention rejected across all profiles
    attn_cudnn = with_attention_implementation(
        Attention(dim=16, num_heads=2, key=k), "cudnn"
    )
    assert not mxonnx.validate_onnx_profile(attn_cudnn, "plain_onnx", opset=18).ok

    # 3. bf16 Conv requires opset >= 22
    conv_bf16 = eqx.nn.Conv2d(4, 4, 3, key=k)
    conv_bf16 = eqx.tree_at(
        lambda m: m.weight, conv_bf16, conv_bf16.weight.astype(jnp.bfloat16)
    )
    rep_c21 = mxonnx.validate_onnx_profile(conv_bf16, "plain_onnx", opset=21)
    assert (
        not rep_c21.ok
        and rep_c21.issues[0].code == "bf16_conv_opset"
        and rep_c21.required_opset == 22
    )
    assert mxonnx.validate_onnx_profile(conv_bf16, "plain_onnx", opset=22).ok

    # 4. QAT FakeQuantized / LearnedQuantizer rejected when allow_unconverted=False, projected when True
    w8_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.Learned(),
    )
    w_plan = mxq.weight_plan(model, w8_spec, min_in_features=8)
    fq_model = lignax.prepare(model, w_plan)
    a_plan = mxq.activation_plan(fq_model, lignax.presets.a8_learned_per_tensor)
    x_cal = jr.normal(jr.PRNGKey(2), (4, 16))
    qat_model, _ = mxq.calibrate_activations(
        fq_model, a_plan, lambda m, inp: jax.vmap(m)(inp), [(x_cal,)], mode="learned"
    )

    rep_strict = mxonnx.validate_onnx_profile(
        qat_model, "ort_cpu", opset=21, allow_unconverted=False
    )
    codes = {i.code for i in rep_strict.issues}
    assert "unconverted_fake_quantized" in codes
    assert "unconverted_learned_quantizer" in codes

    rep_projected = mxonnx.validate_onnx_profile(
        qat_model, "ort_cpu", opset=21, allow_unconverted=True
    )
    assert rep_projected.ok, rep_projected.issues

    # FakeQuantized compute_dtype override & stochastic weight rounding under allow_unconverted=True
    fq_bf16 = lignax.with_compute_dtype(
        lignax.prepare(
            model,
            mxq.weight_plan(model, lignax.presets.w8_per_channel, min_in_features=8),
        ),
        jnp.bfloat16,
    )
    rep_fq_ort = mxonnx.validate_onnx_profile(
        fq_bf16, profile="ort_cpu", opset=21, allow_unconverted=True
    )
    assert not rep_fq_ort.ok
    assert any(issue.code == "ort_cpu_compute_dtype" for issue in rep_fq_ort.issues)
    # A bfloat16 result is a Cast after a float32 DequantizeLinear, so the compute
    # dtype adds no opset floor.
    rep_fq_qdq18 = mxonnx.validate_onnx_profile(
        fq_bf16, profile="onnx_qdq", opset=18, allow_unconverted=True
    )
    assert rep_fq_qdq18.ok, rep_fq_qdq18.issues
    assert rep_fq_qdq18.required_opset == 18

    stoch_w_spec = lignax.QSpec(
        encoding=lignax.presets.w8_per_channel.encoding,
        range=lignax.absmax,
        rounding="stochastic",
    )
    fq_stoch = lignax.prepare(
        model, mxq.weight_plan(model, stoch_w_spec, min_in_features=8)
    )
    assert mxonnx.validate_onnx_profile(
        fq_stoch, profile="onnx_qdq", opset=21, allow_unconverted=True
    ).ok

    # Packed QArray inside Conv2d returns packed_qarray issue instead of raising
    conv_f32 = eqx.nn.Conv2d(8, 8, 3, padding=1, key=k)
    w4_ch_conv = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.absmax,
    )
    conv_packed = lignax.pack_tree(
        lignax.convert(
            lignax.prepare(
                conv_f32,
                mxq.weight_plan(
                    conv_f32, w4_ch_conv, allow_conv=True, min_in_features=1
                ),
            )
        )
    )
    rep_packed_conv = mxonnx.validate_onnx_profile(
        conv_packed, profile="plain_onnx", opset=18
    )
    assert not rep_packed_conv.ok
    assert any(issue.code == "packed_qarray" for issue in rep_packed_conv.issues)

    # 5. Converted W8A8 passes ort_cpu @ opset 18; W4 Block Linear requires opset >= 21; W4 Conv rejected on ort_cpu
    converted = lignax.convert(qat_model)
    assert mxonnx.validate_onnx_profile(converted, "ort_cpu", opset=18).ok

    int4_block = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(lignax.ScaleLevel(lignax.Block(-1, 8), "float32", True),),
        ),
        range=lignax.absmax,
    )
    w4_model = lignax.convert(
        lignax.prepare(model, mxq.weight_plan(model, int4_block, min_in_features=8))
    )
    rep_w4_18 = mxonnx.validate_onnx_profile(w4_model, "ort_cpu", opset=18)
    assert not rep_w4_18.ok and rep_w4_18.required_opset == 21
    assert mxonnx.validate_onnx_profile(w4_model, "ort_cpu", opset=21).ok

    # bf16 compute_dtype on QArray adds no opset floor in onnx_qdq and is rejected in ort_cpu
    w8_bf16 = lignax.with_compute_dtype(converted, jnp.bfloat16)
    assert mxonnx.validate_onnx_profile(w8_bf16, "onnx_qdq", opset=21).ok
    assert not mxonnx.validate_onnx_profile(w8_bf16, "ort_cpu", opset=21).ok

    # A float8_e8m0fnu scale needs opset 24, where it enters the Q/DQ schemas
    wide = eqx.nn.Linear(32, 8, key=k)
    mxfp8_model = lignax.convert(
        lignax.prepare(
            wide, mxq.weight_plan(wide, lignax.presets.mxfp8, min_in_features=8)
        )
    )
    rep_e8m0_23 = mxonnx.validate_onnx_profile(mxfp8_model, "onnx_qdq", opset=23)
    assert not rep_e8m0_23.ok and rep_e8m0_23.required_opset == 24
    assert [(i.code, i.required_opset) for i in rep_e8m0_23.issues] == [
        ("opset_too_low", 24)
    ]
    assert mxonnx.validate_onnx_profile(mxfp8_model, "onnx_qdq", opset=24).ok

    # DynamicQuantizer allowed in plain_onnx, rejected in onnx_qdq/ort_cpu
    dyn_model = mxq.prepare_activations(
        model, mxq.activation_plan(model, lignax.presets.a8_dynamic_per_token)
    )
    assert mxonnx.validate_onnx_profile(dyn_model, "plain_onnx", opset=18).ok
    assert not mxonnx.validate_onnx_profile(dyn_model, "onnx_qdq", opset=21).ok

    # Packed QArray, _FixedCodes, and unmerged PEFT rejected
    assert not mxonnx.validate_onnx_profile(
        lignax.pack_tree(w4_model), "plain_onnx", opset=18
    ).ok
    lora_w4 = apply_lora(
        w4_model,
        LoRAConfig(rank=2, target=mxft.TargetSpec(include=("fc1",))),
        key=jr.PRNGKey(3),
    )
    assert not mxonnx.validate_onnx_profile(lora_w4, "plain_onnx", opset=18).ok
    fc_fixed = mxq.prepare_fixed_codes(w4_model)
    assert not mxonnx.validate_onnx_profile(fc_fixed, "plain_onnx", opset=18).ok


def test_export_onnx_auto_fallback_metadata_external_data_and_plain_quantized_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model = _TinyLinearBlock(jr.PRNGKey(5))
    w8a8 = _w8a8(
        model,
        lambda m, inp: jax.vmap(m)(inp),
        jr.normal(jr.PRNGKey(6), (4, 16)),
        min_in_features=8,
    )

    # A jax2onnx without the lignax Q/DQ plugins (before 0.20.1), which a newer
    # one imitates once its registrations are removed:
    # - profile="auto" falls back cleanly to "plain_onnx"
    # - explicit profile="onnx_qdq" / "ort_cpu" fails closed with RuntimeError
    from jax2onnx.plugins import plugin_system

    plugin_system.import_all_plugins()
    for primitive in _QDQ_PRIMITIVES:
        monkeypatch.delitem(plugin_system.PLUGIN_REGISTRY, primitive, raising=False)

    with pytest.raises(RuntimeError, match="lignax.dequantize_linear"):
        mxonnx.export_onnx(
            w8a8,
            lambda m, x: jax.vmap(m)(x),
            inputs=[jax.ShapeDtypeStruct((2, 16), jnp.float32)],
            profile="onnx_qdq",
            opset=21,
        )

    proto = mxonnx.export_onnx(
        w8a8,
        lambda m, x: jax.vmap(m)(x),
        inputs=[jax.ShapeDtypeStruct((2, 16), jnp.float32)],
        profile="auto",
        opset=21,
        input_names=["x"],
        output_names=["y"],
    )
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["meristax.onnx.profile"] == "plain_onnx"
    assert meta["meristax.onnx.lowering_mode"] == "plain_onnx"
    assert meta["meristax.onnx.opset"] == "21"
    assert "meristax.lignax_version" in meta
    assert "meristax.quantization.fingerprint" in meta

    # Verify exported plain_onnx quantized graph on ORT CPU (dual-pass)
    sample = np.asarray(jr.normal(jr.PRNGKey(7), (2, 16)), dtype=np.float32)
    v_rep = mxonnx.verify_onnx(proto, w8a8, lambda m, x: jax.vmap(m)(x), [(sample,)])
    assert v_rep.profile == "plain_onnx"
    assert v_rep.opt_off_vs_jax[0].max_abs_diff < 1e-4

    # External data staging above threshold, error on output_path=None above threshold,
    # and stale .onnx.data cleanup when rewriting below threshold.
    with pytest.raises(ValueError, match="external_data_threshold"):
        mxonnx.export_onnx(
            model,
            lambda m, x: jax.vmap(m)(x),
            inputs=[jax.ShapeDtypeStruct((2, 16), jnp.float32)],
            output_path=None,
            external_data_threshold=64,
        )

    ext_path = tmp_path / "model.onnx"
    big_lin = eqx.nn.Linear(32, 32, key=jr.PRNGKey(70))
    big_sample = np.asarray(jr.normal(jr.PRNGKey(71), (2, 32)), dtype=np.float32)
    written = mxonnx.export_onnx(
        big_lin,
        lambda m, x: jax.vmap(m)(x),
        inputs=[jax.ShapeDtypeStruct((2, 32), jnp.float32)],
        output_path=ext_path,
        external_data_threshold=64,
    )
    assert written == ext_path
    assert ext_path.is_file()
    data_path = tmp_path / "model.onnx.data"
    assert data_path.is_file() and data_path.stat().st_size > 0
    ext_meta = {
        prop.key: prop.value
        for prop in onnx.load(str(ext_path), load_external_data=False).metadata_props
    }
    assert ext_meta.get("meristax.onnx.external_data_file") == "model.onnx.data"
    # Verify path-based verify_onnx works cleanly on external-data files too
    v_ext = mxonnx.verify_onnx(
        ext_path, big_lin, lambda m, x: jax.vmap(m)(x), [(big_sample,)]
    )
    assert v_ext.opt_off_vs_jax[0].max_abs_diff < 1e-4

    # When all tensors are <= 1024 bytes, no empty .onnx.data file or dangling metadata is written
    tiny_path = tmp_path / "tiny.onnx"
    tiny_lin = eqx.nn.Linear(4, 4, key=jr.PRNGKey(72))
    mxonnx.export_onnx(
        tiny_lin,
        lambda m, x: jax.vmap(m)(x),
        inputs=[jax.ShapeDtypeStruct((2, 4), jnp.float32)],
        output_path=tiny_path,
        external_data_threshold=32,
    )
    assert not (tmp_path / "tiny.onnx.data").exists()
    tiny_meta = {
        prop.key: prop.value
        for prop in onnx.load(str(tiny_path), load_external_data=False).metadata_props
    }
    assert "meristax.onnx.external_data_file" not in tiny_meta

    # Rewriting single-file below threshold removes stale .onnx.data if present
    data_path.write_bytes(b"stale")
    mxonnx.export_onnx(
        model,
        lambda m, x: jax.vmap(m)(x),
        inputs=[jax.ShapeDtypeStruct((2, 16), jnp.float32)],
        output_path=ext_path,
        external_data_threshold=10_000_000,
    )
    assert not data_path.exists()


@requires_qdq_plugins
def test_export_onnx_auto_resolves_to_qdq_and_runs_on_integer_kernels():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(m)(x)

    w8a8 = _w8a8(
        _TinyLinearBlock(jr.PRNGKey(5)),
        forward,
        jr.normal(jr.PRNGKey(6), (4, 16)),
        min_in_features=8,
    )

    proto = mxonnx.export_onnx(
        w8a8,
        forward,
        inputs=[jax.ShapeDtypeStruct(("B", 16), jnp.float32)],
        profile="auto",
        opset=21,
        input_names=["x"],
        output_names=["y"],
    )

    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["meristax.onnx.profile"] == "onnx_qdq"
    assert meta["meristax.onnx.lowering_mode"] == "qdq"
    # Both kernels stay integer codes; neither is folded into a float constant.
    assert [
        (init.data_type, tuple(init.dims))
        for init in proto.graph.initializer
        if init.name.startswith("mx_q_")
    ] == [(TensorProto.INT8, (16, 16)), (TensorProto.INT8, (8, 16))]

    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 16)), dtype=np.float32),)
        for seed, rows in ((7, 2), (8, 3))
    ]
    report = mxonnx.verify_onnx(proto, w8a8, forward, batches, require_qdq_fusion=True)
    assert report.profile == "onnx_qdq"
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
    # One integer kernel per quantized layer, in a default-configured session.
    assert report.fused_quant_ops == {"QGemm": 2}


@requires_qdq_plugins
def test_grouped_convolution_exports_per_channel_integer_kernel_codes():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(m)(x)

    w8a8 = _w8a8(
        eqx.nn.Conv2d(8, 8, 3, padding=1, groups=8, key=jr.PRNGKey(31)),
        forward,
        jr.normal(jr.PRNGKey(32), (4, 8, 6, 6)),
        min_in_features=1,
        allow_conv=True,
    )
    proto = mxonnx.export_onnx(
        w8a8,
        forward,
        inputs=[jax.ShapeDtypeStruct(("B", 8, 6, 6), jnp.float32)],
        profile="onnx_qdq",
        opset=21,
    )

    # The depthwise kernel stays integer codes, dequantized per output channel.
    (kernel,) = [i for i in proto.graph.initializer if i.name.startswith("mx_q_")]
    assert (kernel.data_type, tuple(kernel.dims)) == (TensorProto.INT8, (8, 1, 3, 3))
    (kernel_dq,) = [
        node
        for node in proto.graph.node
        if node.op_type == "DequantizeLinear" and node.input[0] == kernel.name
    ]
    assert helper.get_node_attr_value(kernel_dq, "axis") == 0
    (conv,) = [node for node in proto.graph.node if node.op_type == "Conv"]
    assert helper.get_node_attr_value(conv, "group") == 8

    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 8, 6, 6)), dtype=np.float32),)
        for seed, rows in ((33, 2), (34, 3))
    ]
    report = mxonnx.verify_onnx(proto, w8a8, forward, batches)
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4


@requires_qdq_plugins
def test_conv_output_sites_put_every_convolution_on_an_integer_kernel():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(lambda image: m(image, inference=True))(x)

    convnext = ConvNeXt(
        in_channels=3, depths=[1, 1], dims=[16, 32], num_classes=4, key=jr.PRNGKey(41)
    )
    convs = [
        leaf
        for leaf in jtu.tree_leaves(
            convnext, is_leaf=lambda node: isinstance(node, eqx.nn.Conv)
        )
        if isinstance(leaf, eqx.nn.Conv)
    ]
    # Depthwise and dense convolutions are both present.
    assert {conv.groups == 1 for conv in convs} == {True, False}
    everywhere = {"include_head": True, "include_embeddings": True}
    w8 = lignax.convert(
        lignax.prepare(
            convnext,
            mxq.weight_plan(
                convnext,
                lignax.presets.w8_per_channel,
                min_in_features=1,
                allow_conv=True,
                **everywhere,
            ),
        )
    )
    cal_x = jr.normal(jr.PRNGKey(42), (4, 3, 32, 32))
    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 3, 32, 32)), dtype=np.float32),)
        for seed, rows in ((43, 2), (44, 3))
    ]

    def float_and_integer_convs(include_conv_outputs: bool) -> tuple[int, int]:
        plan = mxq.activation_plan(
            w8,
            lignax.presets.a8_static_per_tensor,
            include_conv_outputs=include_conv_outputs,
            **everywhere,
        )
        w8a8, _ = mxq.calibrate_activations(
            w8, plan, forward, [(cal_x,)], mode="static"
        )
        proto = mxonnx.export_onnx(
            w8a8,
            forward,
            inputs=[jax.ShapeDtypeStruct(("B", 3, 32, 32), jnp.float32)],
            profile="ort_cpu",
            opset=21,
        )
        report = mxonnx.verify_onnx(proto, w8a8, forward, batches)
        assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
        float_convs = sum(
            count
            for op, count in report.float_kernel_ops.items()
            if op in ("Conv", "FusedConv")
        )
        return float_convs, report.fused_quant_ops.get("QLinearConv", 0)

    # ONNX Runtime needs the result quantized as well as the input and the kernel.
    assert float_and_integer_convs(False) == (len(convs), 0)
    assert float_and_integer_convs(True) == (0, len(convs))


@requires_qdq_plugins
def test_one_sided_input_after_relu_lets_the_convolution_before_it_fuse():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(m)(x)

    squeeze_excite = SEModule(16, key=jr.PRNGKey(51))
    w8 = lignax.convert(
        lignax.prepare(
            squeeze_excite,
            mxq.weight_plan(
                squeeze_excite,
                lignax.presets.w8_per_channel,
                min_in_features=1,
                allow_conv=True,
            ),
        )
    )
    cal_x = jr.normal(jr.PRNGKey(52), (4, 16, 6, 6))
    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 16, 6, 6)), dtype=np.float32),)
        for seed, rows in ((53, 2), (54, 3))
    ]

    def integer_convs(asymmetry: str) -> int:
        plan = mxq.activation_plan(
            w8, lignax.presets.a8_static_per_tensor, asymmetry=asymmetry
        )
        assert {site.path for site in plan.sites} == {"fc1.quantizer", "fc2.quantizer"}
        w8a8, _ = mxq.calibrate_activations(
            w8, plan, forward, [(cal_x,)], mode="static"
        )
        proto = mxonnx.export_onnx(
            w8a8,
            forward,
            inputs=[jax.ShapeDtypeStruct(("B", 16, 6, 6), jnp.float32)],
            profile="ort_cpu",
            opset=21,
        )
        report = mxonnx.verify_onnx(proto, w8a8, forward, batches)
        assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
        return report.fused_quant_ops.get("QLinearConv", 0)

    # ONNX Runtime folds the ReLU after `fc1` into QLinearConv only when the quantizer
    # that reads it has its zero point at the lowest code, which the unsigned site gives.
    assert integer_convs("auto") == 1
    assert integer_convs("symmetric_only") == 0


class _Upsampler(eqx.Module):
    stem: eqx.nn.Conv2d
    up: eqx.nn.ConvTranspose2d
    out: eqx.nn.Conv2d

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.out(jax.nn.relu(self.up(jax.nn.relu(self.stem(x)))))


def _upsample_batch(m: Any, x: jax.Array) -> jax.Array:
    return jax.vmap(m)(x)


def _quantized_upsampler(align_biases: bool = True, **transposed: Any) -> Any:
    """Quantize every kernel, input and convolution result of a small upsampler."""
    model = _Upsampler(
        eqx.nn.Conv2d(3, 8, 3, padding=1, key=jr.PRNGKey(51)),
        eqx.nn.ConvTranspose2d(8, 8, key=jr.PRNGKey(52), **transposed),
        eqx.nn.Conv2d(8, 4, 3, padding=1, key=jr.PRNGKey(53)),
    )
    w8 = lignax.convert(
        lignax.prepare(
            model,
            mxq.weight_plan(
                model, lignax.presets.w8_per_channel, min_in_features=1, allow_conv=True
            ),
        )
    )
    assert isinstance(w8.up.weight, lignax.QArray)
    plan = mxq.activation_plan(
        w8, lignax.presets.a8_static_per_tensor, include_conv_outputs=True
    )
    assert {"up.quantizer", "up.output_quantizer"} <= {s.path for s in plan.sites}
    cal_x = jr.normal(jr.PRNGKey(54), (4, 3, 8, 8))
    w8a8, _ = mxq.calibrate_activations(
        w8,
        plan,
        _upsample_batch,
        [(cal_x,)],
        mode="static",
        align_biases=align_biases,
    )
    return w8a8


_TRANSPOSED_CASES: dict[str, dict[str, Any]] = {
    "even_kernel": {"kernel_size": 4, "stride": 2, "padding": 1},
    "output_padding": {
        "kernel_size": 3,
        "stride": 2,
        "padding": 1,
        "output_padding": 1,
    },
    "grouped_dilated": {
        "kernel_size": 3,
        "stride": (2, 3),
        "padding": ((0, 1), (2, 0)),
        "dilation": 2,
        "groups": 4,
    },
    "unit_stride": {"kernel_size": 3, "stride": 1, "padding": 1},
}


def test_zero_insertion_matches_interior_padding():
    x = jr.normal(jr.PRNGKey(55), (3, 4, 5))
    expected = jax.lax.pad(x, 0.0, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
    assert jnp.array_equal(_insert_zeros(x, (2, 3)), expected)
    assert _insert_zeros(x, (1, 1)) is x


@pytest.mark.parametrize("case", sorted(_TRANSPOSED_CASES))
def test_ort_cpu_form_of_a_transposed_convolution_keeps_its_values(case: str):
    w8a8 = _quantized_upsampler(**_TRANSPOSED_CASES[case])
    rewritten = _integer_transposed_convolutions(w8a8)
    assert isinstance(w8a8.up.layer, eqx.nn.ConvTranspose)
    assert isinstance(rewritten.up.layer, eqx.nn.Conv)
    assert jnp.array_equal(
        rewritten.up.layer.weight.values, w8a8.up.layer.weight.values
    )
    x = jr.normal(jr.PRNGKey(56), (2, 3, 8, 8))
    expected = _upsample_batch(resolve_unwrapped(w8a8), x)
    actual = _upsample_batch(resolve_unwrapped(rewritten), x)
    assert actual.shape == expected.shape
    assert jnp.allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "kept",
    [
        {"kernel_size": 2, "stride": 2, "padding": "SAME"},
        {"kernel_size": 2, "stride": 2, "padding": 2},
    ],
    ids=["same_padding", "cropping_padding"],
)
def test_ort_cpu_form_leaves_other_transposed_convolutions_alone(kept: dict[str, Any]):
    w8a8 = _quantized_upsampler(**kept)
    assert _integer_transposed_convolutions(w8a8).up is w8a8.up


@requires_qdq_plugins
@pytest.mark.parametrize("case", sorted(_TRANSPOSED_CASES))
def test_transposed_convolution_runs_on_an_integer_kernel_in_the_ort_cpu_profile(
    case: str,
):
    w8a8 = _quantized_upsampler(**_TRANSPOSED_CASES[case])
    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 3, 8, 8)), dtype=np.float32),)
        for seed, rows in ((57, 2), (58, 3))
    ]

    def kernels(profile: str) -> tuple[dict[str, int], dict[str, int]]:
        proto = mxonnx.export_onnx(
            w8a8,
            _upsample_batch,
            inputs=[jax.ShapeDtypeStruct(("B", 3, 8, 8), jnp.float32)],
            profile=profile,
            opset=21,
        )
        report = mxonnx.verify_onnx(proto, w8a8, _upsample_batch, batches)
        return report.fused_quant_ops, report.float_kernel_ops

    # ONNX Runtime has no integer ConvTranspose, so only the convolution form fuses. With a
    # stride of one the layer already exports as a Conv, which fuses under neither profile
    # unless it is written as one.
    float_form = "Conv" if case == "unit_stride" else "ConvTranspose"
    assert kernels("ort_cpu") == ({"QLinearConv": 3}, {})
    assert kernels("onnx_qdq") == ({"QLinearConv": 2}, {float_form: 1})


@requires_qdq_plugins
def test_aligned_biases_make_integer_and_float_kernels_agree():
    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, 3, 8, 8)), dtype=np.float32),)
        for seed, rows in ((59, 2), (60, 3))
    ]

    def integer_against_float_kernels(align_biases: bool) -> float:
        w8a8 = _quantized_upsampler(
            align_biases=align_biases, **_TRANSPOSED_CASES["even_kernel"]
        )
        proto = mxonnx.export_onnx(
            w8a8,
            _upsample_batch,
            inputs=[jax.ShapeDtypeStruct(("B", 3, 8, 8), jnp.float32)],
            profile="ort_cpu",
            opset=21,
        )
        # Off the grid the kernels disagree beyond the default tolerances.
        tolerances = {} if align_biases else {"atol": 5e-2, "rounding_margin": 0.0}
        report = mxonnx.verify_onnx(proto, w8a8, _upsample_batch, batches, **tolerances)
        assert report.fused_quant_ops == {"QLinearConv": 3}
        assert report.opt_on_vs_opt_off_rounding_batches == 0
        return max(stats.max_abs_diff for stats in report.opt_on_vs_opt_off)

    # QLinearConv rounds its bias to a multiple of `input scale * kernel scale`; the
    # float kernel of the unoptimized graph adds the bias as it is.
    assert integer_against_float_kernels(align_biases=True) < 1e-5
    assert integer_against_float_kernels(align_biases=False) > 1e-3


def _audio_attention(attn: AudioAttention, x: jax.Array) -> jax.Array:
    blocks = -(-x.shape[0] // attn.chunk_size)
    return attn(
        x,
        AudioRelPositionalEncoding(16, attn.context_size).table,
        jnp.ones((blocks, attn.chunk_size, attn.context_size), dtype=bool),
        inference=True,
    )


# (attention factory, unbatched forward, input shape, float products that remain)
_ATTENTION_EXPORT_CASES = {
    "windowed": (
        lambda key: WindowedAttention(16, 2, resolution=4, seq_len=16, key=key),
        lambda m, x: m(x, inference=True),
        (16, 16),
    ),
    "shsa": (lambda key: SHSA(16, 4, 8, key=key), lambda m, x: m(x), (16, 4, 4)),
    "shma": (
        lambda key: SHMA(16, num_heads=2, key=key),
        lambda m, x: m(x, inference=True),
        (16, 4, 4),
    ),
    "mmsa": (
        lambda key: MMSA(16, 2, key=key),
        lambda m, x: m(x, inference=True),
        (5, 16),
    ),
    "sqa": (
        lambda key: SQA(16, 2, key=key),
        lambda m, x: m(x[1:], x[:1], inference=True),
        (6, 16),
    ),
    "conv_attention": (
        lambda key: ConvAttention(16, att_kernel=3, att_stride=2, key=key),
        lambda m, x: m(x, inference=True),
        (16, 8, 8),
    ),
    "tabular_in_context": (
        lambda key: InContextAttention(16, 4, num_kv_heads_test=2, key=key),
        lambda m, x: m(x, 4, inference=True),
        (6, 16),
    ),
    "tabular_decoder": (
        lambda key: AttentionDecoder(3, 16, head_dim=8, num_heads=2, key=key),
        lambda m, x: m(x[:4], x[4:], jnp.array([0, 1, 2, 1]), 4, inference=True),
        (6, 16),
    ),
    "audio": (
        lambda key: AudioAttention(16, 2, chunk_size=4, context_left=3, key=key),
        _audio_attention,
        (8, 16),
    ),
}


@requires_qdq_plugins
@pytest.mark.parametrize("case", sorted(_ATTENTION_EXPORT_CASES))
def test_attention_products_run_on_integer_kernels(case: str):
    factory, unbatched, shape = _ATTENTION_EXPORT_CASES[case]

    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(lambda sample: unbatched(m, sample))(x)

    attention = factory(jr.PRNGKey(61))
    w8 = lignax.convert(
        lignax.prepare(
            attention,
            mxq.weight_plan(
                attention,
                lignax.presets.w8_per_channel,
                min_in_features=1,
                allow_conv=True,
            ),
        )
    )
    plan = mxq.activation_plan(
        w8, lignax.presets.a8_static_per_tensor, include_qkv_inputs=True
    )
    w8a8, _ = mxq.calibrate_activations(
        w8, plan, forward, [(jr.normal(jr.PRNGKey(62), (4, *shape)),)], mode="static"
    )
    proto = mxonnx.export_onnx(
        w8a8,
        forward,
        inputs=[jax.ShapeDtypeStruct(("B", *shape), jnp.float32)],
        profile="ort_cpu",
        opset=21,
    )
    batches = [
        (np.asarray(jr.normal(jr.PRNGKey(seed), (rows, *shape)), dtype=np.float32),)
        for seed, rows in ((63, 2), (64, 3))
    ]
    report = mxonnx.verify_onnx(proto, w8a8, forward, batches)
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
    assert not {"MatMul", "FusedMatMul", "Einsum"} & set(report.float_kernel_ops)
    # The query-key and the probability-value product, at least.
    assert (
        report.fused_quant_ops.get("MatMulIntegerToFloat", 0)
        + report.fused_quant_ops.get("QLinearMatMul", 0)
        >= 2
    )


@requires_qdq_plugins
def test_chunked_attention_inside_a_mapped_frame_loop_runs_on_integer_kernels():
    patches, frames = 18, 2
    tower = EmbeddingGemma2VisionTower(
        dim=16,
        out_dim=16,
        depth=1,
        intermediate_size=32,
        num_heads=2,
        head_dim=8,
        patch_size=2,
        pooling_kernel_size=3,
        position_embedding_size=16,
        # Two chunks per frame: the attention loop runs inside the frame loop.
        attention_chunk_size=patches // 2,
        key=jr.PRNGKey(71),
    )
    columns, rows = np.meshgrid(
        np.arange(6, dtype=np.int32), np.arange(3, dtype=np.int32), indexing="xy"
    )
    grid = np.stack((columns, rows), axis=-1).reshape(patches, 2)

    def forward(m: Any, pixel_values: jax.Array, position_ids: jax.Array):
        return jax.vmap(
            lambda p, q: EmbeddingGemma2._map_media_items(m, p, q, inference=True)
        )(pixel_values, position_ids)

    def batch(seed: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        pixels = jr.uniform(jr.PRNGKey(seed), (size, frames, patches, 12))
        return (
            np.asarray(pixels, dtype=np.float32),
            np.broadcast_to(grid, (size, frames, patches, 2)).copy(),
        )

    every_layer = {"include_head": True, "include_embeddings": True}
    w8 = lignax.convert(
        lignax.prepare(
            tower,
            mxq.weight_plan(
                tower, lignax.presets.w8_per_channel, min_in_features=1, **every_layer
            ),
        )
    )
    plan = mxq.activation_plan(
        w8,
        lignax.presets.a8_static_per_tensor,
        include_qkv_inputs=True,
        **every_layer,
    )
    w8a8, _ = mxq.calibrate_activations(
        w8, plan, forward, [batch(72, 4)], mode="static"
    )
    proto = mxonnx.export_onnx(
        w8a8,
        forward,
        inputs=[
            jax.ShapeDtypeStruct(("B", frames, patches, 12), jnp.float32),
            jax.ShapeDtypeStruct(("B", frames, patches, 2), jnp.int32),
        ],
        profile="ort_cpu",
        opset=21,
    )
    report = mxonnx.verify_onnx(proto, w8a8, forward, [batch(73, 2), batch(74, 3)])
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
    assert report.float_kernel_ops == {}
    # The query-key and the probability-value product of the one block.
    assert (
        report.fused_quant_ops.get("MatMulIntegerToFloat", 0)
        + report.fused_quant_ops.get("QLinearMatMul", 0)
        >= 2
    )


class _TwoReaders(eqx.Module):
    left: eqx.nn.Linear
    right: eqx.nn.Linear

    def __init__(self, key: jax.Array):
        k1, k2 = jr.split(key)
        self.left = eqx.nn.Linear(16, 8, use_bias=False, key=k1)
        self.right = eqx.nn.Linear(16, 8, use_bias=False, key=k2)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        # A token matrix makes both products MatMul. ONNX Runtime fuses a signed
        # activation into MatMulIntegerToFloat only while one operator reads it.
        return jnp.concatenate(
            [jax.vmap(self.left)(tokens), jax.vmap(self.right)(tokens)], axis=-1
        )


def _activation_zero_points(proto: Any) -> list[np.ndarray]:
    initializers = {init.name: init for init in proto.graph.initializer}
    constants = {
        node.output[0]: node.attribute[0].t
        for node in proto.graph.node
        if node.op_type == "Constant"
    }
    return [
        onnx.numpy_helper.to_array(
            initializers.get(node.input[2]) or constants[node.input[2]]
        )
        for node in proto.graph.node
        if node.op_type == "QuantizeLinear"
    ]


def _weight_codes_and_zero_points(proto: Any) -> dict[str, tuple[Any, Any]]:
    """Return the stored codes of each lifted ``QArray`` and the zero point they are read with."""
    initializers = {
        init.name: onnx.numpy_helper.to_array(init) for init in proto.graph.initializer
    }
    producers = {node.output[0]: node for node in proto.graph.node}
    weights = {}
    for node in proto.graph.node:
        if node.op_type != "DequantizeLinear":
            continue
        # The export transposes the codes of a kernel that a MatMul reads.
        source = node.input[0]
        while source in producers and producers[source].op_type == "Transpose":
            source = producers[source].input[0]
        if source.startswith("mx_q_"):
            weights[source] = (initializers[source], initializers[node.input[2]])
    return weights


@requires_qdq_plugins
def test_ort_cpu_profile_exports_unsigned_codes_on_the_same_grid():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return jax.vmap(m)(x)

    w8 = lignax.convert(
        lignax.prepare(
            _TwoReaders(jr.PRNGKey(21)),
            mxq.weight_plan(
                _TwoReaders(jr.PRNGKey(21)),
                lignax.presets.w8_per_channel,
                min_in_features=8,
            ),
        )
    )
    # One signed, symmetric quantizer whose result both products read.
    shared = lignax.StaticQuantizer.from_range(
        jnp.float32(-2.0), jnp.float32(2.0), lignax.presets.a8_static_per_tensor
    )
    assert shared.spec.encoding.format.signed and shared.zero_point is None
    model = ActQuantized(w8, shared)

    def export(profile: str) -> Any:
        return mxonnx.export_onnx(
            model,
            forward,
            inputs=[jax.ShapeDtypeStruct(("B", 3, 16), jnp.float32)],
            profile=profile,
            opset=21,
        )

    signed_proto = export("onnx_qdq")
    (signed_zero_point,) = _activation_zero_points(signed_proto)
    assert signed_zero_point.dtype == np.int8 and signed_zero_point == 0
    signed_weights = _weight_codes_and_zero_points(signed_proto)
    assert len(signed_weights) == 2

    proto = export("ort_cpu")
    (zero_point,) = _activation_zero_points(proto)
    assert zero_point.dtype == np.uint8 and zero_point == 128
    weights = _weight_codes_and_zero_points(proto)
    assert weights.keys() == signed_weights.keys()
    for name, (codes, weight_zero_point) in weights.items():
        signed_codes, signed_weight_zero_point = signed_weights[name]
        assert signed_codes.dtype == np.int8 and not signed_weight_zero_point.any()
        assert codes.dtype == weight_zero_point.dtype == np.uint8
        np.testing.assert_array_equal(codes, signed_codes.astype(np.int16) + 128)
        np.testing.assert_array_equal(weight_zero_point, 128)

    # Inputs beyond the calibrated range saturate at both ends of the code range.
    batches = [
        (
            np.asarray(
                3.0 * jr.normal(jr.PRNGKey(seed), (rows, 3, 16)), dtype=np.float32
            ),
        )
        for seed, rows in ((22, 2), (23, 5))
    ]
    assert all(batch.min() < -2.0 and batch.max() > 2.0 for (batch,) in batches)
    report = mxonnx.verify_onnx(proto, model, forward, batches, require_qdq_fusion=True)
    # The reference is the caller's signed model, so parity shows the grid is unchanged.
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4
    assert sum(report.fused_quant_ops.values()) == 2
    assert report.float_kernel_ops == {}


def test_unsigned_weight_codes_keep_the_values_and_a_shared_kernel_shared():
    kernel = lignax.quantize(
        jr.normal(jr.PRNGKey(31), (8, 16)), lignax.presets.w8_per_channel
    )
    four_bits = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.formats.get("int4"),
            scales=(lignax.ScaleLevel(lignax.per_channel_linear()),),
        ),
        range=lignax.absmax,
    )
    low_bit = lignax.quantize(jr.normal(jr.PRNGKey(32), (8, 16)), four_bits)
    model = {"first": kernel, "second": kernel, "low_bit": low_bit}

    unsigned = _unsigned_weight_codes(model)

    assert unsigned["first"].values.dtype == jnp.uint8
    np.testing.assert_array_equal(
        unsigned["first"].values, np.asarray(kernel.values, np.int16) + 128
    )
    np.testing.assert_array_equal(unsigned["first"].dequantize(), kernel.dequantize())
    # The export stores a kernel once per values array.
    assert unsigned["second"].values is unsigned["first"].values
    assert unsigned["low_bit"] is low_bit


@jax2onnx.onnx_function
class _FunctionProjection(eqx.Module):
    fc: eqx.nn.Linear

    def __call__(self, h: jax.Array) -> jax.Array:
        return jax.vmap(self.fc)(h)


class _BlockWithFunctionBody(eqx.Module):
    fc1: eqx.nn.Linear
    proj: _FunctionProjection

    def __init__(self, key: jax.Array):
        k1, k2 = jr.split(key)
        self.fc1 = eqx.nn.Linear(32, 16, key=k1)
        self.proj = _FunctionProjection(eqx.nn.Linear(16, 8, key=k2))

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj(jax.nn.gelu(jax.vmap(self.fc1)(x)))


@requires_qdq_plugins
def test_export_onnx_lowers_quantizers_inside_onnx_function_bodies():
    def forward(m: Any, x: jax.Array) -> jax.Array:
        return m(x)

    # Only fc1 is wide enough for quantized weights: an @onnx_function module
    # cannot read StateInput-lifted codes, but its input quantizer is static.
    w8a8 = _w8a8(
        _BlockWithFunctionBody(jr.PRNGKey(5)),
        forward,
        jr.normal(jr.PRNGKey(6), (4, 32)),
        min_in_features=32,
    )

    proto = mxonnx.export_onnx(
        w8a8,
        forward,
        inputs=[jax.ShapeDtypeStruct((2, 32), jnp.float32)],
        profile="onnx_qdq",
        opset=21,
    )

    # jax2onnx traces the body after forward() has returned. Outside the lowering
    # context the quantizer would decompose into Div, Round, and Where there.
    (function,) = proto.functions
    body_ops = [node.op_type for node in function.node]
    assert body_ops.count("QuantizeLinear") == 1
    assert body_ops.count("DequantizeLinear") == 1
    assert "Round" not in body_ops

    sample = np.asarray(jr.normal(jr.PRNGKey(7), (2, 32)), dtype=np.float32)
    report = mxonnx.verify_onnx(proto, w8a8, forward, [(sample,)])
    assert report.opt_off_vs_jax[0].max_abs_diff < 1e-4


def test_qdq_closed_jaxpr_contract_with_state_input_symbolic_batch_and_vmap():
    # Acceptance check #5A: verify Q/DQ primitive equations under StateInput-lifted QArray.values,
    # symbolic batch "B", and jax.vmap with zero constant-folding of weights and 0D/1D folded scales.
    model = _TinyLinearBlock(jr.PRNGKey(8))
    w8_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.absmax,
    )
    q_model = lignax.convert(
        lignax.prepare(model, mxq.weight_plan(model, w8_spec, min_in_features=8))
    )
    a_plan = mxq.activation_plan(
        q_model, lignax.presets.a8_static_per_tensor, asymmetry="auto"
    )
    cal_x = jr.normal(jr.PRNGKey(9), (4, 16))
    w8a8, _ = mxq.calibrate_activations(
        q_model, a_plan, lambda m, inp: jax.vmap(m)(inp), [(cal_x,)], mode="static"
    )

    b_sym = jax.export.symbolic_shape("B")[0]
    x_sym = jax.ShapeDtypeStruct((b_sym, 16), jnp.float32)

    # Lift QArray.values as traced arguments (mirroring jax2onnx StateInput lifting)
    w_fc1_vals = w8a8.fc1.layer.weight.values
    w_fc2_vals = w8a8.fc2.layer.weight.values

    def entry(w1_v, w2_v, x):
        m = eqx.tree_at(
            lambda t: (t.fc1.layer.weight.values, t.fc2.layer.weight.values),
            w8a8,
            (w1_v, w2_v),
        )
        with lignax.export_ops.lowering_context(mode="qdq"):
            resolved = mxq._resolve.resolve_unwrapped(m)
            return jax.vmap(resolved)(x)

    closed = jax.make_jaxpr(entry)(
        jax.ShapeDtypeStruct(w_fc1_vals.shape, w_fc1_vals.dtype),
        jax.ShapeDtypeStruct(w_fc2_vals.shape, w_fc2_vals.dtype),
        x_sym,
    )
    prims = [eqn.primitive.name for eqn in closed.jaxpr.eqns]
    assert prims.count("lignax.dequantize_linear") == 2
    assert prims.count("lignax.quantize_dequantize_linear") == 2
    # Scales must be folded constants (no spurious squeeze eqns feeding dequantize_linear)
    assert "squeeze" not in prims
    # Verify per-channel weight axis and per-tensor activation axis
    dq_eqns = [
        e for e in closed.jaxpr.eqns if e.primitive.name == "lignax.dequantize_linear"
    ]
    qdq_eqns = [
        e
        for e in closed.jaxpr.eqns
        if e.primitive.name == "lignax.quantize_dequantize_linear"
    ]
    assert all(e.params["axis"] == 0 for e in dq_eqns)
    assert all(e.params["axis"] is None for e in qdq_eqns)


def test_verify_onnx_counts_a_kernel_once_when_a_loop_runs_it_several_times():
    rng = np.random.default_rng(3)
    x_val = rng.standard_normal((3, 8)).astype(np.float32)
    w_q = rng.integers(-127, 128, (8, 8)).astype(np.int8)
    step = rng.standard_normal((8, 8)).astype(np.float32) * 0.3
    scale = np.float32(0.02)

    def loop_body(prefix: str, nodes: list[Any], result: str) -> Any:
        return helper.make_graph(
            nodes=[
                helper.make_node(
                    "Identity", [f"{prefix}_keep"], [f"{prefix}_keep_out"], name="keep"
                ),
                *nodes,
            ],
            name=prefix,
            inputs=[
                helper.make_tensor_value_info(f"{prefix}_trip", TensorProto.INT64, []),
                helper.make_tensor_value_info(f"{prefix}_keep", TensorProto.BOOL, []),
                helper.make_tensor_value_info(
                    f"{prefix}_state", TensorProto.FLOAT, ["B", 8]
                ),
            ],
            outputs=[
                helper.make_tensor_value_info(
                    f"{prefix}_keep_out", TensorProto.BOOL, []
                ),
                helper.make_tensor_value_info(result, TensorProto.FLOAT, ["B", 8]),
            ],
        )

    def inner_loop(prefix: str, state: str, result: str) -> Any:
        # Both inner bodies name their product alike, as bodies traced from one function do.
        product = helper.make_node(
            "MatMul", [f"{prefix}_state", "step"], [f"{prefix}_next"], name="product"
        )
        return helper.make_node(
            "Loop",
            ["inner_trips", "true", state],
            [result],
            body=loop_body(prefix, [product], f"{prefix}_next"),
            name=f"{prefix}_loop",
        )

    outer = loop_body(
        "outer",
        [
            inner_loop("first", "outer_state", "outer_mid"),
            inner_loop("second", "outer_mid", "outer_next"),
        ],
        "outer_next",
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "scale", "zp"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "scale", "zp"], ["w_dq"]),
            helper.make_node("MatMul", ["x_dq", "w_dq"], ["h"]),
            helper.make_node("Loop", ["outer_trips", "true", "h"], ["y"], body=outer),
        ],
        name="quantized_product_then_float_loops",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 8])],
        initializer=[
            helper.make_tensor("scale", TensorProto.FLOAT, [], [float(scale)]),
            helper.make_tensor("zp", TensorProto.INT8, [], [0]),
            helper.make_tensor("w_q", TensorProto.INT8, [8, 8], w_q.flatten().tolist()),
            helper.make_tensor(
                "step", TensorProto.FLOAT, [8, 8], step.flatten().tolist()
            ),
            helper.make_tensor("outer_trips", TensorProto.INT64, [], [2]),
            helper.make_tensor("inner_trips", TensorProto.INT64, [], [3]),
            helper.make_tensor("true", TensorProto.BOOL, [], [True]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10

    def reference(_m: Any, x: jax.Array) -> jax.Array:
        codes = jnp.clip(jnp.rint(x / scale), -128.0, 127.0)
        h = (codes * scale) @ (jnp.asarray(w_q, dtype=jnp.float32) * scale)
        for _ in range(2 * 2 * 3):
            h = h @ step
        return h

    report = mxonnx.verify_onnx(
        model, eqx.nn.Identity(), reference, [(x_val,), (x_val[:1],)]
    )
    assert sum(report.fused_quant_ops.values()) == 1
    # Two product nodes, each run six times.
    assert report.float_kernel_ops == {"MatMul": 2}


def test_verify_onnx_synthetic_qdq_fusion_telemetry_and_hygiene(tmp_path: Path):
    # Acceptance check #5B: synthetic onnx.helper Q/DQ W8A8 graph fuses to MatMulIntegerToFloat
    # (or QLinearMatMul), and W4A32 block-wise graph fuses to MatMulNBits on ORT CPU!
    rng = np.random.default_rng(12)
    x_val = rng.standard_normal((3, 16)).astype(np.float32)
    w_f32 = rng.standard_normal((16, 8)).astype(np.float32) * 0.25

    # 1. Synthetic W8A8 Q/DQ MatMul (opset 21): X -> Q -> DQ -> MatMul(DQ(W_int8)) -> Y
    x_scale = np.float32(np.max(np.abs(x_val)) / 127.0)
    x_zp = np.int8(0)
    w_scale = np.float32(np.max(np.abs(w_f32)) / 127.0)
    w_zp = np.int8(0)
    w_q = np.clip(np.rint(w_f32 / w_scale), -127, 127).astype(np.int8)

    w8a8_graph = helper.make_graph(
        nodes=[
            helper.make_node("QuantizeLinear", ["x", "x_scale", "x_zp"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "x_scale", "x_zp"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"]),
            helper.make_node("MatMul", ["x_dq", "w_dq"], ["y"]),
        ],
        name="synthetic_w8a8_qdq",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 16])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 8])],
        initializer=[
            helper.make_tensor("x_scale", TensorProto.FLOAT, [], [float(x_scale)]),
            helper.make_tensor("x_zp", TensorProto.INT8, [], [int(x_zp)]),
            helper.make_tensor(
                "w_q", TensorProto.INT8, [16, 8], w_q.flatten().tolist()
            ),
            helper.make_tensor("w_scale", TensorProto.FLOAT, [], [float(w_scale)]),
            helper.make_tensor("w_zp", TensorProto.INT8, [], [int(w_zp)]),
        ],
    )
    w8a8_model = helper.make_model(
        w8a8_graph, opset_imports=[helper.make_opsetid("", 21)]
    )
    w8a8_model.ir_version = 10

    def ref_w8a8(_m: Any, x: jax.Array) -> jax.Array:
        xq = jnp.clip(jnp.rint(x / x_scale), -128.0, 127.0) * x_scale
        wdq = jnp.asarray(w_q, dtype=jnp.float32) * w_scale
        return xq @ wdq

    dummy = eqx.nn.Identity()
    # Symbolic batch "B" with < 2 batches emits UserWarning
    with pytest.warns(UserWarning, match="symbolic batch"):
        rep_warn = mxonnx.verify_onnx(
            w8a8_model, dummy, ref_w8a8, [(x_val,)], require_qdq_fusion=True
        )
    assert rep_warn.raw_qdq_ops == {"DequantizeLinear": 2, "QuantizeLinear": 1}
    assert sum(rep_warn.fused_quant_ops.values()) >= 1
    assert any(
        op in rep_warn.fused_quant_ops
        for op in ("MatMulIntegerToFloat", "QLinearMatMul", "MatMulInteger", "QGemm")
    )

    # 2 batches suppresses symbolic batch warning
    rep_ok = mxonnx.verify_onnx(
        w8a8_model,
        dummy,
        ref_w8a8,
        [(x_val,), (x_val[:1],)],
        require_qdq_fusion=True,
    )
    assert rep_ok.batches_tested == 2
    assert rep_ok.float_kernel_ops == {}

    # A product with a float operand beside the quantized one is reported as a float kernel
    mixed_graph = helper.make_graph(
        nodes=[
            *w8a8_graph.node,
            helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_ref"]),
            helper.make_node("MatMul", ["x", "w_ref"], ["y_float"]),
        ],
        name="synthetic_mixed_kernels",
        inputs=list(w8a8_graph.input),
        outputs=[
            *w8a8_graph.output,
            helper.make_tensor_value_info("y_float", TensorProto.FLOAT, ["B", 8]),
        ],
        initializer=list(w8a8_graph.initializer),
    )
    mixed_model = helper.make_model(
        mixed_graph, opset_imports=[helper.make_opsetid("", 21)]
    )
    mixed_model.ir_version = 10

    def ref_mixed(_m: Any, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return ref_w8a8(_m, x), x @ (jnp.asarray(w_q, dtype=jnp.float32) * w_scale)

    rep_mixed = mxonnx.verify_onnx(
        mixed_model,
        dummy,
        ref_mixed,
        [(x_val,), (x_val[:1],)],
        require_qdq_fusion=True,
    )
    assert sum(rep_mixed.fused_quant_ops.values()) == 1
    assert rep_mixed.float_kernel_ops == {"MatMul": 1}

    # 2. Synthetic W4A32 block-wise MatMul (opset 21) -> MatMulNBits fusion on ORT CPU
    # K=32, N=16, block_size=16 -> W_int4 shape (32, 16), scale shape (2, 16) with axis=0, block_size=16
    x4 = rng.standard_normal((2, 32)).astype(np.float32)
    w4_f32 = rng.standard_normal((32, 16)).astype(np.float32) * 0.25
    w4_blocks = w4_f32.reshape(2, 16, 16)
    w4_scale = (np.max(np.abs(w4_blocks), axis=1) / 7.0).astype(np.float32)  # (2, 16)
    w4_q = (
        np.clip(np.rint(w4_blocks / w4_scale[:, None, :]), -8, 7)
        .astype(np.int8)
        .reshape(32, 16)
    )
    w4_zp = np.zeros((2, 16), dtype=np.int8)

    # Pack signed int4 values into ONNX INT4 TensorProto using onnx.helper.make_tensor
    w4_proto = helper.make_tensor(
        "w4_q", TensorProto.INT4, [32, 16], w4_q.flatten().tolist()
    )
    w4_zp_proto = helper.make_tensor(
        "w4_zp", TensorProto.INT4, [2, 16], w4_zp.flatten().tolist()
    )

    w4_graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "DequantizeLinear",
                ["w4_q", "w4_scale", "w4_zp"],
                ["w4_dq"],
                axis=0,
                block_size=16,
            ),
            helper.make_node("MatMul", ["x", "w4_dq"], ["y"]),
        ],
        name="synthetic_w4_block_qdq",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 32])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
        initializer=[
            w4_proto,
            helper.make_tensor(
                "w4_scale", TensorProto.FLOAT, [2, 16], w4_scale.flatten().tolist()
            ),
            w4_zp_proto,
        ],
    )
    w4_model = helper.make_model(w4_graph, opset_imports=[helper.make_opsetid("", 21)])
    w4_model.ir_version = 10

    def ref_w4(_m: Any, x: jax.Array) -> jax.Array:
        wdq = (
            jnp.asarray(w4_q.reshape(2, 16, 16), dtype=jnp.float32)
            * jnp.asarray(w4_scale[:, None, :], dtype=jnp.float32)
        ).reshape(32, 16)
        return x @ wdq

    rep_w4 = mxonnx.verify_onnx(
        w4_model, dummy, ref_w4, [(x4,)], require_qdq_fusion=True
    )
    assert "MatMulNBits" in rep_w4.fused_quant_ops

    # 3. Leaked PRNG op fails closed; require_qdq_fusion=True fails on pure-float graph
    leaked_graph = helper.make_graph(
        nodes=[helper.make_node("RandomNormalLike", ["x"], ["y"])],
        name="leaked_prng",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8])],
    )
    leaked_model = helper.make_model(
        leaked_graph, opset_imports=[helper.make_opsetid("", 18)]
    )
    with pytest.raises(ValueError, match="leaked"):
        mxonnx.verify_onnx(
            leaked_model, dummy, lambda _m, x: x, [(np.zeros((2, 8), np.float32),)]
        )

    float_proto = mxonnx.export_onnx(
        _TinyLinearBlock(jr.PRNGKey(13)),
        lambda m, x: jax.vmap(m)(x),
        inputs=[jax.ShapeDtypeStruct((2, 16), jnp.float32)],
        opset=18,
    )
    with pytest.raises(ValueError, match="fused 0"):
        mxonnx.verify_onnx(
            float_proto,
            _TinyLinearBlock(jr.PRNGKey(13)),
            lambda m, x: jax.vmap(m)(x),
            [(np.zeros((2, 16), np.float32),)],
            require_qdq_fusion=True,
        )

    # 4. Unnamed duplicate Q/DQ nodes across multiple batches are counted accurately per run,
    # and bare arrays in sample_batches are rejected with TypeError.
    s_t = helper.make_tensor("s", TensorProto.FLOAT, [], [0.1])
    zp_t = helper.make_tensor("zp", TensorProto.UINT8, [], [128])
    dup_graph = helper.make_graph(
        nodes=[
            helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["q1"]),
            helper.make_node("DequantizeLinear", ["q1", "s", "zp"], ["d1"]),
            helper.make_node("Relu", ["d1"], ["r1"]),
            helper.make_node("QuantizeLinear", ["r1", "s", "zp"], ["q2"]),
            helper.make_node("DequantizeLinear", ["q2", "s", "zp"], ["y"]),
        ],
        name="unnamed_dup_qdq",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        initializer=[s_t, zp_t],
    )
    dup_model = helper.make_model(
        dup_graph, opset_imports=[helper.make_opsetid("", 21)]
    )
    dup_model.ir_version = 10

    def ref_dup(_m: Any, x: jax.Array) -> jax.Array:
        d1 = (jnp.clip(jnp.rint(x / 0.1) + 128.0, 0.0, 255.0) - 128.0) * 0.1
        r1 = jax.nn.relu(d1)
        return (jnp.clip(jnp.rint(r1 / 0.1) + 128.0, 0.0, 255.0) - 128.0) * 0.1

    b1 = np.full((2, 4), 0.3, dtype=np.float32)
    b2 = np.full((2, 4), -0.2, dtype=np.float32)
    dup_rep = mxonnx.verify_onnx(dup_model, dummy, ref_dup, [(b1,), (b2,)])
    assert dup_rep.remaining_qdq_ops == {"DequantizeLinear": 2, "QuantizeLinear": 2}

    with pytest.raises(TypeError, match="tuple or list"):
        mxonnx.verify_onnx(dup_model, dummy, ref_dup, [b1])  # type: ignore[list-item]


def _near_tie_qdq_model() -> tuple[Any, np.ndarray, np.ndarray]:
    """Build ``x -> Q -> DQ -> y`` with step 0.5, and inputs away from and next to a boundary."""
    graph = helper.make_graph(
        nodes=[
            helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["codes"]),
            helper.make_node("DequantizeLinear", ["codes", "scale", "zero"], ["y"]),
        ],
        name="near_tie_qdq",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8])],
        initializer=[
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.5]),
            helper.make_tensor("zero", TensorProto.INT8, [], [0]),
        ],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    proto.ir_version = 10
    codes = np.asarray([[-4, -3, -1, 0, 1, 2, 3, 4], [4, 2, 0, -2, -4, 3, 1, -1]])
    inside = ((codes + 0.2) * 0.5).astype(np.float32)
    # Two values sit 2e-5 steps below the boundary between their code and the next one.
    near_tie = inside.copy()
    near_tie[0, 2] = np.float32((-1 + 0.5 - 2e-5) * 0.5)
    near_tie[1, 5] = np.float32((3 + 0.5 - 2e-5) * 0.5)
    return proto, inside, near_tie


def test_verify_onnx_accepts_only_differences_within_the_rounding_envelope(
    tmp_path: Path,
):
    proto, inside, near_tie = _near_tie_qdq_model()
    dummy = eqx.nn.Identity()

    def reference(step: float, early: float) -> Any:
        """Quantize like the graph, rounding ``early`` steps before each boundary."""

        def fn(_m: Any, x: jax.Array) -> jax.Array:
            return jnp.clip(jnp.rint(x / 0.5 + early), -128.0, 127.0) * step

        return fn

    exact = mxonnx.verify_onnx(proto, dummy, reference(0.5, 0.0), [(near_tie,)])
    assert exact.rounding_margin == 1e-4
    assert exact.opt_off_vs_jax_rounding_batches == 0
    assert exact.opt_on_vs_opt_off_rounding_batches == 0

    # An evaluation that is 5e-5 steps off puts both near-tie values on the next code: one
    # whole step apart, on a batch whose other values agree.
    off_by_a_tie = reference(0.5, 5e-5)
    batches = [(inside,), (near_tie,)]
    accepted = mxonnx.verify_onnx(proto, dummy, off_by_a_tie, batches)
    assert accepted.opt_off_vs_jax[0].max_abs_diff == 0.5
    assert accepted.opt_off_vs_jax_rounding_batches == 1
    assert accepted.opt_on_vs_opt_off_rounding_batches == 0

    # The same holds for a model whose tensors live in an external file.
    external = tmp_path / "near_tie.onnx"
    big = onnx.ModelProto.FromString(proto.SerializeToString())
    big.graph.initializer.append(
        helper.make_tensor("unused", TensorProto.FLOAT, [1024], [0.0] * 1024)
    )
    onnx.save(
        big,
        str(external),
        save_as_external_data=True,
        location="near_tie.onnx.data",
        size_threshold=0,
    )
    from_file = mxonnx.verify_onnx(external, dummy, off_by_a_tie, batches)
    assert from_file.opt_off_vs_jax_rounding_batches == 1

    # A margin narrower than the 2e-5 steps to the boundary does not reach it; no margin
    # leaves the tolerances alone.
    for margin in (1e-5, 0.0):
        with pytest.raises(ValueError, match="Pass A .* parity failed"):
            mxonnx.verify_onnx(
                proto, dummy, off_by_a_tie, batches, rounding_margin=margin
            )
    with pytest.raises(ValueError, match="rounding_margin=1e-05"):
        mxonnx.verify_onnx(proto, dummy, off_by_a_tie, batches, rounding_margin=1e-5)

    # A wrong step is a defect. No value of `inside` is near a boundary, so nothing excuses
    # it there; next to the two near-tie values it is still far beyond what they explain.
    for wrong_step, batch in ((0.55, inside), (2.0, near_tie)):
        with pytest.raises(ValueError, match="Pass A .* parity failed"):
            mxonnx.verify_onnx(proto, dummy, reference(wrong_step, 0.0), [(batch,)])

    for invalid in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rounding_margin"):
            mxonnx.verify_onnx(
                proto, dummy, reference(0.5, 0.0), batches, rounding_margin=invalid
            )


def test_rounding_shift_follows_scale_axes_and_nested_graphs():
    scale = np.asarray([0.5, 0.25, 1.0], dtype=np.float32)
    branch = helper.make_graph(
        nodes=[
            helper.make_node("QuantizeLinear", ["per_axis", "s", "z"], ["inner_q"]),
            helper.make_node("DequantizeLinear", ["inner_q", "s", "z"], ["inner"]),
        ],
        name="branch",
        inputs=[],
        outputs=[helper.make_tensor_value_info("inner", TensorProto.FLOAT, [2, 3, 2])],
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "QuantizeLinear", ["x", "scales", "zeros"], ["x_q"], axis=1
            ),
            helper.make_node(
                "DequantizeLinear", ["x_q", "scales", "zeros"], ["per_axis"], axis=1
            ),
            helper.make_node(
                "If", ["flag"], ["y"], then_branch=branch, else_branch=branch
            ),
        ],
        name="axes_and_branches",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 2])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 2])],
        initializer=[
            helper.make_tensor("scales", TensorProto.FLOAT, [3], scale.tolist()),
            helper.make_tensor("zeros", TensorProto.INT8, [3], [0, 0, 0]),
            helper.make_tensor("s", TensorProto.FLOAT, [], [0.125]),
            helper.make_tensor("z", TensorProto.INT8, [], [0]),
            helper.make_tensor("flag", TensorProto.BOOL, [], [True]),
        ],
        value_info=[
            helper.make_tensor_value_info("per_axis", TensorProto.FLOAT, [2, 3, 2])
        ],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    proto.ir_version = 10
    onnx.checker.check_model(proto, full_check=True)

    def quantize(x: np.ndarray, step: np.ndarray, steps: float) -> np.ndarray:
        shifted = x.astype(np.float64) + steps * step
        return np.clip(np.rint(shifted / step), -128, 127) * step

    x = np.random.default_rng(7).uniform(-3, 3, (2, 3, 2)).astype(np.float32)
    for steps in (0.3, -0.3):
        shifted, count = shift_rounding_boundaries(proto, steps)
        # Both branches hold a quantizer of their own.
        assert count == 3
        onnx.checker.check_model(shifted, full_check=True)
        session = ort.InferenceSession(
            shifted.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        (actual,) = session.run(None, {"x": x})
        per_axis = quantize(x, scale.astype(np.float64)[None, :, None], steps)
        expected = quantize(per_axis, np.float64(0.125), steps)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    # The caller's model is not modified.
    assert [node.op_type for node in proto.graph.node] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "If",
    ]

    untyped = onnx.ModelProto.FromString(proto.SerializeToString())
    del untyped.graph.value_info[:]
    _, typed_only = shift_rounding_boundaries(untyped, 0.3)
    # Without a stated type for `per_axis`, the nested quantizers keep their boundaries.
    assert typed_only == 1


def test_loaded_checkpoint_runs_in_onnx_runtime_with_integer_weights(tmp_path: Path):
    model, call, (image,) = random_model_case("vit")
    model = eqx.nn.inference_mode(model)
    batch = jnp.stack([image, 2 * image])

    @eqx.filter_jit
    def _features(model: eqx.Module, x: jax.Array) -> tuple[jax.Array, ...]:
        return tuple(jax.tree.leaves(jax.vmap(partial(call, model))(x)))

    quantized, _ = mxq.quantize_ptq(
        model,
        _features,
        [batch],
        weights=mxq.WeightPTQConfig(
            lignax.presets.w8_per_channel,
            method="rtn",
            bias_correction=False,
            min_in_features=1,
        ),
        activations=lignax.presets.a8_static_per_tensor,
    )
    path = save_model(tmp_path / "vit", quantized, {})
    loaded = load_weights(model, path=path)
    exported = mxonnx.export_onnx(
        loaded, _features, inputs=[jax.ShapeDtypeStruct(batch.shape, batch.dtype)]
    )
    codes = [
        tuple(array.dims)
        for array in exported.graph.initializer
        if array.data_type == TensorProto.INT8 and len(array.dims) == 2
    ]
    shapes = [
        node_at(quantized, name).logical_shape for name in weight_formats(quantized)
    ]
    assert sorted(codes) == sorted(shapes)
    report = mxonnx.verify_onnx(exported, loaded, _features, [(np.asarray(batch),)])
    assert all(output.max_abs_diff < 1e-3 for output in report.opt_off_vs_jax)


def test_onnx_compute_layer_fail_closed_and_strip_compute_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lignax.compute as lc

    from meristax.core.layers import ComputeLinear

    blk = _TinyLinearBlock(jr.PRNGKey(80))
    plan = mxq.compute_plan(
        blk,
        lc.presets.fp8_rowwise,
        min_in_features=8,
        min_out_features=8,
        include_head=True,
    )
    comp_blk = mxq.prepare_compute(blk, plan, backend="emulated")

    # 1) Float ComputeLinear -> single compute_layer issue per compute layer
    report = mxonnx.validate_onnx_profile(comp_blk, profile="onnx_qdq")
    assert not report.ok
    assert {issue.code for issue in report.issues} == {"compute_layer"}
    assert {issue.path for issue in report.issues} == {"fc1", "fc2"}

    # 2) Float LoRALinear(ComputeLinear) -> compute_layer only (no spurious unmerged_peft)
    lora_comp = apply_lora(
        comp_blk,
        LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(81),
    )
    lora_report = mxonnx.validate_onnx_profile(lora_comp, profile="onnx_qdq")
    assert not lora_report.ok
    assert {issue.code for issue in lora_report.issues} == {"compute_layer"}

    # 3) QArray ComputeLinear -> early return avoids secondary ort_cpu / qdq issues
    q_w = lignax.quantize(
        blk.fc1.weight.astype(jnp.bfloat16),
        lignax.presets.nvfp4_2d,
        compute_dtype=jnp.bfloat16,
    )
    q_comp = ComputeLinear(q_w, None, policy=lc.presets.nvfp4, backend="emulated")
    q_report = mxonnx.validate_onnx_profile(q_comp, profile="ort_cpu")
    assert not q_report.ok
    assert [issue.code for issue in q_report.issues] == ["compute_layer"]

    # 4) verify_onnx rejects compute models BEFORE importing onnx / onnxruntime
    from meristax.onnx import _verify

    def _boom():
        raise AssertionError("_import_verify_deps must not run for compute models")

    monkeypatch.setattr(_verify, "_import_verify_deps", _boom)
    with pytest.raises(ValueError, match="strip_compute"):
        mxonnx.verify_onnx(
            "unused.onnx",
            comp_blk,
            lambda m, x: jax.vmap(m)(x),
            [(np.zeros((2, 16), dtype=np.float32),)],
        )

    # 5) strip_compute restores plain float export + verification cleanly
    monkeypatch.undo()
    stripped = mxq.strip_compute(comp_blk)
    x = jr.normal(jr.PRNGKey(82), (2, 16), dtype=jnp.float32)
    proto = mxonnx.export_onnx(
        stripped,
        lambda m, z: jax.vmap(m)(z),
        inputs=[jax.ShapeDtypeStruct(x.shape, x.dtype)],
    )
    verify_rep = mxonnx.verify_onnx(
        proto,
        stripped,
        lambda m, z: jax.vmap(m)(z),
        [(np.asarray(x),)],
    )
    assert all(stat.max_abs_diff < 1e-4 for stat in verify_rep.opt_off_vs_jax)
