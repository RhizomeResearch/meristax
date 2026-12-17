"""Tests for host-streamed packed quantized safetensors checkpoints and Hub cards."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lignax
import lignax.compute as lc
import lignax.packing
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax import _hub
from meristax._io import canonical_json
from meristax._safetensors import (
    _host_array,
    read_safetensors_header,
    read_tensors,
    write_safetensors,
)
from meristax.core._quantize import has_compute_layers
from meristax.core.layers import ActQuantized, ComputeLinear
from meristax.core.tags import Path as TagPath
from meristax.finetune.peft.lora import LoRAConfig, apply_lora
from meristax.multimodal.models.embeddinggemma2.audio import (
    AudioAttention,
    AudioRelPositionalEncoding,
)
from meristax.registry import _MODEL_REGISTRY
from meristax.serialization import (
    CheckpointLimits,
    _aligned_cast,
    _PackedValuesProxy,
    _quantization_fingerprint,
    _WidenedZeroPointProxy,
    from_pretrained,
    from_pretrained_with_state,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.vision.models.vit import VisionTransformer


class _TinyMLP(eqx.Module):
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    cls_proj: eqx.nn.Linear

    def __init__(
        self,
        in_dim: int = 32,
        hidden_dim: int = 32,
        out_dim: int = 10,
        *,
        key: jax.Array,
    ) -> None:
        k1, k2, k3 = jr.split(key, 3)
        self.fc1 = eqx.nn.Linear(in_dim, hidden_dim, key=k1)
        self.fc2 = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        self.cls_proj = eqx.nn.Linear(hidden_dim, out_dim, key=k3)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.cls_proj(jax.nn.gelu(self.fc2(jax.nn.gelu(self.fc1(x)))))


class _CustomTaggedMLP(_TinyMLP):
    def parameter_tags(self, path: TagPath, leaf: Any) -> tuple[str, ...]:
        del leaf
        if path and path[0] == "cls_proj":
            return ("head",)
        return ()


class _StatefulTinyNet(eqx.Module):
    fc1: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    head: eqx.nn.Linear

    def __init__(self, dim: int = 32, out_dim: int = 8, *, key: jax.Array) -> None:
        k1, k2 = jr.split(key)
        self.fc1 = eqx.nn.Linear(dim, dim, key=k1)
        self.norm = eqx.nn.BatchNorm(dim, axis_name="batch", mode="batch")
        self.head = eqx.nn.Linear(dim, out_dim, key=k2)

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, *, inference: bool = True
    ) -> tuple[jax.Array, eqx.nn.State]:
        h = self.fc1(x)
        h, state = self.norm(h, state, inference=inference)
        return self.head(h), state


def _rebind_checkpoint_files(
    ckpt_dir: Path,
    *,
    config_mutator: Any | None = None,
    tensor_mutator: Any | None = None,
) -> None:
    """Rewrite config.json and model.safetensors while keeping config_sha256 & signatures valid."""
    config_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.safetensors"
    config = json.loads(config_path.read_bytes())
    if config_mutator is not None:
        config = config_mutator(config)
    config_bytes = canonical_json(config, label="config")
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()

    header = read_safetensors_header(weights_path, CheckpointLimits(), label="test")
    raw_tensors = read_tensors(
        weights_path, header, lambda _name, arr: arr.copy(), label="test"
    )
    if tensor_mutator is not None:
        raw_tensors = tensor_mutator(raw_tensors)

    payload = json.dumps(
        sorted((name, list(arr.shape)) for name, arr in raw_tensors.items()),
        separators=(",", ":"),
    )
    sig = f"sha256:{hashlib.sha256(payload.encode()).hexdigest()}"
    metadata = dict(header.metadata)
    metadata["config_sha256"] = config_sha256
    metadata["model_signature"] = sig

    config_path.write_bytes(config_bytes)
    write_safetensors(weights_path, raw_tensors, metadata)


def _channel_qspec(fmt: Any, *, symmetric: bool = True) -> lignax.QSpec:
    return lignax.QSpec(
        encoding=lignax.Encoding(
            format=fmt,
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Channel((-1,)),
                    scale_dtype="float32",
                    symmetric=symmetric,
                ),
            ),
        ),
        range=lignax.AbsMax() if symmetric else lignax.MinMax(),
    )


def _quantize_single_weight(module: eqx.Module, spec: lignax.QSpec) -> Any:
    return lignax.convert(
        lignax.prepare(
            module, lignax.QuantPlan(rules=(lignax.Rule(pattern="weight", spec=spec),))
        )
    )


def _assert_qarrays_exact(actual: Any, expected: Any) -> None:
    leaves_a, treedef_a = jtu.tree_flatten(actual)
    leaves_e, treedef_e = jtu.tree_flatten(expected)
    assert treedef_a == treedef_e
    for a, e in zip(leaves_a, leaves_e, strict=True):
        if eqx.is_array(a) and eqx.is_array(e):
            assert a.dtype == e.dtype
            assert a.shape == e.shape
            np.testing.assert_array_equal(np.asarray(a), np.asarray(e))


def test_fixed_code_export_round_trips_without_requantizing(tmp_path: Path):
    base = eqx.nn.Linear(32, 8, key=jr.key(3))
    spec = _channel_qspec(lignax.IntFormat(bits=4, signed=True))
    weight = lignax.quantize(base.weight, spec)
    model = eqx.tree_at(lambda m: m.weight, base, weight)
    tuning = mxq.prepare_fixed_codes(model)
    with pytest.raises(ValueError, match="freeze_codes"):
        save_model(tmp_path / "training", tuning, {})
    updated = eqx.tree_at(lambda m: m.weight.scale, tuning, weight.scale * 1.17)
    deployed = mxq.freeze_codes(updated)
    path = save_model(tmp_path / "deployed", deployed, {})
    loaded = load_weights(base, path=path)
    assert jnp.array_equal(loaded.weight.values, weight.values)
    assert jnp.array_equal(loaded.weight.scale, weight.scale * 1.17)
    assert jnp.allclose(loaded.weight.dequantize(), weight.dequantize() * 1.17)


def test_host_codec_bit_identity_alignment_and_float_checkpoints_untouched(
    tmp_path: Path,
) -> None:
    # 1. Pure-NumPy host pack/unpack bit-identity vs lignax.pack_tree / unpack_tree + 64B alignment
    k = jr.PRNGKey(0)
    for fmt, shape in [
        (lignax.formats.get("nf4"), (16, 32)),
        (lignax.formats.get("nf4"), (15, 17)),  # pad_last = 1
        (lignax.IntFormat(bits=4, signed=True), (12, 19)),  # pad_last = 1
        (lignax.IntFormat(bits=2, signed=True), (8, 17)),  # pad_last = 3
        (lignax.formats.get("fp4_e2m1fn"), (16, 32)),
    ]:
        spec = _channel_qspec(fmt, symmetric=True)
        w = jr.normal(k, shape)
        qa = lignax.quantize(w, spec)
        packed_ref = lignax.pack_tree(qa)

        proxy = _PackedValuesProxy(
            array=qa.values,
            fmt=fmt,
            layout=spec.encoding.layout(shape, "float32", packed=True),
        )
        (host_packed,) = proxy.to_host_chunks()
        assert host_packed.dtype == np.uint8
        assert host_packed.shape == tuple(packed_ref.values.shape)
        np.testing.assert_array_equal(host_packed, np.asarray(packed_ref.values))

        unpacked_host = lignax.packing.unpack_values_host(
            host_packed, fmt, packed_ref.pad_last, align_bytes=64
        )
        assert unpacked_host.ctypes.data % 64 == 0
        unpacked_ref = lignax.unpack_tree(packed_ref)
        np.testing.assert_array_equal(unpacked_host, np.asarray(unpacked_ref.values))

    # 1b. 0-D scalar host extraction, widening proxy, and aligned cast preserve shape ()
    z0_i4 = jnp.array(3, dtype=jnp.int4)
    assert _host_array(z0_i4).shape == ()
    zp_proxy = _WidenedZeroPointProxy(array=z0_i4, shape=(), dtype=np.dtype(np.int8))
    (zp_host,) = zp_proxy.to_host_chunks()
    assert zp_host.shape == () and zp_host.dtype == np.int8
    zp_back = _aligned_cast(zp_host, np.dtype(jnp.int4))
    assert zp_back.shape == () and zp_back.dtype == np.dtype(jnp.int4)
    assert int(zp_back) == 3

    # 2. Byte-identical float checkpoints, no "quantization" key, and zero lignax imports
    model = _TinyMLP(key=jr.PRNGKey(1))
    d1 = save_model(tmp_path / "f1", model, {})
    d2 = save_model(tmp_path / "f2", model, {})
    assert (d1 / "config.json").read_bytes() == (d2 / "config.json").read_bytes()
    assert (d1 / "model.safetensors").read_bytes() == (
        d2 / "model.safetensors"
    ).read_bytes()
    cfg = json.loads((d1 / "config.json").read_bytes())
    assert "quantization" not in cfg
    assert inspect_checkpoint(d1).quantization is None

    # Subprocess check: pure-float save/inspect/load(dtype=bfloat16) never imports lignax
    script = f"""
import sys
import jax.numpy as jnp
import jax.random as jr
from meristax.serialization import save_model, load_weights, inspect_checkpoint
from meristax.vision.models.vit import VisionTransformer

m = VisionTransformer(img_size=16, in_channels=3, dim=16, patch_size=8, num_heads=2, depths=[1], num_classes=4, key=jr.PRNGKey(0))
p = save_model({str(tmp_path / "lazy_float")!r}, m, {{"img_size": 16, "in_channels": 3, "dim": 16, "patch_size": 8, "num_heads": 2, "depths": [1], "num_classes": 4}})
info = inspect_checkpoint(p, model=m)
assert info.quantization is None
loaded = load_weights(m, path=p, dtype=jnp.bfloat16)
assert "lignax" not in sys.modules, f"lignax unexpectedly imported!"
"""
    res = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("nf4", lignax.presets.make_nf4(block_size=16)),
        ("int4_sym", lignax.presets.w4_per_channel),
        (
            "int4_asym_signed",
            _channel_qspec(lignax.IntFormat(bits=4, signed=True), symmetric=False),
        ),
        (
            "int4_asym_unsigned",
            _channel_qspec(lignax.IntFormat(bits=4, signed=False), symmetric=False),
        ),
        (
            "int3_asym",
            _channel_qspec(lignax.IntFormat(bits=3, signed=True), symmetric=False),
        ),
        (
            "uint2_asym",
            _channel_qspec(lignax.IntFormat(bits=2, signed=False), symmetric=False),
        ),
        (
            "int2_asym",
            _channel_qspec(lignax.IntFormat(bits=2, signed=True), symmetric=False),
        ),
        ("int5", _channel_qspec(lignax.IntFormat(bits=5, signed=True), symmetric=True)),
        (
            "int6",
            _channel_qspec(lignax.IntFormat(bits=6, signed=True), symmetric=False),
        ),
        ("int7", _channel_qspec(lignax.IntFormat(bits=7, signed=True), symmetric=True)),
        ("int8", lignax.presets.w8_per_channel),
        ("fp8", _channel_qspec(lignax.formats.get("fp8_e4m3fn"), symmetric=True)),
        ("mxfp8", lignax.presets.mxfp8),
        ("mxfp4", lignax.presets.mxfp4),
        ("nvfp4", lignax.presets.nvfp4),
    ],
)
def test_quantized_checkpoint_exact_roundtrip_all_formats(
    tmp_path: Path, name: str, spec: lignax.QSpec
) -> None:
    model = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=8, key=jr.PRNGKey(2))
    plan = mxq.weight_plan(model, spec, min_in_features=16)
    q_model = lignax.convert(lignax.prepare(model, plan))

    ckpt = save_model(tmp_path / name, q_model, {})

    # inspect_checkpoint with model=None, float model, and pre-quantized model
    info_none = inspect_checkpoint(ckpt)
    assert info_none.quantization is not None
    assert info_none.quantization["schema_version"] == 1
    info_float = inspect_checkpoint(ckpt, model=model)
    assert info_float.quantization == info_none.quantization
    info_quant = inspect_checkpoint(ckpt, model=q_model)
    assert info_quant.quantization == info_none.quantization

    # Load into float template and into pre-quantized model
    loaded_from_float = load_weights(model, path=ckpt, inference_mode=False)
    loaded_from_quant = load_weights(q_model, path=ckpt, inference_mode=False)
    _assert_qarrays_exact(loaded_from_float, q_model)
    _assert_qarrays_exact(loaded_from_quant, q_model)

    # Forward equivalence under call_resolved
    x = jr.normal(jr.PRNGKey(9), (32,))
    y_ref = mxq.call_resolved(q_model, lambda m: m(x))
    y_loaded = mxq.call_resolved(loaded_from_float, lambda m: m(x))
    assert jnp.allclose(y_ref, y_loaded, atol=0.0)


def test_quantized_checkpoint_sharded_stateful_from_pretrained_and_model_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Registered ViT via from_pretrained + sharded checkpoint
    vit_cfg = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": 4,
        "depths": [2],
        "num_classes": 4,
    }
    vit = VisionTransformer(**vit_cfg, key=jr.PRNGKey(3))
    nf4 = lignax.presets.make_nf4(block_size=16)
    q_vit = lignax.convert(
        lignax.prepare(vit, mxq.weight_plan(vit, nf4, min_in_features=16))
    )
    sharded_dir = save_model(
        tmp_path / "vit_sharded", q_vit, vit_cfg, max_shard_bytes=1024
    )
    assert (sharded_dir / "model.safetensors.index.json").is_file()
    info = inspect_checkpoint(sharded_dir)
    assert len(info.weight_files) > 1
    assert info.quantization is not None

    loaded_vit = from_pretrained(sharded_dir, inference_mode=False)
    _assert_qarrays_exact(loaded_vit, q_vit)

    # Model card for stateless quantized checkpoint
    cfg_stateless = json.loads((sharded_dir / "config.json").read_bytes())
    card_stateless = _hub.render_model_card("org/qvit", cfg_stateless, None)
    assert "- quantized" in card_stateless
    assert "meristax.quantize.call_resolved(loaded" in card_stateless

    # 2. Stateful model round-trip via load_weights AND from_pretrained_with_state + model card
    monkeypatch.setitem(
        _MODEL_REGISTRY, "_test_stateful_quant", {"vision": _StatefulTinyNet}
    )
    net, state = eqx.nn.make_with_state(_StatefulTinyNet)(
        dim=32, out_dim=8, key=jr.PRNGKey(4)
    )
    q_net = lignax.convert(
        lignax.prepare(net, mxq.weight_plan(net, nf4, min_in_features=16))
    )
    state_ckpt = save_model(
        tmp_path / "stateful", q_net, {"dim": 32, "out_dim": 8}, state=state
    )
    loaded_net, loaded_state = load_weights(
        net, path=state_ckpt, state=state, inference_mode=False
    )
    _assert_qarrays_exact(loaded_net, q_net)
    _assert_qarrays_exact(loaded_state, state)

    pre_net, pre_state = from_pretrained_with_state(state_ckpt, inference_mode=False)
    _assert_qarrays_exact(pre_net, q_net)
    _assert_qarrays_exact(pre_state, state)

    pre_bf16, _ = from_pretrained_with_state(
        state_ckpt,
        dtype=jnp.bfloat16,
        out_dim=4,
        ignore_mismatched_head=True,
        inference_mode=False,
    )
    assert isinstance(pre_bf16.fc1.weight, lignax.QArray)
    assert pre_bf16.fc1.weight.compute_dtype == "bfloat16"
    assert pre_bf16.fc1.weight.scale.dtype == jnp.float32
    assert pre_bf16.head.weight.shape == (4, 32)
    assert pre_bf16.head.weight.dtype == jnp.bfloat16

    # 3. Odd last-dimension sub-byte (pad_last > 0) full checkpoint round-trip
    odd_lin = eqx.nn.Linear(19, 13, key=jr.PRNGKey(44))
    q_odd = _quantize_single_weight(
        odd_lin, _channel_qspec(lignax.IntFormat(bits=2, signed=True), symmetric=False)
    )
    odd_ckpt = save_model(tmp_path / "odd_pad", q_odd, {})
    _assert_qarrays_exact(
        load_weights(odd_lin, path=odd_ckpt, inference_mode=False), q_odd
    )

    # 4. Non-quantized model holding PEFT wrappers remains saveable via save_model
    float_lora = apply_lora(
        odd_lin,
        LoRAConfig(rank=2, target=mxft.TargetSpec(include=("weight",))),
        key=jr.PRNGKey(45),
    )
    float_peft_ckpt = save_model(tmp_path / "float_peft", float_lora, {})
    _assert_qarrays_exact(
        load_weights(float_lora, path=float_peft_ckpt, inference_mode=False), float_lora
    )

    cfg_stateful = json.loads((state_ckpt / "config.json").read_bytes())
    card_stateful = _hub.render_model_card("org/qstateful", cfg_stateful, None)
    assert "- quantized" in card_stateful
    assert "model, state = meristax.from_pretrained_with_state(" in card_stateful
    assert "meristax.quantize.call_resolved(model" in card_stateful


def test_quantized_checkpoint_replicated_sharding(tmp_path: Path) -> None:
    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    sharding = NamedSharding(mesh, PartitionSpec())

    vit_cfg = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": 4,
        "depths": [1],
        "num_classes": 4,
    }
    vit = VisionTransformer(**vit_cfg, key=jr.PRNGKey(5))
    spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Block(axis=-1, size=16),
                    scale_dtype="float32",
                    symmetric=False,
                ),
            ),
        ),
        range=lignax.MinMax(),
    )
    q_vit = lignax.convert(
        lignax.prepare(vit, mxq.weight_plan(vit, spec, min_in_features=16))
    )
    ckpt = save_model(tmp_path / "sharded_mesh", q_vit, vit_cfg)

    loaded = from_pretrained(ckpt, device=sharding, inference_mode=False)
    for leaf in jtu.tree_leaves(loaded):
        if eqx.is_array(leaf):
            assert leaf.sharding == sharding
    _assert_qarrays_exact(loaded, q_vit)


def test_quantized_checkpoint_resized_head_with_custom_and_shape_taggers(
    tmp_path: Path,
) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base_10 = _CustomTaggedMLP(out_dim=10, key=jr.PRNGKey(10))
    # Quantize EVERYTHING including cls_proj so the quantized head must be pruned on resize
    plan_all = lignax.QuantPlan(
        rules=(lignax.Rule(pattern="**.weight", spec=nf4),),
    )
    q_10 = lignax.convert(lignax.prepare(base_10, plan_all))
    ckpt = save_model(tmp_path / "tagged_head", q_10, {})

    # 1. Resized float head (out_dim=4): fails without ignore_mismatched_head, succeeds with it
    base_4 = _CustomTaggedMLP(out_dim=4, key=jr.PRNGKey(11))
    with pytest.raises(ValueError, match="ignore_mismatched_head=True"):
        load_weights(base_4, path=ckpt, strict=True, ignore_mismatched_head=False)

    loaded_4 = load_weights(
        base_4,
        path=ckpt,
        strict=True,
        ignore_mismatched_head=True,
        inference_mode=False,
    )
    assert isinstance(loaded_4.fc1.weight, lignax.QArray)
    assert isinstance(loaded_4.cls_proj.weight, jax.Array)
    assert loaded_4.cls_proj.weight.shape == (4, 32)
    np.testing.assert_array_equal(
        np.asarray(loaded_4.cls_proj.weight), np.asarray(base_4.cls_proj.weight)
    )

    # 2. Resized pre-quantized head with custom tagger + ignore_mismatched_head=True
    q_4 = lignax.convert(lignax.prepare(base_4, plan_all))
    loaded_q4 = load_weights(
        q_4, path=ckpt, strict=True, ignore_mismatched_head=True, inference_mode=False
    )
    assert isinstance(loaded_q4.cls_proj.weight, lignax.QArray)
    assert loaded_q4.cls_proj.weight.logical_shape == (4, 32)
    _assert_qarrays_exact(loaded_q4.fc1.weight, q_10.fc1.weight)
    _assert_qarrays_exact(loaded_q4.cls_proj.weight, q_4.cls_proj.weight)

    # 3. Shape-inspecting custom head tagger on resized quantized head
    class _ShapeHeadMLP(_TinyMLP):
        def parameter_tags(self, path: TagPath, leaf: Any) -> tuple[str, ...]:
            del path
            if leaf is not None and len(leaf.shape) >= 1 and leaf.shape[0] == 4:
                return ("head",)
            return ()

    shape_m4 = _ShapeHeadMLP(out_dim=4, key=jr.PRNGKey(14))
    loaded_shape_m4 = load_weights(
        shape_m4,
        path=ckpt,
        strict=True,
        ignore_mismatched_head=True,
        inference_mode=False,
    )
    assert isinstance(loaded_shape_m4.fc1.weight, lignax.QArray)
    assert loaded_shape_m4.cls_proj.weight.shape == (4, 32)
    np.testing.assert_array_equal(
        np.asarray(loaded_shape_m4.cls_proj.weight),
        np.asarray(shape_m4.cls_proj.weight),
    )


@jax.default_matmul_precision("highest")
def test_quantized_checkpoint_written_by_lignax_0_1_stays_byte_compatible(
    tmp_path: Path,
) -> None:
    fixture_path = (
        Path(__file__).parents[1] / "data" / "quantized_checkpoint_v0_1_reference.json"
    )
    reference = json.loads(fixture_path.read_text())
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "config.json").write_text(reference["config_json"])
    (frozen / "model.safetensors").write_bytes(
        base64.b64decode(reference["model_safetensors_base64"])
    )

    loaded = load_weights(_TinyMLP(key=jr.key(7)), path=frozen)
    outputs = mxq.call_resolved(
        loaded, lambda m: jax.vmap(m)(jnp.asarray(reference["inputs"], jnp.float32))
    )
    np.testing.assert_allclose(outputs, reference["outputs"], rtol=0, atol=1e-5)

    resaved = save_model(tmp_path / "resaved", loaded, {})

    def _manifest(config_json: str) -> dict[str, Any]:
        quantization = json.loads(config_json)["quantization"]
        for section in ("weights", "activations"):
            del quantization[section]["lignax_version"]
        return quantization

    assert _manifest((resaved / "config.json").read_text()) == _manifest(
        reference["config_json"]
    )

    def _tensor_bytes(checkpoint: Path) -> dict[str, tuple[str, bytes]]:
        weights = checkpoint / "model.safetensors"
        header = read_safetensors_header(weights, CheckpointLimits(), label="test")
        return read_tensors(
            weights,
            header,
            lambda _name, array: (str(array.dtype), array.tobytes()),
            label="test",
        )

    assert _tensor_bytes(resaved) == _tensor_bytes(frozen)


def test_quantized_checkpoint_strict_false_and_dtype_override(tmp_path: Path) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base_10 = _CustomTaggedMLP(out_dim=10, key=jr.PRNGKey(10))
    plan_all = lignax.QuantPlan(rules=(lignax.Rule(pattern="**.weight", spec=nf4),))
    q_10 = lignax.convert(lignax.prepare(base_10, plan_all))
    ckpt = save_model(tmp_path / "tagged_head", q_10, {})

    # 1. Shape-mismatched non-head quantized weight STILL raises even under strict=False
    bad_hidden = _CustomTaggedMLP(hidden_dim=16, out_dim=10, key=jr.PRNGKey(12))
    with pytest.raises(ValueError, match="logical shape"):
        load_weights(bad_hidden, path=ckpt, strict=False)

    # 2. strict=False skips extra/missing leaves
    class _ExtendedMLP(_CustomTaggedMLP):
        extra: jax.Array

        def __init__(self, *, key: jax.Array) -> None:
            super().__init__(out_dim=10, key=key)
            self.extra = jnp.ones((8,), dtype=jnp.float32)

    ext = _ExtendedMLP(key=jr.PRNGKey(13))
    loaded_ext = load_weights(ext, path=ckpt, strict=False, inference_mode=False)
    assert isinstance(loaded_ext.fc1.weight, lignax.QArray)
    np.testing.assert_array_equal(
        np.asarray(loaded_ext.extra), np.ones((8,), np.float32)
    )

    # 3. dtype=jnp.bfloat16 updates QArray.compute_dtype without casting values or scales
    loaded_bf16 = load_weights(
        base_10, path=ckpt, dtype=jnp.bfloat16, inference_mode=False
    )
    assert isinstance(loaded_bf16.fc1.weight, lignax.QArray)
    assert loaded_bf16.fc1.weight.compute_dtype == "bfloat16"
    assert loaded_bf16.fc1.weight.values.dtype == q_10.fc1.weight.values.dtype
    assert loaded_bf16.fc1.weight.scale.dtype == jnp.float32
    assert loaded_bf16.fc1.bias.dtype == jnp.bfloat16

    # MXFP4 float8_e8m0fnu scales remain float8_e8m0fnu under dtype=bfloat16
    mxfp4 = lignax.presets.mxfp4
    q_mx = lignax.convert(
        lignax.prepare(base_10, mxq.weight_plan(base_10, mxfp4, min_in_features=16))
    )
    mx_ckpt = save_model(tmp_path / "mx_bf16", q_mx, {})
    loaded_mx = load_weights(
        base_10, path=mx_ckpt, dtype=jnp.bfloat16, inference_mode=False
    )
    assert loaded_mx.fc1.weight.compute_dtype == "bfloat16"
    assert loaded_mx.fc1.weight.scale.dtype == jnp.float8_e8m0fnu


def test_quantized_checkpoint_pruned_quantized_head_kept_atomically(
    tmp_path: Path,
) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base_10 = _CustomTaggedMLP(out_dim=10, key=jr.PRNGKey(10))
    base_4 = _CustomTaggedMLP(out_dim=4, key=jr.PRNGKey(11))
    base_10_alt = _CustomTaggedMLP(out_dim=10, key=jr.PRNGKey(14))

    # 1. Two-level NF4 resized head keeps values, scale, and scalar global_scale atomically
    nf4_2lvl = lignax.presets.make_nf4(block_size=16, two_level_scale=True)
    q_2lvl_10 = lignax.convert(
        lignax.prepare(
            base_10,
            mxq.weight_plan(base_10, nf4_2lvl, min_in_features=16, include_head=True),
        )
    )
    q_2lvl_4 = lignax.convert(
        lignax.prepare(
            base_4,
            mxq.weight_plan(base_4, nf4_2lvl, min_in_features=16, include_head=True),
        )
    )
    ckpt_2lvl = save_model(tmp_path / "q_2lvl_10", q_2lvl_10, {})
    loaded_2lvl_4 = load_weights(
        q_2lvl_4, path=ckpt_2lvl, ignore_mismatched_head=True, inference_mode=False
    )
    np.testing.assert_array_equal(
        np.asarray(loaded_2lvl_4.fc1.weight.values),
        np.asarray(q_2lvl_10.fc1.weight.values),
    )
    _assert_qarrays_exact(loaded_2lvl_4.cls_proj.weight, q_2lvl_4.cls_proj.weight)

    # 2. Same-shape quantized head with different encoding: NF4 vs INT4 (matching scale shape)
    q_10 = lignax.convert(
        lignax.prepare(
            base_10,
            lignax.QuantPlan(rules=(lignax.Rule(pattern="**.weight", spec=nf4),)),
        )
    )
    ckpt_nf4 = save_model(tmp_path / "q_nf4_10", q_10, {})
    int4_blk16 = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Block(axis=-1, size=16),
                    scale_dtype="float32",
                ),
            ),
        ),
        range=lignax.AbsMax(),
    )
    q_tgt_int4 = lignax.convert(
        lignax.prepare(
            base_10_alt,
            lignax.QuantPlan(
                rules=(
                    lignax.Rule(predicate=lignax.Pattern("fc1.weight"), spec=nf4),
                    lignax.Rule(
                        predicate=lignax.Pattern("cls_proj.weight"), spec=int4_blk16
                    ),
                )
            ),
        )
    )
    loaded_diff_enc = load_weights(
        q_tgt_int4, path=ckpt_nf4, ignore_mismatched_head=True, inference_mode=False
    )
    np.testing.assert_array_equal(
        np.asarray(loaded_diff_enc.fc1.weight.values),
        np.asarray(q_10.fc1.weight.values),
    )
    _assert_qarrays_exact(loaded_diff_enc.cls_proj.weight, q_tgt_int4.cls_proj.weight)

    # 3. Same-shape INT7 vs INT8 head (matching wire values & scale shapes/dtypes)
    int7_pc = _channel_qspec(lignax.IntFormat(bits=7, signed=True), symmetric=True)
    q_ckpt_i7 = lignax.convert(
        lignax.prepare(
            base_10,
            lignax.QuantPlan(
                rules=(
                    lignax.Rule(predicate=lignax.Pattern("fc1.weight"), spec=nf4),
                    lignax.Rule(
                        predicate=lignax.Pattern("cls_proj.weight"), spec=int7_pc
                    ),
                )
            ),
        )
    )
    q_tgt_i8 = lignax.convert(
        lignax.prepare(
            base_10_alt,
            lignax.QuantPlan(
                rules=(
                    lignax.Rule(predicate=lignax.Pattern("fc1.weight"), spec=nf4),
                    lignax.Rule(
                        predicate=lignax.Pattern("cls_proj.weight"),
                        spec=lignax.presets.w8_per_channel,
                    ),
                )
            ),
        )
    )
    ckpt_i7 = save_model(tmp_path / "q_i7_10", q_ckpt_i7, {})
    loaded_i8 = load_weights(
        q_tgt_i8, path=ckpt_i7, ignore_mismatched_head=True, inference_mode=False
    )
    np.testing.assert_array_equal(
        np.asarray(loaded_i8.fc1.weight.values),
        np.asarray(q_ckpt_i7.fc1.weight.values),
    )
    _assert_qarrays_exact(loaded_i8.cls_proj.weight, q_tgt_i8.cls_proj.weight)


def test_quantized_checkpoint_save_rejects_invalid_trees(tmp_path: Path) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=8, key=jr.PRNGKey(20))
    plan = mxq.weight_plan(base, nf4, min_in_features=16)
    q_base = lignax.convert(lignax.prepare(base, plan))

    # 1. Pre-proxy _require_concrete_unaliased catches shared QArray.values & abstract QArray
    aliased = eqx.tree_at(
        lambda m: m.fc2.weight.values, q_base, q_base.fc1.weight.values
    )
    with pytest.raises(ValueError, match="same array"):
        save_model(tmp_path / "aliased", aliased, {})

    abstract_q = eqx.tree_at(
        lambda m: m.fc1.weight.values,
        q_base,
        jax.ShapeDtypeStruct(
            q_base.fc1.weight.values.shape, q_base.fc1.weight.values.dtype
        ),
    )
    with pytest.raises(ValueError, match="abstract"):
        save_model(tmp_path / "abstract", abstract_q, {})

    # 2. FakeQuantized, QArray(packed=True), 0D sub-byte, _is_peft_wrapper rejected on save
    fq_base = lignax.prepare(base, plan)
    with pytest.raises(ValueError, match="FakeQuantized"):
        save_model(tmp_path / "fq", fq_base, {})

    packed_base = lignax.pack_tree(q_base)
    with pytest.raises(ValueError, match="Packed QArray"):
        save_model(tmp_path / "packed", packed_base, {})

    qlora_base = apply_lora(
        q_base,
        LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(21),
    )
    with pytest.raises(ValueError, match="PEFT"):
        save_model(tmp_path / "qlora", qlora_base, {})

    class _ScalarQ(eqx.Module):
        w: Any

    scalar_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=True),
            scales=(
                lignax.ScaleLevel(
                    granularity=lignax.Tensor(), scale_dtype="float32", symmetric=True
                ),
            ),
        ),
        range=lignax.AbsMax(),
    )
    scalar_q = _ScalarQ(
        w=lignax.quantize(jnp.array(0.5, dtype=jnp.float32), scalar_spec)
    )
    with pytest.raises(ValueError, match="0D sub-byte"):
        save_model(tmp_path / "scalar0d", scalar_q, {})

    # 3. Key-path bijection mismatch rejected on save (integer DictKey(0): Meristax '0' vs Lignax '\\i0')
    class _DictHolder(eqx.Module):
        layers: dict[int, Any]

    mismatch_mod = _DictHolder(layers={0: q_base.fc1.weight})
    with pytest.raises(ValueError, match="Key-path mismatch"):
        save_model(tmp_path / "bijection", mismatch_mod, {})


def test_quantized_checkpoint_load_rejects_invalid_templates_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=8, key=jr.PRNGKey(20))
    plan = mxq.weight_plan(base, nf4, min_in_features=16)
    fq_base = lignax.prepare(base, plan)
    q_base = lignax.convert(fq_base)
    packed_base = lignax.pack_tree(q_base)
    valid_ckpt = save_model(tmp_path / "valid", q_base, {})

    # Template rejections (FakeQuantized / packed=True)
    with pytest.raises(ValueError, match="FakeQuantized"):
        load_weights(fq_base, path=valid_ckpt)
    with pytest.raises(ValueError, match="Packed QArray"):
        load_weights(packed_base, path=valid_ckpt)
    with pytest.raises(ValueError, match="Packed QArray"):
        inspect_checkpoint(valid_ckpt, model=packed_base)

    # Unpacked CheckpointLimits enforcement BEFORE reading tensor bytes:
    # fc1.weight is (32, 32): packed is (32, 16) = 512 bytes, unpacked is (32, 32) = 1024 bytes.
    tight_limits = CheckpointLimits(max_tensor_bytes=768)
    with pytest.raises(ValueError, match="max_tensor_bytes"):
        inspect_checkpoint(valid_ckpt, limits=tight_limits)
    with pytest.raises(ValueError, match="max_tensor_bytes"):
        inspect_checkpoint(valid_ckpt, model=base, limits=tight_limits)

    monkeypatch.setattr(
        "meristax.serialization.read_tensors",
        lambda *args, **kwargs: pytest.fail("read_tensors must not run on limit error"),
    )
    with pytest.raises(ValueError, match="max_tensor_bytes"):
        load_weights(base, path=valid_ckpt, limits=tight_limits)
    monkeypatch.undo()

    # Packed (8, 16) <= 24 while unpacked (8, 32) > 24 triggers max_tensor_dimension
    rect = eqx.nn.Linear(32, 8, key=jr.PRNGKey(22))
    rect_ckpt = save_model(tmp_path / "rect", _quantize_single_weight(rect, nf4), {})
    with pytest.raises(ValueError, match="max_tensor_dimension"):
        inspect_checkpoint(rect_ckpt, limits=CheckpointLimits(max_tensor_dimension=24))


def test_quantized_checkpoint_rejects_malformed_manifest_and_stray_headers(
    tmp_path: Path,
) -> None:
    nf4 = lignax.presets.make_nf4(block_size=16)
    base = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=8, key=jr.PRNGKey(20))
    q_base = lignax.convert(
        lignax.prepare(base, mxq.weight_plan(base, nf4, min_in_features=16))
    )
    rect = eqx.nn.Linear(32, 8, key=jr.PRNGKey(22))
    q_rect = _quantize_single_weight(rect, nf4)

    # 1. Explicit "quantization": null, unknown key, wrong schema_version (int & bool),
    # tampered fingerprint, and empty manifest
    null_dir = save_model(tmp_path / "null_q", q_base, {})
    _rebind_checkpoint_files(
        null_dir, config_mutator=lambda c: c | {"quantization": None}
    )
    with pytest.raises(ValueError, match="quantization"):
        inspect_checkpoint(null_dir)

    unk_dir = save_model(tmp_path / "unk_q", q_base, {})
    _rebind_checkpoint_files(
        unk_dir,
        config_mutator=lambda c: (
            c | {"quantization": c["quantization"] | {"compute": {}}}
        ),
    )
    with pytest.raises(ValueError, match="unknown fields"):
        inspect_checkpoint(unk_dir)

    for tag, bad_ver in (("v2", 2), ("bool", True)):
        bad_ver_dir = save_model(tmp_path / f"bad_ver_{tag}", q_base, {})
        _rebind_checkpoint_files(
            bad_ver_dir,
            config_mutator=lambda c, v=bad_ver: (
                c | {"quantization": c["quantization"] | {"schema_version": v}}
            ),
        )
        with pytest.raises(ValueError, match="schema_version"):
            inspect_checkpoint(bad_ver_dir)

    bad_fp_dir = save_model(tmp_path / "bad_fp", q_base, {})
    _rebind_checkpoint_files(
        bad_fp_dir,
        config_mutator=lambda c: (
            c
            | {
                "quantization": c["quantization"]
                | {"fingerprint": "sha256:" + "0" * 64}
            }
        ),
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        inspect_checkpoint(bad_fp_dir)

    empty_dir = save_model(tmp_path / "empty_q", q_base, {})
    empty_manifest = lignax.PlanManifest(entries={})
    _rebind_checkpoint_files(
        empty_dir,
        config_mutator=lambda c: (
            c
            | {
                "quantization": {
                    "schema_version": 1,
                    "weights": empty_manifest.to_dict(),
                    "fingerprint": empty_manifest.fingerprint(),
                }
            }
        ),
    )
    with pytest.raises(ValueError, match="no entries"):
        inspect_checkpoint(empty_dir)

    # 2. Crafted 0D sub-byte entry in manifest on load/inspect
    scalar_encoding = lignax.Encoding(
        format=lignax.IntFormat(bits=4, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Tensor(), scale_dtype="float32", symmetric=True
            ),
        ),
    )
    z0_dir = save_model(tmp_path / "z0_q", q_rect, {})
    m0 = lignax.PlanManifest(
        entries={
            "weight": lignax.ManifestEntry(
                encoding=scalar_encoding,
                logical_shape=(),
                compute_dtype="float32",
            )
        }
    )
    _rebind_checkpoint_files(
        z0_dir,
        config_mutator=lambda c: (
            c
            | {
                "quantization": {
                    "schema_version": 1,
                    "weights": m0.to_dict(),
                    "fingerprint": m0.fingerprint(),
                }
            }
        ),
    )
    with pytest.raises(ValueError, match="0D"):
        inspect_checkpoint(z0_dir)

    # 3. Stray extra header under "{path}." and bare "{path}" collision
    stray_dir = save_model(tmp_path / "stray_child", q_rect, {})
    _rebind_checkpoint_files(
        stray_dir,
        tensor_mutator=lambda t: t | {"weight.extra": np.zeros((1,), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="stray tensor headers"):
        inspect_checkpoint(stray_dir)

    bare_dir = save_model(tmp_path / "bare_collision", q_rect, {})
    _rebind_checkpoint_files(
        bare_dir,
        tensor_mutator=lambda t: t | {"weight": np.zeros((8, 32), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="stray bare tensor header"):
        inspect_checkpoint(bare_dir)


def test_quantized_checkpoint_rejects_corrupted_codes_and_padding_bits(
    tmp_path: Path,
) -> None:
    rect = eqx.nn.Linear(32, 8, key=jr.PRNGKey(22))

    # 1. Out-of-range widened bits<=4 zero_point (signed int4 outside [-8, 7])
    q_asym = _quantize_single_weight(
        rect, _channel_qspec(lignax.IntFormat(bits=4, signed=True), symmetric=False)
    )
    bad_zp_dir = save_model(tmp_path / "bad_zp", q_asym, {})
    _rebind_checkpoint_files(
        bad_zp_dir,
        tensor_mutator=lambda t: (
            t
            | {
                "weight.zero_point": np.full_like(
                    t["weight.zero_point"], 12, dtype=np.int8
                )
            }
        ),
    )
    with pytest.raises(ValueError, match="zero_point.*outside"):
        load_weights(rect, path=bad_zp_dir)

    # 2. Out-of-range bits>=5 narrow-int codes (INT5 signed outside [-16, 15])
    q_i5 = _quantize_single_weight(
        rect, _channel_qspec(lignax.IntFormat(bits=5, signed=True), symmetric=True)
    )
    bad_i5_dir = save_model(tmp_path / "bad_i5", q_i5, {})
    _rebind_checkpoint_files(
        bad_i5_dir,
        tensor_mutator=lambda t: (
            t | {"weight.values": np.full_like(t["weight.values"], 25, dtype=np.int8)}
        ),
    )
    with pytest.raises(ValueError, match="out of range"):
        load_weights(rect, path=bad_i5_dir)

    # 3. Out-of-range bits>=5 asymmetric zero_point (INT6 signed outside [-32, 31])
    q_i6 = _quantize_single_weight(
        rect, _channel_qspec(lignax.IntFormat(bits=6, signed=True), symmetric=False)
    )
    bad_i6_zp_dir = save_model(tmp_path / "bad_i6_zp", q_i6, {})
    _rebind_checkpoint_files(
        bad_i6_zp_dir,
        tensor_mutator=lambda t: (
            t
            | {
                "weight.zero_point": np.full_like(
                    t["weight.zero_point"], 50, dtype=np.int8
                )
            }
        ),
    )
    with pytest.raises(ValueError, match="out of range"):
        load_weights(rect, path=bad_i6_zp_dir)

    # 4. Out-of-range bits>=5 codebook indices (5-bit codebook has 32 levels, index 40 invalid)
    cb5_fmt = lignax.formats.CodebookFormat(
        name="cb5_test",
        levels=tuple(np.linspace(-1.0, 1.0, 32).tolist()),
    )
    q_cb5 = _quantize_single_weight(rect, _channel_qspec(cb5_fmt, symmetric=True))
    bad_cb5_dir = save_model(tmp_path / "bad_cb5", q_cb5, {})
    _rebind_checkpoint_files(
        bad_cb5_dir,
        tensor_mutator=lambda t: (
            t | {"weight.values": np.full_like(t["weight.values"], 40, dtype=np.uint8)}
        ),
    )
    with pytest.raises(ValueError, match="out of range"):
        load_weights(rect, path=bad_cb5_dir)

    # 5. Non-zero trailing pad bits in packed sub-byte values (odd last dim = 17)
    odd_lin = eqx.nn.Linear(17, 8, key=jr.PRNGKey(23))
    q_odd = _quantize_single_weight(
        odd_lin, _channel_qspec(lignax.formats.get("nf4"), symmetric=True)
    )
    bad_pad_dir = save_model(tmp_path / "bad_pad", q_odd, {})

    def _corrupt_pad(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        arr = t["weight.values"].copy()
        arr[..., -1] |= np.uint8(0xF0)  # non-zero high nibble padding bits
        t["weight.values"] = arr
        return t

    _rebind_checkpoint_files(bad_pad_dir, tensor_mutator=_corrupt_pad)
    with pytest.raises(ValueError, match="padding bits"):
        load_weights(odd_lin, path=bad_pad_dir)


@pytest.fixture(scope="module")
def activation_vit():
    vit_cfg = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": [4],
        "depths": [1],
        "num_classes": 4,
    }
    vit = VisionTransformer(**vit_cfg, key=jr.PRNGKey(30))
    img = jr.normal(jr.PRNGKey(31), (3, 32, 32))
    return vit, vit_cfg, img


def _calibrate_vit(vit, img, mode="static"):
    plan = mxq.activation_plan(
        vit, lignax.presets.a8_static_per_tensor, include_head=True
    )
    return mxq.calibrate_activations(
        vit, plan, lambda m, x: m(x, inference=True), [(img,)], mode=mode
    )[0]


def test_dynamic_activation_checkpoint_has_no_scale_tensors(activation_vit, tmp_path):
    vit, vit_cfg, img = activation_vit
    dyn_plan = mxq.activation_plan(
        vit, lignax.presets.a8_dynamic_per_token, asymmetry="auto"
    )
    vit_dyn = mxq.prepare_activations(vit, dyn_plan)
    dyn_dir = save_model(tmp_path / "act_dyn", vit_dyn, vit_cfg)
    dyn_info = inspect_checkpoint(dyn_dir)
    assert dyn_info.quantization is not None
    assert "weights" not in dyn_info.quantization
    assert "activations" in dyn_info.quantization
    assert all(
        "scale_shape" not in entry
        for entry in dyn_info.quantization["activations"]["entries"].values()
    )

    loaded_dyn = from_pretrained(dyn_dir)
    assert jnp.allclose(
        loaded_dyn(img, inference=True), vit_dyn(img, inference=True), atol=1e-6
    )

    first_dyn_path = next(iter(dyn_info.quantization["activations"]["entries"]))
    _rebind_checkpoint_files(
        dyn_dir,
        tensor_mutator=lambda t: (
            t | {f"{first_dyn_path}.scale": np.array(1.0, np.float32)}
        ),
    )
    with pytest.raises(ValueError, match="stray tensor"):
        inspect_checkpoint(dyn_dir)


def test_static_activation_checkpoint_preserves_float32_scales(
    activation_vit, tmp_path
):
    vit, vit_cfg, img = activation_vit
    vit_stat = _calibrate_vit(vit, img)
    stat_dir = save_model(tmp_path / "act_stat", vit_stat, vit_cfg)
    loaded_stat_f32 = from_pretrained(stat_dir)
    assert jnp.allclose(
        loaded_stat_f32(img, inference=True), vit_stat(img, inference=True), atol=1e-6
    )

    loaded_stat_bf16 = from_pretrained(stat_dir, dtype=jnp.bfloat16)
    assert (
        loaded_stat_bf16.blocks[0].blocks[0].attn.qkv.layer.weight.dtype == jnp.bfloat16
    )
    assert (
        loaded_stat_bf16.blocks[0].blocks[0].attn.qkv.quantizer.scale.dtype
        == jnp.float32
    )


def test_joint_checkpoint_skips_only_a_resized_head(activation_vit, tmp_path):
    vit, vit_cfg, img = activation_vit
    nf4 = lignax.presets.make_nf4(block_size=16)
    w_plan = mxq.weight_plan(vit, nf4, min_in_features=16, include_head=True)
    vit_w = lignax.convert(lignax.prepare(vit, w_plan))
    vit_wa = _calibrate_vit(vit_w, img)
    wa_dir = save_model(tmp_path / "joint_wa", vit_wa, vit_cfg)
    wa_info = inspect_checkpoint(wa_dir)
    assert wa_info.quantization is not None
    assert {"weights", "activations", "schema_version", "fingerprint"} == set(
        wa_info.quantization
    )

    loaded_wa = from_pretrained(wa_dir)
    assert jnp.allclose(
        mxq.call_resolved(loaded_wa, lambda m: m(img, inference=True)),
        mxq.call_resolved(vit_wa, lambda m: m(img, inference=True)),
        atol=1e-6,
    )

    # Resized head (num_classes=10): from_pretrained skips wrapping mismatched head
    resized_fp = from_pretrained(wa_dir, num_classes=10, ignore_mismatched_head=True)
    assert isinstance(resized_fp.head, eqx.nn.Linear)
    assert resized_fp.head.out_features == 10
    assert jnp.all(
        jnp.isfinite(mxq.call_resolved(resized_fp, lambda m: m(img, inference=True)))
    )

    # Resized head on pre-wrapped load_weights template: unwraps ActQuantized -> node.layer
    vit_10 = VisionTransformer(**(vit_cfg | {"num_classes": 10}), key=jr.PRNGKey(32))
    vit_10_stat = _calibrate_vit(vit_10, img)
    loaded_lw_10 = load_weights(vit_10_stat, path=wa_dir, ignore_mismatched_head=True)
    assert isinstance(loaded_lw_10.head, eqx.nn.Linear)
    assert jnp.array_equal(loaded_lw_10.head.weight, vit_10_stat.head.layer.weight)

    # A mismatch in the backbone must still fail.
    vit_10_pre = mxq.prepare_activations(
        vit_10,
        mxq.activation_plan(
            vit_10,
            lignax.presets.a8_dynamic_per_token,
            include_head=True,
            asymmetry="auto",
        ),
    )
    with pytest.raises(ValueError, match="Pre-wrapped ActQuantized"):
        load_weights(vit_10_pre, path=wa_dir, ignore_mismatched_head=True)


def test_activation_checkpoint_rejects_learned_scales_and_float_peft(
    activation_vit, tmp_path
):
    vit, vit_cfg, img = activation_vit
    vit_learned = _calibrate_vit(vit, img, mode="learned")
    with pytest.raises(ValueError, match="LearnedQuantizer"):
        save_model(tmp_path / "fail_learned", vit_learned, vit_cfg)

    vit_act_lora = apply_lora(
        _calibrate_vit(vit, img),
        LoRAConfig(rank=2, target=mxft.TargetSpec(tags_any=("attention.qkv",))),
        key=jr.PRNGKey(33),
    )
    with pytest.raises(ValueError, match="PEFT"):
        save_model(tmp_path / "fail_act_peft", vit_act_lora, vit_cfg)


def test_subbyte_activation_zero_point_is_bounds_checked_on_load(tmp_path: Path):
    a4_asym = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=4, signed=False),
            scales=(lignax.ScaleLevel(lignax.Tensor(), "float32", False),),
        ),
        range=lignax.fixed,
    )
    lin = eqx.nn.Linear(16, 8, key=jr.PRNGKey(34))
    cal_a4, _ = mxq.calibrate_activations(
        lin,
        mxq.activation_plan(lin, a4_asym, asymmetry="from_spec"),
        lambda m, x: m(x),
        [jnp.linspace(-1, 1, 16)],
        mode="static",
    )
    a4_dir = save_model(tmp_path / "a4_stat", cal_a4, {})
    loaded_a4 = load_weights(lin, path=a4_dir)
    assert 0 < int(loaded_a4.quantizer.zero_point) < 15
    assert loaded_a4.quantizer.zero_point.dtype == jnp.uint4
    assert jnp.array_equal(loaded_a4.quantizer.zero_point, cal_a4.quantizer.zero_point)

    _rebind_checkpoint_files(
        a4_dir,
        tensor_mutator=lambda t: (
            t | {"quantizer.zero_point": np.array(99, dtype=np.uint8)}
        ),
    )
    with pytest.raises(ValueError, match="outside"):
        load_weights(lin, path=a4_dir)


def _calibrate_vectors(model):
    return mxq.calibrate_activations(
        model,
        mxq.activation_plan(
            model, lignax.presets.a8_static_per_tensor, include_head=True
        ),
        lambda m, x: jax.vmap(m)(x),
        [jr.normal(jr.PRNGKey(42), (4, 16))],
    )[0]


def test_bias_free_quantized_head_can_be_replaced_by_identity(tmp_path: Path):
    class _NoBiasHeadNet(eqx.Module):
        fc: eqx.nn.Linear
        head: eqx.Module

        def __init__(self, head: eqx.Module, *, key: jax.Array):
            self.fc = eqx.nn.Linear(16, 16, key=key)
            self.head = head

        def __call__(self, x: jax.Array, *, inference: bool = True) -> jax.Array:
            return self.head(jax.nn.relu(self.fc(x)))

    nb_net = _NoBiasHeadNet(
        eqx.nn.Linear(16, 5, use_bias=False, key=jr.PRNGKey(40)), key=jr.PRNGKey(41)
    )
    nb_cal = _calibrate_vectors(nb_net)
    nb_dir = save_model(tmp_path / "nb_head", nb_cal, {})
    loaded_id = load_weights(
        _NoBiasHeadNet(eqx.nn.Identity(), key=jr.PRNGKey(43)),
        path=nb_dir,
        ignore_mismatched_head=True,
    )
    assert isinstance(loaded_id.head, eqx.nn.Identity)


def test_non_strict_load_matches_common_activation_sites_in_both_directions(
    tmp_path: Path,
):
    class _Net(eqx.Module):
        fc: eqx.nn.Linear
        extra: eqx.nn.Linear | None

        def __call__(self, x):
            y = self.fc(x)
            return y if self.extra is None else self.extra(jax.nn.relu(y))

    def linear(seed):
        return eqx.nn.Linear(16, 16, key=jr.PRNGKey(seed))

    big = _calibrate_vectors(_Net(linear(44), linear(45)))
    big_dir = save_model(tmp_path / "big_act", big, {})
    small = _Net(linear(46), None)
    with pytest.raises(ValueError, match="does not exist in template"):
        load_weights(small, path=big_dir)
    loaded_small = load_weights(small, path=big_dir, strict=False)
    assert eqx.tree_equal(loaded_small.fc, big.fc)

    small_cal = _calibrate_vectors(small)
    small_dir = save_model(tmp_path / "small_act", small_cal, {})
    loaded_big = load_weights(big, path=small_dir, strict=False)
    assert eqx.tree_equal(loaded_big.fc, small_cal.fc)
    assert eqx.tree_equal(loaded_big.extra, big.extra)


def test_weight_tags_select_the_readout_inside_a_composite_head(tmp_path: Path):
    from meristax.finetune.heads import MLPHead

    tagger_calls: list[tuple[str | int, ...]] = []

    class _CompositeTaggedHeadNet(eqx.Module):
        fc: eqx.nn.Linear
        out_block: eqx.Module

        def __init__(self, out_dim: int, *, key: jax.Array):
            k1, k2 = jr.split(key)
            self.fc = eqx.nn.Linear(16, 16, key=k1)
            self.out_block = MLPHead(16, out_dim, hidden_dim=16, key=k2)

        def __call__(self, x: jax.Array, *, inference: bool = True) -> jax.Array:
            return self.out_block(jax.nn.relu(self.fc(x)), inference=inference)

        def parameter_tags(self, path, leaf):
            tagger_calls.append(path)
            if (
                path == ("out_block", "layers", 1, "weight")
                and leaf is not None
                and getattr(leaf, "ndim", None) == 2
            ):
                return frozenset({"head"})
            return frozenset()

    cm5 = _CompositeTaggedHeadNet(5, key=jr.PRNGKey(49))
    cm5_cal = _calibrate_vectors(cm5)
    cm5_dir = save_model(tmp_path / "comp_head", cm5_cal, {})
    tagger_calls.clear()
    cm10_loaded = load_weights(
        _CompositeTaggedHeadNet(10, key=jr.PRNGKey(51)),
        path=cm5_dir,
        ignore_mismatched_head=True,
    )
    assert ("out_block", "layers", 1, "weight") in tagger_calls
    assert isinstance(cm10_loaded.out_block.layers[1], eqx.nn.Linear)
    assert cm10_loaded.out_block.layers[1].weight.shape == (10, 16)
    assert hasattr(cm10_loaded.fc, "_is_act_quant_wrapper")

    # A different quantizer on a same-shape tagged head keeps the template state.
    cm5_dyn_head = eqx.tree_at(
        lambda m: m.out_block.layers[1],
        cm5_cal,
        ActQuantized(
            cm5.out_block.layers[1],
            lignax.DynamicQuantizer(spec=lignax.presets.a8_dynamic_per_token),
        ),
    )
    cm5_dyn_loaded = load_weights(
        cm5_dyn_head, path=cm5_dir, ignore_mismatched_head=True
    )
    assert isinstance(
        cm5_dyn_loaded.out_block.layers[1].quantizer, lignax.DynamicQuantizer
    )
    with pytest.raises(ValueError, match="Pre-wrapped ActQuantized"):
        load_weights(cm5_dyn_head, path=cm5_dir, ignore_mismatched_head=False)

    narrow_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True, narrow=True),
            scales=(lignax.ScaleLevel(lignax.Tensor(), "float32", True),),
        ),
        range=lignax.fixed,
    )
    sentinel_scale = jnp.asarray(0.12345, dtype=jnp.float32)
    cm5_narrow_head = eqx.tree_at(
        lambda m: m.out_block.layers[1],
        cm5_cal,
        ActQuantized(
            cm5.out_block.layers[1],
            lignax.StaticQuantizer(
                scale=sentinel_scale,
                zero_point=None,
                global_scale=None,
                spec=narrow_spec,
            ),
        ),
    )
    cm5_narrow_loaded = load_weights(
        cm5_narrow_head, path=cm5_dir, ignore_mismatched_head=True
    )
    assert cm5_narrow_loaded.out_block.layers[1].quantizer.spec == narrow_spec
    assert jnp.array_equal(
        cm5_narrow_loaded.out_block.layers[1].quantizer.scale, sentinel_scale
    )

    cm5_float_dir = save_model(tmp_path / "comp_head_float", cm5, {})
    cm10 = _CompositeTaggedHeadNet(10, key=jr.PRNGKey(54))
    cm10_pre = mxq.prepare_activations(
        cm10,
        mxq.activation_plan(
            cm10,
            lignax.presets.a8_dynamic_per_token,
            include_head=True,
        ),
    )
    # Unwrap backbone so only head has an extra ActQuantized wrapper relative to float checkpoint
    cm10_head_only_pre = eqx.tree_at(
        lambda m: (m.fc, m.out_block.layers[0]),
        cm10_pre,
        (cm10_pre.fc.layer, cm10_pre.out_block.layers[0].layer),
    )
    cm10_from_float = load_weights(
        cm10_head_only_pre, path=cm5_float_dir, ignore_mismatched_head=True
    )
    assert isinstance(cm10_from_float.out_block.layers[1], eqx.nn.Linear)
    assert cm10_from_float.out_block.layers[1].weight.shape == (10, 16)


def test_static_per_channel_conv_activations_roundtrip(tmp_path: Path):
    conv2d = eqx.nn.Conv2d(8, 8, kernel_size=3, padding=1, key=jr.PRNGKey(52))
    conv_ch_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-2, -1)), "float32", True),),
        ),
        range=lignax.fixed,
    )
    cx = jr.normal(jr.PRNGKey(53), (4, 8, 6, 6))
    conv_cal, _ = mxq.calibrate_activations(
        conv2d,
        mxq.activation_plan(
            conv2d, conv_ch_spec, allow_conv=True, asymmetry="from_spec"
        ),
        lambda m, b: jax.vmap(m)(b),
        [(cx,)],
    )
    assert conv_cal.quantizer.scale.shape == (8, 1, 1)
    conv_dir = save_model(tmp_path / "conv_per_ch_act", conv_cal, {})
    conv_loaded = load_weights(conv2d, path=conv_dir)
    assert conv_loaded.quantizer.scale.shape == (8, 1, 1)
    assert jnp.allclose(jax.vmap(conv_cal)(cx), jax.vmap(conv_loaded)(cx), atol=0.0)


def test_product_operand_output_quantizer_checkpoints_roundtrip(
    tmp_path: Path,
) -> None:
    def forward(attn: AudioAttention, x: jax.Array) -> jax.Array:
        return attn(
            x,
            AudioRelPositionalEncoding(16, attn.context_size).table,
            jnp.ones((2, attn.chunk_size, attn.context_size), dtype=bool),
            inference=True,
        )

    attn = AudioAttention(16, 2, chunk_size=4, context_left=3, key=jr.PRNGKey(60))
    x = jr.normal(jr.PRNGKey(61), (8, 16))
    plan = mxq.activation_plan(
        attn, lignax.presets.a8_static_per_tensor, include_qkv_inputs=True
    )
    calibrated, _ = mxq.calibrate_activations(attn, plan, forward, [x], mode="static")
    path = save_model(tmp_path / "audio_attention", calibrated, {})
    info = inspect_checkpoint(path)
    assert info.quantization is not None
    assert {"relative_k_proj.quantizer", "relative_k_proj.output_quantizer"} <= set(
        info.quantization["activations"]["entries"]
    )

    blank = AudioAttention(16, 2, chunk_size=4, context_left=3, key=jr.PRNGKey(62))
    loaded = load_weights(blank, path=path)
    assert jnp.array_equal(
        loaded.relative_k_proj.output_quantizer.scale,
        calibrated.relative_k_proj.output_quantizer.scale,
    )
    assert jnp.array_equal(forward(loaded, x), forward(calibrated, x))


def test_conv_output_quantizer_checkpoints_roundtrip_and_unknown_slots_are_rejected(
    tmp_path: Path,
) -> None:
    vit_cfg = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 32,
        "patch_size": 8,
        "num_heads": [4],
        "depths": [1],
        "num_classes": 4,
    }
    vit = VisionTransformer(**vit_cfg, key=jr.PRNGKey(50))
    img = jr.normal(jr.PRNGKey(51), (3, 32, 32))
    plan = mxq.activation_plan(
        vit,
        lignax.presets.a8_static_per_tensor,
        include_embeddings=True,
        include_conv_outputs=True,
    )
    assert "patch_embed.proj.output_quantizer" in {site.path for site in plan.sites}
    vit_cal, _ = mxq.calibrate_activations(
        vit, plan, lambda m, x: m(x, inference=True), [(img,)], mode="static"
    )

    # Input and result quantizers of one convolution round-trip as two manifest entries.
    both_dir = save_model(tmp_path / "conv_both", vit_cal, vit_cfg)
    info = inspect_checkpoint(both_dir)
    assert info.quantization is not None
    entries = info.quantization["activations"]["entries"]
    assert {"patch_embed.proj.quantizer", "patch_embed.proj.output_quantizer"} <= set(
        entries
    )
    loaded = from_pretrained(both_dir)
    for slot in ("quantizer", "output_quantizer"):
        assert jnp.array_equal(
            getattr(loaded.patch_embed.proj, slot).scale,
            getattr(vit_cal.patch_embed.proj, slot).scale,
        )
    assert jnp.allclose(
        loaded(img, inference=True), vit_cal(img, inference=True), atol=1e-6
    )

    # A wrapper holding only a result quantizer round-trips through both loaders.
    conv = eqx.nn.Conv2d(4, 6, 3, padding=1, key=jr.PRNGKey(52))
    feat = jr.normal(jr.PRNGKey(53), (4, 8, 8))
    out_q = lignax.StaticQuantizer.from_range(
        jnp.float32(-1.5), jnp.float32(1.5), lignax.presets.a8_static_per_tensor
    )
    out_only = ActQuantized(conv, None, out_q)
    out_dir = save_model(tmp_path / "conv_out_only", out_only, {})
    out_info = inspect_checkpoint(out_dir)
    assert out_info.quantization is not None
    assert set(out_info.quantization["activations"]["entries"]) == {"output_quantizer"}
    blank = eqx.nn.Conv2d(4, 6, 3, padding=1, key=jr.PRNGKey(54))
    loaded_out = load_weights(blank, path=out_dir)
    assert loaded_out.quantizer is None
    assert jnp.array_equal(loaded_out.output_quantizer.scale, out_q.scale)
    assert jnp.array_equal(loaded_out(feat), out_only(feat))

    # A template wrapped on the other side does not silently accept the checkpoint.
    in_only_template = ActQuantized(blank, out_q)
    with pytest.raises(ValueError, match=r"has slots \['quantizer'\], expected"):
        load_weights(in_only_template, path=out_dir)

    # Activation quantizers outside the wrapper slots have no manifest path.
    class _Stray(eqx.Module):
        conv: eqx.nn.Conv2d
        side_quantizer: Any

    with pytest.raises(ValueError, match="Invalid activation manifest path"):
        save_model(tmp_path / "stray_slot", _Stray(conv, out_q), {})


@pytest.fixture(scope="module")
def compute_vit():
    vit_cfg = {
        "img_size": 32,
        "patch_size": 16,
        "in_channels": 3,
        "dim": 32,
        "depths": [1],
        "num_heads": [4],
        "num_classes": 4,
    }
    vit = VisionTransformer(**vit_cfg, key=jr.PRNGKey(60))
    p_attn = mxq.compute_plan(
        vit,
        lc.presets.fp8_rowwise,
        target=mxft.TargetSpec(include=("*attn*",)),
        min_in_features=16,
        min_out_features=16,
    )
    p_mlp = mxq.compute_plan(
        vit,
        lc.presets.nvfp4,
        target=mxft.TargetSpec(include=("*mlp*",)),
        min_in_features=16,
        min_out_features=16,
    )
    merged_plan = mxq.ComputePlan.merge(p_attn, p_mlp)
    vit_comp = mxq.prepare_compute(vit, merged_plan, backend="emulated")
    return vit, vit_cfg, p_attn, merged_plan, vit_comp


def test_compute_checkpoint_restores_policies_but_omits_runtime_keys(
    compute_vit, tmp_path
):
    vit, vit_cfg, _, merged_plan, vit_comp = compute_vit
    img = jr.normal(jr.PRNGKey(61), (3, 32, 32), dtype=jnp.float32)
    vit_comp_bound = mxq.bind_compute_keys(vit_comp, jr.PRNGKey(62))

    dir_a = save_model(tmp_path / "vit_comp_a", vit_comp, vit_cfg)
    dir_b = save_model(tmp_path / "vit_comp_b", vit_comp_bound, vit_cfg)
    assert (dir_a / "config.json").read_bytes() == (dir_b / "config.json").read_bytes()
    assert (dir_a / "model.safetensors").read_bytes() == (
        dir_b / "model.safetensors"
    ).read_bytes()

    # Non-bool compute= rejected eagerly with TypeError
    with pytest.raises(TypeError, match="compute must be a bool"):
        load_weights(vit, path=dir_a, compute=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="compute must be a bool"):
        from_pretrained(dir_a, compute="true")  # type: ignore[arg-type]

    info = inspect_checkpoint(dir_a)
    assert info.compute_layer_count == len(merged_plan.sites)
    assert info.compute_policy_count == 2
    assert inspect_checkpoint(dir_a, model=vit).compute_layer_count == len(
        merged_plan.sites
    )
    assert inspect_checkpoint(dir_a, model=vit_comp_bound).compute_policy_count == 2

    # Unwrapped float + compute=True -> reconstructs ComputeLinear(native, require_hardware=False)
    loaded_fp = from_pretrained(dir_a)
    assert has_compute_layers(loaded_fp)
    assert isinstance(loaded_fp.blocks[0].blocks[0].attn.qkv, ComputeLinear)
    assert loaded_fp.blocks[0].blocks[0].attn.qkv.backend == "native"
    assert loaded_fp.blocks[0].blocks[0].attn.qkv.require_hardware is False
    assert loaded_fp.blocks[0].blocks[0].attn.qkv.policy == lc.presets.fp8_rowwise
    assert loaded_fp.blocks[0].blocks[0].mlp.fc1.policy == lc.presets.nvfp4

    # Unwrapped float + compute=False -> plain eqx.nn.Linear
    loaded_plain = from_pretrained(dir_a, compute=False)
    assert not has_compute_layers(loaded_plain)
    assert isinstance(loaded_plain.blocks[0].blocks[0].attn.qkv, eqx.nn.Linear)

    # Pre-prepared compute template + compute=True -> enforces policy equality, preserves runtime fields
    loaded_pre = load_weights(vit_comp_bound, path=dir_a, compute=True)
    assert loaded_pre.blocks[0].blocks[0].attn.qkv.backend == "emulated"
    assert loaded_pre.blocks[0].blocks[0].attn.qkv.quant_key is None
    assert jnp.allclose(
        mxq.bind_compute_keys(loaded_pre, jr.PRNGKey(62))(img, inference=True),
        vit_comp_bound(img, inference=True),
        atol=1e-5,
    )

    # dtype=float64 rejected before reading shards; dtype=bfloat16 succeeds
    with pytest.raises(ValueError, match="Unsupported dtype"):
        from_pretrained(dir_a, dtype=jnp.float64)
    loaded_bf16 = from_pretrained(dir_a, dtype=jnp.bfloat16)
    assert loaded_bf16.blocks[0].blocks[0].attn.qkv.weight.dtype == jnp.bfloat16


def test_compute_checkpoint_checks_policy_and_matching_sites(compute_vit, tmp_path):
    vit, vit_cfg, p_attn, _, vit_comp = compute_vit
    dir_a = save_model(tmp_path / "vit_comp", vit_comp, vit_cfg)
    wrong_policy_tmpl = mxq.prepare_compute(
        vit,
        mxq.compute_plan(
            vit,
            lc.presets.mxfp8,
            target=mxft.TargetSpec(include=("*attn*", "*mlp*")),
            min_in_features=16,
            min_out_features=16,
        ),
        backend="emulated",
    )
    with pytest.raises(ValueError, match="policy mismatch"):
        load_weights(wrong_policy_tmpl, path=dir_a, compute=True)
    with pytest.raises(ValueError, match="policy mismatch"):
        inspect_checkpoint(dir_a, model=wrong_policy_tmpl)
    loaded_keep_tmpl = load_weights(wrong_policy_tmpl, path=dir_a, compute=False)
    assert loaded_keep_tmpl.blocks[0].blocks[0].attn.qkv.policy == lc.presets.mxfp8
    assert loaded_keep_tmpl.blocks[0].blocks[0].attn.qkv.backend == "emulated"

    # Pre-prepared compute template path mismatch: strict=True raises, strict=False skips
    partial_tmpl = mxq.prepare_compute(vit, p_attn, backend="emulated")
    with pytest.raises(ValueError, match="pre-prepared compute template paths"):
        load_weights(partial_tmpl, path=dir_a, compute=True, strict=True)
    loaded_nonstrict = load_weights(
        partial_tmpl, path=dir_a, compute=True, strict=False
    )
    assert isinstance(loaded_nonstrict.blocks[0].blocks[0].attn.qkv, ComputeLinear)
    assert isinstance(loaded_nonstrict.blocks[0].blocks[0].mlp.fc1, eqx.nn.Linear)

    # Pre-prepared compute template + plain float checkpoint -> preserves ComputeLinear
    plain_dir = save_model(tmp_path / "vit_plain", vit, vit_cfg)
    assert inspect_checkpoint(plain_dir).compute_layer_count == 0
    loaded_from_plain = load_weights(vit_comp, path=plain_dir)
    assert isinstance(loaded_from_plain.blocks[0].blocks[0].attn.qkv, ComputeLinear)
    assert loaded_from_plain.blocks[0].blocks[0].attn.qkv.backend == "emulated"


def test_float_compute_checkpoint_is_usable_without_lignax(compute_vit, tmp_path):
    _, vit_cfg, _, merged_plan, vit_comp = compute_vit
    dir_a = save_model(tmp_path / "vit_comp", vit_comp, vit_cfg)
    float_comp_cfg = json.loads((dir_a / "config.json").read_bytes())
    card_float = _hub.render_model_card("org/vit-fp8-nvfp4", float_comp_cfg, None)
    assert "- quantized" not in card_float
    assert "bind_compute_keys" in card_float
    assert "model(x)" in card_float
    assert "call_resolved" not in card_float
    assert "with_compute_backend" in card_float
    assert "strip_compute" in card_float

    probe = f"""
import json, sys
from pathlib import Path
import meristax
from meristax import _hub
from meristax.serialization import inspect_checkpoint, from_pretrained
ckpt = Path({str(dir_a)!r})
info = inspect_checkpoint(ckpt)
assert info.compute_layer_count == {len(merged_plan.sites)}
assert info.compute_policy_count == 2
loaded = from_pretrained(ckpt, compute=False)
assert inspect_checkpoint(ckpt, model=loaded).compute_layer_count == {len(merged_plan.sites)}
cfg = json.loads((ckpt / "config.json").read_bytes())
_hub.render_model_card("org/probe", cfg, None)
assert "lignax" not in sys.modules, sorted(k for k in sys.modules if "lignax" in k)
"""
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.fixture(scope="module")
def compute_mlp():
    mlp = _CustomTaggedMLP(in_dim=32, hidden_dim=32, out_dim=16, key=jr.PRNGKey(63))
    mlp_plan = mxq.compute_plan(
        mlp,
        lc.presets.fp8_rowwise,
        min_in_features=16,
        min_out_features=16,
        include_head=True,
    )
    return mxq.prepare_compute(mlp, mlp_plan, backend="emulated")


def test_compute_checkpoint_preserves_resized_tagged_head(compute_mlp, tmp_path):
    mlp_dir = save_model(tmp_path / "mlp_comp", compute_mlp, {})
    mlp_small_head = _CustomTaggedMLP(
        in_dim=32, hidden_dim=32, out_dim=8, key=jr.PRNGKey(64)
    )
    loaded_resized = load_weights(
        mlp_small_head, path=mlp_dir, ignore_mismatched_head=True
    )
    assert isinstance(loaded_resized.fc1, ComputeLinear)
    assert isinstance(loaded_resized.cls_proj, eqx.nn.Linear)
    assert loaded_resized.cls_proj.weight.shape == (8, 32)


def test_compute_checkpoint_reconstructs_and_checks_quantized_weights(tmp_path: Path):
    mlp_q = _TinyMLP(in_dim=32, hidden_dim=32, out_dim=16, key=jr.PRNGKey(65))
    q_w1 = lignax.quantize(
        mlp_q.fc1.weight.astype(jnp.bfloat16),
        lignax.presets.nvfp4_2d,
        compute_dtype=jnp.bfloat16,
    )
    mlp_q_weight_only = eqx.tree_at(lambda m: m.fc1.weight, mlp_q, q_w1)
    weight_only_dir = save_model(tmp_path / "mlp_weight_only", mlp_q_weight_only, {})
    q_comp = ComputeLinear(
        q_w1,
        mlp_q.fc1.bias.astype(jnp.bfloat16),
        policy=lc.presets.nvfp4,
        backend="emulated",
    )
    mlp_q_comp = eqx.tree_at(lambda m: m.fc1, mlp_q, q_comp)
    q_comp_dir = save_model(tmp_path / "mlp_q_comp", mlp_q_comp, {})

    # Unwrapped float + compute=True reconstructs ComputeLinear(weight=QArray)
    reloaded_q_comp = load_weights(mlp_q, path=q_comp_dir, compute=True)
    assert isinstance(reloaded_q_comp.fc1, ComputeLinear)
    assert isinstance(reloaded_q_comp.fc1.weight, lignax.QArray)
    reloaded_q_comp_f16 = load_weights(
        mlp_q, path=q_comp_dir, compute=True, dtype=jnp.float16
    )
    assert reloaded_q_comp_f16.fc1.weight.compute_dtype == "float16"

    reloaded_q_plain = load_weights(mlp_q, path=q_comp_dir, compute=False)
    assert isinstance(reloaded_q_plain.fc1, eqx.nn.Linear)
    assert isinstance(reloaded_q_plain.fc1.weight, lignax.QArray)

    tmpl_nvfp4 = mxq.prepare_compute(
        mlp_q,
        mxq.compute_plan(
            mlp_q,
            lc.presets.nvfp4,
            target=mxft.TargetSpec(include=("fc1.weight",)),
            min_in_features=16,
            min_out_features=16,
        ),
        backend="native",
    )
    loaded_weight_only_compat = load_weights(tmpl_nvfp4, path=weight_only_dir)
    assert isinstance(loaded_weight_only_compat.fc1, ComputeLinear)
    assert isinstance(loaded_weight_only_compat.fc1.weight, lignax.QArray)

    q_1d = lignax.quantize(
        mlp_q.fc1.weight.astype(jnp.bfloat16),
        lignax.presets.nvfp4,
        compute_dtype=jnp.bfloat16,
    )
    weight_only_incompat_dir = save_model(
        tmp_path / "mlp_weight_only_1d",
        eqx.tree_at(lambda m: m.fc1.weight, mlp_q, q_1d),
        {},
    )
    with pytest.raises(ValueError, match="incompatible QArray"):
        load_weights(tmpl_nvfp4, path=weight_only_incompat_dir)

    q_comp_cfg = json.loads((q_comp_dir / "config.json").read_bytes())
    q_comp_cfg["modality"] = "vision"
    card_q = _hub.render_model_card("org/mlp-nvfp4", q_comp_cfg, None)
    assert "- quantized" in card_q
    assert "model(x)" in card_q
    assert "call_resolved" not in card_q

    q_comp_stateful = dict(q_comp_cfg, has_state=True)
    card_state = _hub.render_model_card("org/mlp-nvfp4-state", q_comp_stateful, None)
    assert "from_pretrained_with_state" in card_state
    assert "model(x, state)" in card_state

    # A hybrid checkpoint has a quantized weight outside of a compute layer.
    q_w2 = lignax.quantize(mlp_q.fc2.weight, lignax.presets.nvfp4)
    hybrid = eqx.tree_at(lambda m: m.fc2.weight, mlp_q_comp, q_w2)
    hybrid_dir = save_model(tmp_path / "hybrid", hybrid, {})
    hybrid_cfg = json.loads((hybrid_dir / "config.json").read_bytes())
    hybrid_cfg["modality"] = "vision"
    card_hybrid = _hub.render_model_card("org/mlp-hybrid", hybrid_cfg, None)
    assert "- quantized" in card_hybrid
    assert "call_resolved" in card_hybrid


def test_compute_checkpoint_rejects_peft_and_unregistered_operand_quantizers(
    compute_mlp, tmp_path
):
    lora_comp = apply_lora(
        compute_mlp,
        LoRAConfig(rank=4, target=mxft.TargetSpec(include=("fc1.weight",))),
        key=jr.PRNGKey(66),
    )
    with pytest.raises(ValueError, match="PEFT wrappers"):
        save_model(tmp_path / "peft_comp", lora_comp, {})

    @dataclasses.dataclass(frozen=True)
    class _UnserializableQ:
        encoding: lignax.Encoding = lc.presets.fp8_tensorwise.fprop.lhs.encoding
        requires_key: bool = False
        contracting_multiple: int = 1

        def quantize_operand(self, x_canon, *, key, ctx):
            return lc.presets.fp8_tensorwise.fprop.lhs.quantize_operand(
                x_canon, key=key, ctx=ctx
            )

    custom_comp = ComputeLinear.from_linear(
        compute_mlp.fc1.to_linear(),
        lc.Policy(
            fprop=lc.GemmSpec(_UnserializableQ(), _UnserializableQ()),
            grad_lhs=lc.HIGH_PRECISION,
            grad_rhs=lc.HIGH_PRECISION,
        ),
    )
    with pytest.raises(TypeError, match="strip_compute"):
        save_model(tmp_path / "custom_comp", custom_comp, {})


def test_compute_checkpoint_limits_and_manifest_consistency(compute_mlp, tmp_path):
    directory = save_model(tmp_path / "compute", compute_mlp, {})
    with pytest.raises(ValueError, match="max_tensor_count"):
        inspect_checkpoint(directory, limits=CheckpointLimits(max_tensor_count=1))

    def invalid_kind(config):
        config["quantization"]["compute"]["entries"]["fc1"]["kind"] = "conv3d"
        return config

    def unreferenced_policy(config):
        policies = config["quantization"]["compute"]["policies"]
        policies["p99"] = policies["p0"]
        return config

    for mutate, error in [
        (invalid_kind, "unsupported kind"),
        (unreferenced_policy, "unreferenced policy"),
    ]:
        tampered = save_model(tmp_path / mutate.__name__, compute_mlp, {})
        _rebind_checkpoint_files(tampered, config_mutator=mutate)
        with pytest.raises(ValueError, match=error):
            inspect_checkpoint(tampered)


class _TableModel(eqx.Module):
    tokens: eqx.nn.Embedding
    proj: eqx.nn.Linear

    def __init__(self, *, key):
        e, p = jr.split(key)
        self.tokens = eqx.nn.Embedding(13, 65, key=e)
        self.proj = eqx.nn.Linear(65, 8, key=p)

    def __call__(self, ids):
        from meristax.core.layers._apply import _layer_compute_dtype

        x = jax.vmap(self.tokens)(ids)
        assert _layer_compute_dtype(self.tokens) == x.dtype
        assert self.tokens.num_embeddings == 13
        assert self.tokens.embedding_size == x.shape[-1]
        return jax.vmap(self.proj)(x)


def test_lookup_only_plan_needs_no_calibration_examples():
    model = _TableModel(key=jr.key(43))
    plan = lignax.QuantPlan(
        rules=(
            lignax.Rule(pattern="tokens.weight", spec=lignax.presets.w4_per_channel),
        )
    )
    config = mxq.WeightPTQConfig(plan, packed_embeddings="mse")
    direct, report = mxq.quantize_weights(model, plan, config=config)
    fitted, _ = mxq.quantize_ptq(model, weights=config)
    entry = report.leaves["tokens.weight"]
    assert entry.resident_packed and entry.method_effective == "mse"
    assert entry.method_requested == "gptq"
    _assert_qarrays_exact(fitted, direct)
    with pytest.raises(ValueError, match="lookup-only"):
        mxq.quantize_ptq(
            model, weights=mxq.WeightPTQConfig(plan, packed_embeddings="rtn", magr=True)
        )
    with pytest.raises(ValueError, match=r"tokens\.weight.*NaN"):
        mxq.quantize_ptq(model, weights=config, compute_dtype=jnp.float4_e2m1fn)


@pytest.mark.parametrize("other", ["embedding", "linear"])
def test_packed_lookup_rejects_shared_template_weights(tmp_path, monkeypatch, other):
    class TablePair(eqx.Module):
        tokens: eqx.nn.Embedding
        layer: eqx.nn.Embedding | eqx.nn.Linear

        def __init__(self, *, key, tied=False):
            e, p = jr.split(key)
            self.tokens = eqx.nn.Embedding(13, 65, key=e)
            layer = (
                eqx.nn.Embedding(13, 65, key=p)
                if other == "embedding"
                else eqx.nn.Linear(65, 13, key=p)
            )
            if tied:
                layer = eqx.tree_at(lambda m: m.weight, layer, self.tokens.weight)
            self.layer = layer

    monkeypatch.setitem(_MODEL_REGISTRY, "_test_table_pair", {"language": TablePair})
    model = TablePair(key=jr.key(1))
    spec = _channel_qspec(lignax.IntFormat(bits=4, signed=True))
    packed = lignax.quantize(model.tokens.weight, spec).pack()
    net = eqx.tree_at(lambda m: m.tokens.weight, model, packed)
    path = save_model(tmp_path / "table", net, {})
    _assert_qarrays_exact(from_pretrained(path), net)
    tied = TablePair(key=jr.key(1), tied=True)
    error = r"shared packed embedding.*tokens\.weight.*layer\.weight"
    with pytest.raises(ValueError, match=error):
        inspect_checkpoint(path, model=tied)
    with pytest.raises(ValueError, match=error):
        load_weights(tied, path=path)
    with pytest.raises(ValueError, match=error):
        from_pretrained(path, tied=True)


def test_packed_lookup_requires_nan_capable_compute_dtype(tmp_path, monkeypatch):
    model = _TableModel(key=jr.key(1))
    spec = _channel_qspec(lignax.IntFormat(bits=4, signed=True))
    packed = lignax.quantize(model.tokens.weight, spec).pack()
    net = eqx.tree_at(lambda m: m.tokens.weight, model, packed)
    invalid = lignax.with_compute_dtype(net, jnp.float4_e2m1fn)
    error = r"tokens\.weight.*NaN"
    with pytest.raises(ValueError, match=error):
        mxq.call_resolved(invalid, lambda _: None)
    with pytest.raises(ValueError, match=error):
        save_model(tmp_path / "invalid", invalid, {})

    path = save_model(tmp_path / "valid", net, {})
    floating = save_model(tmp_path / "floating", model, {})
    kept = load_weights(net, path=floating, strict=False)
    _assert_qarrays_exact(kept.tokens, net.tokens)
    monkeypatch.setattr(
        "meristax.serialization.read_tensors",
        lambda *args, **kwargs: pytest.fail("read tensors before dtype validation"),
    )
    with pytest.raises(ValueError, match=error):
        load_weights(model, path=path, dtype=jnp.float4_e2m1fn)
    with pytest.raises(ValueError, match=error):
        load_weights(net, path=floating, dtype=jnp.float4_e2m1fn, strict=False)
    with pytest.raises(ValueError, match="real floating dtype"):
        load_weights(model, path=path, dtype=jnp.float8_e8m0fnu)

    def invalid_dtype(config):
        quant = config["quantization"]
        quant["weights"]["entries"]["tokens.weight"]["compute_dtype"] = "float4_e2m1fn"
        quant["fingerprint"] = _quantization_fingerprint(
            lignax.PlanManifest.from_dict(quant["weights"]),
            None,
            resident_packed=tuple(quant["resident_packed"]),
        )
        return config

    _rebind_checkpoint_files(path, config_mutator=invalid_dtype)
    with pytest.raises(ValueError, match=error):
        inspect_checkpoint(path)


def test_packed_lookup_survives_reload_resolution_and_adapter_lineage(
    tmp_path, monkeypatch
):
    from meristax.core._quantize import logical_param_count
    from meristax.core.parameters import trainable_mask
    from meristax.finetune.peft._compat import hash_inexact_pytree

    m = _TableModel(key=jr.key(43))
    spec = lignax.presets.w4_per_channel
    plan = lignax.QuantPlan(
        rules=tuple(
            lignax.Rule(pattern=path, spec=spec)
            for path in ("tokens.weight", "proj.weight")
        )
    )
    ids = jnp.array([2, 0, 9, 2, 12])

    def forward(net, x):
        return net(x)

    with pytest.raises(ValueError, match="unsupported_layer"):
        mxq.quantize_ptq(m, forward, [ids], weights=plan)
    opts = mxq.WeightPTQConfig(plan, packed_embeddings="rtn")
    pre = mxq.explain_ptq(m, weights=opts)
    assert pre.embedding_methods == {"tokens.weight": ("gptq", "rtn")}
    net, report = mxq.quantize_ptq(
        m, forward, [ids], weights=opts, measure_stage_drift=True
    )
    entry = report.weight_ptq.leaves["tokens.weight"]
    assert entry.resident_packed and entry.fallback_reason == "embedding_lookup"
    assert (entry.method_requested, entry.method_effective) == ("gptq", "rtn")
    assert net.tokens.weight.packed and not net.proj.weight.packed
    assert net.tokens.weight.values.shape == (13, 33)
    unpacked = lignax.unpack_tree(net)
    assert logical_param_count(m) == logical_param_count(net)
    assert not trainable_mask(net).tokens.weight.scale
    path = save_model(tmp_path / "table", net, {})
    assert inspect_checkpoint(path).quantization["resident_packed"] == ["tokens.weight"]
    original = lignax.packing.unpack_values_host

    def guard(packed_values, *args, **kwargs):
        assert packed_values.shape != (13, 33)
        return original(packed_values, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(lignax.packing, "unpack_values_host", guard)
        loaded = load_weights(m, path=path)
    assert loaded.tokens.weight.packed and not loaded.proj.weight.packed
    _assert_qarrays_exact(loaded, net)

    def digest(model):
        return hash_inexact_pytree(
            model,
            include_head=True,
            include_values=True,
            logical_ids_only=False,
            prefix="",
        )

    reference = digest(unpacked)
    # Force several chunks, with row padding and a short last chunk.
    monkeypatch.setattr("meristax._safetensors._HOST_CHUNK_BYTES", 201)
    copy = save_model(tmp_path / "copy", loaded, {})
    assert (path / "model.safetensors").read_bytes() == (
        copy / "model.safetensors"
    ).read_bytes()

    assert digest(unpacked) == digest(loaded) == reference
    expected = mxq.call_resolved(unpacked, lambda f: f(ids))
    for checkpoint in (False, True):
        actual = eqx.filter_jit(
            lambda n, x, checkpoint=checkpoint: mxq.call_resolved(
                n, lambda f: mxq.call_resolved(f, lambda g: g(x)), checkpoint=checkpoint
            )
        )(loaded, ids)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    adapters = apply_lora(
        loaded,
        LoRAConfig(rank=2, target=mxft.TargetSpec(include=("proj",))),
        key=jr.key(20),
    )
    mxft.save_delta(
        adapters,
        tmp_path / "delta",
        base_model=loaded,
        spec=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False),
    )
    mxft.load_delta(unpacked, tmp_path / "delta")
    changed = eqx.tree_at(
        lambda m: m.tokens.weight.scale, loaded, loaded.tokens.weight.scale * 2
    )
    assert digest(changed) != digest(loaded)
    with pytest.raises(ValueError):
        mxft.load_delta(changed, tmp_path / "delta")
    with pytest.raises(ValueError, match="shared packed embedding"):
        shared = jax.tree.map(lambda x: x, (loaded.tokens, loaded.tokens))
        mxq.call_resolved(shared, lambda _: None)
    for index, paths in enumerate(
        ([], ["tokens.weight"] * 2, ["missing.weight"], ["proj.weight"])
    ):
        corrupt = save_model(tmp_path / f"residency-{index}", loaded, {})
        _rebind_checkpoint_files(
            corrupt,
            config_mutator=lambda c, paths=paths: (
                c | {"quantization": c["quantization"] | {"resident_packed": paths}}
            ),
        )
        with pytest.raises(ValueError, match="resident_packed|fingerprint"):
            inspect_checkpoint(corrupt)


def test_row_packed_convolution_roundtrip_restores_shape(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr("meristax._safetensors._HOST_CHUNK_BYTES", 175)

    conv = eqx.nn.Conv2d(64, 32, 1, key=jr.key(42))
    spec = lignax.presets.w4_per_channel
    level = replace(spec.encoding.scales[0], granularity=lignax.Channel((-3, -2, -1)))
    spec = replace(spec, encoding=replace(spec.encoding, row_ndim=3, scales=(level,)))
    net, _ = mxq.quantize_ptq(
        conv, weights=mxq.WeightPTQConfig(spec, method="rtn", allow_conv=True)
    )
    path = save_model(tmp_path / "conv", net, {})
    loaded = load_weights(conv, path=path)
    assert loaded.weight.values.shape == (32, 64, 1, 1)
    np.testing.assert_array_equal(net.weight.values, loaded.weight.values)
    header = read_safetensors_header(
        path / "model.safetensors", CheckpointLimits(), label="conv"
    )
    assert header.tensors["weight.values"].shape == (32, 32)
