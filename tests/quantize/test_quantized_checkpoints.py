"""Tests for host-streamed packed quantized safetensors checkpoints and Hub cards."""

from __future__ import annotations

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
from meristax.core.tags import Path as TagPath
from meristax.finetune.peft.lora import LoRAConfig, apply_lora
from meristax.registry import _MODEL_REGISTRY
from meristax.serialization import (
    CheckpointLimits,
    _aligned_cast,
    _PackedValuesProxy,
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
            array=qa.values, fmt=fmt, shape=tuple(packed_ref.values.shape)
        )
        host_packed = proxy.to_host_array()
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
    zp_host = zp_proxy.to_host_array()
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
            c | {"quantization": c["quantization"] | {"activations": {}}}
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
