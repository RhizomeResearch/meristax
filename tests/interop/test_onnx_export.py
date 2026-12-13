"""ONNX export coverage for every registered Meristax model family."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from jax.errors import InconclusiveDimensionOperation
from jax2onnx import to_onnx
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail

import meristax.vision.models as mxvm
from cases.model_cases import MODEL_CASES, extract_features
from meristax.core.ops import softmax
from meristax.vision.layers.posemb import (
    DinoRoPE,
    PosEmbMLPSwinv1D,
    PosEmbMLPSwinv2D,
    RoPE,
    VisionRoPE,
)

# MODEL_CASES covers every registered built-in family; that completeness is
# enforced by tests/finetune/test_feature_spec_model_coverage.py.


@pytest.mark.parametrize("variant", ["plain", "vmap", "where"])
def test_softmax_exports_the_jax_softmax_graph(variant):
    x = jnp.array([[30.0, 0.0, 0.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
    mask = jnp.array([[True, True, False], [False, True, True], [False] * 3])

    def call(fn):
        if variant == "vmap":
            return jax.vmap(lambda z: fn(z))
        if variant == "where":
            return lambda z: fn(z, where=mask)
        return lambda z: fn(z)

    # jax2onnx swaps in its own jax.nn.softmax during export, so the reference
    # must look it up at call time, as Meristax's softmax does.
    model, reference = (
        to_onnx(call(fn), inputs=[x], opset=18, input_names=["x"], output_names=["y"])
        for fn in (softmax, lambda z, **kwargs: jax.nn.softmax(z, **kwargs))
    )
    onnx.checker.check_model(model)
    # The custom derivative must not add anything to an inference graph.
    assert [node.op_type for node in model.graph.node] == [
        node.op_type for node in reference.graph.node
    ]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(["y"], {"x": np.asarray(x)})
    np.testing.assert_allclose(actual, call(jax.nn.softmax)(x), rtol=1e-6, atol=0)


_SWIN_V2 = {"window_size": (4, 4), "pretrained_window_size": (0, 0), "num_heads": 2}


@pytest.mark.parametrize(
    ("cls", "kwargs", "table"),
    [
        (RoPE, {"shape": (4, 3, 16)}, "rotations"),
        (DinoRoPE, {"dim": 64, "num_heads": 2}, "periods"),
        (VisionRoPE, {"strategy": "period", "dim": 64, "num_heads": 2}, "freqs"),
        (
            VisionRoPE,
            {
                "strategy": "period",
                "dim": 64,
                "num_heads": 2,
                "base": None,
                "min_period": 1.0,
                "max_period": 50.0,
            },
            "freqs",
        ),
        (VisionRoPE, {"strategy": "mode", "dim": 64, "num_heads": 2}, "freqs"),
        (
            PosEmbMLPSwinv1D,
            {"dim": 8, "rank": 2, "seq_len": 16},
            "relative_coords_table",
        ),
        (PosEmbMLPSwinv2D, dict(_SWIN_V2, seq_len=16), "relative_coords_table"),
        (PosEmbMLPSwinv2D, dict(_SWIN_V2, seq_len=16), "relative_position_index"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_posemb_tables_export_as_constants(cls, kwargs, table):
    if cls in (PosEmbMLPSwinv1D, PosEmbMLPSwinv2D):
        kwargs = dict(kwargs, key=jr.PRNGKey(0))
    module = cls(**kwargs)
    expected = getattr(module, table)

    model = to_onnx(
        lambda x: x + getattr(module, table),
        inputs=[jnp.zeros_like(expected)],
        opset=18,
    )

    # The table follows from static fields, so no graph op may recompute it.
    assert [node.op_type for node in model.graph.node] == ["Add"]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(
        None, {model.graph.input[0].name: np.zeros(expected.shape, expected.dtype)}
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_builtin_model_family_exports_to_onnx_with_runtime_parity(case):
    invocation = case.build(jr.PRNGKey(40))
    flat_args, treedef = jax.tree.flatten(invocation.args)
    export_args = (
        [jnp.expand_dims(value, 0) for value in flat_args]
        if case.onnx_batched
        else list(flat_args)
    )

    def inference(*flat_inputs):
        if case.onnx_batched:
            return jax.vmap(
                lambda *sample: extract_features(
                    invocation,
                    *treedef.unflatten(sample),
                    key=invocation.key,
                )
            )(*flat_inputs)
        return extract_features(
            invocation, *treedef.unflatten(flat_inputs), key=invocation.key
        )

    input_names = [f"input_{index}" for index in range(len(flat_args))]
    model_proto = to_onnx(
        inference,
        inputs=export_args,
        opset=18,
        input_names=input_names,
        output_names=["features"],
    )
    onnx.checker.check_model(model_proto)

    session = ort.InferenceSession(
        model_proto.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    (actual,) = session.run(
        ["features"],
        {
            name: np.asarray(value)
            for name, value in zip(input_names, export_args, strict=True)
        },
    )
    # Compiled rather than eager: eager vmap dispatch costs more than the export.
    expected = np.asarray(jax.jit(inference)(*export_args))

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


_RESAMPLING = [
    ("bicubic", True, 0.0),  # timm vit_*, dinov2_*_reg
    ("bicubic", False, 0.1),  # dinov2_*
    ("bicubic", False, 0.0),  # siglip2_*, vit5_*
    ("bilinear", True, 0.0),  # tips_*
]


@pytest.mark.parametrize(
    ("mode", "antialias", "offset", "size"),
    # At the native size (32) the table is used as is, whatever the mode.
    [(*resampling, size) for resampling in _RESAMPLING for size in (16, 48)]
    + [(*_RESAMPLING[0], 32)],
)
def test_learned_pos_embed_vit_exports_at_native_and_resampled_sizes(
    mode, antialias, offset, size
):
    model = mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=0,
        dynamic_img_size=True,
        interpolate_mode=mode,
        interpolate_antialias=antialias,
        interpolate_offset=offset,
        key=jr.PRNGKey(0),
    )
    images = jr.normal(jr.PRNGKey(1), (1, 3, size, size))

    def inference(x):
        return jax.vmap(lambda image: model.features(image, key=None, inference=True))(
            x
        )

    exported = to_onnx(inference, inputs=[images], opset=18)
    onnx.checker.check_model(exported)
    # jax2onnx lowers jax.image.resize to an ONNX Resize that fails for bicubic
    # or antialiased resampling, so the table must export as dense contractions.
    assert "Resize" not in {node.op_type for node in exported.graph.node}
    session = ort.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {exported.graph.input[0].name: np.asarray(images)})
    np.testing.assert_allclose(actual, jax.jit(inference)(images), rtol=1e-5, atol=1e-5)


def _jax2onnx_resize_bug(reason, raises):
    # Strict, so the case fails loudly once jax2onnx fixes its Resize lowering
    # and docs/export.md can drop the limitation.
    return pytest.mark.xfail(
        strict=True, raises=raises, reason=f"jax2onnx 0.19.0 resize lowering: {reason}"
    )


@pytest.mark.parametrize(
    ("in_shape", "out_shape", "method", "antialias"),
    [
        # Layouts and methods that Meristax layers export today.
        ((4, 4, 8), (6, 6, 8), "linear", False),
        ((4, 4, 8), (8, 8, 8), "nearest", False),
        # Below jax2onnx's 1e6-weight cap (input elements times output
        # elements), these methods lower to an exact dense MatMul.
        ((4, 4, 8), (6, 6, 8), "cubic-pytorch", False),
        ((4, 4, 8), (3, 3, 8), "area", True),
        pytest.param(
            (37, 37, 64),
            (16, 16, 64),
            "cubic-pytorch",
            False,
            marks=_jax2onnx_resize_bug(
                "above the exact-MatMul cap, cubic-pytorch falls back to a cubic "
                "Resize that ONNX Runtime rejects on 3-D inputs",
                OrtFail,
            ),
        ),
        pytest.param(
            (4, 4, 8),
            (6, 6, 8),
            "cubic",
            False,
            marks=_jax2onnx_resize_bug(
                "ONNX Runtime runs cubic Resize only on 2-D or 4-D inputs", OrtFail
            ),
        ),
        pytest.param(
            (1, 8, 4, 4),
            (1, 8, 6, 6),
            "cubic",
            False,
            marks=_jax2onnx_resize_bug(
                "Resize omits exclude_outside=1, so border values differ from JAX",
                AssertionError,
            ),
        ),
        pytest.param(
            (8, 8),
            (5, 5),
            "linear",
            True,
            marks=_jax2onnx_resize_bug(
                "antialias=True raises NotImplementedError", NotImplementedError
            ),
        ),
        # The SAM 3 tracker's mask upsampling: antialias changes nothing when
        # upsampling, yet jax2onnx still rejects it.
        pytest.param(
            (2, 8, 8),
            (2, 16, 16),
            "bilinear",
            True,
            marks=_jax2onnx_resize_bug(
                "antialias=True raises NotImplementedError", NotImplementedError
            ),
        ),
    ],
    ids=[
        "linear-hwc",
        "nearest-hwc",
        "cubic-pytorch-hwc",
        "area-antialias-hwc",
        "cubic-pytorch-hwc-above-cap",
        "cubic-hwc",
        "cubic-nchw",
        "linear-antialias-downsample",
        "bilinear-antialias-upsample",
    ],
)
def test_image_resize_exports_with_runtime_parity(
    in_shape, out_shape, method, antialias
):
    image = jr.normal(jr.PRNGKey(0), in_shape)

    def resize(x):
        return jax.image.resize(x, out_shape, method, antialias=antialias)

    exported = to_onnx(resize, inputs=[image], opset=18)
    session = ort.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {exported.graph.input[0].name: np.asarray(image)})
    np.testing.assert_allclose(actual, resize(image), rtol=1e-5, atol=1e-5)


def _tiny_embeddinggemma2():
    from meristax.multimodal.models import EmbeddingGemma2

    # Scale sliding window & chunk sizes down so BOTH dense and multi-chunk
    # block-local jax.lax.map paths run cleanly inside offline CI.
    return EmbeddingGemma2(
        text_config={
            "vocab_size": 64,
            "dim": 16,
            "embedding_dim": 16,
            "depth": 2,
            "intermediate_size": 32,
            "num_heads": 2,
            "sliding_head_dim": 8,
            "sliding_num_kv_heads": 1,
            "full_head_dim": 8,
            "full_num_kv_heads": 1,
            "full_attention_interval": 2,
            "sliding_window": 2,
            "ple_dim": 8,
            "mrl_dims": (8, 16),
            "sliding_window_block_size": 4,
            "full_attention_chunk_size": 4,
        },
        vision_config={
            "dim": 16,
            "out_dim": 16,
            "depth": 2,
            "intermediate_size": 32,
            "num_heads": 2,
            "head_dim": 8,
            "patch_size": 2,
            "pooling_kernel_size": 3,
            "position_embedding_size": 16,
            "attention_chunk_size": 9,
        },
        audio_config={
            "num_mel_bins": 16,
            "subsampling_conv_channels": (4, 4),
            "dim": 16,
            "output_proj_dims": 16,
            "out_dim": 16,
            "depth": 2,
            "num_heads": 2,
            "ffn_mult": 2,
            "conv_kernel_size": 3,
            "attention_chunk_size": 4,
            "attention_context_left": 5,
            "attention_context_right": 0,
        },
        image_token_id=60,
        audio_token_id=61,
        video_token_id=62,
        pad_token_id=0,
        key=jr.PRNGKey(0),
    )


def test_embeddinggemma2_modular_onnx_seams_and_guards(tmp_path):
    from models.export_embeddinggemma2_onnx import validate_exportable_model

    from meristax.core.layers import with_attention_implementation

    model = _tiny_embeddinggemma2()

    cudnn_model = with_attention_implementation(model, "cudnn")
    with pytest.raises(ValueError, match="cudnn|xla"):
        validate_exportable_model(cudnn_model)

    def _assert_zero_remat_and_ort(fn, inputs, input_names):
        proto = to_onnx(
            fn,
            inputs=inputs,
            opset=18,
            input_names=input_names,
            output_names=["out"],
        )
        onnx.checker.check_model(proto)
        op_types = {node.op_type for node in proto.graph.node}
        assert not any("remat" in op.lower() for op in op_types), op_types
        sess = ort.InferenceSession(
            proto.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        (actual,) = sess.run(
            ["out"],
            {
                name: np.asarray(val)
                for name, val in zip(input_names, inputs, strict=True)
            },
        )
        expected = np.asarray(jax.jit(fn)(*inputs))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    # Seam 1: vision encoder (18 patches -> 2 chunked attention blocks of 9)
    gx, gy = jnp.meshgrid(
        jnp.arange(6, dtype=jnp.int32), jnp.arange(3, dtype=jnp.int32), indexing="xy"
    )
    pos = jnp.stack((gx, gy), axis=-1).reshape(1, 18, 2)
    pv = jr.uniform(jr.PRNGKey(1), (1, 18, 12), dtype=jnp.float32)
    _assert_zero_remat_and_ort(
        lambda p, xy: jax.vmap(lambda a, b: model.encode_vision(a, b, inference=True))(
            p, xy
        ),
        [pv, pos],
        ["pixel_values", "pixel_position_ids"],
    )

    # Seam 2: audio encoder
    audio_f = jr.normal(jr.PRNGKey(2), (1, 16, 16), dtype=jnp.float32)
    audio_m = jnp.ones((1, 16), dtype=jnp.bool_)
    _assert_zero_remat_and_ort(
        lambda f, m: jax.vmap(lambda a, b: model.encode_audio(a, b, inference=True))(
            f, m
        ),
        [audio_f, audio_m],
        ["audio_features", "audio_mask"],
    )

    # Seam 3: encode_text across block-local sliding threshold (L=12 > Bq+2W=8 -> 12*12=144 > 3*4*8=96)
    ids_long = jnp.array([[2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1]], dtype=jnp.int32)
    mask_long = jnp.ones((1, 12), dtype=jnp.bool_)
    _assert_zero_remat_and_ort(
        lambda ids, m: jax.vmap(
            lambda a, b: model.encode_text(a, b, truncate_dim=8, inference=True)
        )(ids, m),
        [ids_long, mask_long],
        ["input_ids", "attention_mask"],
    )

    # Seam 4: encode_with_embeds with masked compaction across vision + video + audio
    ids_mm = jnp.array([[2, 60, 62, 61, 61, 5, 6, 7, 8, 9, 10, 1]], dtype=jnp.int32)
    v_emb = jr.normal(jr.PRNGKey(3), (1, 2, 16), dtype=jnp.float32)
    v_mask = jnp.array([[True, False]], dtype=jnp.bool_)
    vid_emb = jr.normal(jr.PRNGKey(4), (1, 2, 16), dtype=jnp.float32)
    vid_mask = jnp.array([[False, True]], dtype=jnp.bool_)
    a_emb = jr.normal(jr.PRNGKey(5), (1, 3, 16), dtype=jnp.float32)
    a_mask = jnp.array([[True, False, True]], dtype=jnp.bool_)
    _assert_zero_remat_and_ort(
        lambda ids, m, ve, vm, vide, vidm, ae, am: jax.vmap(
            lambda *args: model.encode_with_embeds(
                args[0],
                args[1],
                vision_embeds=args[2],
                video_embeds=args[4],
                audio_embeds=args[6],
                vision_mask=args[3],
                video_mask=args[5],
                audio_mask=args[7],
                inference=True,
            )
        )(ids, m, ve, vm, vide, vidm, ae, am),
        [ids_mm, mask_long, v_emb, v_mask, vid_emb, vid_mask, a_emb, a_mask],
        [
            "input_ids",
            "attention_mask",
            "vision_embeds",
            "vision_mask",
            "video_embeds",
            "video_mask",
            "audio_embeds",
            "audio_mask",
        ],
    )


def _jax2onnx_symbolic_batch_bug(reason, raises):
    # Strict, so the case fails loudly once upstream jax2onnx fixes symbolic
    # batch ("B") lowering and EmbeddingGemma 2 dynamic-batch export can ship.
    return pytest.mark.xfail(
        strict=True,
        raises=raises,
        reason=f"jax2onnx 0.19.0 symbolic batch ('B'): {reason}",
    )


@pytest.mark.parametrize(
    "seam",
    [
        "encode_vision",
        pytest.param(
            "encode_text_padded_chunk",
            marks=_jax2onnx_symbolic_batch_bug(
                "lax.pad passes raw _DimExpr to onnx_ir.Shape in chunked attention",
                InconclusiveDimensionOperation,
            ),
        ),
        pytest.param(
            "encode_text_block_local_sliding",
            marks=_jax2onnx_symbolic_batch_bug(
                "lax.pad passes raw _DimExpr to onnx_ir.Shape in sliding attention",
                InconclusiveDimensionOperation,
            ),
        ),
        pytest.param(
            "encode_audio",
            marks=_jax2onnx_symbolic_batch_bug(
                "lax.pad passes raw _DimExpr to onnx_ir.Shape in Conformer context pad",
                InconclusiveDimensionOperation,
            ),
        ),
        pytest.param(
            "encode_with_embeds",
            marks=_jax2onnx_symbolic_batch_bug(
                "lax.pad passes raw _DimExpr to onnx_ir.Shape in text fusion",
                InconclusiveDimensionOperation,
            ),
        ),
        pytest.param(
            "encode_vision_frames",
            marks=_jax2onnx_symbolic_batch_bug(
                "lax.scan with scatter_add overrides symbolic axis 0 with scan length F",
                OrtFail,
            ),
        ),
    ],
)
def test_embeddinggemma2_dynamic_batch_onnx_export(seam):
    model = _tiny_embeddinggemma2()
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(
        np.arange(6, dtype=np.int32), np.arange(3, dtype=np.int32), indexing="xy"
    )
    grid_18 = np.stack((gx, gy), axis=-1).reshape(18, 2)

    if seam == "encode_vision":

        def fn(pv, pos):
            return jax.vmap(lambda a, b: model.encode_vision(a, b, inference=True))(
                pv, pos
            )

        specs = [
            jax.ShapeDtypeStruct(("B", 18, 12), jnp.float32),
            jax.ShapeDtypeStruct(("B", 18, 2), jnp.int32),
        ]
        names = ["pixel_values", "pixel_position_ids"]

        def make_samples(b):
            return (
                rng.random((b, 18, 12), dtype=np.float32),
                np.broadcast_to(grid_18[None], (b, 18, 2)).copy(),
            )

    elif seam == "encode_text_padded_chunk":

        def fn(ids, mask):
            return jax.vmap(
                lambda a, b: model.encode_text(a, b, truncate_dim=8, inference=True)
            )(ids, mask)

        specs = [
            jax.ShapeDtypeStruct(("B", 6), jnp.int32),
            jax.ShapeDtypeStruct(("B", 6), jnp.bool_),
        ]
        names = ["input_ids", "attention_mask"]

        def make_samples(b):
            return (
                rng.integers(3, 50, size=(b, 6), dtype=np.int32),
                np.ones((b, 6), dtype=bool),
            )

    elif seam == "encode_text_block_local_sliding":

        def fn(ids, mask):
            return jax.vmap(
                lambda a, b: model.encode_text(a, b, truncate_dim=8, inference=True)
            )(ids, mask)

        specs = [
            jax.ShapeDtypeStruct(("B", 12), jnp.int32),
            jax.ShapeDtypeStruct(("B", 12), jnp.bool_),
        ]
        names = ["input_ids", "attention_mask"]

        def make_samples(b):
            return (
                rng.integers(3, 50, size=(b, 12), dtype=np.int32),
                np.ones((b, 12), dtype=bool),
            )

    elif seam == "encode_audio":

        def fn(features, mask):
            return jax.vmap(lambda a, b: model.encode_audio(a, b, inference=True))(
                features, mask
            )

        specs = [
            jax.ShapeDtypeStruct(("B", 16, 16), jnp.float32),
            jax.ShapeDtypeStruct(("B", 16), jnp.bool_),
        ]
        names = ["audio_features", "audio_mask"]

        def make_samples(b):
            return (
                rng.standard_normal((b, 16, 16)).astype(np.float32),
                np.ones((b, 16), dtype=bool),
            )

    elif seam == "encode_with_embeds":

        def fn(ids, mask, ve, vm, vide, vidm, ae, am):
            return jax.vmap(
                lambda *args: model.encode_with_embeds(
                    args[0],
                    args[1],
                    vision_embeds=args[2],
                    video_embeds=args[4],
                    audio_embeds=args[6],
                    vision_mask=args[3],
                    video_mask=args[5],
                    audio_mask=args[7],
                    inference=True,
                )
            )(ids, mask, ve, vm, vide, vidm, ae, am)

        specs = [
            jax.ShapeDtypeStruct(("B", 12), jnp.int32),
            jax.ShapeDtypeStruct(("B", 12), jnp.bool_),
            jax.ShapeDtypeStruct(("B", 2, 16), jnp.float32),
            jax.ShapeDtypeStruct(("B", 2), jnp.bool_),
            jax.ShapeDtypeStruct(("B", 2, 16), jnp.float32),
            jax.ShapeDtypeStruct(("B", 2), jnp.bool_),
            jax.ShapeDtypeStruct(("B", 3, 16), jnp.float32),
            jax.ShapeDtypeStruct(("B", 3), jnp.bool_),
        ]
        names = [
            "input_ids",
            "attention_mask",
            "vision_embeds",
            "vision_mask",
            "video_embeds",
            "video_mask",
            "audio_embeds",
            "audio_mask",
        ]

        def make_samples(b):
            ids = np.tile(
                np.array([[2, 60, 62, 61, 61, 5, 6, 7, 8, 9, 10, 1]], dtype=np.int32),
                (b, 1),
            )
            return (
                ids,
                np.ones((b, 12), dtype=bool),
                rng.standard_normal((b, 2, 16)).astype(np.float32),
                np.tile(np.array([[True, False]]), (b, 1)),
                rng.standard_normal((b, 2, 16)).astype(np.float32),
                np.tile(np.array([[False, True]]), (b, 1)),
                rng.standard_normal((b, 3, 16)).astype(np.float32),
                np.tile(np.array([[True, False, True]]), (b, 1)),
            )

    else:
        assert seam == "encode_vision_frames"

        def fn(pv, pos):
            return jax.vmap(
                lambda p, q: model._encode_vision_frames(p, q, inference=True)[0]
            )(pv, pos)

        specs = [
            jax.ShapeDtypeStruct(("B", 2, 18, 12), jnp.float32),
            jax.ShapeDtypeStruct(("B", 2, 18, 2), jnp.int32),
        ]
        names = ["pixel_values", "pixel_position_ids"]

        def make_samples(b):
            return (
                rng.random((b, 2, 18, 12), dtype=np.float32),
                np.broadcast_to(grid_18[None, None], (b, 2, 18, 2)).copy(),
            )

    proto = to_onnx(
        fn,
        inputs=specs,
        opset=18,
        input_names=names,
        output_names=["out"],
    )
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for batch_size in (1, 3):
        sample_inputs = make_samples(batch_size)
        (actual,) = sess.run(
            ["out"],
            {name: val for name, val in zip(names, sample_inputs, strict=True)},
        )
        expected = np.asarray(jax.jit(fn)(*(jnp.asarray(v) for v in sample_inputs)))
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
