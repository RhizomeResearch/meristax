"""Tests for opt-in NaFlex preprocessing and VisionTransformer execution."""

from __future__ import annotations

import json
import operator

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import ml_dtypes
import numpy as np
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
import meristax.vision.models as mxvm
from meristax.vision import (
    NaFlexImage,
    NaFlexPreprocessingSpec,
    collate_naflex,
    naflex_grid_size,
    patchify_array,
    preprocess_naflex,
)
from meristax.vision.layers.patch import PatchEmbedding
from meristax.vision.layers.posemb import (
    CompositeVisionRoPE,
    LearnedPosEmbed,
    VisionRoPE,
)
from support.optional import require_extra

KEY = jr.PRNGKey(0)


def _to_jax(naflex: NaFlexImage) -> NaFlexImage:
    return jax.tree.map(jnp.asarray, naflex)


def _grid_coords(h: int, w: int, *, pad: int = 0) -> jax.Array:
    gh, gw = jnp.meshgrid(
        jnp.arange(h, dtype=jnp.int32),
        jnp.arange(w, dtype=jnp.int32),
        indexing="ij",
    )
    coords = jnp.stack([gh, gw], axis=-1).reshape(h * w, 2)
    if pad > 0:
        coords = jnp.concatenate([coords, jnp.full((pad, 2), -1, jnp.int32)], axis=0)
    return coords


def _cast_floating(tree, dtype):
    return jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _build_family_vit(
    family: str,
    *,
    dynamic_img_size: bool = True,
    depths: list[int] | None = None,
    **overrides,
):
    """Build tiny representatives of every VisionTransformer preset family."""
    key = jr.PRNGKey(10)
    depths = [1] if depths is None else depths
    if family == "vit":
        return mxvm.vit_tiny_patch16_224(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            num_classes=4,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "dinov2":
        return mxvm.dinov2_vits14(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "dinov2_reg":
        return mxvm.dinov2_vits14_reg(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "dinov2_swiglu":
        return mxvm.dinov2_vitg14_reg(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "dinov3":
        return mxvm.dinov3_vits16_pretrain_lvd1689m(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=2,
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "dinov3_swiglu":
        return mxvm.dinov3_vits16plus_pretrain_lvd1689m(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=2,
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "eupe":
        return mxvm.eupe_vitt16(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=2,
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "lingbot":
        return mxvm.lingbot_vits16(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=2,
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "siglip2":
        return mxvm.siglip2_vitb16_256(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "tips":
        return mxvm.tips_vits14_hr(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=[2],
            depths=depths,
            dynamic_img_size=dynamic_img_size,
            key=key,
            **overrides,
        )
    if family == "vit5":
        return mxvm.vit5_small(
            img_size=32,
            patch_size=8,
            dim=16,
            num_heads=2,
            depths=depths,
            num_classes=4,
            init_values=1.0,
            dynamic_img_size=dynamic_img_size,
            local_pos_embed_config_patch={
                "strategy": "mode",
                "freqs_for": "lang",
                "theta": 10000,
                "pt_seq_len": 4,
            },
            key=key,
            **overrides,
        )
    raise AssertionError(f"Unknown test family: {family}")


ALL_FAMILIES = (
    "vit",
    "dinov2",
    "dinov2_reg",
    "dinov2_swiglu",
    "dinov3",
    "dinov3_swiglu",
    "eupe",
    "lingbot",
    "siglip2",
    "tips",
    "vit5",
)


# ---------------------------------------------------------------------------
# 1. Host NaFlex preprocessing, spec, and collation
# ---------------------------------------------------------------------------


class TestHostNaFlex:
    @pytest.mark.parametrize(
        ("height", "width", "patch_size", "max_patches"),
        [
            (256, 256, 16, 256),
            (600, 800, 16, 256),
            (1080, 1920, 16, 256),
            (1920, 1080, 14, 576),
            (10, 10_000, 16, 256),
            (10_000, 10, 16, 256),
            (3, 3, 16, 1),
            (1, 1, 16, 1),
            (1, 1, 16, 256),
            (100, 100, (8, 16), 2),
            (128, 256, 16, 128),
            (1, 10_000, 16, 64),
            (100_000, 100_000, 16, 16),
        ],
    )
    def test_grid_size_bounds_and_exact_fits(
        self, height, width, patch_size, max_patches
    ):
        gh, gw = naflex_grid_size(
            height, width, patch_size=patch_size, max_patches=max_patches
        )
        assert gh >= 1 and gw >= 1
        assert 1 <= gh * gw <= max_patches
        # Transpose symmetry holds for both square and rectangular patch sizes.
        swapped_ps = (
            (patch_size[1], patch_size[0])
            if isinstance(patch_size, tuple)
            else patch_size
        )
        assert naflex_grid_size(
            width, height, patch_size=swapped_ps, max_patches=max_patches
        ) == (gw, gh)
        # Exact multiples that fill the budget stay exact; unbounded integer
        # search also fills the full budget on tiny images (unlike HF's
        # upper_bound=100.0 float cap).
        if (height, width, patch_size, max_patches) in (
            (256, 256, 16, 256),
            (1, 1, 16, 256),
        ):
            assert (gh, gw) == (16, 16)
        if (height, width, patch_size, max_patches) == (128, 256, 16, 128):
            assert (gh, gw) == (8, 16)

    @pytest.mark.parametrize(
        ("height", "width", "max_patches", "expected"),
        [
            (480, 640, 128, (9, 12)),
            (480, 640, 576, (21, 27)),
            (600, 800, 128, (9, 12)),
            (400, 600, 64, (6, 9)),
            (240, 320, 256, (14, 18)),
            (100, 2000, 64, (2, 32)),
            (100, 2000, 256, (4, 64)),
        ],
    )
    def test_grid_size_matches_siglip2_reference_targets(
        self, height, width, max_patches, expected
    ):
        assert (
            naflex_grid_size(height, width, patch_size=16, max_patches=max_patches)
            == expected
        )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"height": 0, "width": 32}, "height"),
            ({"height": 32, "width": -4}, "width"),
            ({"height": 32, "width": 32, "patch_size": 0}, "patch_size"),
            ({"height": 32, "width": 32, "patch_size": (16, 16, 16)}, "patch_size"),
            ({"height": 32, "width": 32, "max_patches": 0}, "max_patches"),
            ({"height": 32, "width": 32, "max_patches": True}, "max_patches"),
        ],
    )
    def test_grid_size_rejects_invalid_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            naflex_grid_size(**kwargs)

    def test_patchify_array_packs_patches_and_pads_tail(self):
        rng = np.random.default_rng(0)
        image = rng.standard_normal((4, 16, 24)).astype(np.float32)

        unpadded = patchify_array(image, patch_size=8)
        assert unpadded.patches.shape == (6, 4, 8, 8)
        assert unpadded.coords.shape == (6, 2)
        assert unpadded.coords.dtype == np.int32
        np.testing.assert_array_equal(unpadded.grid_shape, [2, 3])
        np.testing.assert_array_equal(
            unpadded.coords, [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
        )
        np.testing.assert_array_equal(unpadded.patches[4], image[:, 8:16, 8:16])
        assert bool(np.all(unpadded.valid_mask))

        padded = patchify_array(image, patch_size=8, max_patches=10)
        assert padded.patches.shape == (10, 4, 8, 8)
        np.testing.assert_array_equal(padded.patches[:6], unpadded.patches)
        np.testing.assert_array_equal(padded.patches[6:], 0.0)
        np.testing.assert_array_equal(padded.coords[6:], -1)
        np.testing.assert_array_equal(padded.valid_mask, [True] * 6 + [False] * 4)

    def test_patchify_array_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="channel-first"):
            patchify_array(np.zeros((16, 16), dtype=np.float32), patch_size=8)
        with pytest.raises(ValueError, match="floating-point"):
            patchify_array(np.zeros((3, 16, 16), dtype=np.uint8), patch_size=8)
        with pytest.raises(ValueError, match="divisible"):
            patchify_array(np.zeros((3, 15, 16), dtype=np.float32), patch_size=8)
        with pytest.raises(ValueError, match="exceeds max_patches"):
            patchify_array(
                np.zeros((3, 16, 16), dtype=np.float32), patch_size=8, max_patches=3
            )

    def test_preprocess_naflex_accepts_path_pil_and_uint8_identically(self, tmp_path):
        pil_image = require_extra("PIL.Image", ("extras", "multimodal"))
        rgb = np.full((48, 64, 3), [128, 64, 32], dtype=np.uint8)
        pil = pil_image.fromarray(rgb, mode="RGB")
        path = tmp_path / "sample.png"
        pil.save(path)

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        from_path = preprocess_naflex(
            path, patch_size=16, max_patches=16, mean=mean, std=std
        )
        from_pil = preprocess_naflex(
            pil, patch_size=16, max_patches=16, mean=mean, std=std
        )
        from_arr = preprocess_naflex(
            rgb, patch_size=16, max_patches=16, mean=mean, std=std
        )

        for other in (from_pil, from_arr):
            np.testing.assert_array_equal(from_path.patches, other.patches)
            np.testing.assert_array_equal(from_path.coords, other.coords)
            np.testing.assert_array_equal(from_path.grid_shape, other.grid_shape)

        assert from_path.patches.shape == (16, 3, 16, 16)
        assert from_path.patches.dtype == np.float32
        num_valid = int(from_path.grid_shape[0] * from_path.grid_shape[1])
        expected_pixel = (np.array([128, 64, 32]) / 255.0 - np.array(mean)) / np.array(
            std
        )
        np.testing.assert_allclose(
            from_path.patches[:num_valid, :, 0, 0],
            np.broadcast_to(expected_pixel, (num_valid, 3)),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_array_equal(from_path.patches[num_valid:], 0.0)

    def test_preprocess_naflex_grayscale_bfloat16_and_astype(self):
        pil_image = require_extra("PIL.Image", ("extras", "multimodal"))
        gray = pil_image.new("L", (32, 32), color=128)

        out = preprocess_naflex(
            gray,
            patch_size=16,
            max_patches=8,
            resampling="bilinear",
            dtype="bfloat16",
        )
        assert out.patches.dtype == np.dtype(ml_dtypes.bfloat16)
        assert out.coords.dtype == np.int32
        assert out.grid_shape.dtype == np.int32

        f32 = out.astype(np.float32)
        assert f32.patches.dtype == np.float32
        assert f32.coords.dtype == np.int32

        jax_bf16 = _to_jax(f32).astype(jnp.bfloat16)
        assert jax_bf16.patches.dtype == jnp.bfloat16
        assert jax_bf16.coords.dtype == jnp.int32

    def test_preprocess_naflex_rejects_bad_arguments(self):
        with pytest.raises(ValueError, match="mean and std"):
            preprocess_naflex(np.zeros((16, 16, 3), dtype=np.uint8), mean=(0.5,) * 3)
        with pytest.raises(ValueError, match="strictly positive"):
            preprocess_naflex(
                np.zeros((16, 16, 3), dtype=np.uint8),
                mean=(0.5,) * 3,
                std=(0.5, 0.0, 0.5),
            )
        with pytest.raises(ValueError, match="resampling"):
            preprocess_naflex(
                np.zeros((16, 16, 3), dtype=np.uint8), resampling="nearest"
            )
        with pytest.raises(ValueError, match="floating-point"):
            preprocess_naflex(np.zeros((16, 16, 3), dtype=np.uint8), dtype=np.uint8)

    def test_preprocess_naflex_rejects_bad_image_inputs(self):
        require_extra("PIL.Image", ("extras", "multimodal"))
        with pytest.raises(ValueError, match="patchify_array"):
            preprocess_naflex(np.zeros((16, 16, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="HWC RGB"):
            preprocess_naflex(np.zeros((3, 16, 16), dtype=np.uint8))
        with pytest.raises(TypeError, match="preprocess_naflex expects"):
            preprocess_naflex(12345)

    def test_preprocessing_spec_round_trip_and_fingerprint(self):
        spec = NaFlexPreprocessingSpec(
            patch_size=14,
            max_patches=576,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            resampling="bilinear",
        )
        reloaded = NaFlexPreprocessingSpec.from_dict(
            json.loads(json.dumps(spec.to_dict()))
        )
        assert reloaded == spec
        assert reloaded.fingerprint() == spec.fingerprint()
        assert spec.fingerprint().startswith("sha256:")

        other = NaFlexPreprocessingSpec(
            patch_size=16,
            max_patches=576,
            mean=spec.mean,
            std=spec.std,
            resampling=spec.resampling,
        )
        assert other.fingerprint() != spec.fingerprint()

        with pytest.raises(ValueError, match="Unknown NaFlexPreprocessingSpec"):
            NaFlexPreprocessingSpec.from_dict({**spec.to_dict(), "extra": 1})
        with pytest.raises(
            ValueError, match="Missing required NaFlexPreprocessingSpec"
        ):
            NaFlexPreprocessingSpec.from_dict({"patch_size": [16, 16]})

    def test_preprocessing_spec_preprocess_matches_preprocess_naflex(self):
        require_extra("PIL.Image", ("extras", "multimodal"))
        spec = NaFlexPreprocessingSpec(
            patch_size=14,
            max_patches=576,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            resampling="bilinear",
        )
        rgb = np.full((32, 48, 3), 100, dtype=np.uint8)
        a = spec.preprocess(rgb)
        b = preprocess_naflex(
            rgb,
            patch_size=14,
            max_patches=576,
            mean=spec.mean,
            std=spec.std,
            resampling="bilinear",
        )
        np.testing.assert_array_equal(a.patches, b.patches)
        np.testing.assert_array_equal(a.coords, b.coords)

    def test_collate_naflex_pads_and_validates(self):
        rng = np.random.default_rng(1)
        a = patchify_array(
            rng.standard_normal((3, 16, 24)).astype(np.float32), patch_size=8
        )
        b = patchify_array(
            rng.standard_normal((3, 24, 16)).astype(np.float32),
            patch_size=8,
            max_patches=10,
        )

        batch = collate_naflex([a, b], max_patches=12)
        assert batch.patches.shape == (2, 12, 3, 8, 8)
        assert batch.coords.shape == (2, 12, 2)
        assert batch.grid_shape.shape == (2, 2)
        assert batch.valid_mask.shape == (2, 12)
        np.testing.assert_array_equal(batch.valid_mask[0], [True] * 6 + [False] * 6)
        np.testing.assert_array_equal(batch.valid_mask[1], [True] * 6 + [False] * 6)
        np.testing.assert_array_equal(batch.patches[0, :6], a.patches)
        np.testing.assert_array_equal(batch.patches[0, 6:], 0.0)

        with pytest.raises(ValueError, match="non-empty"):
            collate_naflex([])
        with pytest.raises(TypeError, match="NaFlexImage"):
            collate_naflex([object()])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="smaller than the longest"):
            collate_naflex([a, b], max_patches=8)
        with pytest.raises(ValueError, match="Mismatched patch dtype"):
            collate_naflex([a, b.astype("bfloat16")])
        with pytest.raises(ValueError, match="Mismatched patch shape"):
            c = patchify_array(np.zeros((1, 16, 16), dtype=np.float32), patch_size=8)
            collate_naflex([a, c])


# ---------------------------------------------------------------------------
# 2. Layer-level NaFlex parity (PatchEmbedding, LearnedPosEmbed, VisionRoPE)
# ---------------------------------------------------------------------------


class TestLayerNaFlexParity:
    @pytest.mark.parametrize("patch_size", [8, (4, 8)])
    @pytest.mark.parametrize("norm_layer", [None, eqx.nn.LayerNorm])
    @pytest.mark.parametrize(
        "dtype,input_dtype",
        [
            (jnp.float32, jnp.float32),
            (jnp.bfloat16, jnp.bfloat16),
            (jnp.bfloat16, jnp.float32),
        ],
    )
    def test_patch_embedding_embed_patches_matches_dense_call(
        self, patch_size, norm_layer, dtype, input_dtype
    ):
        layer = _cast_floating(
            PatchEmbedding(
                3,
                16,
                patch_size,
                flatten=True,
                dynamic_img_size=True,
                norm_layer=norm_layer,
                key=KEY,
            ),
            dtype,
        )
        image = jr.normal(jr.PRNGKey(2), (3, 16, 24)).astype(input_dtype)
        dense = layer(image.astype(dtype))

        naflex = _to_jax(patchify_array(np.asarray(image), patch_size=patch_size))
        actual = layer.embed_patches(naflex.patches)

        assert actual.dtype == dtype
        atol = 1e-2 if dtype == jnp.bfloat16 else 1e-5
        np.testing.assert_allclose(
            actual.astype(jnp.float32), dense.astype(jnp.float32), rtol=1e-4, atol=atol
        )

    def test_patch_embedding_embed_patches_validation(self):
        layer = PatchEmbedding(3, 16, (4, 8), key=KEY)
        with pytest.raises(ValueError, match="expects shape"):
            layer.embed_patches(jnp.zeros((4, 3, 4)))
        with pytest.raises(ValueError, match="floating normalized patches"):
            layer.embed_patches(jnp.zeros((4, 3, 4, 8), dtype=jnp.uint8))
        with pytest.raises(ValueError, match="PatchEmbedding.patch_size"):
            layer.embed_patches(jnp.zeros((4, 3, 8, 8)))
        with pytest.raises(ValueError, match="in_channels"):
            layer.embed_patches(jnp.zeros((4, 1, 4, 8)))

    @pytest.mark.parametrize(
        ("mode", "antialias", "offset"),
        [
            ("bicubic", False, 0.0),
            ("bicubic", False, 0.1),
            ("bicubic", True, 0.0),
            ("bilinear", True, 0.0),
            ("bilinear", False, 0.0),
            ("bicubic", True, 0.1),
            ("bilinear", False, 0.1),
        ],
    )
    @pytest.mark.parametrize("new_size", [(5, 11), (12, 3), (6, 11), (6, 6)])
    def test_learned_pos_embed_resample_for_positions_matches_resample(
        self, mode, antialias, offset, new_size
    ):
        old_side = 6
        pe = LearnedPosEmbed(
            weight=jr.normal(KEY, (1 + old_side * old_side, 8)),
            dim=8,
            embed_size=old_side,
            num_prefix_tokens=1,
            num_embedded_prefix_tokens=1,
            global_pos_embed_cls=True,
            global_pos_embed_reg=False,
            antialias=antialias,
            interpolation=mode,
            interpolate_offset=offset,
        )
        expected = pe.resample(new_size=new_size, old_size=(old_side, old_side))

        h, w = new_size
        padded_coords = _grid_coords(h, w, pad=5)

        actual = pe.resample_for_positions(
            padded_coords,
            jnp.array([h, w], dtype=jnp.int32),
            old_size=(old_side, old_side),
        )
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(
            actual[1 : 1 + h * w], expected[1:], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_array_equal(actual[1 + h * w :], 0.0)

    @pytest.mark.parametrize("new_size", [(8, 8), (5, 7), (10, 4), (1, 12), (9, 9)])
    def test_learned_pos_embed_bilinear_antialias_matches_siglip2_formula(
        self, new_size
    ):
        # Closed-form translation of Siglip2VisionEmbeddings.resize_positional_embeddings.
        old_side = 8
        weight = np.asarray(jr.normal(jr.PRNGKey(17), (old_side * old_side, 12)))
        pe = LearnedPosEmbed(
            weight=jnp.asarray(weight),
            dim=12,
            embed_size=old_side,
            num_prefix_tokens=0,
            num_embedded_prefix_tokens=0,
            global_pos_embed_cls=False,
            global_pos_embed_reg=False,
            antialias=True,
            interpolation="bilinear",
            interpolate_offset=0.0,
        )
        h, w = new_size
        n_valid = h * w
        max_len = n_valid + 6
        coords = _grid_coords(h, w, pad=6)
        actual = np.asarray(
            pe.resample_for_positions(coords, jnp.array([h, w], dtype=jnp.int32))
        )

        # Reference formula from transformers Siglip2VisionEmbeddings.
        sizes = np.array([[h, w]], dtype=np.float32)
        positions = np.arange(max_len, dtype=np.float32)[:, None]
        rows = np.floor(positions / sizes[:, 1:])
        output_index = np.concatenate([rows, positions - rows * sizes[:, 1:]], axis=-1)
        output_index = output_index * (positions < n_valid)
        scale = old_side / sizes
        support = np.maximum(scale, 1.0)
        center = (output_index + 0.5) * scale - 0.5
        source = np.arange(old_side, dtype=np.float32)
        w1d = np.clip(
            1.0 - np.abs(source - center[..., None]) / support[..., None], 0.0, None
        )
        w1d = w1d / w1d.sum(axis=-1, keepdims=True)
        w2d = (w1d[:, 0, :, None] * w1d[:, 1, None, :]).reshape(max_len, -1)
        expected = w2d @ weight

        np.testing.assert_allclose(
            actual[:n_valid], expected[:n_valid], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_array_equal(actual[n_valid:], 0.0)

    def test_learned_pos_embed_resample_for_positions_bfloat16_vmap_and_grad(self):
        pe = LearnedPosEmbed(
            weight=jr.normal(KEY, (16, 8)).astype(jnp.bfloat16),
            dim=8,
            embed_size=4,
            num_prefix_tokens=0,
            num_embedded_prefix_tokens=0,
            global_pos_embed_cls=False,
            global_pos_embed_reg=False,
            antialias=True,
            interpolation="bicubic",
        )
        a = _to_jax(
            patchify_array(
                np.zeros((3, 16, 24), dtype=np.float32), patch_size=8, max_patches=12
            )
        )
        b = _to_jax(
            patchify_array(
                np.zeros((3, 24, 16), dtype=np.float32), patch_size=8, max_patches=12
            )
        )
        coords = jnp.stack([a.coords, b.coords], axis=0)
        grids = jnp.stack([a.grid_shape, b.grid_shape], axis=0)

        batched = jax.jit(jax.vmap(lambda c, g: pe.resample_for_positions(c, g)))(
            coords, grids
        )
        assert batched.dtype == jnp.bfloat16
        assert batched.shape == (2, 12, 8)
        np.testing.assert_array_equal(batched[:, 6:], 0.0)

        pe_f32 = eqx.tree_at(lambda m: m.weight, pe, pe.weight.astype(jnp.float32))
        grad_dense = eqx.filter_grad(
            lambda m: jnp.sum(m.resample(new_size=(2, 3), old_size=(4, 4)) ** 2)
        )(pe_f32).weight
        grad_naflex = eqx.filter_grad(
            lambda m: jnp.sum(m.resample_for_positions(a.coords, a.grid_shape) ** 2)
        )(pe_f32).weight
        np.testing.assert_allclose(grad_naflex, grad_dense, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("normalize_coords", ("min", "max", "separate"))
    @pytest.mark.parametrize("inference", (True, False))
    def test_vision_rope_period_positions_match_dense_factors(
        self, normalize_coords, inference
    ):
        rope = VisionRoPE(
            strategy="period",
            dim=32,
            num_heads=2,
            base=100.0,
            normalize_coords=normalize_coords,
            shift_coords=0.1,
            jitter_coords=1.2,
            rescale_coords=1.5,
        )
        key = None if inference else jr.PRNGKey(9)
        expected = rope.get_factors(
            H=3, W=5, num_prefix_tokens=2, key=key, inference=inference
        )

        coords = _grid_coords(3, 5, pad=4)
        actual = rope.get_factors_for_positions(
            coords,
            jnp.array([3, 5], dtype=jnp.int32),
            num_prefix_tokens=2,
            key=key,
            inference=inference,
        )
        np.testing.assert_allclose(actual.sin[:17], expected.sin, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(actual.cos[:17], expected.cos, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(actual.sin[17:], 0.0)
        np.testing.assert_array_equal(actual.cos[17:], 1.0)

    def test_composite_rope_mode_positions_match_dense_factors(self):
        patch_rope = VisionRoPE(
            strategy="mode",
            dim=32,
            num_heads=2,
            freqs_for="lang",
            theta=10000,
            pt_seq_len=4,
        )
        reg_rope = VisionRoPE(
            strategy="mode",
            dim=32,
            num_heads=2,
            freqs_for="lang",
            theta=100,
            pt_seq_len=2,
        )
        composite = CompositeVisionRoPE(
            patch_rope, reg_rope=reg_rope, num_prefix_tokens=1, num_registers=4
        )
        expected = composite.get_factors(H=3, W=4, inference=True)

        coords = _grid_coords(3, 4, pad=3)
        actual = composite.get_factors_for_positions(
            coords, jnp.array([3, 4], dtype=jnp.int32), inference=True
        )
        np.testing.assert_allclose(actual.sin[:17], expected.sin, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(actual.cos[:17], expected.cos, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(actual.sin[17:], 0.0)
        np.testing.assert_array_equal(actual.cos[17:], 1.0)


# ---------------------------------------------------------------------------
# 3. End-to-end VisionTransformer NaFlex parity across all 8 ViT families
# ---------------------------------------------------------------------------


class TestVisionTransformerNaFlex:
    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_all_vit_families_match_dense_unpadded_and_padded(self, family):
        # Exercise multi-block intermediate_features on representative RoPE/APE/suffix families.
        depths = [2] if family in ("dinov3", "dinov2_reg", "vit5") else [1]
        model = _build_family_vit(family, dynamic_img_size=True, depths=depths)
        # Non-square 3x5 patch grid (24x40 pixels at patch_size=8).
        image = jr.normal(jr.PRNGKey(31), (3, 24, 40))
        naflex_exact = _to_jax(patchify_array(np.asarray(image), patch_size=8))
        naflex_padded = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=23)
        )
        tap_indices = tuple(range(sum(depths)))

        @eqx.filter_jit
        def run_all(m, x):
            return (
                m(x, inference=True),
                m.features(x, inference=True),
                m.forward_features(x, inference=True),
                m.intermediate_features(
                    x, inference=True, indices=tap_indices, apply_norm=True
                ),
            )

        dense_out, dense_feat, dense_fwd, dense_inter = run_all(model, image)

        prefix = model.num_prefix_tokens
        suffix = model.num_suffix_tokens
        valid_patches = 15

        for naflex in (naflex_exact, naflex_padded):
            n_slots = naflex.patches.shape[0]
            out, feat, fwd, inter = run_all(model, naflex)

            np.testing.assert_allclose(out, dense_out, rtol=1e-4, atol=1e-4)

            # Prefix tokens, valid patch tokens, suffix tokens all match dense;
            # padded patch slots are exact zeros.
            patch_end = feat.shape[0] - suffix
            np.testing.assert_allclose(
                feat[: prefix + valid_patches],
                dense_feat[: prefix + valid_patches],
                rtol=1e-4,
                atol=1e-4,
            )
            if n_slots > valid_patches:
                np.testing.assert_array_equal(
                    feat[prefix + valid_patches : patch_end], 0.0
                )
            if suffix:
                np.testing.assert_allclose(
                    feat[patch_end:], dense_feat[-suffix:], rtol=1e-4, atol=1e-4
                )

            if dense_fwd["x_norm_cls_token"] is None:
                assert fwd["x_norm_cls_token"] is None
            else:
                np.testing.assert_allclose(
                    fwd["x_norm_cls_token"],
                    dense_fwd["x_norm_cls_token"],
                    rtol=1e-4,
                    atol=1e-4,
                )
            np.testing.assert_allclose(
                fwd["x_norm_reg_tokens"],
                dense_fwd["x_norm_reg_tokens"],
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                fwd["x_norm_suffix_tokens"],
                dense_fwd["x_norm_suffix_tokens"],
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                fwd["x_norm_patchtokens"][:valid_patches],
                dense_fwd["x_norm_patchtokens"],
                rtol=1e-4,
                atol=1e-4,
            )
            if n_slots > valid_patches:
                np.testing.assert_array_equal(
                    fwd["x_norm_patchtokens"][valid_patches:], 0.0
                )

            for got_tap, ref_tap in zip(inter, dense_inter, strict=True):
                np.testing.assert_allclose(
                    got_tap[: prefix + valid_patches],
                    ref_tap[: prefix + valid_patches],
                    rtol=1e-4,
                    atol=1e-4,
                )
                if n_slots > valid_patches:
                    np.testing.assert_array_equal(
                        got_tap[prefix + valid_patches : patch_end], 0.0
                    )
                if suffix:
                    np.testing.assert_allclose(
                        got_tap[patch_end:], ref_tap[-suffix:], rtol=1e-4, atol=1e-4
                    )

    @pytest.mark.parametrize("family", ("vit", "dinov2", "siglip2", "tips", "vit5"))
    def test_fixed_size_default_ape_models_accept_naflex_without_rebuilding(
        self, family
    ):
        fixed_model = _build_family_vit(family, dynamic_img_size=False)
        dynamic_model = _build_family_vit(family, dynamic_img_size=True)
        image = jr.normal(jr.PRNGKey(32), (3, 24, 40))

        # Dense CHW contract stays strict when dynamic_img_size=False.
        with pytest.raises(AssertionError):
            fixed_model(image, inference=True)

        # Opt-in NaFlex works on the exact same unmodified fixed_model.
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=20)
        )
        np.testing.assert_allclose(
            fixed_model(naflex, inference=True),
            dynamic_model(image, inference=True),
            rtol=1e-4,
            atol=1e-4,
        )

    @pytest.mark.parametrize(
        "global_pool", ("", "token", "cls_patch_mean", "avg", "max", "avgmax")
    )
    def test_all_global_pool_modes_match_dense_with_negative_features(
        self, global_pool
    ):
        model = mxvm.VisionTransformer(
            img_size=32,
            in_channels=3,
            dim=16,
            patch_size=8,
            num_heads=2,
            depths=[1],
            num_classes=0,
            reg_tokens=2,
            dynamic_img_size=True,
            global_pool=global_pool,
            key=jr.PRNGKey(40),
        )
        # Shift final norm bias strongly negative so unmasked max would clamp to 0.
        model = eqx.tree_at(
            lambda m: m.norm.bias, model, jnp.full_like(model.norm.bias, -5.0)
        )
        image = jr.normal(jr.PRNGKey(41), (3, 16, 24))
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=12)
        )

        dense_out = eqx.filter_jit(lambda m, x: m(x, inference=True))(model, image)
        naflex_out = eqx.filter_jit(lambda m, x: m(x, inference=True))(model, naflex)

        if global_pool == "":
            np.testing.assert_allclose(naflex_out[:9], dense_out, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(naflex_out[9:], 0.0)
            # A biased linear head must also keep padded slots zeroed when unpooled.
            headed = mxvm.VisionTransformer(
                img_size=32,
                in_channels=3,
                dim=16,
                patch_size=8,
                num_heads=2,
                depths=[1],
                num_classes=4,
                reg_tokens=2,
                dynamic_img_size=True,
                global_pool="",
                key=jr.PRNGKey(40),
            )
            headed = eqx.tree_at(
                lambda m: m.head.bias, headed, jnp.full_like(headed.head.bias, 2.5)
            )
            headed_out = eqx.filter_jit(lambda m, x: m(x, inference=True))(
                headed, naflex
            )
            headed_dense = eqx.filter_jit(lambda m, x: m(x, inference=True))(
                headed, image
            )
            np.testing.assert_allclose(
                headed_out[:9], headed_dense, rtol=1e-4, atol=1e-4
            )
            np.testing.assert_array_equal(headed_out[9:], 0.0)
        else:
            np.testing.assert_allclose(naflex_out, dense_out, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("family", ("dinov3", "siglip2", "vit5"))
    def test_mixed_aspect_ratio_vmap_batch_compiles_once_and_matches_per_image(
        self, family
    ):
        model = _build_family_vit(family, dynamic_img_size=True)
        images = [
            jr.normal(jr.PRNGKey(50), (3, 16, 32)),  # 2x4 = 8 patches (landscape)
            jr.normal(jr.PRNGKey(51), (3, 32, 16)),  # 4x2 = 8 patches (portrait)
            jr.normal(jr.PRNGKey(52), (3, 24, 24)),  # 3x3 = 9 patches (square)
        ]
        host_batch = collate_naflex(
            [patchify_array(np.asarray(im), patch_size=8) for im in images],
            max_patches=12,
        )
        jax_batch = _to_jax(host_batch)

        @eqx.filter_jit
        def run_batch(m, batch):
            return jax.vmap(lambda x: m(x, inference=True))(batch)

        actual = run_batch(model, jax_batch)
        expected = jnp.stack([model(im, inference=True) for im in images], axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("family", ("dinov3", "dinov2_reg"))
    def test_training_gradients_and_mim_mask_match_dense(self, family):
        model = _build_family_vit(family, dynamic_img_size=True)
        image = jr.normal(jr.PRNGKey(60), (3, 16, 24))
        mask_2d = jnp.array([[1, 0, 1], [0, 1, 1]], dtype=jnp.int32)
        mask_1d = jnp.concatenate([mask_2d.reshape(-1), jnp.zeros((4,), jnp.int32)])
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )
        train_key = jr.PRNGKey(61)

        @eqx.filter_jit
        def eval_grad_dense(m):
            feat = m.features(image, key=train_key, mask=mask_2d, inference=False)
            grad = eqx.filter_grad(
                lambda mod: jnp.sum(mod(image, key=train_key, inference=False) ** 2)
            )(m)
            return feat, grad

        @eqx.filter_jit
        def eval_grad_naflex(m):
            feat = m.features(naflex, key=train_key, mask=mask_1d, inference=False)
            grad = eqx.filter_grad(
                lambda mod: jnp.sum(mod(naflex, key=train_key, inference=False) ** 2)
            )(m)
            return feat, grad

        dense_feat, g_dense = eval_grad_dense(model)
        naflex_feat, g_naflex = eval_grad_naflex(model)
        prefix = model.num_prefix_tokens
        np.testing.assert_allclose(
            naflex_feat[: prefix + 6], dense_feat, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_array_equal(naflex_feat[prefix + 6 :], 0.0)

        with pytest.raises(ValueError, match="mask must have shape"):
            model.features(naflex, key=train_key, mask=mask_2d, inference=False)

        for gd, gn in zip(
            jax.tree.leaves(eqx.filter(g_dense, eqx.is_array)),
            jax.tree.leaves(eqx.filter(g_naflex, eqx.is_array)),
            strict=True,
        ):
            assert jnp.all(jnp.isfinite(gn))
            np.testing.assert_allclose(gn, gd, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        ("class_token", "reg_tokens", "global_pool"),
        [
            (True, 1, ""),
            (True, 1, "token"),
            (True, 1, "cls_patch_mean"),
            (True, 1, "avg"),
            (True, 1, "max"),
            (True, 1, "avgmax"),
            # Prefix-free model (like SigLIP 2): 100% False attention mask!
            (False, 0, ""),
            (False, 0, "avg"),
            (False, 0, "max"),
            (False, 0, "avgmax"),
        ],
    )
    def test_all_padded_dummy_image_has_finite_outputs_and_gradients(
        self, class_token, reg_tokens, global_pool
    ):
        model = mxvm.VisionTransformer(
            img_size=32,
            in_channels=3,
            dim=16,
            patch_size=8,
            num_heads=2,
            depths=[1],
            num_classes=0,
            class_token=class_token,
            reg_tokens=reg_tokens,
            global_pos_embed_cls=class_token,
            global_pool=global_pool,
            key=jr.PRNGKey(70),
        )
        dummy = NaFlexImage(
            patches=jnp.zeros((6, 3, 8, 8), dtype=jnp.float32),
            coords=jnp.full((6, 2), -1, dtype=jnp.int32),
            grid_shape=jnp.array([0, 0], dtype=jnp.int32),
        )

        @eqx.filter_jit
        def eval_dummy(m, patches):
            x = dummy._replace(patches=patches)
            out = m(x, inference=True)
            grads = eqx.filter_grad(
                lambda pair: jnp.sum(
                    pair[0](dummy._replace(patches=pair[1]), inference=True) ** 2
                )
            )((m, patches))
            return out, grads

        out, (m_grad, p_grad) = eval_dummy(model, dummy.patches)
        assert jnp.all(jnp.isfinite(out))
        if global_pool in ("avg", "max", "avgmax") or not class_token:
            np.testing.assert_array_equal(out, 0.0)
        assert jnp.all(jnp.isfinite(p_grad))
        np.testing.assert_array_equal(p_grad, 0.0)
        for leaf in jax.tree.leaves(eqx.filter(m_grad, eqx.is_array)):
            assert jnp.all(jnp.isfinite(leaf))

    @pytest.mark.parametrize("family", ("dinov3", "siglip2"))
    def test_fused_attention_path_matches_xla_and_handles_all_padded_naflex(
        self, family, monkeypatch
    ):
        import meristax.core.layers.attention as attn_mod
        from meristax.core.layers import with_attention_implementation

        orig_fused = attn_mod._fused_attention
        monkeypatch.setattr(
            attn_mod,
            "_fused_attention",
            lambda q, k, v, allowed=None, **kw: orig_fused(
                q,
                k,
                v,
                allowed,
                implementation="xla",
                **{key: val for key, val in kw.items() if key != "implementation"},
            ),
        )
        model_bf16 = _cast_floating(_build_family_vit(family), jnp.bfloat16)
        model_fused = with_attention_implementation(model_bf16, "cudnn")
        image = jr.normal(jr.PRNGKey(81), (3, 16, 24)).astype(jnp.bfloat16)
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )
        dummy = NaFlexImage(
            patches=jnp.zeros((6, 3, 8, 8), dtype=jnp.bfloat16),
            coords=jnp.full((6, 2), -1, dtype=jnp.int32),
            grid_shape=jnp.array([0, 0], dtype=jnp.int32),
        )

        np.testing.assert_allclose(
            model_fused(naflex, inference=True).astype(jnp.float32),
            model_bf16(naflex, inference=True).astype(jnp.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        for sample in (naflex, dummy):
            out = model_fused(sample, inference=True)
            grads = eqx.filter_grad(
                lambda m, x=sample: jnp.sum(
                    m(x, inference=True).astype(jnp.float32) ** 2
                )
            )(model_fused)
            assert jnp.all(jnp.isfinite(out))
            assert all(
                jnp.all(jnp.isfinite(leaf))
                for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_array))
            )

    @pytest.mark.parametrize("family", ("dinov3", "siglip2"))
    @pytest.mark.skipif(jax.default_backend() != "gpu", reason="cuDNN requires CUDA")
    def test_cudnn_mixed_precision_batch_with_empty_image(self, family):
        from meristax.core.layers import with_attention_implementation

        model = _cast_floating(_build_family_vit(family), jnp.bfloat16)
        image = (
            np.random.default_rng(42).standard_normal((3, 16, 24)).astype(np.float32)
        )
        sample = _to_jax(patchify_array(image, patch_size=8, max_patches=10))
        empty = NaFlexImage(
            jnp.zeros_like(sample.patches),
            jnp.full_like(sample.coords, -1),
            jnp.zeros_like(sample.grid_shape),
        )
        batch = jax.tree.map(lambda x, y: jnp.stack((x, y)), sample, empty)

        def loss(m):
            output = jax.vmap(lambda x: m(x, inference=True))(batch)
            return output[:, 0].astype(jnp.float32).sum(), output

        fused = with_attention_implementation(model, "cudnn")
        (_, actual), grads = eqx.filter_jit(
            eqx.filter_value_and_grad(loss, has_aux=True)
        )(fused)
        expected = model(sample.astype(jnp.bfloat16), inference=True)
        assert actual.dtype == jnp.bfloat16
        np.testing.assert_allclose(
            actual[0].astype(jnp.float32),
            expected.astype(jnp.float32),
            rtol=0.02,
            atol=0.01,
        )
        np.testing.assert_array_equal(actual[1].astype(jnp.float32), 0)
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(grads))

    @pytest.mark.parametrize("family", ("dinov3", "siglip2"))
    def test_bfloat16_forward_and_gradients_are_finite(self, family):
        model = _cast_floating(_build_family_vit(family), jnp.bfloat16)
        image = jr.normal(jr.PRNGKey(80), (3, 16, 24)).astype(jnp.bfloat16)
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )

        @eqx.filter_jit
        def eval_bf16(m, x):
            out = m(x, inference=True)
            grads = eqx.filter_grad(
                lambda mod: jnp.sum(mod(x, inference=True).astype(jnp.float32) ** 2)
            )(m)
            return out, grads

        out, grads = eval_bf16(model, naflex)
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))
        for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_array)):
            assert jnp.all(jnp.isfinite(leaf))

    def test_global_pos_embed_reg_and_non_contiguous_coords(self):
        model = mxvm.VisionTransformer(
            img_size=32,
            in_channels=3,
            dim=16,
            patch_size=8,
            num_heads=2,
            depths=[1],
            num_classes=0,
            reg_tokens=2,
            global_pos_embed_cls=True,
            global_pos_embed_reg=True,
            dynamic_img_size=True,
            key=jr.PRNGKey(42),
        )
        image = jr.normal(jr.PRNGKey(43), (3, 16, 24))
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )
        run = eqx.filter_jit(lambda m, x: m(x, inference=True))
        np.testing.assert_allclose(
            run(model, naflex), run(model, image), rtol=1e-4, atol=1e-4
        )

        # Non-contiguous valid coordinates with an interior (-1, -1) hole: valid
        # outputs stay identical to the compacted sequence and the hole stays 0.
        keep = jnp.array([0, 2, 5])
        compact = NaFlexImage(
            patches=naflex.patches[keep],
            coords=naflex.coords[keep],
            grid_shape=naflex.grid_shape,
        )
        gapped = NaFlexImage(
            patches=jnp.concatenate(
                [compact.patches[:1], jnp.zeros((1, 3, 8, 8)), compact.patches[1:]],
                axis=0,
            ),
            coords=jnp.concatenate(
                [
                    compact.coords[:1],
                    jnp.full((1, 2), -1, jnp.int32),
                    compact.coords[1:],
                ],
                axis=0,
            ),
            grid_shape=compact.grid_shape,
        )
        np.testing.assert_allclose(
            run(model, gapped), run(model, compact), rtol=1e-4, atol=1e-4
        )
        gapped_patches = eqx.filter_jit(
            lambda m, x: m.forward_features(x, inference=True)["x_norm_patchtokens"]
        )(model, gapped)
        np.testing.assert_array_equal(gapped_patches[1], 0.0)

    def test_prepare_tokens_rejects_naflex_image(self):
        model = _build_family_vit("dinov3")
        naflex = _to_jax(
            patchify_array(np.zeros((3, 16, 16), dtype=np.float32), patch_size=8)
        )
        with pytest.raises(ValueError, match="prepare_tokens requires a dense CHW"):
            model.prepare_tokens(naflex, key=None, inference=True)

    def test_siglip2_naflex_matches_transformers_reference(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        from transformers.models.siglip2.image_processing_siglip2 import (
            get_image_size_for_max_num_patches,
        )

        # 1. Host grid sizing matches official Siglip2ImageProcessor.
        for height, width, max_p in (
            (224, 224, 256),
            (480, 640, 128),
            (480, 640, 576),
            (1080, 1920, 256),
            (100, 2000, 64),
            (240, 320, 256),
            (600, 800, 128),
            (400, 600, 64),
        ):
            hf_h, hf_w = get_image_size_for_max_num_patches(height, width, 16, max_p)
            assert naflex_grid_size(
                height, width, patch_size=16, max_patches=max_p
            ) == (
                hf_h // 16,
                hf_w // 16,
            )

        # 2. Vision encoder parity against Siglip2VisionModel (NaFlex: bilinear+antialias)
        #    and SiglipVisionModel (fixed-res interpolate_pos_encoding: bicubic).
        torch.manual_seed(0)
        siglip2_cfg = transformers.Siglip2VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            num_patches=36,  # 6x6 learned pos-embed grid
            patch_size=8,
            hidden_act="gelu_pytorch_tanh",
            layer_norm_eps=1e-6,
            attention_dropout=0.0,
            vision_use_head=False,
        )
        siglip2_cfg._attn_implementation = "eager"
        hf_naflex = transformers.Siglip2VisionModel(siglip2_cfg).eval()

        siglip_cfg = transformers.SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=48,
            patch_size=8,
            hidden_act="gelu_pytorch_tanh",
            layer_norm_eps=1e-6,
            attention_dropout=0.0,
            vision_use_head=False,
        )
        siglip_cfg._attn_implementation = "eager"
        hf_fixed = transformers.SiglipVisionModel(siglip_cfg).eval()
        hf_fixed_vm = getattr(hf_fixed, "vision_model", hf_fixed)
        with torch.no_grad():
            lin_w = hf_naflex.embeddings.patch_embedding.weight
            conv_w = lin_w.reshape(32, 8, 8, 3).permute(0, 3, 1, 2).contiguous()
            hf_fixed_vm.embeddings.patch_embedding.weight.copy_(conv_w)
            hf_fixed_vm.embeddings.patch_embedding.bias.copy_(
                hf_naflex.embeddings.patch_embedding.bias
            )
            hf_fixed_vm.embeddings.position_embedding.weight.copy_(
                hf_naflex.embeddings.position_embedding.weight
            )
            hf_fixed_vm.encoder.load_state_dict(hf_naflex.encoder.state_dict())
            hf_fixed_vm.post_layernorm.load_state_dict(
                hf_naflex.post_layernorm.state_dict()
            )

        def _copy_weights(model):
            def _to_jnp(tensor):
                return jnp.asarray(tensor.detach().cpu().numpy(), dtype=jnp.float32)

            pe_w = (
                hf_naflex.embeddings.patch_embedding.weight.detach()
                .cpu()
                .numpy()
                .reshape(32, 8, 8, 3)
                .transpose(0, 3, 1, 2)
            )
            pe_b = (
                hf_naflex.embeddings.patch_embedding.bias.detach()
                .cpu()
                .numpy()[:, None, None]
            )
            updates = [
                (lambda m: m.patch_embed.proj.weight, jnp.asarray(pe_w)),
                (lambda m: m.patch_embed.proj.bias, jnp.asarray(pe_b)),
                (
                    lambda m: m.global_pos_embed.weight,
                    _to_jnp(hf_naflex.embeddings.position_embedding.weight),
                ),
                (lambda m: m.norm.weight, _to_jnp(hf_naflex.post_layernorm.weight)),
                (lambda m: m.norm.bias, _to_jnp(hf_naflex.post_layernorm.bias)),
            ]
            for idx, layer in enumerate(hf_naflex.encoder.layers):
                qkv_w = torch.cat(
                    [
                        layer.self_attn.q_proj.weight,
                        layer.self_attn.k_proj.weight,
                        layer.self_attn.v_proj.weight,
                    ],
                    dim=0,
                )
                qkv_b = torch.cat(
                    [
                        layer.self_attn.q_proj.bias,
                        layer.self_attn.k_proj.bias,
                        layer.self_attn.v_proj.bias,
                    ],
                    dim=0,
                )
                for attr, src in (
                    ("prenorm.weight", layer.layer_norm1.weight),
                    ("prenorm.bias", layer.layer_norm1.bias),
                    ("attn.qkv.weight", qkv_w),
                    ("attn.qkv.bias", qkv_b),
                    ("attn.proj.weight", layer.self_attn.out_proj.weight),
                    ("attn.proj.bias", layer.self_attn.out_proj.bias),
                    ("norm.weight", layer.layer_norm2.weight),
                    ("norm.bias", layer.layer_norm2.bias),
                    ("mlp.fc1.weight", layer.mlp.fc1.weight),
                    ("mlp.fc1.bias", layer.mlp.fc1.bias),
                    ("mlp.fc2.weight", layer.mlp.fc2.weight),
                    ("mlp.fc2.bias", layer.mlp.fc2.bias),
                ):
                    updates.append(
                        (
                            lambda m, i=idx, get=operator.attrgetter(attr): get(
                                m.blocks[0].blocks[i]
                            ),
                            _to_jnp(src),
                        )
                    )
            for getter, value in updates:
                model = eqx.tree_at(getter, model, value)
            return model

        base_kwargs = {
            "img_size": 48,
            "patch_size": 8,
            "dim": 32,
            "num_heads": [4],
            "depths": [2],
            "mlp_ratio": 2.0,
            "global_pool": "avg",
            "key": jr.PRNGKey(0),
        }
        mx_naflex = _copy_weights(
            mxvm.siglip2_vitb16_256(
                **base_kwargs,
                interpolate_mode="bilinear",
                interpolate_antialias=True,
            )
        )
        mx_fixed = _copy_weights(mxvm.siglip2_vitb16_256(**base_kwargs))

        rng = np.random.default_rng(7)
        grids = [(6, 6), (4, 7), (8, 3), (1, 10)]
        max_patches = 40
        mx_items, chws, hf_pvals, hf_masks = [], [], [], []
        for gh, gw in grids:
            chw = rng.standard_normal((3, gh * 8, gw * 8)).astype(np.float32)
            chws.append(chw)
            item = patchify_array(chw, patch_size=8, max_patches=max_patches)
            mx_items.append(item)
            hf_pvals.append(item.patches.transpose(0, 2, 3, 1).reshape(max_patches, -1))
            hf_masks.append(item.valid_mask.astype(np.int32))

        batch = _to_jax(collate_naflex(mx_items, max_patches=max_patches))

        with torch.no_grad():
            hf_naflex_tokens = hf_naflex(
                pixel_values=torch.from_numpy(np.stack(hf_pvals)),
                pixel_attention_mask=torch.from_numpy(np.stack(hf_masks)),
                spatial_shapes=torch.tensor(grids, dtype=torch.long),
            ).last_hidden_state.numpy()

        with jax.default_matmul_precision("highest"):
            mx_naflex_tokens = np.asarray(
                jax.vmap(lambda x: mx_naflex.forward_features(x, inference=True))(
                    batch
                )["x_norm_patchtokens"]
            )
            mx_naflex_pooled = np.asarray(
                jax.vmap(lambda x: mx_naflex(x, inference=True))(batch)
            )
            mx_fixed_tokens = np.asarray(
                jax.vmap(lambda x: mx_fixed.forward_features(x, inference=True))(batch)[
                    "x_norm_patchtokens"
                ]
            )

        for idx, (gh, gw) in enumerate(grids):
            n_valid = gh * gw
            np.testing.assert_allclose(
                mx_naflex_tokens[idx, :n_valid],
                hf_naflex_tokens[idx, :n_valid],
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_array_equal(mx_naflex_tokens[idx, n_valid:], 0.0)
            np.testing.assert_allclose(
                mx_naflex_pooled[idx],
                hf_naflex_tokens[idx, :n_valid].mean(axis=0),
                rtol=1e-5,
                atol=1e-5,
            )
            with torch.no_grad():
                hf_fixed_tokens = (
                    hf_fixed(
                        pixel_values=torch.from_numpy(chws[idx])[None],
                        interpolate_pos_encoding=True,
                    )
                    .last_hidden_state[0]
                    .numpy()
                )
            np.testing.assert_allclose(
                mx_fixed_tokens[idx, :n_valid],
                hf_fixed_tokens,
                rtol=1e-5,
                atol=1e-5,
            )


# ---------------------------------------------------------------------------
# 4. Ecosystem interop: finetune (FeatureSpec, LoRA, VPT), quantize, ONNX
# ---------------------------------------------------------------------------


class TestNaFlexEcosystemInterop:
    def test_finetune_extract_features_probes_and_feature_specs_on_naflex(self):
        model = _build_family_vit("dinov3", depths=[2])
        model = eqx.tree_at(
            lambda m: m.norm.bias, model, jnp.full_like(model.norm.bias, 1.5)
        )
        image = jr.normal(jr.PRNGKey(90), (3, 16, 24))
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )
        full_valid = jnp.concatenate(
            [jnp.ones((model.num_prefix_tokens,), dtype=jnp.bool_), naflex.valid_mask]
        )

        # 1. Default pool="auto", mean_patch, cls_patch_mean, mean_token,
        #    LinearProbe, and AttentionPoolingProbe (both positional and x= kwarg).
        for pool in ("auto", "mean_patch", "cls_patch_mean", "mean_token"):
            ref = mxft.extract_features(model, image, pool=pool, inference=True)
            np.testing.assert_allclose(
                mxft.extract_features(model, naflex, pool=pool, inference=True),
                ref,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                mxft.extract_features(model, x=naflex, pool=pool, inference=True),
                ref,
                rtol=1e-4,
                atol=1e-4,
            )
        linear_probe = mxft.make_linear_probe(
            model, in_features=16, out_features=4, key=jr.PRNGKey(97)
        )
        linear_ref = linear_probe(image, inference=True)
        np.testing.assert_allclose(
            linear_probe(naflex, inference=True), linear_ref, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            linear_probe(x=naflex, inference=True), linear_ref, rtol=1e-4, atol=1e-4
        )
        for prepend_cls, n_last in ((False, None), (True, None), (True, 2)):
            in_features = 16 * (n_last or 1)
            attn_probe = mxft.make_attention_pool_probe(
                model,
                in_features=in_features,
                out_features=4,
                embed_dim=16,
                num_heads=2,
                n_last_blocks=n_last,
                prepend_cls_token=prepend_cls,
                key=jr.PRNGKey(98),
            )
            attn_ref = attn_probe(image, inference=True)
            np.testing.assert_allclose(
                attn_probe(naflex, inference=True), attn_ref, rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(
                attn_probe(x=naflex, inference=True), attn_ref, rtol=1e-4, atol=1e-4
            )

        # 2. Explicit FeatureSpec across endpoints, selections, and mask_field shapes.
        spec = mxft.FeatureSpec(
            endpoint="forward_features",
            output_layout="BNC",
            token_selection="patches",
            pooling="mean_patch",
            mask_field="x.valid_mask",
            mask_polarity="valid",
            return_metadata=True,
        )
        result = mxft.extract_features(model, naflex, feature_spec=spec, inference=True)
        expected_native = model(image, inference=True)
        np.testing.assert_allclose(
            result.features, expected_native, rtol=1e-4, atol=1e-4
        )
        assert result.levels[0].patch_size == (8, 8)
        assert result.levels[0].grid_size is None
        assert result.levels[0].input_size is None

        np.testing.assert_allclose(
            mxft.extract_features(
                model,
                x=naflex,
                feature_spec=mxft.FeatureSpec(
                    "forward_features", "BNC", "all", "native"
                ),
                inference=True,
            ),
            expected_native,
            rtol=1e-4,
            atol=1e-4,
        )

        dense_tokens = model.features(image, inference=True)
        expected_patch_mean = jnp.mean(dense_tokens[model.num_prefix_tokens :], axis=0)
        expected_cls_patch = jnp.concatenate([dense_tokens[0], expected_patch_mean])

        for sp, kw, expected in (
            (
                mxft.FeatureSpec("forward_features", "BNC", "all", "native"),
                {},
                expected_native,
            ),
            (
                mxft.FeatureSpec(
                    "features",
                    "BNC",
                    "patches",
                    "mean_patch",
                    mask_field="x.valid_mask",
                    mask_polarity="valid",
                ),
                {},
                expected_patch_mean,
            ),
            (
                mxft.FeatureSpec(
                    "features",
                    "BNC",
                    "patches",
                    "mean_patch",
                    mask_field="attn_mask",
                    mask_polarity="valid",
                ),
                {"attn_mask": full_valid},
                expected_patch_mean,
            ),
            (
                mxft.FeatureSpec(
                    "features",
                    "BNC",
                    "all",
                    "cls_patch_mean",
                    mask_field="x.valid_mask",
                    mask_polarity="valid",
                ),
                {},
                expected_cls_patch,
            ),
            (
                mxft.FeatureSpec(
                    "features",
                    "BNC",
                    "all",
                    "cls_patch_mean",
                    mask_field="attn_mask",
                    mask_polarity="valid",
                ),
                {"attn_mask": full_valid},
                expected_cls_patch,
            ),
            (
                mxft.FeatureSpec(
                    "forward_features",
                    "BNC",
                    "all",
                    "cls_patch_mean",
                    mask_field="x.valid_mask",
                    mask_polarity="valid",
                ),
                {},
                expected_cls_patch,
            ),
            (
                mxft.FeatureSpec(
                    "forward_features",
                    "BNC",
                    "all",
                    "cls_patch_mean",
                    mask_field="attn_mask",
                    mask_polarity="valid",
                ),
                {"attn_mask": full_valid},
                expected_cls_patch,
            ),
        ):
            got = mxft.extract_features(
                model, naflex, feature_spec=sp, inference=True, **kw
            )
            np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

        # Masked attention pooling & intermediate_features with patch-only mask.
        att_ref = mxft.extract_features(
            model,
            image,
            feature_spec=mxft.FeatureSpec("features", "BNC", "patches", "attention"),
            key=jr.PRNGKey(99),
            inference=True,
        )
        for field, kw in (
            ("x.valid_mask", {}),
            ("attn_mask", {"attn_mask": full_valid}),
        ):
            att_got = mxft.extract_features(
                model,
                naflex,
                feature_spec=mxft.FeatureSpec(
                    "features",
                    "BNC",
                    "patches",
                    "attention",
                    mask_field=field,
                    mask_polarity="valid",
                ),
                key=jr.PRNGKey(99),
                inference=True,
                **kw,
            )
            np.testing.assert_allclose(att_got, att_ref, rtol=1e-4, atol=1e-4)

        inter_spec = mxft.FeatureSpec(
            "intermediate_features",
            "BNC",
            "patches",
            "mean_patch",
            endpoint_options={"n_last_blocks": 2, "apply_norm": True},
            layer_aggregation={"method": "mean"},
            mask_field="x.valid_mask",
            mask_polarity="valid",
        )
        inter_ref = mxft.extract_features(
            model,
            image,
            feature_spec=mxft.FeatureSpec(
                "intermediate_features",
                "BNC",
                "patches",
                "mean_patch",
                endpoint_options={"n_last_blocks": 2, "apply_norm": True},
                layer_aggregation={"method": "mean"},
            ),
            inference=True,
        )
        np.testing.assert_allclose(
            mxft.extract_features(
                model, naflex, feature_spec=inter_spec, inference=True
            ),
            inter_ref,
            rtol=1e-4,
            atol=1e-4,
        )

    @pytest.mark.parametrize("depth", ("shallow", "deep"))
    @pytest.mark.parametrize("family", ("dinov3", "siglip2", "vit5"))
    def test_vpt_prompted_model_endpoints_and_feature_specs_match_dense(
        self, depth, family
    ):
        base = _build_family_vit(family, depths=[2], dynamic_img_size=True)
        if hasattr(base.norm, "bias") and base.norm.bias is not None:
            base = eqx.tree_at(
                lambda m: m.norm.bias, base, jnp.full_like(base.norm.bias, 1.5)
            )
        prompted = mxft.apply_prompts(
            base,
            mxft.PromptConfig(num_tokens=3, depth=depth, prepend_to="after_cls"),
            key=jr.PRNGKey(91),
        )
        image = jr.normal(jr.PRNGKey(92), (3, 16, 24))
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )

        # __call__, forward_features, intermediate_features, extract_features(pool="auto")
        dense_out = prompted(image, inference=True)
        np.testing.assert_allclose(
            prompted(naflex, inference=True), dense_out, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            prompted(x=naflex, inference=True), dense_out, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            mxft.extract_features(prompted, naflex, pool="auto", inference=True),
            mxft.extract_features(prompted, image, pool="auto", inference=True),
            rtol=1e-4,
            atol=1e-4,
        )

        suffix = base.num_suffix_tokens
        fwd = prompted.forward_features(naflex, inference=True)
        pad_start = fwd.shape[0] - suffix - 4
        pad_end = fwd.shape[0] - suffix
        np.testing.assert_array_equal(fwd[pad_start:pad_end], 0.0)
        np.testing.assert_allclose(
            prompted.forward_features(x=naflex, inference=True),
            fwd,
            rtol=1e-4,
            atol=1e-4,
        )

        taps = prompted.intermediate_features(
            naflex, inference=True, indices=(0, 1), apply_norm=True
        )
        for tap in taps:
            np.testing.assert_array_equal(tap[pad_start:pad_end], 0.0)
        for tap_kw, tap_pos in zip(
            prompted.intermediate_features(
                x=naflex, inference=True, indices=(0, 1), apply_norm=True
            ),
            taps,
            strict=True,
        ):
            np.testing.assert_allclose(tap_kw, tap_pos, rtol=1e-4, atol=1e-4)

        # FeatureSpec with BOTH patch-only x.valid_mask and full prompted attn_mask.
        if family == "dinov3" and depth == "deep":
            prompted_full_valid = jnp.concatenate(
                [jnp.ones((1 + 3 + 4,), dtype=jnp.bool_), naflex.valid_mask]
            )
            for excl in (True, False):
                ref = mxft.extract_features(
                    prompted,
                    image,
                    feature_spec=mxft.FeatureSpec(
                        "forward_features",
                        "BNC",
                        "all",
                        "mean_patch",
                        exclude_prompt_tokens=excl,
                    ),
                    inference=True,
                )
                got_patch = mxft.extract_features(
                    prompted,
                    naflex,
                    feature_spec=mxft.FeatureSpec(
                        "forward_features",
                        "BNC",
                        "all",
                        "mean_patch",
                        exclude_prompt_tokens=excl,
                        mask_field="x.valid_mask",
                        mask_polarity="valid",
                    ),
                    inference=True,
                )
                got_full = mxft.extract_features(
                    prompted,
                    naflex,
                    feature_spec=mxft.FeatureSpec(
                        "forward_features",
                        "BNC",
                        "all",
                        "mean_patch",
                        exclude_prompt_tokens=excl,
                        mask_field="attn_mask",
                        mask_polarity="valid",
                    ),
                    attn_mask=prompted_full_valid,
                    inference=True,
                )
                np.testing.assert_allclose(got_patch, ref, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(got_full, ref, rtol=1e-4, atol=1e-4)

        # Prefix-free model with after_cls and leading padded slot keeps slot 0 zeroed.
        if family == "siglip2" and depth == "shallow":
            gapped = NaFlexImage(
                patches=jnp.concatenate(
                    [jnp.zeros((1, 3, 8, 8)), naflex.patches[:6]], axis=0
                ),
                coords=jnp.concatenate(
                    [jnp.full((1, 2), -1, jnp.int32), naflex.coords[:6]], axis=0
                ),
                grid_shape=naflex.grid_shape,
            )
            gapped_feat = prompted.features(gapped, inference=True)
            np.testing.assert_array_equal(gapped_feat[0], 0.0)
            assert float(jnp.max(jnp.abs(gapped_feat[1]))) > 0.0

    def test_finetune_recipes_step_with_finite_gradients_on_naflex_batch(self):
        base = _build_family_vit("dinov3", depths=[2], num_classes=4)
        batch = _to_jax(
            collate_naflex(
                [
                    patchify_array(
                        np.asarray(jr.normal(jr.PRNGKey(101), (3, 16, 24))),
                        patch_size=8,
                    ),
                    patchify_array(
                        np.asarray(jr.normal(jr.PRNGKey(102), (3, 24, 16))),
                        patch_size=8,
                    ),
                ],
                max_patches=10,
            )
        )
        lora_model = mxft.lora_transformer(base, key=jr.PRNGKey(103), rank=2, alpha=4.0)
        vpt_model = mxft.vpt_deep(base, key=jr.PRNGKey(104), num_tokens=3)
        for plan in (
            mxft.full_ft_llrd(base),
            mxft.prepare_finetune(
                lora_model, trainable=mxft.TrainableSpec(mode="peft")
            ),
            mxft.prepare_finetune(vpt_model, trainable=mxft.TrainableSpec(mode="peft")),
        ):

            @eqx.filter_jit
            def step(trainable, frozen=plan.frozen):
                def loss_fn(params):
                    mod = eqx.combine(params, frozen)
                    logits = jax.vmap(lambda x, k: mod(x, key=k, inference=False))(
                        batch, jr.split(jr.PRNGKey(105), 2)
                    )
                    return jnp.mean(logits**2)

                return eqx.filter_value_and_grad(loss_fn)(trainable)

            loss, grads = step(plan.trainable)
            assert jnp.isfinite(loss)
            grad_leaves = [
                leaf for leaf in jax.tree.leaves(grads) if eqx.is_array(leaf)
            ]
            assert grad_leaves
            assert all(jnp.all(jnp.isfinite(leaf)) for leaf in grad_leaves)
            assert any(jnp.any(leaf != 0) for leaf in grad_leaves)

    def test_lora_and_lignax_quantization_work_on_naflex(self):
        import lignax

        base = _build_family_vit("siglip2")
        image = jr.normal(jr.PRNGKey(93), (3, 16, 24))
        naflex = _to_jax(
            patchify_array(np.asarray(image), patch_size=8, max_patches=10)
        )

        lora = mxft.apply_lora(
            base,
            mxft.LoRAConfig(rank=2, alpha=4.0),
            key=jr.PRNGKey(94),
        )
        run = eqx.filter_jit(lambda m, x: m(x, inference=True))
        np.testing.assert_allclose(
            run(lora, naflex),
            run(lora, image),
            rtol=1e-4,
            atol=1e-4,
        )

        q_plan = mxq.weight_plan(base, lignax.presets.w8_per_channel, min_in_features=4)
        q_model = lignax.convert(lignax.prepare(base, q_plan))
        run_q = eqx.filter_jit(
            lambda m, x: mxq.call_resolved(m, lambda mod: mod(x, inference=True))
        )
        q_naflex = run_q(q_model, naflex)
        q_dense = run_q(q_model, image)
        np.testing.assert_allclose(q_naflex, q_dense, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("family", ("dinov3", "siglip2", "dinov2_reg", "vit5"))
    def test_naflex_vit_exports_to_onnx_with_runtime_parity(self, family):
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        to_onnx = pytest.importorskip("jax2onnx").to_onnx
        model = _build_family_vit(family, dynamic_img_size=True)
        batch = _to_jax(
            collate_naflex(
                [
                    patchify_array(
                        np.asarray(jr.normal(jr.PRNGKey(95), (3, 16, 24))),
                        patch_size=8,
                    ),
                    patchify_array(
                        np.asarray(jr.normal(jr.PRNGKey(96), (3, 24, 16))),
                        patch_size=8,
                    ),
                ],
                max_patches=10,
            )
        )

        def forward(patches, coords, grid_shape):
            return jax.vmap(
                lambda p, c, g: model(NaFlexImage(p, c, g), inference=True)
            )(patches, coords, grid_shape)

        exported = to_onnx(
            forward,
            inputs=[batch.patches, batch.coords, batch.grid_shape],
            opset=18,
            input_names=["patches", "coords", "grid_shape"],
            output_names=["output"],
        )
        onnx.checker.check_model(exported)
        assert "Resize" not in {node.op_type for node in exported.graph.node}

        session = ort.InferenceSession(
            exported.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        (actual,) = session.run(
            ["output"],
            {
                "patches": np.asarray(batch.patches),
                "coords": np.asarray(batch.coords),
                "grid_shape": np.asarray(batch.grid_shape),
            },
        )
        expected = np.asarray(
            jax.jit(forward)(batch.patches, batch.coords, batch.grid_shape)
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
