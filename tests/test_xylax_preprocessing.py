"""Cross-library checks for installations with Xylax vision and acoustic extras."""

from pathlib import Path

import numpy as np
import pytest
from models.audio_preprocessing import VARIANTS as AST_VARIANTS
from models.audio_preprocessing import deterministic_waveform

from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform
from meristax.vision import ImageTransform, get_image_preprocessing_spec

xylax = pytest.importorskip("xylax")
DATA = Path(__file__).parent / "data"


def _evaluate(pipeline, record):
    from xylax.core.specs import LoaderOptions

    loader = xylax.load(
        xylax.sources.wrap([record]),
        pipeline,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )
    with loader.iter_ready() as batches:
        return next(batches)


@pytest.mark.parametrize("suffix", ["", "_seg", "_pose", "_obb", "_obj365", "_cls"])
def test_worker_pixels_match_standalone_preprocessing(suffix):
    from xylax.vision import from_image_preprocessing_spec

    spec = get_image_preprocessing_spec("libreyolo26_n" + suffix)
    pipeline = from_image_preprocessing_spec(spec.to_dict(), labeled=False)
    image = np.random.default_rng(42).integers(0, 256, (425, 641, 3), dtype=np.uint8)
    prepared = spec.preprocess(image)
    batch = _evaluate(pipeline, {"image": image})
    np.testing.assert_allclose(batch["image"][0], prepared.pixels, atol=5e-7, rtol=0)
    if suffix != "_cls":
        geometry = batch["geometry"]
        np.testing.assert_array_equal(geometry["original_size"][0], image.shape[:2])
        np.testing.assert_array_equal(
            geometry["post_padding"][0, 2::-2], prepared.transform.padding
        )
        assert (
            ImageTransform.from_geometry({k: v[0] for k, v in geometry.items()})
            == prepared.transform
        )


@pytest.mark.parametrize("variant", AST_VARIANTS)
def test_batched_ast_matches_upstream_and_resampled_stereo(variant):
    from xylax.acoustic import from_ast_preprocessing_spec

    spec = get_ast_preprocessing_spec(variant)
    pipeline = from_ast_preprocessing_spec(spec.to_dict())
    tone = deterministic_waveform()
    with np.load(DATA / f"{variant}_raw_audio_reference.npz") as reference:
        values = _evaluate(
            pipeline, {"waveform": tone, "sample_rate": 16000, "label": 1}
        )["features"][0]
        np.testing.assert_allclose(values, reference["input_values"], atol=5e-4, rtol=0)
    stereo = np.stack([tone, tone * 0.5], axis=1)
    resampled = _evaluate(
        pipeline, {"waveform": stereo, "sample_rate": 22050, "label": 1}
    )["features"][0]
    np.testing.assert_allclose(
        resampled,
        preprocess_ast_waveform(stereo.T, 22050, spec=spec),
        atol=5e-4,
        rtol=0,
    )


def test_packed_records_keep_model_specific_token_layouts():
    from meristax.multimodal import EmbeddingGemma2PreprocessingSpec, preprocess_image
    from meristax.vision import NaFlexPreprocessingSpec, collate_naflex

    image = np.zeros((32, 48, 3), np.uint8)
    patches = NaFlexPreprocessingSpec(patch_size=16, max_patches=6)
    multimodal = EmbeddingGemma2PreprocessingSpec(image_max_soft_tokens=70)

    def prepare(record):
        rgb = record["image"]
        return {
            "patches": patches.preprocess(rgb),
            "vision": preprocess_image(
                rgb, max_soft_tokens=multimodal.image_max_soft_tokens
            ),
        }

    source = xylax.sources.wrap([{"image": image}], adapter=prepare)
    row = source[0]
    batch = collate_naflex([row["patches"]], max_patches=6)
    assert batch.patches.shape == (1, 6, 3, 16, 16)
    pixels, positions, tokens = row["vision"]
    assert tokens <= 70
    assert len(positions) == len(pixels)


@pytest.mark.reference_parity
@pytest.mark.parametrize("variant", AST_VARIANTS)
def test_checkpoint_pipeline_matches_upstream_ast_tokens_and_logits(variant):
    from xylax.acoustic import from_ast_preprocessing_spec

    from meristax.audio import models
    from support.reference_cache import require_cached_variant

    require_cached_variant(variant)
    pipeline = from_ast_preprocessing_spec(
        get_ast_preprocessing_spec(variant).to_dict()
    )
    values = _evaluate(
        pipeline,
        {"waveform": deterministic_waveform(), "sample_rate": 16000, "label": 1},
    )["features"][0]
    model = getattr(models, variant)(pretrained=True, verify="strict")
    features = model.forward_features(values, key=None, inference=True)
    with np.load(DATA / f"{variant}_raw_audio_reference.npz") as reference:
        for name in ("cls_token", "dist_token"):
            np.testing.assert_allclose(
                features["x_norm_" + name], reference[name], atol=5e-4, rtol=0
            )
        np.testing.assert_allclose(
            model(values, key=None, inference=True),
            reference["logits"],
            atol=5e-4,
            rtol=0,
        )
