from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import meristax.audio.models as am
from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform
from meristax.audio.io import resample_sinc_interp_hann
from support.reference_cache import require_cached_variant

DATA_DIR = Path(__file__).parents[1] / "data"
KEY = jax.random.PRNGKey(42)
CASES = (
    (
        "ast_base_patch16_audioset_10_10_0_4593",
        am.ast_base_patch16_audioset_10_10_0_4593,
    ),
    (
        "ast_base_patch16_speechcommands_v2_10_10_0_9812",
        am.ast_base_patch16_speechcommands_v2_10_10_0_9812,
    ),
)
RESAMPLING_RATES = (8_000, 22_050, 44_100, 48_000)


def _waveform():
    time = np.arange(16_000, dtype=np.float32) / 16_000
    return (
        0.35 * np.sin(2 * np.pi * 440 * time) + 0.15 * np.sin(2 * np.pi * 997 * time)
    ).astype(np.float32)


@pytest.mark.parametrize("sample_rate", RESAMPLING_RATES)
def test_pure_numpy_resampling_matches_pinned_torchaudio_reference(sample_rate):
    reference = np.load(DATA_DIR / "ast_resampling_reference.npz", allow_pickle=False)
    actual = resample_sinc_interp_hann(
        reference[f"input_{sample_rate}"], sample_rate, 16_000
    )

    np.testing.assert_allclose(
        actual, reference[f"resampled_{sample_rate}"], atol=1e-4, rtol=0
    )


@pytest.mark.parametrize(("variant", "factory"), CASES)
@pytest.mark.reference_parity
def test_raw_waveform_matches_pinned_upstream_features(variant, factory):
    del factory
    reference = np.load(DATA_DIR / f"{variant}_raw_audio_reference.npz")
    actual = preprocess_ast_waveform(
        _waveform(), 16_000, spec=get_ast_preprocessing_spec(variant)
    )

    np.testing.assert_allclose(actual, reference["input_values"], atol=5e-4, rtol=0)


@pytest.mark.parametrize(("variant", "factory"), CASES)
@pytest.mark.reference_parity
def test_raw_waveform_matches_pinned_upstream_ast_outputs(variant, factory):
    require_cached_variant(variant)
    reference = np.load(DATA_DIR / f"{variant}_raw_audio_reference.npz")
    input_values = jnp.asarray(
        preprocess_ast_waveform(
            _waveform(), 16_000, spec=get_ast_preprocessing_spec(variant)
        )
    )
    model = factory(pretrained=True)

    features = model.forward_features(input_values, key=KEY, inference=True)
    logits = model(input_values, key=KEY, inference=True)

    np.testing.assert_allclose(
        features["x_norm_cls_token"], reference["cls_token"], atol=5e-4, rtol=0
    )
    np.testing.assert_allclose(
        features["x_norm_dist_token"], reference["dist_token"], atol=5e-4, rtol=0
    )
    np.testing.assert_allclose(logits, reference["logits"], atol=5e-4, rtol=0)
