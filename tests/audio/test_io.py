import wave
from dataclasses import FrozenInstanceError, asdict, replace

import numpy as np
import pytest

from meristax.audio import (
    get_ast_preprocessing_spec,
    load_ast_wav,
    preprocess_ast_waveform,
)
from meristax.audio.io import (
    decode_pcm16_wav,
    mono_float32,
    resample_sinc_interp_hann,
)

AUDIOSPEC = get_ast_preprocessing_spec("ast_base_patch16_audioset_10_10_0_4593")
SPEECHSPEC = get_ast_preprocessing_spec(
    "ast_base_patch16_speechcommands_v2_10_10_0_9812"
)


def _tone(sample_rate=16_000, seconds=1.0):
    time = np.arange(round(sample_rate * seconds), dtype=np.float32) / sample_rate
    return (
        0.35 * np.sin(2 * np.pi * 440 * time) + 0.15 * np.sin(2 * np.pi * 997 * time)
    ).astype(np.float32)


def test_checkpoint_specs_are_immutable_and_complete():
    assert AUDIOSPEC.sample_rate == 16_000
    assert AUDIOSPEC.max_frames == 1024
    assert AUDIOSPEC.num_mel_bins == 128
    assert SPEECHSPEC.max_frames == 128
    assert SPEECHSPEC.normalization_mean == -6.845978
    assert asdict(AUDIOSPEC)["checkpoint_revision"] == (
        "f826b80d28226b62986cc218e5cec390b1096902"
    )
    assert type(AUDIOSPEC)(**asdict(AUDIOSPEC)) == AUDIOSPEC
    assert type(AUDIOSPEC).from_dict(AUDIOSPEC.to_dict()) == AUDIOSPEC
    assert AUDIOSPEC.fingerprint() != SPEECHSPEC.fingerprint()
    with pytest.raises(ValueError, match="ast-v1"):
        type(AUDIOSPEC).from_dict(SPEECHSPEC.to_dict() | {"schema": "other"})
    with pytest.raises(FrozenInstanceError):
        AUDIOSPEC.max_frames = 10


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sample_rate", 0, "sample_rate"),
        ("channel_policy", "left", "channel policy"),
        ("resampling_method", "linear", "sinc_interp_hann"),
        ("fft_length", 400, "power of two"),
        ("snip_edges", False, "snip_edges=True"),
        ("normalization_std", 0.0, "Normalization"),
        ("crop_policy", "center", "end-cropping"),
    ],
)
def test_checkpoint_spec_rejects_incompatible_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(AUDIOSPEC, **{field: value})


def test_unknown_variant_names_supported_specs():
    with pytest.raises(ValueError, match="Supported variants"):
        get_ast_preprocessing_spec("ast_base_patch16_224")


def test_waveform_happy_path_padding_and_dtype():
    features = preprocess_ast_waveform(_tone(), 16_000, spec=AUDIOSPEC)

    assert features.shape == (1024, 128)
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))
    expected_padding = (0.0 - AUDIOSPEC.normalization_mean) / (
        AUDIOSPEC.normalization_std * AUDIOSPEC.normalization_scale
    )
    np.testing.assert_allclose(features[-1], expected_padding)


def test_multichannel_policy_averages_channels():
    waveform = _tone()
    stereo = np.stack([waveform, waveform * 0.5])

    actual = preprocess_ast_waveform(stereo, 16_000, spec=SPEECHSPEC)
    expected = preprocess_ast_waveform(waveform * 0.75, 16_000, spec=SPEECHSPEC)

    np.testing.assert_array_equal(actual, expected)


def test_resampling_is_deterministic():
    waveform = _tone(sample_rate=8_000)

    first = preprocess_ast_waveform(waveform, 8_000, spec=SPEECHSPEC)
    second = preprocess_ast_waveform(waveform, 8_000, spec=SPEECHSPEC)

    np.testing.assert_array_equal(first, second)


def test_long_waveform_is_truncated_at_frame_boundary():
    waveform = _tone(seconds=2.0)
    samples_for_128_frames = 400 + 127 * 160

    long_features = preprocess_ast_waveform(waveform, 16_000, spec=SPEECHSPEC)
    boundary_features = preprocess_ast_waveform(
        waveform[:samples_for_128_frames], 16_000, spec=SPEECHSPEC
    )

    np.testing.assert_array_equal(long_features, boundary_features)


@pytest.mark.parametrize(
    ("waveform", "sampling_rate", "error", "message"),
    [
        (np.array([], dtype=np.float32), 16_000, ValueError, "one sample"),
        (np.zeros(399, dtype=np.float32), 16_000, ValueError, "at least 400"),
        (np.zeros((1, 1, 1), dtype=np.float32), 16_000, ValueError, "shape"),
        (np.array([np.nan], dtype=np.float32), 16_000, ValueError, "finite"),
        (np.array([1.1], dtype=np.float32), 16_000, ValueError, "normalized"),
        (np.zeros(400, dtype=np.float32), 0, ValueError, "positive"),
        (np.zeros(400, dtype=np.float32), 16_000.0, TypeError, "integer"),
        (np.zeros(400, dtype=np.float32), True, TypeError, "integer"),
    ],
)
def test_invalid_waveform_inputs(waveform, sampling_rate, error, message):
    with pytest.raises(error, match=message):
        preprocess_ast_waveform(waveform, sampling_rate, spec=SPEECHSPEC)


@pytest.mark.parametrize(("orig", "new", "length"), [(5, 3, 5), (3, 5, 12)])
def test_resample_stereo_impulse_with_partial_final_phase(orig, new, length):
    waveform = np.zeros((2, 7), dtype=np.float32)
    waveform[:, 0] = [1.0, -0.5]
    actual = resample_sinc_interp_hann(waveform, orig, new)
    scale = 0.99 * min(orig, new) / orig
    t = np.arange(length) * (orig / new) * scale
    kernel = np.where(t < 6, np.sinc(t) * np.cos(np.pi * t / 12) ** 2 * scale, 0)
    np.testing.assert_allclose(actual, waveform[:, :1] * kernel, atol=1e-7)


def test_resample_sinc_interp_hann_edge_cases():
    empty_1d = resample_sinc_interp_hann(
        np.zeros((0,), dtype=np.float32), 8_000, 16_000
    )
    assert empty_1d.shape == (0,)
    assert empty_1d.dtype == np.float32

    empty_2d = resample_sinc_interp_hann(
        np.zeros((2, 0), dtype=np.float32), 44_100, 16_000
    )
    assert empty_2d.shape == (2, 0)
    assert empty_2d.dtype == np.float32

    tone = _tone(sample_rate=16_000, seconds=0.1)
    same = resample_sinc_interp_hann(tone, 16_000, 16_000)
    assert same is not tone
    np.testing.assert_array_equal(same, tone)

    stereo = np.stack([tone, tone * 0.5])
    resampled_stereo = resample_sinc_interp_hann(stereo, 16_000, 8_000)
    assert resampled_stereo.shape == (2, 800)
    assert resampled_stereo.dtype == np.float32
    np.testing.assert_allclose(
        resampled_stereo[1], resampled_stereo[0] * 0.5, atol=1e-6
    )

    with pytest.raises(TypeError, match="orig_freq"):
        resample_sinc_interp_hann(tone, True, 16_000)
    with pytest.raises(ValueError, match="new_freq"):
        resample_sinc_interp_hann(tone, 16_000, 0)
    with pytest.raises(ValueError, match="rolloff"):
        resample_sinc_interp_hann(tone, 16_000, 8_000, rolloff=0.0)
    with pytest.raises(ValueError, match="shape"):
        resample_sinc_interp_hann(np.zeros((1, 1, 10), dtype=np.float32), 16_000, 8_000)


def test_decode_pcm16_wav_rejects_corrupt_and_non_wav_files(tmp_path):
    corrupt = tmp_path / "bad.wav"
    corrupt.write_bytes(b"not a wav file")

    with pytest.raises(ValueError, match="uncompressed 16-bit PCM WAV"):
        decode_pcm16_wav(corrupt)

    mono = mono_float32(np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32))
    np.testing.assert_array_equal(mono, np.array([0.5, -0.5], dtype=np.float32))


def test_load_ast_wav_decodes_pcm16_and_applies_channel_policy(tmp_path):
    waveform = _tone()
    stereo = np.stack([waveform, waveform * 0.5])
    interleaved = np.round(stereo.T * 32767).astype("<i2")
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(interleaved.tobytes())

    actual = load_ast_wav(path, spec=SPEECHSPEC)
    decoded = interleaved.astype(np.float32).T / 32768.0
    expected = preprocess_ast_waveform(decoded, 16_000, spec=SPEECHSPEC)

    np.testing.assert_array_equal(actual, expected)
