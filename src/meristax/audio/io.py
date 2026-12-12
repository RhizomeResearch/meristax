"""Checkpoint-linked waveform preprocessing for pretrained AST models."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType

import numpy as np

__all__ = [
    "AudioPreprocessingSpec",
    "decode_pcm16_wav",
    "get_ast_preprocessing_spec",
    "load_ast_wav",
    "mono_float32",
    "preprocess_ast_waveform",
    "resample_sinc_interp_hann",
]


@dataclass(frozen=True, slots=True)
class AudioPreprocessingSpec:
    """Immutable preprocessing contract for one upstream AST checkpoint."""

    variant: str
    checkpoint: str
    checkpoint_revision: str
    feature_extractor: str
    feature_extractor_version: str
    sample_rate: int
    channel_policy: str
    amplitude_convention: str
    resampling_method: str
    resampling_lowpass_filter_width: int
    resampling_rolloff: float
    frame_length_ms: float
    frame_shift_ms: float
    fft_length: int
    window_type: str
    dither: float
    energy_floor: float
    low_frequency_hz: float
    high_frequency_hz: float
    num_mel_bins: int
    preemphasis_coefficient: float
    raw_energy: bool
    remove_dc_offset: bool
    round_to_power_of_two: bool
    snip_edges: bool
    subtract_mean: bool
    use_energy: bool
    use_log_fbank: bool
    use_power: bool
    mel_scale: str
    log_transform: str
    normalization_mean: float
    normalization_std: float
    normalization_scale: float
    normalization_order: str
    max_frames: int
    crop_policy: str
    padding_policy: str
    padding_value: float

    def __post_init__(self) -> None:
        if not self.variant or not self.checkpoint or not self.checkpoint_revision:
            raise ValueError("Variant, checkpoint, and revision must be non-empty.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.channel_policy != "mean_to_mono":
            raise ValueError("Only the 'mean_to_mono' channel policy is supported.")
        if self.amplitude_convention != "float32_unit_range":
            raise ValueError(
                "Only normalized float32 waveform amplitudes are supported."
            )
        if self.resampling_method != "sinc_interp_hann":
            raise ValueError("Only the 'sinc_interp_hann' resampler is supported.")
        if self.resampling_lowpass_filter_width <= 0:
            raise ValueError("resampling_lowpass_filter_width must be positive.")
        if not 0.0 < self.resampling_rolloff <= 1.0:
            raise ValueError("resampling_rolloff must be in (0, 1].")
        if self.frame_length_ms <= 0 or self.frame_shift_ms <= 0:
            raise ValueError("Frame length and shift must be positive.")
        frame_length = round(self.sample_rate * self.frame_length_ms / 1000)
        expected_fft_length = 1 << (frame_length - 1).bit_length()
        if not self.round_to_power_of_two or self.fft_length != expected_fft_length:
            raise ValueError(
                "fft_length must be the next power of two covering one frame."
            )
        if not self.snip_edges:
            raise ValueError("Only snip_edges=True framing is supported.")
        if self.window_type != "hanning":
            raise ValueError(
                "Checkpoint-faithful AST preprocessing uses a Hanning window."
            )
        if self.dither != 0.0:
            raise ValueError("Dither must be disabled for deterministic preprocessing.")
        if not 0 <= self.low_frequency_hz < self.sample_rate / 2:
            raise ValueError("low_frequency_hz must be below Nyquist.")
        if self.high_frequency_hz > self.sample_rate / 2:
            raise ValueError("high_frequency_hz must not exceed Nyquist.")
        if self.num_mel_bins <= 3:
            raise ValueError("num_mel_bins must be greater than three.")
        if self.mel_scale != "kaldi" or self.log_transform != "natural_log":
            raise ValueError(
                "Only Kaldi mel bins with a natural logarithm are supported."
            )
        if not self.use_log_fbank or not self.use_power or self.use_energy:
            raise ValueError(
                "AST requires log-power filter banks without an energy bin."
            )
        if self.normalization_std <= 0 or self.normalization_scale <= 0:
            raise ValueError(
                "Normalization scale and standard deviation must be positive."
            )
        if self.normalization_order != "after_crop_pad":
            raise ValueError("AST normalization must occur after cropping or padding.")
        if self.max_frames <= 0:
            raise ValueError("max_frames must be positive.")
        if self.crop_policy != "truncate_end" or self.padding_policy != "pad_end":
            raise ValueError(
                "Only upstream AST end-cropping and end-padding are supported."
            )
        if not np.isfinite(self.padding_value):
            raise ValueError("padding_value must be finite.")


def _spec(
    *,
    variant: str,
    checkpoint: str,
    revision: str,
    max_frames: int,
    mean: float,
    std: float,
) -> AudioPreprocessingSpec:
    return AudioPreprocessingSpec(
        variant=variant,
        checkpoint=checkpoint,
        checkpoint_revision=revision,
        feature_extractor="transformers.ASTFeatureExtractor",
        feature_extractor_version="5.13.1",
        sample_rate=16_000,
        channel_policy="mean_to_mono",
        amplitude_convention="float32_unit_range",
        resampling_method="sinc_interp_hann",
        resampling_lowpass_filter_width=6,
        resampling_rolloff=0.99,
        frame_length_ms=25.0,
        frame_shift_ms=10.0,
        fft_length=512,
        window_type="hanning",
        dither=0.0,
        energy_floor=1.0,
        low_frequency_hz=20.0,
        high_frequency_hz=0.0,
        num_mel_bins=128,
        preemphasis_coefficient=0.97,
        raw_energy=True,
        remove_dc_offset=True,
        round_to_power_of_two=True,
        snip_edges=True,
        subtract_mean=False,
        use_energy=False,
        use_log_fbank=True,
        use_power=True,
        mel_scale="kaldi",
        log_transform="natural_log",
        normalization_mean=mean,
        normalization_std=std,
        normalization_scale=2.0,
        normalization_order="after_crop_pad",
        max_frames=max_frames,
        crop_policy="truncate_end",
        padding_policy="pad_end",
        padding_value=0.0,
    )


_AST_PREPROCESSING_SPECS = MappingProxyType(
    {
        "ast_base_patch16_audioset_10_10_0_4593": _spec(
            variant="ast_base_patch16_audioset_10_10_0_4593",
            checkpoint="MIT/ast-finetuned-audioset-10-10-0.4593",
            revision="f826b80d28226b62986cc218e5cec390b1096902",
            max_frames=1024,
            mean=-4.2677393,
            std=4.5689974,
        ),
        "ast_base_patch16_speechcommands_v2_10_10_0_9812": _spec(
            variant="ast_base_patch16_speechcommands_v2_10_10_0_9812",
            checkpoint="MIT/ast-finetuned-speech-commands-v2",
            revision="315b0b847a3ca207e68b718503ad72066612eacd",
            max_frames=128,
            mean=-6.845978,
            std=5.5654526,
        ),
    }
)


def get_ast_preprocessing_spec(variant: str) -> AudioPreprocessingSpec:
    """Return the pinned waveform preprocessing contract for ``variant``."""
    try:
        return _AST_PREPROCESSING_SPECS[variant]
    except KeyError as exc:
        supported = ", ".join(sorted(_AST_PREPROCESSING_SPECS))
        raise ValueError(
            f"No raw-waveform preprocessing spec is available for {variant!r}. "
            f"Supported variants: {supported}."
        ) from exc


def _validate_positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def mono_float32(waveform: np.ndarray) -> np.ndarray:
    """Validate and downmix a 1D ``(samples,)`` or 2D ``(channels, samples)`` waveform."""
    array = np.asarray(waveform)
    if array.ndim not in (1, 2):
        raise ValueError("waveform must have shape (samples,) or (channels, samples).")
    if array.ndim == 2:
        if array.shape[0] == 0:
            raise ValueError("waveform must contain at least one channel.")
        array = np.mean(array.astype(np.float32), axis=0)
    else:
        array = array.astype(np.float32)
    if array.size == 0:
        raise ValueError("waveform must contain at least one sample.")
    if not np.all(np.isfinite(array)):
        raise ValueError("waveform samples must all be finite.")
    if np.any(array < -1.0) or np.any(array > 1.0):
        raise ValueError("waveform samples must use the normalized [-1, 1] range.")
    return np.ascontiguousarray(array)


def resample_sinc_interp_hann(
    waveform: np.ndarray,
    orig_freq: int,
    new_freq: int,
    *,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> np.ndarray:
    """Pure-NumPy windowed-sinc (Hann) resampler matching TorchAudio's ``sinc_interp_hann``."""
    _validate_positive_int(orig_freq, "orig_freq")
    _validate_positive_int(new_freq, "new_freq")
    _validate_positive_int(lowpass_filter_width, "lowpass_filter_width")
    if isinstance(rolloff, bool) or not isinstance(rolloff, (int, float)):
        raise TypeError("rolloff must be a float in (0, 1].")
    if not 0.0 < rolloff <= 1.0:
        raise ValueError("rolloff must be in (0, 1].")

    array = np.asarray(waveform)
    if array.ndim not in (1, 2):
        raise ValueError("waveform must have shape (samples,) or (channels, samples).")

    orig_len = array.shape[-1]
    if orig_len == 0:
        return np.empty((*array.shape[:-1], 0), dtype=np.float32)
    if orig_freq == new_freq:
        return np.array(array, dtype=np.float32, copy=True)

    gcd = math.gcd(orig_freq, new_freq)
    orig_g = orig_freq // gcd
    new_g = new_freq // gcd
    base_freq = min(orig_g, new_g) * float(rolloff)
    width = math.ceil(lowpass_filter_width * orig_g / base_freq)
    scale = base_freq / orig_g
    target_length = math.ceil(new_freq * orig_len / orig_freq)

    is_1d = array.ndim == 1
    x = np.ascontiguousarray(array[None, :] if is_1d else array, dtype=np.float32)
    channels = x.shape[0]
    pad_left = width + 1
    pad_right = width + 2
    padded = np.pad(x, ((0, 0), (pad_left, pad_right)), mode="constant")

    offsets = np.arange(-width, width + 2, dtype=np.int64)
    out = np.empty((channels, target_length), dtype=np.float32)
    chunk_size = 16_384
    ratio = orig_g / new_g
    for start in range(0, target_length, chunk_size):
        stop = min(start + chunk_size, target_length)
        n = np.arange(start, stop, dtype=np.int64)
        exact = (n * orig_g) / new_g
        base = np.floor(exact).astype(np.int64)
        sample_idx = base[:, None] + offsets[None, :]
        # dt = (i - n * orig_g / new_g) * base_freq / orig_g
        t = (sample_idx - n[:, None] * ratio) * scale
        t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)
        window = np.cos(t * (math.pi / (2.0 * lowpass_filter_width))) ** 2
        t_pi = t * math.pi
        sinc = np.where(
            t_pi == 0.0, 1.0, np.sin(t_pi) / np.where(t_pi == 0.0, 1.0, t_pi)
        )
        weights = (sinc * window * scale).astype(np.float32)
        gathered = padded[:, sample_idx + pad_left]
        out[:, start:stop] = np.einsum("ckt,kt->ck", gathered, weights)

    return out[0] if is_1d else out


def _kaldi_mel(freq_hz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def _kaldi_fbank(waveform: np.ndarray, *, spec: AudioPreprocessingSpec) -> np.ndarray:
    """Compute pure-NumPy Kaldi log-power mel filterbanks matching ``spec``."""
    window_size = int(spec.sample_rate * spec.frame_length_ms * 0.001)
    window_shift = int(spec.sample_rate * spec.frame_shift_ms * 0.001)
    num_samples = waveform.shape[0]
    num_frames = 1 + (num_samples - window_size) // window_shift

    stride = waveform.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        waveform,
        shape=(num_frames, window_size),
        strides=(window_shift * stride, stride),
    ).astype(np.float32, copy=True)

    if spec.remove_dc_offset:
        frames -= np.mean(frames, axis=1, keepdims=True)

    if spec.preemphasis_coefficient != 0.0:
        coeff = np.float32(spec.preemphasis_coefficient)
        prev = np.concatenate((frames[:, :1], frames[:, :-1]), axis=1)
        frames = frames - coeff * prev

    hann = (
        0.5
        - 0.5
        * np.cos(
            (2.0 * math.pi / (window_size - 1))
            * np.arange(window_size, dtype=np.float64)
        )
    ).astype(np.float32)
    frames *= hann[None, :]

    spectrum = np.fft.rfft(frames, n=spec.fft_length, axis=-1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)

    num_fft_bins = spec.fft_length // 2
    nyquist = 0.5 * spec.sample_rate
    low_freq = spec.low_frequency_hz
    high_freq = (
        spec.high_frequency_hz
        if spec.high_frequency_hz > 0.0
        else nyquist + spec.high_frequency_hz
    )
    mel_low = float(_kaldi_mel(low_freq))
    mel_high = float(_kaldi_mel(high_freq))
    mel_delta = (mel_high - mel_low) / (spec.num_mel_bins + 1)

    bins = np.arange(spec.num_mel_bins, dtype=np.float64)[:, None]
    left_mel = mel_low + bins * mel_delta
    center_mel = mel_low + (bins + 1.0) * mel_delta
    right_mel = mel_low + (bins + 2.0) * mel_delta

    fft_bin_width = spec.sample_rate / spec.fft_length
    mel_f = _kaldi_mel(fft_bin_width * np.arange(num_fft_bins, dtype=np.float64))[
        None, :
    ]
    up_slope = (mel_f - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel_f) / (right_mel - center_mel)
    mel_banks = np.zeros((num_fft_bins + 1, spec.num_mel_bins), dtype=np.float32)
    mel_banks[:num_fft_bins, :] = np.maximum(0.0, np.minimum(up_slope, down_slope)).T

    mel_energies = power @ mel_banks
    mel_energies = np.maximum(mel_energies, np.finfo(np.float32).eps)
    features = np.log(mel_energies).astype(np.float32, copy=False)
    if spec.subtract_mean:
        features = features - np.mean(features, axis=0, keepdims=True)
    return features


def preprocess_ast_waveform(
    waveform: np.ndarray,
    sampling_rate: int,
    *,
    spec: AudioPreprocessingSpec,
) -> np.ndarray:
    """Convert one normalized waveform to checkpoint-faithful AST input values.

    Waveform arrays are mono ``(samples,)`` or channel-first
    ``(channels, samples)``. Multi-channel inputs are averaged to mono. This is
    a deterministic CPU boundary and is not JAX-jittable.
    """
    _validate_positive_int(sampling_rate, "sampling_rate")

    array = mono_float32(waveform)
    frame_samples = round(spec.sample_rate * spec.frame_length_ms / 1000)
    if sampling_rate == spec.sample_rate and array.size < frame_samples:
        raise ValueError(
            f"waveform must contain at least {frame_samples} samples after resampling."
        )
    if sampling_rate != spec.sample_rate:
        array = resample_sinc_interp_hann(
            array,
            sampling_rate,
            spec.sample_rate,
            lowpass_filter_width=spec.resampling_lowpass_filter_width,
            rolloff=spec.resampling_rolloff,
        )
    if array.size < frame_samples:
        raise ValueError(
            f"waveform must contain at least {frame_samples} samples after resampling."
        )

    features = _kaldi_fbank(array, spec=spec)
    features = features[: spec.max_frames]
    if features.shape[0] < spec.max_frames:
        features = np.pad(
            features,
            ((0, spec.max_frames - features.shape[0]), (0, 0)),
            mode="constant",
            constant_values=spec.padding_value,
        )
    features = (features - spec.normalization_mean) / (
        spec.normalization_std * spec.normalization_scale
    )
    return features.astype(np.float32, copy=False)


def decode_pcm16_wav(path: str | PathLike[str]) -> tuple[np.ndarray, int]:
    """Decode an uncompressed 16-bit PCM WAV file into ``((channels, samples), sample_rate)``."""
    try:
        with wave.open(str(Path(path)), "rb") as wav:
            if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2:
                raise ValueError(
                    "Only uncompressed 16-bit PCM WAV files are supported."
                )
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            "Only uncompressed 16-bit PCM WAV files are supported."
        ) from exc
    if channels <= 0 or sample_rate <= 0:
        raise ValueError("Only uncompressed 16-bit PCM WAV files are supported.")
    samples = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
    waveform = samples.astype(np.float32).T / 32768.0
    return waveform, sample_rate


def load_ast_wav(
    path: str | PathLike[str], *, spec: AudioPreprocessingSpec
) -> np.ndarray:
    """Decode a local 16-bit PCM WAV file and preprocess it for AST."""
    waveform, sampling_rate = decode_pcm16_wav(path)
    return preprocess_ast_waveform(waveform, sampling_rate, spec=spec)
