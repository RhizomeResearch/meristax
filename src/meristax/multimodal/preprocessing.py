"""JAX-free host preprocessing, prompts, and tokenization for EmbeddingGemma 2."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import itertools
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import ml_dtypes
import numpy as np
import numpy.typing as npt

from meristax.audio.io import (
    decode_pcm16_wav,
    mono_float32,
    resample_sinc_interp_hann,
)
from meristax.language.tokenizers import load_tokenizer_json

__all__ = [
    "TASK_PROMPTS",
    "EmbeddingGemma2Input",
    "EmbeddingGemma2PreprocessingSpec",
    "EmbeddingGemma2Tokenizer",
    "PreprocessedVideo",
    "collate_inputs",
    "format_document",
    "format_query",
    "load_audio_wav",
    "prepare_input",
    "preprocess_audio",
    "preprocess_image",
    "preprocess_video",
]

_BFLOAT16 = np.dtype(ml_dtypes.bfloat16)
_ALLOWED_FLOAT_DTYPES = (np.dtype(np.float32), _BFLOAT16, np.dtype(np.float64))

_COMPRESSED_AUDIO_SUFFIXES = frozenset(
    {".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".webm", ".mp4", ".mkv"}
)
_VIDEO_CONTAINER_SUFFIXES = frozenset(
    {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".mpeg", ".mpg", ".gif"}
)

_BOI_TOKEN = "<|image>"
_EOI_TOKEN = "<image|>"
_BOA_TOKEN = "<|audio>"
_EOA_TOKEN = "<audio|>"


@dataclasses.dataclass(frozen=True)
class EmbeddingGemma2PreprocessingSpec:
    """Prompt-independent preprocessing invariants for EmbeddingGemma 2.

    Serialized into ``text/config.json["input_spec"]`` so external data
    pipelines such as ``xylax`` can verify numerical and tokenization parity
    against :meth:`fingerprint`.
    """

    tokenizer_identifier: str = "embeddinggemma2"
    bos_token_id: int = 2
    eos_token_id: int = 1
    pad_token_id: int = 0
    boi_token_id: int = 255999
    image_token_id: int = 258880
    eoi_token_id: int = 258882
    boa_token_id: int = 256000
    audio_token_id: int = 258881
    eoa_token_id: int = 258883
    video_token_id: int = 258884
    image_placeholder: str = "<|image|>"
    video_placeholder: str = "<|video|>"
    audio_placeholder: str = "<|audio|>"
    max_seq_length: int = 8192
    patch_size: int = 16
    pooling_kernel_size: int = 3
    supported_soft_tokens: tuple[int, ...] = (70, 140, 280, 560, 1120)
    image_max_soft_tokens: int = 280
    video_max_soft_tokens: int = 140
    video_max_frames: int = 32
    video_fps: float = 1.0
    audio_sampling_rate: int = 16000
    audio_feature_size: int = 128
    audio_frame_length: int = 320
    audio_hop_length: int = 160
    audio_fft_length: int = 512
    audio_min_frequency: float = 0.0
    audio_max_frequency: float = 8000.0
    audio_mel_floor: float = 1e-3
    audio_max_samples: int = 480000
    audio_pad_multiple: int = 128

    def to_dict(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["supported_soft_tokens"] = list(self.supported_soft_tokens)
        return payload

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


_DEFAULT_SPEC = EmbeddingGemma2PreprocessingSpec()


TASK_PROMPTS: Mapping[str, str] = MappingProxyType(
    {
        "BitextMining": "task: search result | query: ",
        "Classification": "task: classification | query: ",
        "Clustering": "task: clustering | query: ",
        "CodeRetrieval": "task: code retrieval | query: ",
        "Document": "title: none | text: ",
        "FactChecking": "task: fact checking | query: ",
        "InstructionRetrieval": "task: code retrieval | query: ",
        "MultilabelClassification": "task: classification | query: ",
        "PairClassification": "task: sentence similarity | query: ",
        "QuestionAnswering": "task: question answering | query: ",
        "Reranking": "task: search result | query: ",
        "Retrieval": "task: search result | query: ",
        "Retrieval-document": "title: none | text: ",
        "Retrieval-query": "task: search result | query: ",
        "STS": "task: sentence similarity | query: ",
        "SearchQuery": "task: search result | query: ",
        "SentenceSimilarity": "task: sentence similarity | query: ",
        "Summarization": "task: sentence similarity | query: ",
        "document": "title: none | text: ",
        "query": "task: search result | query: ",
    }
)


def _validate_float_dtype(dtype: npt.DTypeLike, *, label: str = "dtype") -> np.dtype:
    target = np.dtype(dtype)
    if target == np.dtype(np.float16):
        raise ValueError(
            f"{label}='float16' is unsupported for EmbeddingGemma 2 because "
            "activations exceed float16 range and overflow to NaN; use "
            "float32 or bfloat16."
        )
    if target not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"{label} must be float32, bfloat16, or float64; got {target}."
        )
    return target


def _is_floating_array(array: Any) -> bool:
    dtype = np.dtype(array.dtype)
    return bool(np.issubdtype(dtype, np.floating) or dtype == _BFLOAT16)


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


class EmbeddingGemma2Input(NamedTuple):
    """Unbatched (or vmapped/collated batched) multimodal input PyTree.

    All masks follow ``True = valid`` and ``False = padding``.
    """

    input_ids: Any
    attention_mask: Any
    pixel_values: Any = None
    image_position_ids: Any = None
    video_pixel_values: Any = None
    video_position_ids: Any = None
    audio_features: Any = None
    audio_mask: Any = None

    def astype(self, dtype: npt.DTypeLike) -> EmbeddingGemma2Input:
        """Cast floating media fields to *dtype*, preserving ``uint8`` and integer/bool fields."""
        target = _validate_float_dtype(dtype)

        def _maybe_cast(value: Any) -> Any:
            if value is None or not _is_floating_array(value):
                return value
            return value.astype(target)

        return self._replace(
            pixel_values=_maybe_cast(self.pixel_values),
            video_pixel_values=_maybe_cast(self.video_pixel_values),
            audio_features=_maybe_cast(self.audio_features),
        )


@dataclasses.dataclass(frozen=True)
class PreprocessedVideo:
    """Preprocessed frames (and optional soundtrack) for one video clip."""

    pixel_values: np.ndarray
    pixel_position_ids: np.ndarray
    num_soft_tokens_per_frame: int
    timestamps_s: tuple[float, ...] | None = None
    audio_features: np.ndarray | None = None
    audio_mask: np.ndarray | None = None
    num_audio_soft_tokens: int | None = None
    add_timestamps: bool = False
    duration_s: float | None = None


def format_query(text: str, task: str = "Retrieval") -> str:
    """Prefix *text* with an official EmbeddingGemma 2 task query prompt."""
    if not isinstance(text, str) or not text:
        raise ValueError("format_query requires a non-empty text string.")
    if task not in TASK_PROMPTS:
        supported = ", ".join(sorted(TASK_PROMPTS))
        raise ValueError(f"Unknown task {task!r}. Expected one of: {supported}.")
    return f"{TASK_PROMPTS[task]}{text}"


def format_document(text: str, title: str | None = None) -> str:
    """Format *text* and optional *title* as an EmbeddingGemma 2 document prompt."""
    if not isinstance(text, str) or not text:
        raise ValueError("format_document requires a non-empty text string.")
    if title is not None and not isinstance(title, str):
        raise TypeError(f"title must be a str or None, got {type(title).__name__}.")
    return f"title: {title if title is not None else 'none'} | text: {text}"


class EmbeddingGemma2Tokenizer:
    """Verified Rust ``tokenizers`` wrapper for EmbeddingGemma 2."""

    def __init__(
        self,
        identifier: str | None = None,
        url: str | None = None,
        path: str | os.PathLike[str] | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        if identifier is None and url is None and path is None:
            identifier = _DEFAULT_SPEC.tokenizer_identifier
        self._tokenizer = load_tokenizer_json(
            identifier=identifier,
            url=url,
            path=path,
            expected_sha256=expected_sha256,
        )
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}.")
        return list(
            self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        )

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())


@functools.lru_cache(maxsize=1)
def _default_tokenizer() -> EmbeddingGemma2Tokenizer:
    return EmbeddingGemma2Tokenizer()


def _require_pillow() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Image preprocessing requires Pillow, which is part of the "
            "'multimodal' extra. Install it with: "
            'pip install "meristax[multimodal]"'
        ) from exc
    return Image


def _get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    *,
    patch_size: int = 16,
    max_patches: int = 2520,
    pooling_kernel_size: int = 3,
) -> tuple[int, int]:
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    ideal_height = factor * height
    ideal_width = factor * width
    side_mult = pooling_kernel_size * patch_size

    target_height = math.floor(ideal_height / side_mult) * side_mult
    target_width = math.floor(ideal_width / side_mult) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError(
            "Attempting to resize to a 0 x 0 image. Resized dimensions must be "
            f"divisible by pooling_kernel_size * patch_size = {side_mult}."
        )

    max_side_length = (max_patches // (pooling_kernel_size**2)) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(math.floor(width / height) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(math.floor(height / width) * side_mult, max_side_length)

    if target_height * target_width > target_px:
        raise ValueError(
            f"Resizing [{height}x{width}] to [{target_height}x{target_width}] "
            f"exceeds {max_patches} patches with patch_size={patch_size}."
        )

    return target_height, target_width


def preprocess_image(
    image: Any,
    *,
    max_soft_tokens: int = 280,
    dtype: npt.DTypeLike | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """NaFlex aspect-ratio-preserving image patchification for EmbeddingGemma 2.

    Accepts a ``PIL.Image.Image`` or a ``uint8`` ``(H, W, 3)`` RGB NumPy array.
    Returns ``(pixel_values, pixel_position_ids, num_soft_tokens)`` where
    ``pixel_values`` has shape ``(max_soft_tokens * 9, 768)`` (``uint8`` in
    ``[0, 255]`` by default, or rescaled to ``[0, 1]`` when a floating *dtype*
    is passed) and ``pixel_position_ids`` has shape ``(max_soft_tokens * 9, 2)``
    with ``(-1, -1)`` tail padding.
    """
    if (
        isinstance(max_soft_tokens, bool)
        or max_soft_tokens not in _DEFAULT_SPEC.supported_soft_tokens
    ):
        raise ValueError(
            "max_soft_tokens must be one of "
            f"{_DEFAULT_SPEC.supported_soft_tokens}, got {max_soft_tokens!r}."
        )

    target_dtype: np.dtype | None
    if dtype is None:
        target_dtype = None
    else:
        resolved = np.dtype(dtype)
        if resolved == np.dtype(np.uint8):
            target_dtype = None
        else:
            target_dtype = _validate_float_dtype(resolved)

    Image = _require_pillow()

    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB") if image.mode != "RGB" else image
        width, height = pil_img.size
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Image must have positive dimensions, got {height}x{width}."
            )
        array_hwc: np.ndarray | None = None
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise ValueError(
                "preprocess_image expects a PIL.Image.Image or uint8 (H, W, 3) "
                f"RGB NumPy array; got dtype={image.dtype}."
            )
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "preprocess_image expects an HWC RGB array of shape (H, W, 3), "
                f"not CHW or grayscale; got shape {image.shape}."
            )
        height, width = int(image.shape[0]), int(image.shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Image must have positive dimensions, got {height}x{width}."
            )
        array_hwc = np.ascontiguousarray(image)
        pil_img = None
    else:
        raise TypeError(
            "preprocess_image expects a PIL.Image.Image or uint8 (H, W, 3) "
            f"NumPy array; got {type(image).__name__}."
        )

    patch_size = _DEFAULT_SPEC.patch_size
    pooling_kernel_size = _DEFAULT_SPEC.pooling_kernel_size
    max_patches = max_soft_tokens * (pooling_kernel_size**2)
    target_h, target_w = _get_aspect_ratio_preserving_size(
        height,
        width,
        patch_size=patch_size,
        max_patches=max_patches,
        pooling_kernel_size=pooling_kernel_size,
    )

    if (target_h, target_w) != (height, width):
        if pil_img is None:
            pil_img = Image.fromarray(array_hwc, mode="RGB")
        pil_img = pil_img.resize(
            (target_w, target_h), resample=Image.Resampling.BICUBIC
        )
        rgb = np.asarray(pil_img, dtype=np.uint8)
    elif array_hwc is not None:
        rgb = array_hwc
    else:
        rgb = np.asarray(pil_img, dtype=np.uint8)

    patch_h = target_h // patch_size
    patch_w = target_w // patch_size
    num_patches = patch_h * patch_w
    patches = (
        rgb.reshape(patch_h, patch_size, patch_w, patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(num_patches, patch_size * patch_size * 3)
    )

    grid_x, grid_y = np.meshgrid(
        np.arange(patch_w, dtype=np.int32),
        np.arange(patch_h, dtype=np.int32),
        indexing="xy",
    )
    positions = np.stack((grid_x, grid_y), axis=-1).reshape(num_patches, 2)

    pad_len = max_patches - num_patches
    if pad_len > 0:
        patches = np.pad(
            patches, ((0, pad_len), (0, 0)), mode="constant", constant_values=0
        )
        positions = np.pad(
            positions, ((0, pad_len), (0, 0)), mode="constant", constant_values=-1
        )
    else:
        patches = np.ascontiguousarray(patches)

    if target_dtype is not None:
        patches = (patches.astype(np.float32) * (1.0 / 255.0)).astype(target_dtype)

    num_soft_tokens = num_patches // (pooling_kernel_size**2)
    return patches, positions, num_soft_tokens


def _htk_hz_to_mel(freq: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + (freq / 700.0))


def _htk_mel_to_hz(mels: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mels / 2595.0) - 1.0)


@functools.lru_cache(maxsize=4)
def _gemma4_htk_mel_filterbank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> np.ndarray:
    """Hz-space triangular HTK mel filterbank matching HuggingFace ``mel_filter_bank``."""
    mel_min = _htk_hz_to_mel(min_frequency)
    mel_max = _htk_hz_to_mel(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    filter_freqs = _htk_mel_to_hz(mel_freqs)
    fft_freqs = np.linspace(
        0.0, sampling_rate // 2, num_frequency_bins, dtype=np.float64
    )
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    return np.maximum(0.0, np.minimum(down_slopes, up_slopes))


@functools.lru_cache(maxsize=4)
def _periodic_hann_window(frame_length: int) -> np.ndarray:
    n = np.arange(frame_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / frame_length)).astype(np.float32)


def _check_wav_path(path: str | os.PathLike[str]) -> Path:
    resolved = Path(path)
    suffix = resolved.suffix.lower()
    if suffix in _COMPRESSED_AUDIO_SUFFIXES:
        raise ValueError(
            f"Compressed audio container {suffix!r} ({resolved.name}) is not "
            "decoded by meristax; decode to a mono 16 kHz waveform with xylax "
            "or ffmpeg (or convert to uncompressed 16-bit PCM WAV) first."
        )
    return resolved


def load_audio_wav(
    path: str | os.PathLike[str],
    *,
    target_sample_rate: int = 16000,
    allow_resample: bool = True,
) -> np.ndarray:
    """Load an uncompressed 16-bit PCM WAV file as a mono ``float32`` waveform."""
    _validate_positive_int(target_sample_rate, name="target_sample_rate")
    resolved = _check_wav_path(path)
    waveform, sample_rate = decode_pcm16_wav(resolved)
    mono = mono_float32(waveform)
    if sample_rate != target_sample_rate:
        if not allow_resample:
            raise ValueError(
                f"Expected {target_sample_rate} Hz audio, got {sample_rate} Hz "
                f"from {resolved}. Pass allow_resample=True to resample."
            )
        mono = resample_sinc_interp_hann(mono, sample_rate, target_sample_rate)
    return mono


def _compute_sscp_len(num_frames: int) -> int:
    for _ in range(2):
        num_frames = (num_frames + 1) // 2
    return num_frames


def _audio_frame_boundary(seconds: float) -> int:
    if seconds == 0:
        return 0
    input_raw_length = round(seconds * _DEFAULT_SPEC.audio_sampling_rate)
    boundary = (
        input_raw_length - _DEFAULT_SPEC.audio_frame_length // 2 - 1
    ) // _DEFAULT_SPEC.audio_hop_length + 1
    return _compute_sscp_len(max(boundary, 0))


def preprocess_audio(
    waveform: np.ndarray | Sequence[float] | str | os.PathLike[str],
    *,
    sample_rate: int = 16000,
    allow_resample: bool = True,
    max_length: int = 480000,
    audio_pad_multiple: int | None = 128,
    dtype: npt.DTypeLike = np.float32,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute 128-bin HTK log-mel STFT features for EmbeddingGemma 2.

    Returns ``(audio_features, audio_mask, num_soft_tokens)`` where
    ``audio_features`` has shape ``(T_padded, 128)``, ``audio_mask`` is a
    ``bool`` array (``True = valid``), and ``num_soft_tokens`` equals the
    exact number of valid audio tokens emitted by the 4x subsampling stem.
    """
    target_dtype = _validate_float_dtype(dtype)
    _validate_positive_int(sample_rate, name="sample_rate")
    _validate_positive_int(max_length, name="max_length")
    if audio_pad_multiple is not None:
        _validate_positive_int(audio_pad_multiple, name="audio_pad_multiple")

    if isinstance(waveform, (str, os.PathLike)):
        mono = load_audio_wav(
            waveform,
            target_sample_rate=_DEFAULT_SPEC.audio_sampling_rate,
            allow_resample=allow_resample,
        )
    else:
        mono = mono_float32(np.asarray(waveform))
        if sample_rate != _DEFAULT_SPEC.audio_sampling_rate:
            if not allow_resample:
                raise ValueError(
                    f"Expected {_DEFAULT_SPEC.audio_sampling_rate} Hz audio, got "
                    f"{sample_rate} Hz. Pass allow_resample=True to resample."
                )
            mono = resample_sinc_interp_hann(
                mono, sample_rate, _DEFAULT_SPEC.audio_sampling_rate
            )

    if mono.size == 0:
        raise ValueError("Audio waveform cannot be empty.")

    mono = np.ascontiguousarray(mono[:max_length], dtype=np.float32)

    frame_length = _DEFAULT_SPEC.audio_frame_length
    hop_length = _DEFAULT_SPEC.audio_hop_length
    fft_length = _DEFAULT_SPEC.audio_fft_length
    pad_left = frame_length // 2
    frame_size_for_unfold = frame_length + 1

    sample_mask = np.ones(mono.shape[0], dtype=bool)
    padded_wave = np.pad(mono, (pad_left, 0), mode="constant", constant_values=0.0)
    padded_mask = np.pad(
        sample_mask, (pad_left, 0), mode="constant", constant_values=False
    )

    num_frames = (padded_wave.shape[0] - frame_size_for_unfold) // hop_length + 1
    if num_frames <= 0:
        min_samples = frame_size_for_unfold - pad_left
        raise ValueError(
            f"Audio waveform of {mono.shape[0]} samples is too short to form "
            f"an STFT frame (need at least {min_samples} samples at 16 kHz)."
        )

    strides = (padded_wave.strides[0] * hop_length, padded_wave.strides[0])
    frames_to_process = np.lib.stride_tricks.as_strided(
        padded_wave, shape=(num_frames, frame_size_for_unfold), strides=strides
    )
    frames = frames_to_process[..., :-1] * _periodic_hann_window(frame_length)
    stft = np.fft.rfft(frames, n=fft_length, axis=-1)
    magnitude = np.abs(stft)
    mel_filters = _gemma4_htk_mel_filterbank(
        fft_length // 2 + 1,
        _DEFAULT_SPEC.audio_feature_size,
        _DEFAULT_SPEC.audio_min_frequency,
        _DEFAULT_SPEC.audio_max_frequency,
        _DEFAULT_SPEC.audio_sampling_rate,
    )
    mel_spec = np.matmul(magnitude, mel_filters)
    log_mel = np.log(mel_spec + np.float64(_DEFAULT_SPEC.audio_mel_floor))

    frame_end_indices = np.arange(num_frames) * hop_length + frame_size_for_unfold - 1
    mask = padded_mask[frame_end_indices].astype(bool)

    features = log_mel.astype(np.float32)
    features = np.where(mask[:, None], features, np.float32(0.0))

    if audio_pad_multiple is not None:
        rem = num_frames % audio_pad_multiple
        if rem != 0:
            pad_frames = audio_pad_multiple - rem
            features = np.pad(
                features,
                ((0, pad_frames), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )
            mask = np.pad(mask, (0, pad_frames), mode="constant", constant_values=False)

    features = features.astype(target_dtype, copy=False)
    num_soft_tokens = int(mask[::2][::2].sum())
    return features, mask, num_soft_tokens


def _timestamp_fmt(sec: float) -> str:
    rounded = round(sec)
    return f"{rounded // 60:02d}:{rounded % 60:02d}"


def preprocess_video(
    frames: Any,
    *,
    timestamps_s: Sequence[float] | None = None,
    fps: float | None = None,
    audio: np.ndarray | Sequence[float] | str | os.PathLike[str] | None = None,
    audio_sample_rate: int = 16000,
    max_frames: int = 32,
    overflow_strategy: Literal["uniform", "truncate"] = "uniform",
    max_soft_tokens: int = 140,
    add_timestamps: bool | None = None,
    audio_pad_multiple: int | None = 128,
    dtype: npt.DTypeLike | None = None,
) -> PreprocessedVideo:
    """Preprocess pre-decoded RGB video frames and optional soundtrack.

    Compressed video files (``.mp4``, ``.webm``, etc.) are rejected with an
    actionable error; decode frames in ``xylax`` or a video decoder first.
    """
    if isinstance(frames, (str, os.PathLike)):
        suffix = Path(frames).suffix.lower()
        kind = f" {suffix!r}" if suffix in _VIDEO_CONTAINER_SUFFIXES else ""
        raise ValueError(
            f"Video container files{kind} ({Path(frames).name}) are not decoded "
            "by meristax; pass pre-decoded RGB frames (from xylax, decord, "
            "PyAV, or OpenCV) instead."
        )

    _validate_positive_int(max_frames, name="max_frames")
    if overflow_strategy not in ("uniform", "truncate"):
        raise ValueError(
            "overflow_strategy must be 'uniform' or 'truncate', got "
            f"{overflow_strategy!r}."
        )
    if timestamps_s is not None and fps is not None:
        raise ValueError("Specify at most one of 'timestamps_s' or 'fps', not both.")
    if fps is not None and (
        isinstance(fps, bool) or fps <= 0 or not math.isfinite(fps)
    ):
        raise ValueError(f"fps must be a positive finite number, got {fps!r}.")

    resolved_add_timestamps = (
        audio is not None if add_timestamps is None else bool(add_timestamps)
    )
    if audio is not None and not resolved_add_timestamps:
        raise ValueError("add_timestamps cannot be False when audio is supplied.")
    if resolved_add_timestamps and timestamps_s is None and fps is None:
        raise ValueError(
            "add_timestamps=True requires either 'timestamps_s' or 'fps' so "
            "frame timestamps can be formatted."
        )

    if isinstance(frames, np.ndarray):
        if frames.ndim != 4:
            raise ValueError(
                "4D video array must have shape (num_frames, H, W, 3); got "
                f"shape {frames.shape}."
            )
        frame_list: list[Any] = [frames[i] for i in range(frames.shape[0])]
    elif isinstance(frames, Sequence):
        frame_list = list(frames)
    else:
        raise TypeError(
            "frames must be a sequence of PIL images / uint8 (H, W, 3) arrays "
            f"or a 4D uint8 (T, H, W, 3) array; got {type(frames).__name__}."
        )

    total_frames = len(frame_list)
    if total_frames == 0:
        raise ValueError("Video frames cannot be empty.")

    raw_timestamps: list[float] | None
    duration_s: float | None = None
    if timestamps_s is not None:
        raw_timestamps = [float(t) for t in timestamps_s]
        if len(raw_timestamps) != total_frames:
            raise ValueError(
                f"timestamps_s length ({len(raw_timestamps)}) must match "
                f"number of frames ({total_frames})."
            )
        if any(not math.isfinite(t) or t < 0 for t in raw_timestamps):
            raise ValueError("timestamps_s values must be finite and non-negative.")
        if any(b < a for a, b in itertools.pairwise(raw_timestamps)):
            raise ValueError(
                "timestamps_s values must be monotonically non-decreasing."
            )
        indices = np.arange(total_frames, dtype=int)
        duration_s = float(raw_timestamps[-1] + 1.0)
    elif fps is not None:
        duration_s = total_frames / float(fps)
        target_fps = _DEFAULT_SPEC.video_fps
        step = float(fps) / target_fps
        num_sampled = max(1, int(duration_s * target_fps))
        indices = np.array(
            [min(total_frames - 1, int(i * step)) for i in range(num_sampled)],
            dtype=int,
        )
        raw_timestamps = [i / float(fps) for i in range(total_frames)]
    else:
        indices = np.arange(total_frames, dtype=int)
        raw_timestamps = None

    if len(indices) > max_frames:
        if overflow_strategy == "truncate":
            indices = indices[:max_frames]
        else:
            linspace_idx = np.linspace(0, len(indices) - 1, max_frames, dtype=int)
            indices = indices[linspace_idx]

    selected_frames = [frame_list[int(i)] for i in indices]
    selected_timestamps = (
        tuple(raw_timestamps[int(i)] for i in indices)
        if raw_timestamps is not None
        else None
    )

    patches_list: list[np.ndarray] = []
    pos_list: list[np.ndarray] = []
    soft_counts: list[int] = []
    for frame in selected_frames:
        p, pos, n_soft = preprocess_image(
            frame, max_soft_tokens=max_soft_tokens, dtype=dtype
        )
        patches_list.append(p)
        pos_list.append(pos)
        soft_counts.append(n_soft)

    if len(set(soft_counts)) != 1:
        raise ValueError(
            "All frames in a video must have identical dimensions; got "
            f"soft-token counts {soft_counts}."
        )

    audio_features: np.ndarray | None = None
    audio_mask: np.ndarray | None = None
    num_audio_soft_tokens: int | None = None
    if audio is not None:
        audio_dtype: npt.DTypeLike = (
            np.float32
            if dtype is None or np.dtype(dtype) == np.dtype(np.uint8)
            else dtype
        )
        audio_features, audio_mask, num_audio_soft_tokens = preprocess_audio(
            audio,
            sample_rate=audio_sample_rate,
            audio_pad_multiple=audio_pad_multiple,
            dtype=audio_dtype,
        )

    return PreprocessedVideo(
        pixel_values=np.stack(patches_list, axis=0),
        pixel_position_ids=np.stack(pos_list, axis=0),
        num_soft_tokens_per_frame=soft_counts[0],
        timestamps_s=selected_timestamps,
        audio_features=audio_features,
        audio_mask=audio_mask,
        num_audio_soft_tokens=num_audio_soft_tokens,
        add_timestamps=resolved_add_timestamps,
        duration_s=duration_s,
    )


def _format_video_expansion(video: PreprocessedVideo) -> str:
    num_frames = int(video.pixel_values.shape[0])
    num_soft = video.num_soft_tokens_per_frame
    video_tok = _DEFAULT_SPEC.video_placeholder
    audio_tok = _DEFAULT_SPEC.audio_placeholder

    if not video.add_timestamps:
        frame_str = f"{_BOI_TOKEN}{video_tok * num_soft}{_EOI_TOKEN}"
        return "".join([frame_str] * num_frames)

    if video.timestamps_s is None:
        raise ValueError("Timestamped video expansion requires non-None timestamps_s.")

    if video.audio_features is None or video.num_audio_soft_tokens is None:
        return " ".join(
            f"{_timestamp_fmt(sec)} {_BOI_TOKEN}{video_tok * num_soft}{_EOI_TOKEN}"
            for sec in video.timestamps_s
        )

    frame_seconds = [round(s) for s in video.timestamps_s]
    duration = (
        video.duration_s
        if video.duration_s is not None
        else float(frame_seconds[-1] + 1)
    )
    total_seconds = max(1, int(duration))
    num_audio_per_sec = _audio_frame_boundary(1.0)
    num_audio_total = video.num_audio_soft_tokens

    audio_secs = list(range(frame_seconds[0], total_seconds))
    counts = [
        min(num_audio_per_sec, max(0, num_audio_total - k * num_audio_per_sec))
        for k in range(len(audio_secs))
    ]
    if counts:
        counts[-1] += num_audio_total - sum(counts)
    elif num_audio_total > 0:
        audio_secs = [frame_seconds[0]]
        counts = [num_audio_total]
    audio_tokens = dict(zip(audio_secs, counts, strict=True))

    segments: list[str] = []
    for idx, frame_sec in enumerate(frame_seconds):
        segments.append(
            f"{_timestamp_fmt(frame_sec)} {_BOI_TOKEN}{video_tok * num_soft}{_EOI_TOKEN}"
        )
        end_sec = (
            frame_seconds[idx + 1]
            if idx < num_frames - 1
            else max(total_seconds, frame_sec + 1)
        )
        for sec in range(frame_sec, end_sec):
            token_count = audio_tokens.get(sec, 0)
            if token_count > 0:
                segments.append(
                    f"{_timestamp_fmt(sec)} {_BOA_TOKEN}{audio_tok * token_count}{_EOA_TOKEN}"
                )
    return " ".join(segments)


def _normalize_images_arg(images: Any) -> list[Any]:
    if images is None:
        return []
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            return [images]
        if images.ndim == 4:
            return [images[i] for i in range(images.shape[0])]
        raise ValueError(
            "images array must have shape (H, W, 3) or (I, H, W, 3); got "
            f"{images.shape}."
        )
    if isinstance(images, (str, bytes, os.PathLike)):
        raise TypeError(
            "images expects PIL.Image.Image or uint8 (H, W, 3) arrays, not "
            f"{type(images).__name__}."
        )
    if isinstance(images, Sequence):
        if len(images) == 0:
            raise ValueError(
                "images sequence cannot be empty; pass images=None instead."
            )
        return list(images)
    return [images]


def _normalize_audio_arg(audio: Any) -> list[Any]:
    if audio is None:
        return []
    if isinstance(audio, (str, os.PathLike)):
        return [audio]
    if isinstance(audio, np.ndarray):
        if audio.ndim <= 2:
            return [audio]
        raise ValueError(
            f"Single audio waveform array must be 1D or 2D, got shape {audio.shape}."
        )
    if isinstance(audio, Sequence):
        if len(audio) == 0:
            raise ValueError("audio sequence cannot be empty; pass audio=None instead.")
        first = audio[0]
        if isinstance(first, (int, float, np.number)) and not isinstance(first, bool):
            return [np.asarray(audio)]
        return list(audio)
    raise TypeError(f"Unsupported audio input type: {type(audio).__name__}.")


def _pad_and_stack_audio(
    clips: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    audio_pad_multiple: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    ref_dtype = np.dtype(clips[0][0].dtype)
    for feat, _ in clips[1:]:
        if np.dtype(feat.dtype) != ref_dtype:
            raise ValueError(
                f"Mixed audio clip dtypes in example: {ref_dtype} vs {feat.dtype}."
            )
    max_t = max(feat.shape[0] for feat, _ in clips)
    if audio_pad_multiple is not None and max_t % audio_pad_multiple != 0:
        max_t = (
            (max_t + audio_pad_multiple - 1) // audio_pad_multiple
        ) * audio_pad_multiple

    feats_out: list[np.ndarray] = []
    masks_out: list[np.ndarray] = []
    for feat, mask in clips:
        pad_t = max_t - feat.shape[0]
        if pad_t > 0:
            feat = np.pad(
                feat, ((0, pad_t), (0, 0)), mode="constant", constant_values=0.0
            )
            mask = np.pad(mask, (0, pad_t), mode="constant", constant_values=False)
        feats_out.append(feat)
        masks_out.append(mask)
    return np.stack(feats_out, axis=0), np.stack(masks_out, axis=0)


def _replace_placeholders_in_order(
    prompt: str,
    *,
    image_expansions: list[str],
    video_expansion: str | None,
    audio_expansions: list[str],
) -> tuple[str, list[str]]:
    """Expand placeholders left-to-right and report the order audio streams occur."""
    img_tok = _DEFAULT_SPEC.image_placeholder
    vid_tok = _DEFAULT_SPEC.video_placeholder
    aud_tok = _DEFAULT_SPEC.audio_placeholder
    tokens = (img_tok, vid_tok, aud_tok)

    img_idx = 0
    aud_idx = 0
    used_video = False
    audio_order: list[str] = []
    out: list[str] = []
    cursor = 0
    n = len(prompt)
    while cursor < n:
        next_pos = n
        matched: str | None = None
        for tok in tokens:
            pos = prompt.find(tok, cursor)
            if pos != -1 and pos < next_pos:
                next_pos = pos
                matched = tok
        if matched is None:
            out.append(prompt[cursor:])
            break
        out.append(prompt[cursor:next_pos])
        if matched == img_tok:
            out.append(image_expansions[img_idx])
            img_idx += 1
        elif matched == vid_tok:
            assert video_expansion is not None and not used_video
            out.append(video_expansion)
            used_video = True
            audio_order.append("video")
        else:
            out.append(audio_expansions[aud_idx])
            audio_order.append(f"audio:{aud_idx}")
            aud_idx += 1
        cursor = next_pos + len(matched)
    return "".join(out), audio_order


def prepare_input(
    *,
    text: str | None = None,
    images: Any = None,
    video: Any = None,
    audio: Any = None,
    task: str | None = None,
    title: str | None = None,
    tokenizer: EmbeddingGemma2Tokenizer | None = None,
    image_max_soft_tokens: int = 280,
    video_max_soft_tokens: int = 140,
    text_pad_multiple: int | None = None,
    audio_pad_multiple: int | None = 128,
    dtype: npt.DTypeLike | None = None,
) -> EmbeddingGemma2Input:
    """Prepare a single unbatched :class:`EmbeddingGemma2Input` on the host."""
    if text is None and images is None and video is None and audio is None:
        raise ValueError(
            "prepare_input requires at least one of text, images, video, or audio."
        )
    if task is not None and title is not None:
        raise ValueError("Pass at most one of 'task' or 'title', not both.")
    if (task is not None or title is not None) and text is None:
        raise ValueError("'task' and 'title' require non-None 'text'.")
    if text_pad_multiple is not None:
        _validate_positive_int(text_pad_multiple, name="text_pad_multiple")
    if audio_pad_multiple is not None:
        _validate_positive_int(audio_pad_multiple, name="audio_pad_multiple")

    image_dtype: npt.DTypeLike | None
    audio_dtype: npt.DTypeLike
    if dtype is None:
        image_dtype = None
        audio_dtype = np.float32
    else:
        resolved = np.dtype(dtype)
        if resolved == np.dtype(np.uint8):
            image_dtype = None
            audio_dtype = np.float32
        else:
            validated = _validate_float_dtype(resolved)
            image_dtype = validated
            audio_dtype = validated

    image_items = _normalize_images_arg(images)
    audio_items = _normalize_audio_arg(audio)
    video_proc: PreprocessedVideo | None
    if video is None:
        video_proc = None
    elif isinstance(video, PreprocessedVideo):
        video_proc = video
    else:
        video_proc = preprocess_video(
            video,
            max_soft_tokens=video_max_soft_tokens,
            audio_pad_multiple=audio_pad_multiple,
            dtype=image_dtype,
        )

    img_tok = _DEFAULT_SPEC.image_placeholder
    vid_tok = _DEFAULT_SPEC.video_placeholder
    aud_tok = _DEFAULT_SPEC.audio_placeholder

    if text is None:
        placeholder_parts = (
            [img_tok] * len(image_items)
            + ([vid_tok] if video_proc is not None else [])
            + [aud_tok] * len(audio_items)
        )
        prompt = " ".join(placeholder_parts)
    else:
        if task is not None:
            prompt = format_query(text, task=task)
        elif title is not None:
            prompt = format_document(text, title=title)
        else:
            prompt = text

        n_img_tok = prompt.count(img_tok)
        n_vid_tok = prompt.count(vid_tok)
        n_aud_tok = prompt.count(aud_tok)
        expected_vid = 1 if video_proc is not None else 0
        if n_img_tok != len(image_items):
            raise ValueError(
                f"Expected {len(image_items)} {img_tok!r} placeholder(s) in text "
                f"(for example '<|image|> caption' or 'query <|image|>'), found "
                f"{n_img_tok}."
            )
        if n_vid_tok != expected_vid:
            raise ValueError(
                f"Expected {expected_vid} {vid_tok!r} placeholder(s) in text "
                f"(for example '<|video|> caption'), found {n_vid_tok}."
            )
        if n_aud_tok != len(audio_items):
            raise ValueError(
                f"Expected {len(audio_items)} {aud_tok!r} placeholder(s) in text "
                f"(for example '<|audio|> transcript'), found {n_aud_tok}."
            )

    pixel_values: np.ndarray | None = None
    image_position_ids: np.ndarray | None = None
    image_expansions: list[str] = []
    total_image_soft = 0
    if image_items:
        p_list: list[np.ndarray] = []
        pos_list: list[np.ndarray] = []
        for item in image_items:
            p, pos, n_soft = preprocess_image(
                item, max_soft_tokens=image_max_soft_tokens, dtype=image_dtype
            )
            p_list.append(p)
            pos_list.append(pos)
            image_expansions.append(f"{_BOI_TOKEN}{img_tok * n_soft}{_EOI_TOKEN}")
            total_image_soft += n_soft
        pixel_values = np.stack(p_list, axis=0)
        image_position_ids = np.stack(pos_list, axis=0)

    video_pixel_values: np.ndarray | None = None
    video_position_ids: np.ndarray | None = None
    video_expansion: str | None = None
    total_video_soft = 0
    if video_proc is not None:
        video_pixel_values = video_proc.pixel_values
        if image_dtype is not None:
            if video_pixel_values.dtype == np.uint8:
                video_pixel_values = (
                    video_pixel_values.astype(np.float32) * (1.0 / 255.0)
                ).astype(image_dtype)
            elif np.dtype(video_pixel_values.dtype) != np.dtype(image_dtype):
                video_pixel_values = video_pixel_values.astype(image_dtype)
        video_position_ids = video_proc.pixel_position_ids
        video_expansion = _format_video_expansion(video_proc)
        total_video_soft = (
            int(video_proc.pixel_values.shape[0]) * video_proc.num_soft_tokens_per_frame
        )

    standalone_audio_clips: list[tuple[np.ndarray, np.ndarray]] = []
    audio_expansions: list[str] = []
    total_audio_soft = 0
    for clip in audio_items:
        feat, mask, n_soft = preprocess_audio(
            clip, audio_pad_multiple=audio_pad_multiple, dtype=audio_dtype
        )
        standalone_audio_clips.append((feat, mask))
        audio_expansions.append(f"{_BOA_TOKEN}{aud_tok * n_soft}{_EOA_TOKEN}")
        total_audio_soft += n_soft

    expanded_prompt, audio_order = _replace_placeholders_in_order(
        prompt,
        image_expansions=image_expansions,
        video_expansion=video_expansion,
        audio_expansions=audio_expansions,
    )

    ordered_audio_clips: list[tuple[np.ndarray, np.ndarray]] = []
    for entry in audio_order:
        if entry == "video":
            if (
                video_proc is not None
                and video_proc.audio_features is not None
                and video_proc.audio_mask is not None
                and video_proc.num_audio_soft_tokens is not None
            ):
                vid_audio = video_proc.audio_features
                if dtype is not None and np.dtype(vid_audio.dtype) != np.dtype(
                    audio_dtype
                ):
                    vid_audio = vid_audio.astype(audio_dtype)
                ordered_audio_clips.append((vid_audio, video_proc.audio_mask))
                total_audio_soft += video_proc.num_audio_soft_tokens
        else:
            clip_idx = int(entry.split(":", 1)[1])
            ordered_audio_clips.append(standalone_audio_clips[clip_idx])

    audio_features: np.ndarray | None = None
    audio_mask: np.ndarray | None = None
    if ordered_audio_clips:
        audio_features, audio_mask = _pad_and_stack_audio(
            ordered_audio_clips, audio_pad_multiple=audio_pad_multiple
        )

    tok = _default_tokenizer() if tokenizer is None else tokenizer
    token_ids = tok.encode(expanded_prompt, add_special_tokens=True)
    total_tokens = len(token_ids)
    total_vision_soft = total_image_soft + total_video_soft
    text_tokens = total_tokens - total_vision_soft - total_audio_soft
    if total_tokens > _DEFAULT_SPEC.max_seq_length:
        raise ValueError(
            f"Prepared input has {total_tokens} tokens (text={text_tokens}, "
            f"vision={total_vision_soft}, audio={total_audio_soft}), exceeding "
            f"the {_DEFAULT_SPEC.max_seq_length}-token EmbeddingGemma 2 budget."
        )

    n_img_ids = token_ids.count(_DEFAULT_SPEC.image_token_id)
    n_vid_ids = token_ids.count(_DEFAULT_SPEC.video_token_id)
    n_aud_ids = token_ids.count(_DEFAULT_SPEC.audio_token_id)
    if n_img_ids != total_image_soft:
        raise ValueError(
            f"Image token count mismatch: prompt tokenized to {n_img_ids} "
            f"image tokens but image preprocessing produced {total_image_soft}."
        )
    if n_vid_ids != total_video_soft:
        raise ValueError(
            f"Video token count mismatch: prompt tokenized to {n_vid_ids} "
            f"video tokens but video preprocessing produced {total_video_soft}."
        )
    if n_aud_ids != total_audio_soft:
        raise ValueError(
            f"Audio token count mismatch: prompt tokenized to {n_aud_ids} "
            f"audio tokens but audio preprocessing produced {total_audio_soft}."
        )

    input_ids = np.asarray(token_ids, dtype=np.int32)
    attention_mask = np.ones(total_tokens, dtype=bool)
    if text_pad_multiple is not None:
        rem = total_tokens % text_pad_multiple
        if rem != 0:
            padded_len = total_tokens + (text_pad_multiple - rem)
            if padded_len > _DEFAULT_SPEC.max_seq_length:
                raise ValueError(
                    f"Padding sequence length {total_tokens} to a multiple of "
                    f"{text_pad_multiple} gives {padded_len}, exceeding the "
                    f"{_DEFAULT_SPEC.max_seq_length}-token limit."
                )
            pad_len = padded_len - total_tokens
            input_ids = np.pad(
                input_ids,
                (0, pad_len),
                mode="constant",
                constant_values=_DEFAULT_SPEC.pad_token_id,
            )
            attention_mask = np.pad(
                attention_mask, (0, pad_len), mode="constant", constant_values=False
            )

    return EmbeddingGemma2Input(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_position_ids=image_position_ids,
        video_pixel_values=video_pixel_values,
        video_position_ids=video_position_ids,
        audio_features=audio_features,
        audio_mask=audio_mask,
    )


def _collate_vision_field(
    examples: Sequence[EmbeddingGemma2Input],
    *,
    pixels_attr: str,
    pos_attr: str,
    label: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    present: list[tuple[np.ndarray, np.ndarray]] = []
    for ex in examples:
        raw_pixels = getattr(ex, pixels_attr)
        raw_pos = getattr(ex, pos_attr)
        if raw_pixels is None:
            if raw_pos is not None:
                raise ValueError(
                    f"collate_inputs found {pos_attr} without {pixels_attr}."
                )
            continue
        if raw_pos is None:
            raise ValueError(f"collate_inputs found {pixels_attr} without {pos_attr}.")
        pixels = np.asarray(raw_pixels)
        pos = np.asarray(raw_pos)
        if pixels.ndim != 3 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
            raise ValueError(
                f"{pixels_attr} must have non-empty 3D shape (K, N_patches, P); "
                f"got {pixels.shape}."
            )
        expected_pos_shape = (pixels.shape[0], pixels.shape[1], 2)
        if pos.shape != expected_pos_shape:
            raise ValueError(
                f"{pos_attr} shape {pos.shape} does not match expected "
                f"{expected_pos_shape} for {pixels_attr}."
            )
        present.append((pixels, pos))
    if not present:
        return None, None

    ref_pixels, _ = present[0]
    ref_dtype = np.dtype(ref_pixels.dtype)
    ref_tail = ref_pixels.shape[1:]
    max_items = 0
    for pixels, _ in present:
        if np.dtype(pixels.dtype) != ref_dtype:
            raise ValueError(
                f"Mixed {label} dtypes in batch: {ref_dtype} vs {pixels.dtype}."
            )
        if pixels.shape[1:] != ref_tail:
            raise ValueError(
                f"Mismatched {label} patch-budget shapes in batch: "
                f"{ref_tail} vs {pixels.shape[1:]}."
            )
        max_items = max(max_items, int(pixels.shape[0]))

    n_patches, patch_dim = ref_tail
    batched_pixels = np.zeros(
        (len(examples), max_items, n_patches, patch_dim), dtype=ref_dtype
    )
    batched_pos = np.full((len(examples), max_items, n_patches, 2), -1, dtype=np.int32)
    for idx, ex in enumerate(examples):
        pixels = getattr(ex, pixels_attr)
        pos = getattr(ex, pos_attr)
        if pixels is not None:
            pixels_arr = np.asarray(pixels, dtype=ref_dtype)
            count = int(pixels_arr.shape[0])
            batched_pixels[idx, :count] = pixels_arr
            batched_pos[idx, :count] = np.asarray(pos, dtype=np.int32)
    return batched_pixels, batched_pos


def collate_inputs(
    examples: Sequence[EmbeddingGemma2Input],
    *,
    text_pad_multiple: int = 64,
    audio_pad_multiple: int = 128,
) -> EmbeddingGemma2Input:
    """Collate unbatched :class:`EmbeddingGemma2Input` examples into a padded batch."""
    if not examples:
        raise ValueError("collate_inputs requires at least one example.")
    _validate_positive_int(text_pad_multiple, name="text_pad_multiple")
    _validate_positive_int(audio_pad_multiple, name="audio_pad_multiple")

    text_rows: list[tuple[np.ndarray, np.ndarray]] = []
    for ex in examples:
        ids = np.asarray(ex.input_ids, dtype=np.int32)
        mask = np.asarray(ex.attention_mask, dtype=bool)
        if ids.ndim != 1 or mask.ndim != 1 or ids.shape != mask.shape:
            raise ValueError(
                "Each example must have matching 1D input_ids and attention_mask; "
                f"got {ids.shape} and {mask.shape}."
            )
        if ids.shape[0] == 0:
            raise ValueError("Each example must have non-empty input_ids.")
        text_rows.append((ids, mask))

    max_text_len = max(int(ids.shape[0]) for ids, _ in text_rows)
    padded_text_len = (
        (max_text_len + text_pad_multiple - 1) // text_pad_multiple
    ) * text_pad_multiple
    if padded_text_len > _DEFAULT_SPEC.max_seq_length:
        raise ValueError(
            f"Collated text length {padded_text_len} (max={max_text_len}, "
            f"text_pad_multiple={text_pad_multiple}) exceeds the "
            f"{_DEFAULT_SPEC.max_seq_length}-token EmbeddingGemma 2 limit."
        )

    batch_size = len(examples)
    input_ids = np.full(
        (batch_size, padded_text_len), _DEFAULT_SPEC.pad_token_id, dtype=np.int32
    )
    attention_mask = np.zeros((batch_size, padded_text_len), dtype=bool)
    for idx, (ids, mask) in enumerate(text_rows):
        seq_len = ids.shape[0]
        input_ids[idx, :seq_len] = ids
        attention_mask[idx, :seq_len] = mask

    pixel_values, image_position_ids = _collate_vision_field(
        examples,
        pixels_attr="pixel_values",
        pos_attr="image_position_ids",
        label="image",
    )
    video_pixel_values, video_position_ids = _collate_vision_field(
        examples,
        pixels_attr="video_pixel_values",
        pos_attr="video_position_ids",
        label="video",
    )

    audio_present: list[tuple[np.ndarray, np.ndarray]] = []
    for ex in examples:
        if ex.audio_features is None:
            if ex.audio_mask is not None:
                raise ValueError(
                    "collate_inputs found audio_mask without audio_features."
                )
            continue
        if ex.audio_mask is None:
            raise ValueError("collate_inputs found audio_features without audio_mask.")
        feat = np.asarray(ex.audio_features)
        mask = np.asarray(ex.audio_mask, dtype=bool)
        if feat.ndim != 3 or feat.shape[0] <= 0 or feat.shape[1] <= 0:
            raise ValueError(
                "audio_features must have non-empty 3D shape (A, T_max, F); "
                f"got {feat.shape}."
            )
        if mask.shape != feat.shape[:2]:
            raise ValueError(
                f"audio_mask shape {mask.shape} does not match expected "
                f"{feat.shape[:2]} for audio_features."
            )
        audio_present.append((feat, mask))

    audio_features: np.ndarray | None = None
    audio_mask: np.ndarray | None = None
    if audio_present:
        ref_feat, _ = audio_present[0]
        ref_dtype = np.dtype(ref_feat.dtype)
        feat_dim = int(ref_feat.shape[-1])
        max_clips = 0
        max_frames = 0
        for feat, _ in audio_present:
            if np.dtype(feat.dtype) != ref_dtype:
                raise ValueError(
                    f"Mixed audio dtypes in batch: {ref_dtype} vs {feat.dtype}."
                )
            if int(feat.shape[-1]) != feat_dim:
                raise ValueError(
                    f"Mismatched audio feature widths in batch: {feat_dim} vs {feat.shape[-1]}."
                )
            max_clips = max(max_clips, int(feat.shape[0]))
            max_frames = max(max_frames, int(feat.shape[1]))

        padded_frames = (
            (max_frames + audio_pad_multiple - 1) // audio_pad_multiple
        ) * audio_pad_multiple
        audio_features = np.zeros(
            (batch_size, max_clips, padded_frames, feat_dim), dtype=ref_dtype
        )
        audio_mask = np.zeros((batch_size, max_clips, padded_frames), dtype=bool)
        for idx, ex in enumerate(examples):
            if ex.audio_features is not None:
                feat = np.asarray(ex.audio_features, dtype=ref_dtype)
                mask = np.asarray(ex.audio_mask, dtype=bool)
                n_clips, n_frames = int(feat.shape[0]), int(feat.shape[1])
                audio_features[idx, :n_clips, :n_frames] = feat
                audio_mask[idx, :n_clips, :n_frames] = mask

    return EmbeddingGemma2Input(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_position_ids=image_position_ids,
        video_pixel_values=video_pixel_values,
        video_position_ids=video_position_ids,
        audio_features=audio_features,
        audio_mask=audio_mask,
    )
