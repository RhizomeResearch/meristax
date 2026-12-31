"""Tests for JAX-free EmbeddingGemma 2 host preprocessing and collation."""

from __future__ import annotations

import wave
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from meristax.multimodal import (
    TASK_PROMPTS,
    EmbeddingGemma2Input,
    EmbeddingGemma2PreprocessingSpec,
    EmbeddingGemma2Tokenizer,
    collate_inputs,
    format_document,
    format_query,
    load_audio_wav,
    prepare_input,
    preprocess_audio,
    preprocess_image,
    preprocess_video,
)
from support.optional import require_extra


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    pcm = np.clip(samples, -1.0, 1.0)
    data = (pcm * 32767.0).astype("<i2")
    channels = 1 if data.ndim == 1 else data.shape[1]
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data.tobytes())
    return path


def _make_tiny_tokenizer_json(path: Path) -> Path:
    require_extra("tokenizers", ("tokenizers", "multimodal"))
    from tokenizers import (
        Padding,
        Tokenizer,
        Truncation,
        models,
        pre_tokenizers,
        processors,
    )

    special_ids = [
        (255999, "<|image>"),
        (256000, "<|audio>"),
        (258880, "<|image|>"),
        (258881, "<|audio|>"),
        (258882, "<image|>"),
        (258883, "<audio|>"),
        (258884, "<|video|>"),
    ]
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
        "caption": 6,
        "query": 7,
        "task:": 8,
        "search": 9,
        "result": 10,
        "|": 11,
        "query:": 12,
        "title:": 13,
        "none": 14,
        "text:": 15,
        "00:00": 16,
        "00:01": 17,
        "00:02": 18,
        **{content: token_id for token_id, content in special_ids},
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single=[{"ids": [2]}, {"seq": "A"}, {"ids": [1]}],
    )
    tok.add_special_tokens([content for _, content in special_ids])
    tok.padding = Padding(length=8)
    tok.truncation = Truncation(max_length=3)
    tok.save(str(path))
    return path


def test_preprocessing_spec_fingerprint_and_task_prompts():
    spec = EmbeddingGemma2PreprocessingSpec()
    as_dict = spec.to_dict()
    assert isinstance(as_dict["supported_soft_tokens"], list)
    assert as_dict["supported_soft_tokens"] == [70, 140, 280, 560, 1120]
    assert type(spec).from_dict(as_dict) == spec
    fp = spec.fingerprint()
    assert fp.startswith("sha256:") and len(fp) == len("sha256:") + 64
    assert fp == EmbeddingGemma2PreprocessingSpec().fingerprint()
    assert (
        fp != EmbeddingGemma2PreprocessingSpec(image_max_soft_tokens=140).fingerprint()
    )

    assert len(TASK_PROMPTS) == 20
    assert (
        format_query("hello", task="Retrieval") == "task: search result | query: hello"
    )
    assert (
        format_query("def f(): pass", task="CodeRetrieval")
        == "task: code retrieval | query: def f(): pass"
    )
    assert format_document("body") == "title: none | text: body"
    assert format_document("body", title="Doc") == "title: Doc | text: body"

    with pytest.raises(ValueError, match="non-empty"):
        format_query("")
    with pytest.raises(ValueError, match="Unknown task"):
        format_query("hello", task="NotATask")
    with pytest.raises(ValueError, match="non-empty"):
        format_document("")
    with pytest.raises(TypeError, match="title"):
        format_document("body", title=123)  # type: ignore[arg-type]


def test_input_astype_casts_only_floating_media_fields():
    inp = EmbeddingGemma2Input(
        input_ids=np.array([2, 4, 1], dtype=np.int32),
        attention_mask=np.array([True, True, True], dtype=bool),
        pixel_values=np.zeros((1, 9, 768), dtype=np.uint8),
        image_position_ids=np.zeros((1, 9, 2), dtype=np.int32),
        video_pixel_values=np.ones((1, 9, 768), dtype=np.float32),
        video_position_ids=np.zeros((1, 9, 2), dtype=np.int32),
        audio_features=np.ones((1, 128, 128), dtype=np.float32),
        audio_mask=np.ones((1, 128), dtype=bool),
    )
    cast = inp.astype(ml_dtypes.bfloat16)
    assert cast.input_ids.dtype == np.int32
    assert cast.attention_mask.dtype == bool
    assert cast.pixel_values.dtype == np.uint8  # uint8 patches stay lossless uint8
    assert cast.video_pixel_values.dtype == np.dtype(ml_dtypes.bfloat16)
    assert cast.audio_features.dtype == np.dtype(ml_dtypes.bfloat16)

    with pytest.raises(ValueError, match="float16"):
        inp.astype(np.float16)
    with pytest.raises(ValueError, match="float32, bfloat16, or float64"):
        inp.astype(np.int32)


def test_preprocess_image_naflex_buckets_and_validation():
    require_extra("PIL", ("extras", "multimodal"))
    from PIL import Image

    # Non-square PIL RGBA image -> converted to RGB, uint8 default patches.
    rgba = Image.fromarray(np.full((120, 240, 4), 128, dtype=np.uint8), mode="RGBA")
    patches, pos, n_soft = preprocess_image(rgba, max_soft_tokens=70)
    assert patches.shape == (70 * 9, 768)
    assert patches.dtype == np.uint8
    assert pos.shape == (70 * 9, 2)
    assert pos.dtype == np.int32
    assert 0 < n_soft <= 70
    valid_patches = n_soft * 9
    assert np.all(pos[:valid_patches] >= 0)
    assert np.all(pos[valid_patches:] == -1)

    # NaFlex scales aspect-preservingly to fit the soft-token budget and supports float32 / bfloat16 rescaling.
    arr = np.full((96, 144, 3), 255, dtype=np.uint8)
    p_u8, pos_u8, n_u8 = preprocess_image(arr, max_soft_tokens=70)
    p_f32, pos_f32, n_f32 = preprocess_image(arr, max_soft_tokens=70, dtype=np.float32)
    p_bf16, _, _ = preprocess_image(arr, max_soft_tokens=70, dtype=ml_dtypes.bfloat16)
    assert n_u8 == n_f32 == 60  # 2:3 aspect inside 70-token budget -> 6x10 soft tokens
    assert p_u8.dtype == np.uint8 and np.all(p_u8[: n_u8 * 9] == 255)
    assert np.array_equal(pos_u8, pos_f32)
    np.testing.assert_allclose(p_f32[: n_u8 * 9], 1.0, atol=1e-6)
    assert np.all(p_f32[n_u8 * 9 :] == 0.0)
    assert p_bf16.dtype == np.dtype(ml_dtypes.bfloat16)

    # Validation errors.
    with pytest.raises(ValueError, match="supported|max_soft_tokens"):
        preprocess_image(arr, max_soft_tokens=100)
    with pytest.raises(ValueError, match="uint8"):
        preprocess_image(np.zeros((48, 48, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="HWC"):
        preprocess_image(np.zeros((3, 48, 48), dtype=np.uint8))
    with pytest.raises(ValueError, match="float16"):
        preprocess_image(arr, dtype=np.float16)
    with pytest.raises(ValueError, match="float32, bfloat16, or float64"):
        preprocess_image(arr, dtype=np.int16)


def test_load_audio_wav_and_preprocess_audio(tmp_path):
    t16 = np.arange(16000, dtype=np.float32) / 16000.0
    wave16 = (0.4 * np.sin(2.0 * np.pi * 440.0 * t16)).astype(np.float32)
    wav16 = _write_pcm16_wav(tmp_path / "clip16.wav", wave16, sample_rate=16000)

    loaded = load_audio_wav(wav16, allow_resample=False)
    assert loaded.dtype == np.float32 and loaded.shape == (16000,)

    # 44.1 kHz resampling vs strict allow_resample=False.
    t44 = np.arange(44100, dtype=np.float32) / 44100.0
    wave44 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t44)).astype(np.float32)
    wav44 = _write_pcm16_wav(tmp_path / "clip44.wav", wave44, sample_rate=44100)
    resampled = load_audio_wav(wav44, allow_resample=True)
    assert resampled.shape == (16000,)
    with pytest.raises(ValueError, match="16000 Hz"):
        load_audio_wav(wav44, allow_resample=False)

    # Compressed containers & corrupt files rejected.
    with pytest.raises(ValueError, match="xylax|ffmpeg"):
        load_audio_wav(tmp_path / "song.mp3")
    with pytest.raises(ValueError, match="xylax|ffmpeg"):
        preprocess_audio(tmp_path / "song.flac")

    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"not a wav file")
    with pytest.raises(ValueError, match="PCM"):
        load_audio_wav(bad_wav)

    feats, mask, n_soft = preprocess_audio(wave16, audio_pad_multiple=128)
    assert feats.shape == (128, 128)
    assert feats.dtype == np.float32
    assert mask.shape == (128,) and mask.dtype == bool
    assert int(mask.sum()) == 99
    assert np.all(feats[~mask] == 0.0)
    assert n_soft == int(mask[::2][::2].sum()) == 25

    feats_bf16, unpadded_mask, n_unpadded = preprocess_audio(
        wave16, dtype=ml_dtypes.bfloat16, audio_pad_multiple=None
    )
    assert feats_bf16.dtype == np.dtype(ml_dtypes.bfloat16)
    np.testing.assert_array_equal(feats_bf16, feats[:99].astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(unpadded_mask, np.ones(99, dtype=bool))
    assert n_unpadded == n_soft

    with pytest.raises(ValueError, match="float16"):
        preprocess_audio(wave16, dtype=np.float16)
    with pytest.raises(ValueError, match="too short"):
        preprocess_audio(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="at least one sample"):
        preprocess_audio(np.zeros(0, dtype=np.float32))


def test_preprocess_video_sampling_timestamps_and_guards(tmp_path):
    require_extra("PIL", ("extras", "multimodal"))

    with pytest.raises(ValueError, match="pre-decoded"):
        preprocess_video(tmp_path / "clip.mp4")
    with pytest.raises(ValueError, match="pre-decoded"):
        preprocess_video("clip.webm")

    frames = [np.full((48, 48, 3), i * 10, dtype=np.uint8) for i in range(10)]
    wave2 = np.zeros(32000, dtype=np.float32)

    with pytest.raises(ValueError, match="at most one"):
        preprocess_video(frames, timestamps_s=list(range(10)), fps=1.0)
    with pytest.raises(ValueError, match="add_timestamps"):
        preprocess_video(
            frames, timestamps_s=list(range(10)), audio=wave2, add_timestamps=False
        )
    with pytest.raises(ValueError, match="timestamps_s.*fps"):
        preprocess_video(frames, add_timestamps=True)

    # Visual-only default: add_timestamps=False.
    v_only = preprocess_video(
        frames, max_frames=4, overflow_strategy="truncate", max_soft_tokens=70
    )
    assert v_only.pixel_values.shape == (4, 70 * 9, 768)
    assert v_only.pixel_values.dtype == np.uint8
    assert v_only.add_timestamps is False
    assert v_only.audio_features is None

    # Uniform capping + audio auto-enables timestamps.
    v_av = preprocess_video(
        frames,
        timestamps_s=[float(i) for i in range(10)],
        audio=wave2,
        max_frames=3,
        overflow_strategy="uniform",
        max_soft_tokens=70,
    )
    assert v_av.pixel_values.shape[0] == 3
    assert v_av.add_timestamps is True
    assert v_av.timestamps_s == (0.0, 4.0, 9.0)
    assert v_av.audio_features is not None and v_av.num_audio_soft_tokens is not None

    # Non-monotonic timestamps_s rejected; high-fps duration_s not inflated by frame count.
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        preprocess_video(
            frames[:2], timestamps_s=[2.0, 1.0], audio=wave2, max_soft_tokens=70
        )
    v_fast = preprocess_video(
        frames[:4], timestamps_s=[0.0, 0.1, 0.2, 0.3], max_soft_tokens=70
    )
    assert v_fast.duration_s == pytest.approx(1.3)


def test_tokenizer_preserves_template_and_sparse_ids_without_length_limits(tmp_path):
    path = _make_tiny_tokenizer_json(tmp_path / "tokenizer.json")
    tokenizer = EmbeddingGemma2Tokenizer(path=path)
    assert tokenizer.encode("hello world") == [2, 4, 5, 1]
    assert tokenizer.encode("hello world", add_special_tokens=False) == [4, 5]
    assert tokenizer.token_to_id("<|image|>") == 258880
    assert tokenizer.encode("<|image|><|audio|>") == [2, 258880, 258881, 1]


def test_prepare_input_and_collate_inputs_end_to_end(tmp_path):
    require_extra("PIL", ("extras", "multimodal"))
    tok_path = _make_tiny_tokenizer_json(tmp_path / "tok.json")
    tok = EmbeddingGemma2Tokenizer(path=tok_path)

    # Text-only with query prompt.
    ex_text = prepare_input(text="hello world", task="Retrieval", tokenizer=tok)
    assert ex_text.input_ids.dtype == np.int32
    assert ex_text.attention_mask.dtype == bool
    assert ex_text.input_ids[0] == 2 and ex_text.input_ids[-1] == 1
    assert ex_text.pixel_values is None and ex_text.audio_features is None

    # Pure image (text=None synthesizes placeholder).
    img = np.full((48, 48, 3), 100, dtype=np.uint8)
    ex_img = prepare_input(images=img, image_max_soft_tokens=70, tokenizer=tok)
    assert ex_img.pixel_values is not None and ex_img.pixel_values.shape == (
        1,
        70 * 9,
        768,
    )
    assert int((ex_img.input_ids == 258880).sum()) == 64

    # Video + audio interleaved.
    wave2 = np.zeros(32000, dtype=np.float32)
    vid = preprocess_video(
        [img, img],
        timestamps_s=[0.0, 1.0],
        audio=wave2,
        max_soft_tokens=70,
    )
    ex_vid = prepare_input(text="<|video|> caption", video=vid, tokenizer=tok)
    assert (
        ex_vid.video_pixel_values is not None
        and ex_vid.video_pixel_values.shape[0] == 2
    )
    assert ex_vid.audio_features is not None and ex_vid.audio_features.shape[0] == 1
    assert int((ex_vid.input_ids == 258884).sum()) == 2 * vid.num_soft_tokens_per_frame
    assert int((ex_vid.input_ids == 258881).sum()) == vid.num_audio_soft_tokens

    # Mixed-modality batch collation synthesizes dummy padded slots.
    batch = collate_inputs(
        [ex_text, ex_img, ex_vid], text_pad_multiple=16, audio_pad_multiple=128
    )
    assert batch.input_ids.shape[0] == 3 and batch.input_ids.shape[1] % 16 == 0
    assert batch.pixel_values is not None and batch.pixel_values.shape[:2] == (3, 1)
    assert np.all(batch.image_position_ids[0] == -1)
    assert np.all(batch.image_position_ids[2] == -1)
    assert batch.video_pixel_values is not None and batch.video_pixel_values.shape[
        :2
    ] == (3, 2)
    assert np.all(batch.video_position_ids[0] == -1)
    assert batch.audio_features is not None and batch.audio_features.shape[:2] == (3, 1)
    assert not np.any(batch.audio_mask[0])
    assert np.any(batch.audio_mask[2])

    # Validation errors.
    with pytest.raises(ValueError, match="at least one"):
        prepare_input(tokenizer=tok)
    with pytest.raises(ValueError, match="require non-None 'text'"):
        prepare_input(images=img, task="Retrieval", tokenizer=tok)
    with pytest.raises(ValueError, match="at most one"):
        prepare_input(text="hello", task="Retrieval", title="Doc", tokenizer=tok)
    with pytest.raises(ValueError, match="<\\|image\\|>"):
        prepare_input(text="missing placeholder", images=img, tokenizer=tok)
    with pytest.raises(ValueError, match="8192"):
        prepare_input(text=" ".join(["hello"] * 8200), tokenizer=tok)
    with pytest.raises(ValueError, match="at least one"):
        collate_inputs([])

    # Mismatched image patch budgets rejected by collate_inputs.
    ex_img_140 = prepare_input(images=img, image_max_soft_tokens=140, tokenizer=tok)
    with pytest.raises(ValueError, match="patch-budget"):
        collate_inputs([ex_img, ex_img_140])

    # Mixed media dtypes rejected by collate_inputs.
    ex_img_f32 = prepare_input(
        images=img, image_max_soft_tokens=70, dtype=np.float32, tokenizer=tok
    )
    with pytest.raises(ValueError, match="Mixed image dtypes"):
        collate_inputs([ex_img, ex_img_f32])

    # Explicit dtype=bfloat16 applies to pre-built PreprocessedVideo + standalone audio.
    wave_tone = (0.3 * np.sin(np.linspace(0.0, 20.0, 16000, dtype=np.float32))).astype(
        np.float32
    )
    ex_interleaved = prepare_input(
        text="<|audio|> middle <|video|> end <|image|>",
        images=img,
        video=vid,
        audio=wave_tone,
        image_max_soft_tokens=70,
        dtype=ml_dtypes.bfloat16,
        tokenizer=tok,
    )
    assert ex_interleaved.video_pixel_values is not None
    assert ex_interleaved.video_pixel_values.dtype == np.dtype(ml_dtypes.bfloat16)
    assert ex_interleaved.audio_features is not None
    assert ex_interleaved.audio_features.dtype == np.dtype(ml_dtypes.bfloat16)
    assert ex_interleaved.audio_features.shape[0] == 2
    # Standalone audio appeared before <|video|>, so clip 0 is non-zero tone and clip 1 is silent video audio.
    assert np.max(np.abs(ex_interleaved.audio_features[0].astype(np.float32))) > 0.0
    assert np.allclose(
        ex_interleaved.audio_features[1].astype(np.float32),
        vid.audio_features.astype(ml_dtypes.bfloat16).astype(np.float32),
    )


@pytest.mark.parametrize(
    ("bad_input", "match"),
    [
        (
            EmbeddingGemma2Input(
                np.array([], dtype=np.int32), np.array([], dtype=bool)
            ),
            "non-empty input_ids",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                image_position_ids=np.zeros((1, 9, 2), dtype=np.int32),
            ),
            "image_position_ids without pixel_values",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                video_position_ids=np.zeros((1, 9, 2), dtype=np.int32),
            ),
            "video_position_ids without video_pixel_values",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                audio_mask=np.ones((1, 8), dtype=bool),
            ),
            "audio_mask without audio_features",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                pixel_values=np.zeros((9, 768), dtype=np.uint8),
                image_position_ids=np.zeros((1, 9, 2), dtype=np.int32),
            ),
            "3D shape",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                pixel_values=np.zeros((1, 9, 768), dtype=np.uint8),
                image_position_ids=np.zeros((2, 9, 2), dtype=np.int32),
            ),
            "image_position_ids shape",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                audio_features=np.zeros((8, 128), dtype=np.float32),
                audio_mask=np.ones((1, 8), dtype=bool),
            ),
            "3D shape",
        ),
        (
            EmbeddingGemma2Input(
                np.array([2, 1], dtype=np.int32),
                np.array([True, True], dtype=bool),
                audio_features=np.zeros((1, 8, 128), dtype=np.float32),
                audio_mask=np.ones((2, 8), dtype=bool),
            ),
            "audio_mask shape",
        ),
    ],
)
def test_collate_inputs_validation_errors(
    bad_input: EmbeddingGemma2Input, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        collate_inputs([bad_input])
