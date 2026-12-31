# meristax.multimodal

## Overview

Multimodal package for architectures where multiple modalities fuse inside one Equinox PyTree. The package root lazily
re-exports the JAX-free host preprocessing, prompt templating, tokenization, and batch-collation helpers from sibling
`preprocessing.py` so data-loading workers (including external pipelines such as `xylax`) can prepare inputs without
initializing JAX, Equinox, or `meristax.multimodal.models`. Pure-JAX multimodal models live under the
[models](./models/EGM.md) subpackage (documented alias `mxmm`).

## Interface

- `EmbeddingGemma2PreprocessingSpec` \[preprocessing.py:EmbeddingGemma2PreprocessingSpec\]: frozen dataclass recording
  prompt-independent preprocessing invariants (tokenizer ID, special token IDs, NaFlex patch budgets
  `(70, 140, 280, 560, 1120)`, STFT parameters, and video defaults) with `.to_dict()` (JSON primitives), `.from_dict()`
  (restores tuple fields) and `.fingerprint() -> "sha256:..."`.
- `TASK_PROMPTS: Mapping[str, str]` \[preprocessing.py:TASK_PROMPTS\]: immutable mapping of the 20 official
  EmbeddingGemma 2 task prompt prefixes, paired with `format_query(text, task="Retrieval")` and
  `format_document(text, title=None)` [preprocessing.py:format_query, preprocessing.py:format_document].
- `EmbeddingGemma2Input(input_ids, attention_mask, pixel_values=None, image_position_ids=None, video_pixel_values=None, video_position_ids=None, audio_features=None, audio_mask=None)`
  \[preprocessing.py:EmbeddingGemma2Input\]: `NamedTuple` PyTree with `True = valid` masks and `.astype(dtype)` casting
  floating media fields only (preserving `uint8` image/video patches and integer/boolean fields).
- `EmbeddingGemma2Tokenizer(identifier=None, url=None, path=None, expected_sha256=None)`
  \[preprocessing.py:EmbeddingGemma2Tokenizer\]: Rust `tokenizers` wrapper delegating verified loading to
  [../language/tokenizers.py:load_tokenizer_json], defaulting `identifier="embeddinggemma2"` only when all three source
  arguments are `None`. Compile the configuration once. `.encode(text, *, add_special_tokens=True) -> list[int]`
  disables JSON padding and truncation so `prepare_input` controls sequence length.
- `preprocess_image(image, *, max_soft_tokens=280, dtype=None) -> (pixel_values, pixel_position_ids, num_soft_tokens)`
  \[preprocessing.py:preprocess_image\]: NaFlex aspect-ratio-preserving `BICUBIC` resize (multiples of 48) and patchify
  returning `uint8` `[0, 255]` patches by default (or `[0, 1]` floating patches when a floating `dtype` is given) plus
  `int32` `(x, y)` coordinates tail-padded with `(-1, -1)`.
- `load_audio_wav(path, *, target_sample_rate=16000, allow_resample=True) -> np.ndarray` and
  `preprocess_audio(waveform, *, sample_rate=16000, allow_resample=True, max_length=480000, audio_pad_multiple=128, dtype=np.float32) -> (audio_features, audio_mask, num_soft_tokens)`
  \[preprocessing.py:load_audio_wav, preprocessing.py:preprocess_audio\]: pure-NumPy 16 kHz resampling (reusing
  [../audio/io.py]) and 128-bin HTK log-magnitude STFT in `float32`.
- `PreprocessedVideo` and
  `preprocess_video(frames, *, timestamps_s=None, fps=None, audio=None, audio_sample_rate=16000, max_frames=32, overflow_strategy="uniform", max_soft_tokens=140, add_timestamps=None, audio_pad_multiple=128, dtype=None)`
  \[preprocessing.py:PreprocessedVideo, preprocessing.py:preprocess_video\]: frame capping, patchification, and optional
  timestamped soundtrack interleaving over pre-decoded RGB frames.
- `prepare_input(*, text=None, images=None, video=None, audio=None, task=None, title=None, tokenizer=None, image_max_soft_tokens=280, video_max_soft_tokens=140, text_pad_multiple=None, audio_pad_multiple=128, dtype=None) -> EmbeddingGemma2Input`
  and `collate_inputs(examples, *, text_pad_multiple=64, audio_pad_multiple=128) -> EmbeddingGemma2Input`
  [preprocessing.py:prepare_input, preprocessing.py:collate_inputs].
- Subpackages:
  - [models](./models/EGM.md): auto-exported multimodal model classes and variant factories.

## Invariants

- Importing `meristax.multimodal` or `meristax.multimodal.preprocessing` never imports `jax`, `equinox`,
  `huggingface_hub`, `lignax`, `torch`, `tensorflow`, or `meristax.multimodal.models` \[__init__.py:__getattr__\].
- Package-graph acyclicity is enforced in both directions: `meristax.multimodal` never top-level imports `training`,
  `quantize`, `vision`, `tabular`, `timeseries`, `conversion`, `jax2onnx`, `lignax`, `torch`, or `tensorflow`, and none
  of `core`, `vision`, `language`, `audio`, `tabular`, or `timeseries` top-level imports `meristax.multimodal`.
- `float16` is rejected across `EmbeddingGemma2Input.astype`, `preprocess_image`, `preprocess_audio`, and
  `prepare_input` [preprocessing.py:\_validate_float_dtype].
- `preprocess_audio` takes complete windows of `audio_frame_length + 1` samples after left padding and excludes the last
  sample from the FFT. Only tail padding added after feature extraction is masked. The number of valid soft tokens is
  `ceil(num_frames / 4)` before padding [preprocessing.py:preprocess_audio, preprocessing.py:\_compute_sscp_len].
- Compressed media container paths (`.mp3`, `.flac`, `.mp4`, `.webm`, etc.), float or CHW `(3, H, W)` image arrays,
  `timestamps_s` + `fps` together, non-monotonic `timestamps_s`, `add_timestamps=False` with `audio`, `task`/`title`
  without `text`, placeholder count mismatches, and sequences exceeding 8,192 tokens fail fast with actionable
  `ValueError`s \[preprocessing.py:preprocess_image, preprocessing.py:load_audio_wav, preprocessing.py:preprocess_video,
  preprocessing.py:prepare_input\].
- `prepare_input` honors an explicit `dtype` even when given a pre-built `PreprocessedVideo`, and rejects mixed audio
  clip dtypes [preprocessing.py:prepare_input, preprocessing.py:\_pad_and_stack_audio].
- `collate_inputs` rejects empty batches, empty `input_ids`, orphan `*_position_ids`/`audio_mask` fields, invalid
  ranks/shapes, mismatched patch-budget shapes, mixed media dtypes, and padded text lengths above 8,192, synthesizing
  all-padded dummy slots (`(-1, -1)` / `False`) for mixed-modality batches [preprocessing.py:collate_inputs].

## Side Effects

- `preprocess_image` lazily imports `PIL.Image`, raising an `ImportError` pointing to the `multimodal` extra when
  missing [preprocessing.py:\_require_pillow].
- `prepare_input` caches a default `EmbeddingGemma2Tokenizer()` via `functools.lru_cache(maxsize=1)` when
  `tokenizer is None`. The `embeddinggemma2` tokenizer entry pins `text/tokenizer.json` in
  `RhizomeResearch/embeddinggemma-2` independently of checkpoint downloads [preprocessing.py:\_default_tokenizer].
- `load_audio_wav` reads local PCM16 WAV files from disk [preprocessing.py:load_audio_wav].

## Verification

- Run:
  `devenv shell -- uv run pytest tests/multimodal/test_import_firewall.py tests/multimodal/test_preprocessing.py -q`
