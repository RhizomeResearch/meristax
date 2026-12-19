# Multimodal Architecture (`meristax.multimodal`), EmbeddingGemma 2, and Pre-3.0.0 Zero-Framework Helper Unification

- **Author:** clementpoiret
- **Status:** Implemented (Hub publication pending)
- **Date:** 2026-12-12

______________________________________________________________________

## Overview

This specification covers two linked deliverables for `meristax` (building on implemented
[03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), with designs `04` and `05` covering the follow-up quantization
specs):

- **Pre-3.0.0 zero-framework runtime helper unification:** Because `meristax 3.0.0` is unreleased and public optional
  extras are not yet frozen under semantic versioning ([stability.md](../reference/stability.md)), runtime preprocessing
  and tokenization across Audio Spectrogram Transformer (AST, `meristax.audio.io`), SAM 3.1 (`ClipBpeTokenizer`), TIPS
  (`SentencePieceTokenizer`), and EmbeddingGemma 2 unify onto Rust `tokenizers`, Pillow, and pure NumPy. This retires
  the `[audio]`, `[clip]`, and `[language]` preprocessing/tokenization extras (`torch`, `torchaudio`, `tensorflow`,
  `tensorflow-text`, `ftfy`, `regex`) across Python 3.12–3.14 while keeping `[torch]` for PyTorch conversion and
  `[dependency-groups].reference` (`transformers`) for maintainer parity scripts. SAM 3.1, TIPS, and AST model classes
  and weight tensors remain in `vision`, `language`, and `audio`.
- **Unified multimodal package (`meristax.multimodal`) and EmbeddingGemma 2:** Introduces a top-level
  `meristax.multimodal` package (models alias `mxmm`) for architectures where multiple modalities fuse inside one
  Equinox PyTree, and implements, converts, and prepares Google's
  [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0, ungated, 744.4M parameters,
  ~1.39 GiB in native `bfloat16`) for `RhizomeResearch/embeddinggemma-2` on Hugging Face Hub. EmbeddingGemma 2 maps text
  (including code), images, audio, and timestamped video into a shared 768-dimensional L2-normalized space with
  Matryoshka Representation Learning (MRL) truncation (`512`, `256`, `128`). It supports selective modality loading via
  per-component Hub subfolders, multi-tower `meristax.training` (`mxt`) and Design 03 weight quantization (`mxq`),
  multi-GPU sharding, and modular opset-18 ONNX export via `jax2onnx`.

The per-directory `EGM.md` contracts document the code that implements this design (see
[Implementation Contracts](#implementation-contracts)); this document records the architectural decisions, contracts,
tradeoffs, and verification guarantees. Dataset loading, shuffling, Arrow caching, Grain worker pools, and compressed
media container decoding (MP4, WebM, MP3, FLAC) remain outside `meristax`, owned by callers or sibling library `xylax`.

## The Problem

Users wanting multimodal embeddings, fine-tuning, weight quantization, multi-GPU execution, and ONNX export in
`meristax`—and maintainers preparing to freeze `meristax 3.0.0`—faced six blockers:

- **No package home for fused multimodal architectures:** Every existing model lived in a single-modality package
  (`vision`, `language`, `audio`, `tabular`, `timeseries`). EmbeddingGemma 2 splices vision and audio soft tokens
  directly into a 24-layer bidirectional Gemma 4 text backbone; placing it under `meristax.language` hides a 168M ViT
  and a 306M audio Conformer under language.
- **Monolithic checkpoints defeat selective modality loading:** `meristax._hub.fetch_checkpoint` downloads every weight
  file in a checkpoint folder before tracing a template, and `_load_built` enforces `strict=True`. Shipping one ~1.39
  GiB monolithic checkpoint forces text-only users (~517 MiB) to download ~903 MiB of unused vision and audio weights
  and exceeds `STRICT_VERIFY_MAX_BYTES = 1 GiB` (downgrading `verify="auto"` from `"strict"` SHA-256 re-hashing to
  `"fast"` mtime/size checks on warm cache). Meanwhile, any selective Hub storage layout must still support
  single-directory `save_model` / `from_pretrained` round-trips after fine-tuning or quantizing a subset.
- **Dense attention, uncheckpointed scan loops, variable shapes, and dynamic scatter break JAX scaling and ONNX:**
  - Materialized dense `float32` `(H, L, L)` attention over `L = 8,192` tokens (`H = 4`) allocates `1.00 GiB` per layer
    (`24.0 GiB` of retained training activations across 24 layers), and dense Conformer attention over long audio
    (`7,500` post-subsampling tokens for 300 s audio at `H = 8`) would allocate `20.1 GiB` across 12 layers (even at the
    30 s default cap of `3,000` STFT frames -> `750` soft tokens, chunked `12×24` local attention takes `580 KiB` per
    layer vs. `206 MiB` dense). Conversely, unconditional sliding-window padding wastes up to 80× attention-pair FLOPs
    at `L = 64`, and uncheckpointed `jax.lax.map` chunk loops retain full `O(L^2)` activations under `jax.grad`.
  - Upstream preserves arbitrary image aspect ratios across five variable-aspect patching (NaFlex) soft-token budgets
    (`70`, `140`, `280`, `560`, `1120`), accepts variable-length audio and multi-frame video, and splices soft tokens
    via PyTorch boolean-mask scatter (illegal under `jax.jit`, `jax.vmap`, and `jax2onnx`). Full `float32` ONNX (~2.77
    GiB) exceeds protobuf's 2 GiB limit, and opset-18 `Conv` lacks `bfloat16` support.
- **Precision, tagging, and fine-tuning traps across multi-tower models:**
  - Upstream documents `float16` overflow to `NaN`s (Conformer activations use a `1e10` clamp far above `float16`'s
    `65,504` max), `models/_conversion.py:to_numpy` crashed on PyTorch `bfloat16` tensors, and passing default `float32`
    audio STFT or `[0, 1]` images into native `bfloat16` checkpoints either crashed `lax.conv_general_dilated` (mixed
    `float32`/`bfloat16`) or silently promoted activations to `float32` unless tower entries cast to the projection's
    compute dtype.
  - Canonical parameter tagging missed `ffn1`/`ffn2` and GeGLU `gate`/`up`/`down`; `meristax.training` collapsed
    independent `blocks.0..N` stacks across text (`24L`), vision (`16L`), and audio (`12L`) in LLRD and partial
    fine-tuning; and `extract_features` silently fell back to `<bos>` `"cls"` pooling on unknown token models while
    `FeatureSpec.mask_field` hardcoded `True = padding` polarity and rejected nested attributes.
- **Standalone inference gap vs. `xylax`:** Sibling library `xylax` owns dataset I/O, shuffling, caching, Grain workers,
  and compressed decoding, and explicitly excludes NaFlex variable-aspect patching, task prompt prefixing, and
  multimodal placeholder interleaving (`xylax` `docs/designs/03-text-and-multimodal.md`). Standalone `meristax` users
  need JAX-free single-example helpers without duplicating dataset infrastructure.
- **Fragmented legacy runtime extras before `3.0.0` freeze:** Previously `meristax` required `tensorflow` +
  `tensorflow-text` for TIPS `SentencePieceTokenizer` (unsupported on Python 3.13–3.14), `torch` + `torchaudio` (~1.2
  GiB) for AST preprocessing, and `ftfy` + `regex` for SAM 3.1 `ClipBpeTokenizer`. Meanwhile
  `src/meristax/language/__init__.py` eagerly imported JAX whenever a host tokenizer was imported, and TIPS text
  encoders were the sole published checkpoints without named factories ([pretrained.md](../reference/pretrained.md)).

## Goals

- **Zero-framework runtime helper unification before `3.0.0`:**
  - Replace `torch`/`torchaudio` in `meristax.audio.io` with pure-NumPy polyphase Hann-sinc resampling and Kaldi fbank
    (per-frame DC removal only), retiring `[audio]`, relaxing AST's spectrogram tolerance in
    `tests/data/reference_provenance.json` from `0.0` to `5e-4`, and keeping end-to-end AST model parity within `5e-4`.
  - Replace `ftfy`/`regex` in `ClipBpeTokenizer` with Rust `tokenizers` over packaged `bpe_simple_vocab_16e6.txt.gz`
    plus stdlib `html.unescape` and `unicodedata.normalize("NFC")`, retiring `[clip]` with exact integer-ID parity on
    `clip_tokenizer_reference.json` and `sam31_image_reference.npz`.
  - Migrate `SentencePieceTokenizer` onto a shared JAX-free Rust `tokenizers` JSON loader (with conversion tooling to
    publish `text/tokenizer.json` to `RhizomeResearch/tips-vitb14-hr` without altering weight files), retire
    `[language]` TensorFlow in favor of `[tokenizers]` (`tokenizers>=1.0.0,<2`) and `[multimodal]`
    (`meristax[tokenizers]`, `pillow>=11.1.0`), make `src/meristax/language/__init__.py` lazy and JAX-free, and add the
    six `tips_*_text` factories.
- **Acyclic multimodal package tier (`meristax.multimodal`):** Establish an acyclic package graph with a lazy, JAX-free
  `meristax.multimodal` root and sibling `preprocessing.py` (outside `models/` so host helpers never trigger eager
  `models/__init__.py` JAX imports), models alias `mxmm`, and full cross-cutting registration across
  `meristax.registry`, `MODEL_CASES`, ONNX, structure signatures, and distribution tests.
- **Full-modality `EmbeddingGemma2` with bounded memory, native `bfloat16` execution, and upstream numerical parity:**
  Implement the 24-layer bidirectional Gemma 4 text backbone, 16-layer variable-aspect vision tower, and 12-layer
  Universal Speech Model (USM) Conformer audio tower reusing `eqx.nn.RMSNorm` / `eqx.nn.LayerNorm`, trace-time
  dense/block-local sliding-window attention, shared `inference is False`-rematerialized `chunked_attention`, `O(N)`
  scatter-add 3×3 vision pooling, `jax.lax.map` media chunking, call-time `checkpoint: bool = False`, MRL truncation
  (`128`, `256`, `512`, `768`) before float32 L2 normalization, and explicit `jnp.float16` rejection. Parity targets
  against upstream `google/embeddinggemma-2`: `float32` text/image/audio/video/MRL `MAE <= 1e-4`, native `bfloat16`
  cosine similarity `>= 0.999` with `MAE <= 5e-3`, exact equivalence between selectively loaded subsets and the full
  model, and ORT CPU `float32` parity `atol <= 1e-4`.
- **Selective modality loading behind a single public factory:** Support per-component `format_version = 1` Hub
  subfolders (`text/`, `vision/`, `audio/`, each `<= 1 GiB` plus pinned `text/tokenizer.json`) behind one public factory
  `mxmm.embeddinggemma2(...)` enforcing pre-allocation cumulative `CheckpointLimits`, uniform single-device or
  replicated multi-GPU `device=` placement, and single-directory `save_model` / `from_pretrained` round-trips via
  `model.model_config`.
- **Multi-tower `meristax.training`, Design 03 weight quantization, multi-GPU, and modular `jax2onnx`:** Scope
  multi-tower LLRD, uniform-LR PEFT/quantization groups, `partial_ft_last_k_blocks`, `partial_unfreeze`, and `masks.py`
  via `depth_scope` derived from `tagged("multimodal.*")`; add `FeatureSpec.mask_polarity`, dotted `mask_field`
  traversal, and `default_feature_spec()`; keep every linear layer compatible with PEFT wrappers and Design 03 weight
  quantization; enable vision-only cuDNN attention with sequence-length masks; and verify modular opset-18 `float32`
  ONNX seams (`encode_vision`, `encode_audio`, `encode_with_embeds`, `encode_text`).
- **Lossless standalone JAX-free helpers and `xylax` alignment:** Reuse shared `language/tokenizers.py` and
  `audio/io.py` helpers, emit lossless `int32` text, `uint8` `[0, 255]` vision/video patches (rescaled on-device), and
  `float32` audio STFT inside `EmbeddingGemma2Input` (`NamedTuple` with `.astype(dtype)`), and persist
  prompt-independent `EmbeddingGemma2PreprocessingSpec` (with `.fingerprint()`) in `text/config.json["input_spec"]`.

## Non-Goals

- **Relocating SAM 3.1, TIPS, or AST model classes:** They stay in `vision`, `language`, and `audio` to preserve stable
  import paths, `VisionTransformer` preset cohesion, and published Hub weight layouts.
- **Dataset pipelines or compressed media decoding in `meristax`:** Dataset iteration, shuffling, caching, Grain
  workers, and MP4/WebM/MP3/FLAC decoding remain in callers and `xylax`.
- **Generic multimodal base classes or `meristax.catalog` integration:** No `MultimodalModel` base class,
  `meristax.multimodal.layers`, `meristax.training.multimodal`, or separate video-tower class with a single multimodal
  family; `EmbeddingGemma2` is omitted from experimental `meristax.catalog._CATALOG_PROVIDERS`.
- **Checkpoint format changes (`format_version = 2`):** No changes to the `format_version = 1` checkpoint layout,
  `_hub.py` download protocol, [02-pretrained-weights.md](02-pretrained-weights.md), or
  [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)'s `PlanManifest`; `serialization.py` adds only internal
  multi-subfolder header pre-checking (`_load_built_components`).
- **Public ONNX wrapper APIs inside `src/meristax/`:** `src/meristax/` stays free of `jax2onnx` imports and external
  ONNX tensor-naming schemas; the multi-file exporter CLI lives in `models/export_embeddinggemma2_onnx.py` alongside a
  recipe in [export.md](../how-to/export.md).
- **`float16` execution, quantized ONNX Q/DQ export, and `jax2onnx` workarounds:** `float16` fails fast; quantized ONNX
  Q/DQ export belongs to Design 04 (`04-activation-quantization-and-onnx.md`); any `jax2onnx` bug is fixed upstream.

## Open Questions

Empirical feasibility probes against live `google/embeddinggemma-2` (`f9972ac22e696a105c482202646979e33e4b5a1e`),
`jax2onnx 0.19.0`, and `RhizomeResearch/tips-vitb14-hr` resolved all four design questions prior to implementation:

- **Question 1 (Resolved — Live `google/embeddinggemma-2` checkpoint and `transformers` floor):** Live
  `google/embeddinggemma-2` (`f9972ac22e696a105c482202646979e33e4b5a1e`, Apache 2.0, 1,376 `bfloat16` tensors,
  `tokenizer.json` 30.7 MiB `< 64 MiB`) targets `transformers>=5.18.0`. Live tensors confirm projection-only PLE,
  in-checkpoint `embedding_projection`, `layer_scalar` buffers, direct `RMSNorm` weights, `scaling = 1.0`, no
  `attention_k_eq_v` or partial RoPE, unclipped `vision_tower` (`standardize = False`) with pure-coordinate 3×3 pooling,
  and clipped USM Conformer `audio_tower` with bias-free `LayerNorm`, causal depthwise `Conv1d`, and biased
  `output_proj`.
- **Question 2 (Resolved — Modular `jax2onnx 0.19.0` + ORT CPU export):** All four modular opset-18 `float32` graphs
  (`vision_encoder.onnx`, `audio_encoder.onnx`, `text_fusion.onnx`, `text_model.onnx`) stay under protobuf's 2 GiB
  limit, pass `onnx.checker.check_model`, emit zero `remat2` ops, and match JAX on ORT CPU within `max_abs <= 2.84e-5`.
  Upstream `jax2onnx 0.19.0` symbolic-`"B"` bugs on `lax.rem` and `lax.pad` are tracked in
  [Risks & Mitigations](#risks--mitigations). The [dynamic-batch tests](../../tests/interop/test_onnx_export.py) with
  the PyPI 0.20.0 wheel, JAX 0.11.2 and ORT 1.32.0 still fail on four padding paths and the video loop. All six
  miniature cases pass with the [local 0.20.0 build](04-activation-quantization-and-onnx.md#65-cpu-qualification). Use a
  fixed batch with the published wheels.
- **Question 3 (Resolved — TIPS `SentencePieceTokenizer` migration):** Live `RhizomeResearch/tips-vitb14-hr`
  `text/sentencepiece.model` is SentencePiece BPE (`model_type = 2`, `byte_fallback = True`, `nmt_nfkc`), whereas
  `tests/data/tiny_sentencepiece.json` originated from Unigram (`model_type = 1`). Standardizing on Rust `tokenizers`
  JSON (`models/tips_text.py --convert-tokenizer --tokenizer-python PATH`) eliminates custom protobuf parsing and
  unifies Meristax and `xylax`.
- **Question 4 (Resolved — Extras, host defaults, and WAV resampling):** Consolidating extras to `[tokenizers]` and
  `[multimodal]` (self-referencing `meristax[tokenizers]` plus Pillow) eliminates duplicate pins. Host helpers emit
  `int32` text, unconverted `uint8` `[0, 255]` vision/video patches (rescaled on-device), and `float32` audio STFT (cast
  on-device at the stem conv to its compute dtype so native `bfloat16` checkpoints run out of the box, with optional
  `.astype(jnp.bfloat16)` / `dtype="bfloat16"` to halve audio transfer bytes), reusing `meristax.audio.io`'s pure-NumPy
  `resample_sinc_interp_hann`.

## Critical User Journeys (CUJs)

### CUJ 1: Text-Only Selective Loading, Prompt Templating, and Matryoshka Truncation

- **Given:** A user installs `meristax[tokenizers]` (no Pillow, `xylax`, `torch`, or `tensorflow`) on Python 3.12–3.14.
- **When:** The user loads `model = mxmm.embeddinggemma2(pretrained=True, modalities=("text",))`, formats a query and
  document with `format_query` / `format_document`, prepares `inputs = prepare_input(text=...)`, and calls
  `model(inputs, truncate_dim=256, inference=True)`.
- **Then:** Only `text/` (~517 MiB `bfloat16`) and `text/tokenizer.json` (30.7 MiB) download under strict SHA-256
  verification; vision and audio never download or instantiate; the returned 256-d unit-norm `bfloat16` vector matches
  upstream (cosine `>= 0.999` in `bfloat16`, `MAE <= 1e-4` in `float32`, truncated before float32 L2 normalization); and
  passing image or audio inputs raises a `ValueError` naming the required `modalities=` reload call.

### CUJ 2: Full Multimodal Embedding in Native `bfloat16` and Multi-GPU `vmap`

- **Given:** A user installs `meristax[multimodal]` and holds text, a non-square PIL image, a 44.1 kHz or 16 kHz PCM16
  WAV clip, and pre-decoded `(frames, timestamps_s)` video frames.
- **When:** The user loads `model = mxmm.embeddinggemma2(pretrained=True, device=sharding)`, prepares padded
  `EmbeddingGemma2Input` values via `prepare_input` / `collate_inputs`, and executes `eqx.filter_jit` + `jax.vmap`
  (optionally calling `with_attention_implementation(model, "cudnn")` on GPU).
- **Then:** Text, `uint8` images/video, and audio run in native `bfloat16` across all towers out of the box; cuDNN
  accelerates the 16-layer vision tower using 4-byte sequence-length masks while text and audio stay on `"xla"`; vision
  compiles at most 5 static executables per `(batch_size, dtype, inference, checkpoint)` signature across aspect ratios;
  `jax.lax.map` frame chunking bounds video VRAM; and invalid dtypes (`float16`), containers (`.mp4`/`.mp3`), image
  layouts (`(3, H, W)` float), or `> 8,192` token sequences raise actionable `ValueError`s.

### CUJ 3: Selective-Subset Fine-Tuning, Multi-Tower LLRD, Probing, and Quantization Round-Trip

- **Given:** An engineer adapts EmbeddingGemma 2 on image-text retrieval using LoRA/QLoRA or full/partial fine-tuning
  (`dtype=jnp.float32, inference_mode=False`).
- **When:** The engineer loads `modalities=("text", "vision")`, applies `LLRDConfig`, `partial_ft_last_k_blocks`,
  `make_linear_probe`, `extract_features` (including token-level probing via
  `FeatureSpec("features", "BTC", "all", "mean_token", mask_field="inputs.attention_mask", mask_polarity="valid")`),
  targets towers via `TargetSpec` / `multimodal.*` tags or Design 03 `mxq.weight_plan`, runs steps with
  `checkpoint=True`, saves via `save_model(out_dir, model, model.model_config)`, and reloads via
  `meristax.from_pretrained(out_dir)`.
- **Then:** Audio weights never download; `make_linear_probe` preserves `text_model.embedding_projection`; `depth_scope`
  keeps text and vision LLRD schedules, trailing norms, and uniform-LR PEFT/quantization groups disjoint while
  preserving LoRA+ `lora_A`/`lora_B` prefixes and `multimodal.*` tags; `extract_features` uses `default_feature_spec()`
  rather than `<bos>`; and `from_pretrained(out_dir)` reconstructs the text + vision model identically.

### CUJ 4: Modular ONNX Export via `jax2onnx` and ORT Verification

- **Given:** A deployment engineer wants standard ONNX graphs for ORT CPU/GPU.
- **When:** The engineer loads `dtype=jnp.float32` (`"xla"` attention, `inference=True`) and exports `encode_vision`,
  `encode_audio`, and `encode_with_embeds` (or `encode_text` for text-only) via `jax2onnx.to_onnx(..., opset=18)` or
  `models/export_embeddinggemma2_onnx.py`.
- **Then:** Every modular graph stays under protobuf's 2 GiB limit, emits zero `remat2` ops, passes
  `onnx.checker.check_model`, and matches JAX outputs on ORT CPU (`atol <= 1e-4`), while `"cudnn"` attention, or
  quantized leaves under `profile="plain_onnx"`, fail fast with actionable `ValueError`s.

### CUJ 5: Unified Zero-Framework Helpers Across AST, SAM 3.1, and TIPS on Python 3.12–3.14

- **Given:** A user installs `meristax` (plus `meristax[tokenizers]` for tokenizers) on Python 3.12–3.14 with zero
  `torch`, `torchaudio`, `tensorflow`, `tensorflow-text`, `ftfy`, or `regex`.
- **When:** The user preprocesses WAV audio for AST (`meristax.audio.io`), tokenizes text for SAM 3.1 and TIPS inside
  JAX-free host workers, and loads a TIPS text encoder via its named factory (`tips_*_text(pretrained=True)`).
- **Then:** AST matches TorchAudio fbank and end-to-end AST logits within `5e-4`, SAM 3.1 matches
  `clip_tokenizer_reference.json` identically, TIPS runs on Rust `tokenizers` across Python 3.12–3.14, importing host
  helpers never imports JAX, and every published TIPS checkpoint has a named factory.

### CUJ 6: Maintainer Conversion, Pinned Parity Verification, and Ungated Hub Publishing

- **Given:** A maintainer has access to ungated `google/embeddinggemma-2` and `--group reference`
  (`transformers>=5.18`).
- **When:** The maintainer runs `models/embeddinggemma2.py`, validates fixtures with `models/validate_references.py`,
  previews cards with `models/hub_publish.py --dry-run`, and publishes `RhizomeResearch/embeddinggemma-2`.
- **Then:** Native `bfloat16` tensors convert without upcasting to `float32`, all 1,376 upstream keys map strictly into
  `text/`, `vision/`, and `audio/` with bit-identical reload, the Hub card renders composite
  `mxmm.embeddinggemma2(pretrained=True)` usage, and `_hub_manifest.json` pins immutable 40-char SHAs and SHA-256
  digests.

## Technical Plan (Architecture)

### Calibration validity and retrieval

Text uses positive token validity for both projection probes and query/key operands. Probability observers intersect
query validity with the actual attention band and key validity. Local windows index the padded mask with the same
offsets as the context. Full attention slices only the query rows for each chunk. This leaves the forward softmax
unchanged.

Vision starts with non-sentinel patch positions and observes a pooled token only if its spatial cell has a valid patch.
Audio follows stride-two subsampling twice, then the blocked query and context indices. Relative-position projections
have their own geometry. The [tiny tower checks](../../tests/multimodal/test_embeddinggemma2.py) include a masked frame
inside an otherwise valid clip and a partially padded spatial grid. Verify the tower counts before evaluating soft-token
insertion.

For retrieval truncate to a supported dimension before FP32 normalization. Archive corpus encoder and index digests and
break ties deterministically. Keep frozen-index and rebuilt-index evaluations separate. In a frozen index, compare
coordinates against the teacher or use teacher documents and negatives. Within-student similarities alone cannot detect
an orthogonal rotation. The [small retrieval control](../research/quantized-recovery.md#check-a-frozen-retrieval-index)
exercises repeated IDs, padding and alternative lookup formats. The
[five-language benchmark](../../benchmarks/multilingual_retrieval.py) uses the text tower on held-out translations at
128, 256, 512 and 768 dimensions. It measures nDCG@10 and Recall@10 by language and for queries containing a rare token,
before and after restoring BF16 adapters. It pairs per-query outcomes with the same teacher and separates frozen and
rebuilt index reports. Check the [recovery protocol](../research/quantized-recovery.md#multilingual-text-retrieval) and
[paired evaluation](08-recipe-comparison.md).

### Implementation Contracts

The per-directory `EGM.md` contracts document the concrete classes, functions, signatures, error conditions, private
helpers, and invariants implementing this specification. This document does not duplicate them:

- [src/meristax/EGM.md](../../src/meristax/EGM.md): root registry (`"multimodal"`), `_load_built_components` cumulative
  `CheckpointLimits` pre-checking, and top-level package invariants.
- [src/meristax/multimodal/EGM.md](../../src/meristax/multimodal/EGM.md): lazy JAX-free root, `TASK_PROMPTS`,
  `EmbeddingGemma2PreprocessingSpec`, `EmbeddingGemma2Input`, `EmbeddingGemma2Tokenizer`, NaFlex image/video, 16 kHz HTK
  audio, `prepare_input`, and `collate_inputs`.
- [src/meristax/multimodal/models/EGM.md](../../src/meristax/multimodal/models/EGM.md) and
  [src/meristax/multimodal/models/embeddinggemma2/EGM.md](../../src/meristax/multimodal/models/embeddinggemma2/EGM.md):
  `EmbeddingGemma2`, `EmbeddingGemma2TextModel`, `EmbeddingGemma2VisionTower`, `EmbeddingGemma2AudioTower`,
  `ClippableLinear`, `embeddinggemma2(...)`, `truncate_embeddings`, and pure-JAX compaction/splicing invariants.
- [src/meristax/audio/EGM.md](../../src/meristax/audio/EGM.md): pure-NumPy `decode_pcm16_wav`, `mono_float32`,
  `resample_sinc_interp_hann`, and Kaldi fbank.
- [src/meristax/language/EGM.md](../../src/meristax/language/EGM.md): lazy JAX-free root, Rust `tokenizers`
  `load_tokenizer_json`, `SentencePieceTokenizer`, `ClipBpeTokenizer`, and the six `tips_*_text` factories.
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md) and
  [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md): `static_table`, `CANONICAL_TAGS` / MLP
  tagging, `is_fixed_code_weight` in `logical_weight_dtype`, `rms_norm`, `_call_vector_module`, `_layer_compute_dtype`,
  shared `chunked_attention`, and `_fused_attention` `scale` / `head_dim` guards.
- [src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md) and
  [src/meristax/vision/models/sam3/EGM.md](../../src/meristax/vision/models/sam3/EGM.md): `static_table` and
  `chunked_attention` reuse.
- [src/meristax/training/EGM.md](../../src/meristax/training/EGM.md) and
  [src/meristax/training/peft/EGM.md](../../src/meristax/training/peft/EGM.md): `ParamInfo.depth_scope`, multi-tower
  LLRD / uniform-LR PEFT and quantization grouping, per-scope partial/surgical selection, `FeatureSpec.mask_polarity`,
  dotted `mask_field`, `default_feature_spec()`, and `call_base` delegation to `_call_vector_module`.

### High-Level Architecture and Data Flow

```text
Package Import DAG (A ──► B means "A imports B", matching Design 03; verified by test_import_firewall.py)

  meristax.training  /  meristax.quantize
          │
          ▼
  meristax.multimodal (lazy root; sibling preprocessing.py is JAX-free)
       │        │                   │
       │        ▼                   ▼
       │  meristax.language   meristax.audio     (plus disjoint vision, tabular, timeseries)
       │  (lazy root; Rust    (pure-NumPy WAV /
       │   tokenizers)         sinc / Kaldi)
       ▼        ▼                   ▼
  meristax.core (+ root registry, serialization, _hub, _safetensors, _io)

  Optional conversion utility: meristax.conversion (PyTorch/timm weight mapping; not imported at runtime)

  Cross-Repo Boundary (zero runtime import between meristax and xylax):
  RhizomeResearch/embeddinggemma-2/text/tokenizer.json + text/config.json["input_spec"] (JSON + fingerprint)
         ◄──────────────────── shared data contract ────────────────────►  xylax (datasets / Grain / decoding)
```

```text
Unbatched EmbeddingGemma2 Execution & Modular ONNX Seams

  [Host, JAX-free: meristax/multimodal/preprocessing.py -> reuses language/tokenizers.py & audio/io.py]
    raw text / PIL image / WAV or waveform / pre-decoded video frames + timestamps
        │  Rust tokenizers + Pillow NaFlex patchify (uint8) + pure-NumPy 128-mel HTK (float32) + MM:SS
        ▼
  EmbeddingGemma2Input (typing.NamedTuple PyTree; attention_mask True=valid)
        │
        ├──► (if images/video) encode_vision [ONNX Seam 1 -> (S, 512), ~672 MiB fp32]
        │      uint8/[0,1] -> [-1,1] -> 16L ViT (axial 2D RoPE, cuDNN seq-len mask)
        │      -> O(N) scatter-add 3×3 pool -> unscaled RMSNorm -> Linear(768->512)
        │
        ├──► (if audio)        encode_audio  [ONNX Seam 2 -> (A_out, 512), ~1.14 GiB fp32]
        │      2× [Conv2d(s=2) + bias-free LayerNorm + ReLU] -> input_proj -> 12L USM Conformer
        │      (ClippableLinear, chunked rel-attn, causal DWConv1d) -> output_proj -> RMSNorm -> Linear(1536->512)
        │
        ▼
  encode_with_embeds [ONNX Seam 3 -> (D,), ~1.01 GiB fp32]
    embed_tokens (mask media IDs -> pad_id, * sqrt(512))
    -> O(M) masked contiguous compaction (optional vision/video/audio masks) + clamped prefix-sum Gather/Where splice
       (image 258880, video 258884, audio 258881)
    -> projection-only PLE -> 24L Bidirectional Backbone (20× sliding W=512 GQA hd=256; 4× chunked full MQA hd=512)
       each block: Attn + GeGLU MLP + PLE residual gate -> * stop_gradient(layer_scalar)
    -> final RMSNorm(512) -> embedding_projection Linear(512->768)   [features() output: (L, 768)]
    -> float32 masked mean pool -> static slice [:truncate_dim] -> float32 L2 norm (l2_norm) -> activation dtype
```

### 1. Package Topology, Extras, and Zero-Framework Helpers

- **Acyclic layout and lazy roots:** `meristax.multimodal` and `meristax.language` expose PEP 562 `__getattr__` lazy
  roots so importing host tokenizers or preprocessing helpers never imports JAX, Equinox, or `models/`.
  `meristax.multimodal.preprocessing` sits as a sibling of `models/` so importing it never triggers eager model imports.
- **Consolidated extras (`pyproject.toml`):** `ml-dtypes>=0.5.0` moves to `[project.dependencies]`; `[tokenizers]`
  (`tokenizers>=1.0.0,<2`) and `[multimodal]` (`meristax[tokenizers]`, `pillow>=11.1.0`) replace the retired `[audio]`,
  `[clip]`, and `[language]` extras across Python 3.12–3.14. `[dependency-groups].reference` requires
  `transformers>=5.18.0`. Generate upstream references in a separate environment because Transformers pins the older
  tokenizer API. Check the resulting fixtures with the runtime `multimodal` extra.
- **Unified helpers:** `meristax.audio.io` implements pure-NumPy polyphase Hann-sinc resampling and Kaldi log-power
  fbank (per-frame DC removal only) with no Torch/TorchAudio dependency; `meristax.language.tokenizers` unifies
  `ClipBpeTokenizer` and `SentencePieceTokenizer` onto Rust `tokenizers` JSON; and `meristax.language.models` provides
  the six named `tips_*_text` factories. See [audio/EGM.md](../../src/meristax/audio/EGM.md) and
  [language/EGM.md](../../src/meristax/language/EGM.md).

### 2. Core Primitives and Multi-Tower Fine-Tuning Contracts

- **Shared core ops:** `rms_norm` wraps `eqx.nn.RMSNorm` in float32; `_call_vector_module` and `_layer_compute_dtype`
  uniformly dispatch and inspect plain layers, PEFT wrappers, `QArray`, `FakeQuantized`, `_FixedCodes`, and
  `_ResolvedLayer` without importing `lignax` or `training`; `chunked_attention` lifts SAM 3.1's chunked attention into
  `meristax.core.layers.attention` with native GQA/MQA, exact-multiple pad skipping, `v.dtype` softmax cast-back, and
  strict `inference is False` rematerialization; `_fused_attention` adds explicit `scale` forwarding and a
  `head_dim <= 128` (`% 8 == 0`) cuDNN guard; and `static_table` moves to `meristax.core.paths`.
- **Tower-scoped fine-tuning:** `EmbeddingGemma2` tags its towers and projectors via `tagged("multimodal.*")`, pre-block
  PLE via `tagged("embedding", "embedding.token")`, and audio stem via `tagged("embedding", "embedding.stem")`.
  `ParamInfo.depth_scope` isolates each tower's block depth schedule across LLRD, uniform-LR PEFT/quantization
  groupings, `partial_ft_last_k_blocks`, `partial_unfreeze`, and `masks.py` while leaving single-tower behavior
  byte-identical.
- **Explicit feature specs:** `FeatureSpec` adds `mask_polarity: Literal["padding", "valid"] = "padding"` (with
  backward-compatible version-2 bundle decoding), accepts dotted `mask_field` attribute paths (e.g.
  `"inputs.attention_mask"`), and `extract_features` consults `model.default_feature_spec()` under `pool="auto"`.

### 3. `EmbeddingGemma2` Architecture and Hub Subfolder Layout

- **Pure-JAX unbatched modules:** `EmbeddingGemma2` fuses `EmbeddingGemma2TextModel` (24L 5:1 sliding/full Gemma 4
  backbone with projection-only PLE, `layer_scalar` buffers, `embedding_projection`, and MRL slicing before float32
  `l2_norm`), `EmbeddingGemma2VisionTower` (16L NaFlex ViT with axial 2D RoPE, vision-only cuDNN sequence-length
  attention, `O(N)` scatter-add 3×3 pooling, and `projector`), and `EmbeddingGemma2AudioTower` (4× stride-2 Conv2d +
  bias-free LayerNorm stem, 12L USM Conformer with `ClippableLinear` buffers, chunked relative attention, causal
  depthwise `Conv1d`, and `projector`). All modules reject `jnp.float16`, honor call-time `checkpoint: bool = False`,
  and compact/splice multi-item soft tokens via pure-JAX `O(M)` sentinel scatter and clamped prefix-sum
  `Gather`/`Where`. See [embeddinggemma2/EGM.md](../../src/meristax/multimodal/models/embeddinggemma2/EGM.md).
- **Masked text pooling.** Select valid token rows before reducing in FP32. A padded row with a nonfinite feature
  contributes exactly zero to the output and the derivative. Divide by the valid count, clamped to at least one. Check
  the normalized embedding and its gradient, and exercise the dynamic-batch ONNX seams.
- **Per-component Hub subfolders (`RhizomeResearch/embeddinggemma-2`, Apache 2.0, native `bfloat16`):**

| Subfolder | Manifest Variant               | Registered Architecture                       | Params | `bfloat16` Size                        | Subset Downloads                         |
| --------- | ------------------------------ | --------------------------------------------- | ------ | -------------------------------------- | ---------------------------------------- |
| `text/`   | `embeddinggemma2_text`         | `embeddinggemma2` (`vision=None, audio=None`) | 271.0M | ~517 MiB (+ 30.7 MiB `tokenizer.json`) | `text`: ~517 MiB                         |
| `vision/` | `embeddinggemma2_vision_tower` | `embeddinggemma2_vision_tower`                | 167.8M | ~320 MiB                               | `text+vision`: ~837 MiB                  |
| `audio/`  | `embeddinggemma2_audio_tower`  | `embeddinggemma2_audio_tower`                 | 305.6M | ~583 MiB                               | `text+audio`: ~1.07 GiB; full: ~1.39 GiB |

- **Single public factory (`mxmm.embeddinggemma2`):** Validates `modalities`, rejects `float16`, enforces pre-allocation
  cumulative `CheckpointLimits` across requested subfolders via `serialization._load_built_components`, places loaded
  towers uniformly on `device=`, and exposes dynamic `model.model_config` so fine-tuned or quantized subsets round-trip
  through single-directory `save_model` / `from_pretrained`. Because every subfolder stays below
  `STRICT_VERIFY_MAX_BYTES = 1 GiB`, `verify="auto"` runs `"strict"` per file (pass `verify="fast"` or
  `MERISTAX_VERIFY=fast` for latency-sensitive warm reloads).
- **Conversion and modular ONNX CLI:** `models/embeddinggemma2.py` converts all 1,376 `bfloat16` tensors from pinned
  `google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e`, writes `EmbeddingGemma2PreprocessingSpec` to
  `text/config.json["input_spec"]`, and verifies float32 and bfloat16 upstream parity plus selective-load bit-identity.
  `models/export_embeddinggemma2_onnx.py` exports `< 2 GiB` opset-18 `float32` modular graphs (`vision_encoder.onnx`,
  `audio_encoder.onnx`, `text_fusion.onnx`, or `text_model.onnx`), fails fast on `"cudnn"` attention and on quantized
  leaves under `profile="plain_onnx"` (the `Q/DQ` profiles of Design 04 export quantized checkpoints), and verifies ORT
  CPU parity (`atol = 1e-4, rtol = 0`).

### 4. Measured Live Parity and ONNX Verification

Verified against pinned upstream `google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e`
(`transformers 5.24.1`) and ONNX Runtime CPU (`jax2onnx 0.19.0`, opset 18, `float32`):

| Check                                                                   | Result                           | Target        |
| ----------------------------------------------------------------------- | -------------------------------- | ------------- |
| Text query / document / MRL `{128,256,512}` (`float32` MAE)             | `1.88e-8` – `3.55e-8`            | `<= 1e-4`     |
| Image / audio / video (`float32` MAE)                                   | `6.70e-8` – `1.06e-7`            | `<= 1e-4`     |
| Native `bfloat16` cosine similarity (all modalities)                    | `0.999823` – `0.999940`          | `>= 0.999`    |
| Native `bfloat16` MAE (all modalities & MRL)                            | `2.96e-4` – `6.03e-4`            | `<= 5e-3`     |
| Text-only selective load vs. full model on text                         | Bit-identical (`np.array_equal`) | Bit-identical |
| `vision_encoder.onnx` (672 MiB) ORT CPU `max_abs_diff`                  | `2.84e-5`                        | `<= 1e-4`     |
| `audio_encoder.onnx` (1.14 GiB) ORT CPU `max_abs_diff`                  | `6.20e-6`                        | `<= 1e-4`     |
| `text_fusion.onnx` (1.01 GiB) ORT CPU `max_abs_diff`                    | `2.68e-6`                        | `<= 1e-4`     |
| `text_model.onnx` (1.01 GiB, `truncate_dim=256`) ORT CPU `max_abs_diff` | `7.12e-7`                        | `<= 1e-4`     |

## Alternatives Considered

### Hub Storage Alternatives

#### Alternative A: Monolithic 744M Checkpoint Loaded with `strict=False`

- **Pros:** Root `meristax.from_pretrained("RhizomeResearch/embeddinggemma-2")` works without a subfolder and matches a
  full user `save_model` directory.
- **Cons:** `_hub.fetch_checkpoint` downloads all ~1.39 GiB before tracing (wasting ~903 MiB for text-only users),
  exceeds `STRICT_VERIFY_MAX_BYTES = 1 GiB` (downgrading `verify="auto"`), and disables strict tensor verification.
- **Reason for Rejection:** Defeats selective modality downloads and weakens checkpoint integrity checks.

#### Alternative B: Four Pre-Baked Subset Repositories (`text`, `text+vision`, `text+audio`, `full`)

- **Pros:** Single-root `from_pretrained` target per subset with `strict=True`.
- **Cons:** Duplicates the 517 MiB text backbone 4× and vision/audio 2× (~3.8 GiB on Hub), breaks HF cache reuse across
  subsets, and multiplies manifest maintenance.
- **Reason for Rejection:** Unnecessary weight duplication and cache amplification compared to per-component subfolders.

#### Alternative C: Component-Aligned Semantic Shards with Two-Phase Fetch

- **Pros:** Identical sharded root layout for both Hub and user `save_model` / `push_to_hub` checkpoints.
- **Cons:** Requires changing `_hub.py`, `serialization.py`, `inspect_checkpoint`, `verify="auto"` byte sums,
  [02-pretrained-weights.md](02-pretrained-weights.md), and [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)'s
  `PlanManifest`.
- **Reason for Rejection:** Per-component subfolders achieve `< 1 GiB` selective downloads and single-directory
  `save_model` round-trips via `model.model_config` with zero checkpoint-format changes.

### Package, API, and Helper Unification Alternatives

#### Alternative D: Placing EmbeddingGemma 2 Under `meristax.language` or Relocating SAM 3.1 / TIPS to `multimodal`

- **Pros:** Avoids a sixth modality package (`language`), or groups every cross-modal model in one directory.
- **Cons:** Placing EmbeddingGemma 2 under `language` hides 168M ViT and 306M Conformer towers under language; moving
  SAM 3.1 and TIPS breaks `VisionTransformer` preset cohesion and forces 7+ Hub checkpoint re-uploads solely to rewrite
  `"modality"` metadata.
- **Reason for Rejection:** Top-level `meristax.multimodal` hosts natively fused multi-modality PyTrees while preserving
  stable import paths and Hub checkpoints for unimodal/two-tower models.

#### Alternative E: Exposing Six Combinatorial Public Factories or `register_model(component=True)`

- **Pros:** Gives each subfolder and subset a dedicated factory name without updating `models/hub_publish.py`.
- **Cons:** Expands the v3 public API with redundant aliases (`embeddinggemma2_text_vision`, etc.) and leaks internal
  storage layout into `meristax.registry`.
- **Reason for Rejection:** Single-tensor sub-tower `__call__` outputs satisfy `MODEL_CASES` / `FeatureSpec` directly
  with zero `registry.py` flags, and one `mxmm.embeddinggemma2(modalities=...)` factory covers every subset.

#### Alternative F: Deferring Helper Cleanup Past `3.0.0` or Keeping Binary `.model` Parsing (`sentencepiece`)

- **Pros:** Smaller initial scope or retaining raw `.model` file loading for TIPS.
- **Cons:** Shipping `3.0.0` with `[audio]` (`torch`/`torchaudio`), `[language]` (TF unsupported on Python 3.13–3.14),
  and `[clip]` (`ftfy`/`regex`) freezes legacy framework extras under semantic versioning; custom `.model` protobuf
  parsing requires maintaining separate decoders for BPE and Unigram protobuf schemas, while `sentencepiece` adds a
  second native tokenizer dependency and still leaves `xylax` without `tokenizer.json`.
- **Reason for Rejection:** Unifying all helpers onto Rust `tokenizers` and pure NumPy before `3.0.0` freezes removes
  all legacy framework runtime dependencies cleanly.

### Precision, Execution, and Export Alternatives

#### Alternative G: Custom `RMSNorm` Class or Promoting Hub Weights to `float32`

- **Pros:** Custom `RMSNorm` mirrors PyTorch `pow(-0.5)`; `float32` Hub weights avoid load-time casting for full FT/ORT.
- **Cons:** Custom `@register_norm() class RMSNorm` collides with `_NORM_REGISTRY["rmsnorm"] = eqx.nn.RMSNorm`;
  `float32` Hub weights double downloads to ~2.77 GiB and push `text/` and `audio/` above
  `STRICT_VERIFY_MAX_BYTES = 1 GiB`.
- **Reason for Rejection:** Reusing `eqx.nn.RMSNorm` via `rms_norm` avoids registry collisions, and native `bfloat16`
  Hub weights halve transfer size while callers needing `float32` pass `dtype=jnp.float32`.

#### Alternative H: Dense `one_hot` 3×3 Vision Pooling

- **Pros:** Mirrors upstream `Gemma4VisionPooler`'s explicit `one_hot` averaging matrix.
- **Cons:** Allocates `43.1 MiB` and executes `17.3 GFLOPs` per 10,080-patch image (~2,000× more FLOPs than `O(N)`
  scatter-add).
- **Reason for Rejection:** `O(N)` float32 scatter-add pooling matches `one_hot` within `2.38e-7`, cuts pooling FLOPs
  ~2,000×, and exports cleanly to ONNX opset-18 `ScatterND`.

#### Alternative I: Unconditional Sliding-Window Padding

- **Pros:** One attention code path across all sequence lengths.
- **Cons:** Wastes up to 80× attention-pair FLOPs at short text lengths (`L = 64`).
- **Reason for Rejection:** Trace-time dispatch selects direct banded attention for `L <= 1,402` and `O(L * (Bq + 2W))`
  block-local sliding-window attention for `L > 1,402`.

#### Alternative J: Public ONNX Wrappers Inside `src/meristax/`

- **Pros:** Emits external `onnx-community` tensor names from a single library call.
- **Cons:** Pulls `jax2onnx` concerns and third-party tensor-naming schemas into `src/meristax/`'s semantic-versioned
  public API.
- **Reason for Rejection:** Pure-JAX ONNX seams paired with `models/export_embeddinggemma2_onnx.py` and
  [export.md](../how-to/export.md) keep `src/meristax/` minimal and framework-independent.

## Risks & Mitigations

| Risk / Limit                                                                                | Impact                                                                                                                                       | Mitigation                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wide text attention (`head_dim = 256/512`) exceeds cuDNN `<= 128` limit                     | Text backbone runs on XLA rather than cuDNN FlashAttention on GPUs.                                                                          | Trace-time dense/block-local dispatch (`L <= 1,402` vs `O(L * (Bq + 2W))`), native GQA/MQA, `bfloat16` `weights @ v`, and `inference is False` chunk remat keep throughput and VRAM bounded; cuDNN accelerates the 16-layer `head_dim = 64` vision tower.                                                                   |
| Upstream `jax2onnx 0.19.0` `rem.py` and `pad.py` fail on symbolic `"B"`                     | Dynamic-batch `"B"` ONNX export fails when `lax.rem` or `lax.pad` runs on a symbolic batch dim (e.g. `pos_ids // 3` or audio block padding). | Use non-negative `lax.div` where inputs are clamped `>= 0`, set vision `attention_chunk_size = 630` and skip `jnp.pad` when `Q % chunk_size == 0`, default exporter CLI to concrete `--batch-size 1` (failing fast on `--batch-size dynamic` when `jax2onnx` raises), and fix `rem.py` / `pad.py` upstream per `AGENTS.md`. |
| Unbucketed text/audio/video lengths trigger XLA recompilation overhead                      | Repeated 744M-parameter compilations on every unique prompt or clip length.                                                                  | Expose explicit `text_pad_multiple = 64`, `audio_pad_multiple = 128`, 5 vision buckets `(70, 140, 280, 560, 1120)`, and `max_frames = 32` in `prepare_input` / `collate_inputs`.                                                                                                                                            |
| Removing `[audio]`, `[clip]`, `[language]` extras and binary `.model` TIPS loading          | Breaks pre-3.0.0 callers pinning old extras or passing raw `.model` paths to `SentencePieceTokenizer`.                                       | `3.0.0` is unreleased; document exact migrations in [docs/reference/compatibility.md](../reference/compatibility.md), raise actionable `ImportError` / `ValueError` diagnostics naming `[tokenizers]` / `tokenizer.json`, and preserve older Hub commits by 40-char SHA.                                                    |
| Bumping `[dependency-groups].reference` to `transformers>=5.18.0`                           | Upstream `transformers` API churn could break existing reference-parity or converter scripts.                                                | Verify existing `--group reference` parity scripts and `models/validate_references.py` under `transformers>=5.18.0`.                                                                                                                                                                                                        |
| AST `5e-4` spectrogram tolerance relaxation and `ftfy` removal in `ClipBpeTokenizer`        | Slight FFT rounding drift in AST; broken mojibake text is no longer auto-repaired for SAM 3.1.                                               | Verify end-to-end AST model logits (feeding pure-NumPy spectrograms) stay within `5e-4` and pin multi-rate resampling in `tests/data/ast_resampling_reference.npz`; match `transformers.CLIPTokenizerFast` behavior and document mojibake caveat.                                                                           |
| Integration with Design 03 (`meristax.quantize`, `core/_quantize.py`, `training/labels.py`) | `_FixedCodes`, `quant_scale`/`quant_zero_point` labels, or `lignax` lazy-import checks could diverge on multimodal models.                   | Reuse `core._quantize` (`logical_weight_dtype` extended for `_FixedCodes`), scope uniform-LR labels per `depth_scope`, test real `mxq` workflows on `EmbeddingGemma2`, and preserve `assert "lignax" not in sys.modules` in `test_distribution.py`.                                                                         |
| `xylax` preprocessing or Hub multi-subfolder partial publish drift                          | Subtle numerical mismatch between standalone helpers and `xylax`, or half-uploaded Hub commits.                                              | Pin `EmbeddingGemma2PreprocessingSpec.fingerprint()` in `text/config.json["input_spec"]`, run `models/hub_publish.py --dry-run`, and upload via single Hub commits per repo (`plan_repository` enforces complete staging).                                                                                                  |

______________________________________________________________________

## Non-Functional Requirements

### Security and Privacy

- **Pinned supply-chain integrity:** Hub checkpoints and tokenizers are pinned to immutable 40-char commit SHAs and
  per-file SHA-256 digests in `src/meristax/_hub_manifest.json`. `tokenizer.json` (30.7 MiB) stays under
  `_MAX_TOKENIZER_BYTES = 64 MiB`, and all three EmbeddingGemma 2 weight subfolders stay under
  `STRICT_VERIFY_MAX_BYTES = 1 GiB`.
- **Untrusted host-input resource bounds:** `preprocess_image` retains Pillow's default `Image.MAX_IMAGE_PIXELS`
  decompression-bomb guard; `load_audio_wav` / `preprocess_audio` reject empty, corrupt, or non-PCM16 WAVs
  (`ValueError`) and truncate raw waveforms at `max_length = 480_000` samples (30 s at 16 kHz -> up to `3,000` STFT
  frames -> up to `750` audio soft tokens); `preprocess_video` caps sampled frames at `max_frames = 32`; and
  `load_tokenizer_json(url=...)` enforces `http://` or `https://` URLs, the 64 MiB cap, and mandatory `expected_sha256`
  or server SHA-256 `ETag` verification before parsing.

### Performance, Precision, and Multi-GPU Scalability

- **Memory and compute budgets:** Attention backward memory is bounded to `O(L * (Bq + 2W))` for `L > 1,402` sliding
  layers and `O(chunk_size * L)` for full layers via `inference is False` chunk rematerialization (emitting zero
  `remat2` in ONNX); vision pooling avoids the `43.1 MiB` dense `one_hot` matrix; vision cuDNN attention uses 4-byte
  `key_value_seq_lengths`; and casting softmax weights to `v.dtype` keeps `weights @ v` in `bfloat16`.
- **Multi-GPU & CI budgets:** `embeddinggemma2(..., device=sharding)` places all loaded towers uniformly onto single
  devices or replicated `NamedSharding(mesh, PartitionSpec())` for data-parallel `jax.vmap` (partitioned tensor/FSDP
  sharding uses post-load `jax.device_put`), and `EmbeddingGemma2Input` (`NamedTuple`) shards via `jax.device_put` under
  `jax.jit` + `jax.vmap` (`uint8` vision patches halve transfer bytes vs. `bfloat16` and quarter them vs. `float32`).
  Static vision buckets `(70, 140, 280, 560, 1120)` cap XLA vision compilations to `<= 5` per signature across aspect
  ratios. Offline CI uses tiny synthetic configs (`< 1 GiB` per xdist worker).
- **Host tokenization:** Load the verified JSON into an editable configuration and compile once per wrapper.
  `EmbeddingGemma2Tokenizer` passes `padding=None` and `truncation=None` on each encode so prompt assembly owns the
  sequence length. Meristax leaves the process-wide thread limit to the application or its worker initializer.

### Hub Publication Status and Rollback

- **Publication status:** All code, conversion scripts, modular ONNX export, offline/ONNX/training/quantization tests,
  and local live parity checks are implemented and verified. Publishing `text/tokenizer.json` to
  `RhizomeResearch/tips-vitb14-hr` and publishing `RhizomeResearch/embeddinggemma-2` (updating
  `src/meristax/_hub_manifest.json`, `models/huggingface/repositories.toml`, `LICENSES/pretrained/`, and
  `tests/data/embeddinggemma2_reference.npz`) remain pending maintainer Hub publication with
  `MERISTAX_PUBLISH_HF_TOKEN`.
- **Rollback:** Reverting published Hub updates restores prior `_hub_manifest.json` pinned to immutable 40-char commit
  SHAs, leaving published history intact.

______________________________________________________________________

## Additional Resources

- Implementation contracts listed under [Implementation Contracts](#implementation-contracts).
- [docs/designs/01-sam3.md](01-sam3.md) — SAM 3.1 multi-component architecture and host/device boundary.
- [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md) — `format_version = 1` checkpoints, component
  subfolders, `_hub_manifest.json`, and `RhizomeResearch` publishing.
- [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) — `lignax` QAT, QLoRA/QDoRA/LoftQ, and packed
  checkpoint invariants.
- [docs/how-to/multimodal.md](../how-to/multimodal.md), [docs/dev/testing.md](../dev/testing.md),
  [docs/how-to/export.md](../how-to/export.md), [docs/concepts/precision.md](../concepts/precision.md),
  [docs/reference/stability.md](../reference/stability.md), [docs/reference/pretrained.md](../reference/pretrained.md),
  and [docs/designs/SITEMAP.md](SITEMAP.md).
- Upstream [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)
  (`f9972ac22e696a105c482202646979e33e4b5a1e`, Apache 2.0) and
  [`huggingface/transformers`](https://github.com/huggingface/transformers) `embedding_gemma2` / `gemma4` reference
  implementations.
- Sibling data-pipeline specification: `xylax` `docs/designs/03-text-and-multimodal.md`.

## Future Improvements

- **Native `xylax` EmbeddingGemma 2 preset:** Consume `RhizomeResearch/embeddinggemma-2/text/tokenizer.json` and certify
  parity against `EmbeddingGemma2PreprocessingSpec` golden fixtures.
- **Hardware-accelerated kernels for `head_dim = 256/512`:** Integrate Pallas / FlashAttention kernels when JAX adds
  portable wide-head bidirectional sliding-window support without changing PyTrees or checkpoints.
