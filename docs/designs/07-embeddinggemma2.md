# Multimodal Architecture (`meristax.multimodal`), EmbeddingGemma 2, and Pre-3.0.0 Zero-Framework Helper Unification

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-12

______________________________________________________________________

## Overview

This specification defines Design 07 for `meristax` (building on implemented Design 03 for core weight quantization,
with designs `04`–`06` reserved for follow-up quantization phases) across two linked deliverables sequenced in three
ordered, CI-green rollout stages (Stages A–C):

- **Pre-3.0.0 zero-framework runtime helper unification (Stage A):** Because `meristax 3.0.0` is unreleased and public
  optional extras are not yet frozen under semantic versioning ([stability.md](../stability.md)), Stage A unifies
  runtime preprocessing and tokenization across Audio Spectrogram Transformer (AST, `meristax.audio.io`), SAM 3.1
  (`ClipBpeTokenizer`), TIPS (`SentencePieceTokenizer`), and EmbeddingGemma 2 onto Rust `tokenizers`, Pillow, and pure
  NumPy. This retires the `[audio]`, `[clip]`, and `[language]` preprocessing/tokenization extras (`torch`,
  `torchaudio`, `tensorflow`, `tensorflow-text`, `ftfy`, `regex`) across Python 3.12–3.14 while keeping `[torch]` for
  PyTorch conversion and `[dependency-groups].reference` (`transformers`) for maintainer parity scripts. SAM 3.1, TIPS,
  and AST model classes and weight tensors remain in `vision`, `language`, and `audio`.
- **Unified multimodal package (`meristax.multimodal`) and EmbeddingGemma 2 (Stages B–C):** Introduces a top-level
  `meristax.multimodal` package (models alias `mxmm`) for architectures where multiple modalities fuse inside one
  Equinox PyTree, and implements, converts, and publishes Google's
  [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0, ungated, 744.4M parameters,
  ~1.39 GiB in native `bfloat16`) to `RhizomeResearch/embeddinggemma-2` on Hugging Face Hub. EmbeddingGemma 2 maps text
  (including code), images, audio, and timestamped video into a shared 768-dimensional L2-normalized space with
  Matryoshka Representation Learning (MRL) truncation (`512`, `256`, `128`). It supports selective modality loading via
  per-component Hub subfolders, multi-tower `meristax.finetune` (`mxft`) and Design 03 weight quantization (`mxq`),
  multi-GPU sharding, and modular opset-18 ONNX export via `jax2onnx`.

Dataset loading, shuffling, Arrow caching, Grain worker pools, and compressed media container decoding (MP4, WebM, MP3,
FLAC) remain outside `meristax`, owned by callers or sibling library `xylax`.

## The Problem

Users wanting multimodal embeddings, fine-tuning, weight quantization, multi-GPU execution, and ONNX export in
`meristax`—and maintainers preparing to freeze `meristax 3.0.0`—face six blockers:

- **No package home for fused multimodal architectures:** Every existing model lives in a single-modality package
  (`vision`, `language`, `audio`, `tabular`, `timeseries`). EmbeddingGemma 2 splices vision and audio soft tokens
  directly into a 24-layer bidirectional Gemma 4 text backbone; placing it under `meristax.language` hides a 168M ViT
  and a 306M audio Conformer under language.
- **Monolithic checkpoints defeat selective modality loading:** `meristax._hub.fetch_checkpoint` downloads every weight
  file in a checkpoint folder before tracing a template (instantiating abstract `ShapeDtypeStruct` leaves via
  `eqx.filter_eval_shape`), and `_load_built` enforces `strict=True`. Shipping one ~1.39 GiB monolithic checkpoint
  forces text-only users (~517 MiB) to download ~903 MiB of unused vision and audio weights and exceeds
  `STRICT_VERIFY_MAX_BYTES = 1 GiB` (downgrading `verify="auto"` from `"strict"` full-file SHA-256 re-hashing to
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
    `65,504` max), `models/_conversion.py:to_numpy` crashes on PyTorch `bfloat16` tensors, and passing default `float32`
    audio STFT or `[0, 1]` images into native `bfloat16` Hub checkpoints either crashes `lax.conv_general_dilated`
    (mixed `float32`/`bfloat16`) or silently promotes activations to `float32` unless tower entries cast to the
    projection's compute dtype.
  - `src/meristax/core/tags.py:canonical_tags_for_path` misses `ffn1`/`ffn2` and GeGLU `gate`/`up`/`down`;
    `src/meristax/finetune/{labels,recipes,masks}.py` collapse independent `blocks.0..N` stacks across text (`24L`),
    vision (`16L`), and audio (`12L`) in layer-wise learning-rate decay (`LLRDConfig`) and `partial_ft_last_k_blocks`;
    and `src/meristax/finetune/feature_extraction.py` silently falls back to `<bos>` `"cls"` pooling on unknown token
    models while `FeatureSpec.mask_field` hardcodes `True = padding` polarity and rejects nested attributes.
- **Standalone inference gap vs. `xylax`:** Sibling library `xylax` owns dataset I/O, shuffling, caching, Grain workers,
  and compressed decoding, and explicitly excludes NaFlex variable-aspect patching, task prompt prefixing, and
  multimodal placeholder interleaving (`xylax` `docs/designs/03-text-and-multimodal.md`). Standalone `meristax` users
  need JAX-free single-example helpers without duplicating dataset infrastructure.
- **Fragmented legacy runtime extras before `3.0.0` freeze:** Today `meristax` requires `tensorflow` + `tensorflow-text`
  for TIPS `SentencePieceTokenizer` (unsupported on Python 3.13–3.14), `torch` + `torchaudio` (~1.2 GiB) for AST
  preprocessing, and `ftfy` + `regex` for SAM 3.1 `ClipBpeTokenizer`. Meanwhile `src/meristax/language/__init__.py`
  eagerly imports JAX whenever a host tokenizer is imported, and TIPS text encoders remain the sole published
  checkpoints without named factories ([pretrained.md](../pretrained.md)).

## Goals

- **Zero-framework runtime helper unification before `3.0.0` (Stage A):**
  - Replace `torch`/`torchaudio` in `meristax.audio.io` with pure-NumPy polyphase Hann-sinc resampling and Kaldi fbank
    (per-frame DC removal only), retiring `[audio]`, relaxing `tests/data/reference_provenance.json`'s spectrogram
    `intermediate_tolerance` from `0.0` to `5e-4`, and keeping end-to-end AST model parity within `5e-4`.
  - Replace `ftfy`/`regex` in `ClipBpeTokenizer` with Rust `tokenizers` over packaged `bpe_simple_vocab_16e6.txt.gz`
    plus stdlib `html.unescape` and `unicodedata.normalize("NFC")`, retiring `[clip]` with exact integer-ID parity on
    `clip_tokenizer_reference.json` and `sam31_image_reference.npz`.
  - Publish parity-verified `text/tokenizer.json` to `RhizomeResearch/tips-vitb14-hr` (preserving byte-identical weight
    files), migrate `SentencePieceTokenizer` onto a shared JAX-free Rust `tokenizers` loader, retire `[language]`
    TensorFlow in favor of `[tokenizers]` (`tokenizers>=0.22.2`) and `[multimodal]` (`meristax[tokenizers]`,
    `pillow>=11.1.0`), make `src/meristax/language/__init__.py` lazy and JAX-free, and add the six `tips_*_text`
    factories.
- **Acyclic multimodal package tier (`meristax.multimodal`):** Establish an acyclic package graph with a lazy, JAX-free
  `src/meristax/multimodal/__init__.py` and sibling `src/meristax/multimodal/preprocessing.py` (outside `models/` so
  host helpers never trigger eager `models/__init__.py` JAX imports), models alias `mxmm`, and registration across
  `meristax.registry`, `tests/cases/model_cases.py`, `tests/test_distribution.py`, and [SITEMAP.md](SITEMAP.md).
- **Full-modality `EmbeddingGemma2` with bounded memory, native `bfloat16` execution, and upstream numerical parity:**
  Implement the 24-layer bidirectional Gemma 4 text backbone, 16-layer variable-aspect vision tower, and 12-layer
  Universal Speech Model (USM) Conformer audio tower using `eqx.nn.RMSNorm` / `eqx.nn.LayerNorm` (no custom norm
  classes), trace-time dense/block-local sliding-window attention, shared `inference is False`-rematerialized
  `chunked_attention` (casting softmax weights to `v.dtype` before `weights @ v`), `O(N)` scatter-add 3×3 vision
  pooling, `jax.lax.map` frame chunking, call-time `checkpoint: bool = False`, MRL truncation (`128`, `256`, `512`,
  `768`) before float32 L2 normalization (via `l2_norm`), and explicit `jnp.float16` rejection. Parity targets against
  upstream `google/embeddinggemma-2`: `float32` text/image/audio/video/MRL `MAE <= 1e-4`, native `bfloat16` cosine
  similarity `>= 0.999` with pinned MAE, exact equivalence between selectively loaded subsets and the full model, and
  ORT CPU `float32` parity `atol <= 1e-4`.
- **Selective modality loading behind a single public factory:** Publish `RhizomeResearch/embeddinggemma-2` (Apache 2.0,
  ungated, native `bfloat16`) using existing `format_version = 1` per-component subfolders (`text/`, `vision/`,
  `audio/`, each `<= 1 GiB` plus pinned `text/tokenizer.json`). Expose one public factory `mxmm.embeddinggemma2(...)`
  matching `build_model_variant`'s loading, pre-allocation cumulative `CheckpointLimits`, and single-device / replicated
  multi-GPU `device=` placement contract, with `model.model_config` supporting single-directory `save_model` /
  `push_to_hub` / `from_pretrained` round-trips.
- **Multi-tower `meristax.finetune`, Design 03 weight quantization, multi-GPU, and modular `jax2onnx`:** Scope
  multi-tower LLRD, uniform-LR parameter-efficient fine-tuning (PEFT), `partial_ft_last_k_blocks`, and `masks.py` via
  `depth_scope` derived from `meristax.core.parameters.tagged("multimodal.*")`; add `FeatureSpec.mask_polarity`, dotted
  `mask_field` traversal, and `default_feature_spec()`; keep every linear layer compatible with PEFT wrappers and Design
  03 weight quantization; enable vision-only cuDNN attention with sequence-length masks; and verify modular opset-18
  `float32` ONNX seams (`encode_vision`, `encode_audio`, `encode_with_embeds`, `encode_text`) in
  `tests/interop/test_onnx_export.py`.
- **Lossless standalone JAX-free helpers and `xylax` alignment:** Reuse shared `language/tokenizers.py` and
  `audio/io.py` helpers (including `allow_resample=True` pure-NumPy WAV resampling with bit-exact 16 kHz pass-through),
  emit lossless `int32` text, `uint8` `[0, 255]` vision/video patches (rescaled on-device), and `float32` audio STFT
  inside `EmbeddingGemma2Input` (`typing.NamedTuple` with `.astype(dtype)`), and persist prompt-independent
  `EmbeddingGemma2PreprocessingSpec` (with `.fingerprint()`) in `text/config.json["input_spec"]`.

## Non-Goals

- **Relocating SAM 3.1, TIPS, or AST model classes:** They stay in `vision`, `language`, and `audio` to preserve stable
  import paths, `VisionTransformer` preset cohesion, and published Hub weight layouts.
- **Dataset pipelines or compressed media decoding in `meristax`:** Dataset iteration, shuffling, caching, Grain
  workers, and MP4/WebM/MP3/FLAC decoding remain in callers and `xylax`.
- **Generic multimodal base classes or `meristax.catalog` integration:** No `MultimodalModel` base class,
  `meristax.multimodal.layers`, `meristax.finetune.multimodal`, or separate video-tower class with a single multimodal
  family; `EmbeddingGemma2` is omitted from experimental `meristax.catalog._CATALOG_PROVIDERS` (an experimental
  prototype covering one model per single-modality package that does not yet model multi-subfolder composite checkpoints
  or optional-field `NamedTuple` inputs).
- **Checkpoint format changes (`format_version = 2`):** No changes to the `format_version = 1` checkpoint layout,
  `_hub.py` download protocol, [02-pretrained-weights.md](02-pretrained-weights.md), or
  [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)'s `PlanManifest` (packed quantization metadata schema);
  `serialization.py` adds only an internal multi-subfolder header pre-check helper for cumulative `CheckpointLimits`.
- **Public ONNX wrapper APIs inside `src/meristax/`:** `src/meristax/` stays free of `jax2onnx` imports and external
  ONNX tensor-naming schemas; the multi-file exporter CLI lives in `models/export_embeddinggemma2_onnx.py` alongside a
  recipe in [export.md](../export.md).
- **`float16` execution, quantized ONNX Q/DQ export, and `jax2onnx` workarounds:** `float16` fails fast; quantized ONNX
  Q/DQ export belongs to reserved Design 04 (`04-activation-quantization-and-onnx.md`); any `jax2onnx` bug is fixed
  upstream.

## Open Questions

Empirical feasibility probes against live `google/embeddinggemma-2` (`f9972ac22e696a105c482202646979e33e4b5a1e`),
`jax2onnx 0.19.0`, and `RhizomeResearch/tips-vitb14-hr`—plus codebase audits—resolved all four design questions:

- **Question 1 (Resolved — Live `google/embeddinggemma-2` checkpoint and `transformers` floor):** Live
  `google/embeddinggemma-2` (`sha: f9972ac22e696a105c482202646979e33e4b5a1e`, ungated Apache 2.0, `model.safetensors`
  `1,488,915,288` B, 1,376 `bfloat16` tensors, `tokenizer.json` `32,170,510` B `< 64 MiB`) targets
  `transformers>=5.18.0` (PyPI `5.27.1`), so `[dependency-groups].reference` bumps from `>=5.13.1` to `>=5.18.0`. Live
  tensors confirm projection-only Per-Layer Embeddings (PLE, `language_model.ple`, no separate token lookup table),
  `language_model.embedding_projection` inside `model.safetensors`, `layer_scalar` buffers, direct `RMSNorm` `weight`,
  `scaling = 1.0`, no `attention_k_eq_v`, no partial RoPE, unclipped `vision_tower` (`standardize = False`) with
  pure-coordinate 3×3 pooling, and clipped USM Conformer `audio_tower` with bias-free `LayerNorm`, causal depthwise
  `Conv1d`, and biased `output_proj`.
- **Question 2 (Resolved — Isolated `jax2onnx 0.19.0` + ONNX Runtime (ORT) CPU probes):** Isolated synthetic op-group
  probes in opset-18 `float32` (RMSNorm/GeGLU/PLE, sliding-window grouped-query attention (GQA), 2D axial RoPE, `O(N)`
  scatter-add 3×3 pooling, Conformer subsampling + causal depthwise `Conv1d` + chunked relative attention, `jax.vmap`
  with dynamic batch `"B"` over `jax.lax.map` GQA chunked attention, and prefix-sum `Gather` + `Where` splicing + MRL
  `l2_norm`) passed `onnx.checker.check_model` and ORT CPU parity (`max_diff <= 9.54e-7`). End-to-end assembled model
  graphs are verified in Stage B (`tests/interop/test_onnx_export.py`); upstream `jax2onnx 0.19.0` symbolic-`"B"` bugs
  on integer floor division (`plugins/jax/lax/rem.py:147`) and `lax.pad` (`plugins/jax/lax/pad.py:225`) are tracked in
  [Risks & Mitigations](#risks--mitigations).
- **Question 3 (Resolved — TIPS `SentencePieceTokenizer` migration):** Live `RhizomeResearch/tips-vitb14-hr`
  `text/sentencepiece.model` (731 KiB, 32k pieces) is SentencePiece BPE (`model_type = 2`, `byte_fallback = True`,
  `nmt_nfkc` `precompiled_charsmap`), whereas `tests/data/tiny_sentencepiece.model` is Unigram (`model_type = 1`).
  Converting and publishing parity-verified `text/tokenizer.json` to `RhizomeResearch/tips-vitb14-hr` in Stage A
  standardizes all Meristax and `xylax` tokenizers on Rust `tokenizers` JSON without custom protobuf parsing code.
- **Question 4 (Resolved — Extras, host defaults, and WAV resampling):** Consolidating extras to `[tokenizers]` and
  `[multimodal]` (self-referencing `meristax[tokenizers]` plus Pillow) eliminates duplicated pins while keeping all
  three stages in Design 07. Host helpers emit `int32` text, unconverted `uint8` `[0, 255]` vision/video patches
  (rescaled on-device), and `float32` audio STFT features (cast on-device at the stem conv to its compute dtype so
  native `bfloat16` checkpoints run out of the box without mandatory `.astype(jnp.bfloat16)`, while optional
  `inputs.astype(jnp.bfloat16)` / `dtype="bfloat16"` halves host-to-device audio bytes). Standalone audio helpers reuse
  `meristax.audio.io`'s pure-NumPy `resample_sinc_interp_hann` (`allow_resample=True`, bit-exact 16 kHz pass-through).

## Critical User Journeys (CUJs)

### CUJ 1: Text-Only Selective Loading, Prompt Templating, and Matryoshka Truncation

- **Given:** A user installs `meristax[tokenizers]` (no Pillow, `xylax`, `torch`, or `tensorflow`) on Python 3.12–3.14.
- **When:** The user loads `model = mxmm.embeddinggemma2(pretrained=True, modalities=("text",))`, formats a query and
  document with `format_query` / `format_document`, prepares `inputs = prepare_input(text=...)`, and calls
  `model(inputs, truncate_dim=256, inference=True)`.
- **Then:** Only `text/` (~517 MiB `bfloat16`) and `text/tokenizer.json` (30.7 MiB) download from
  `RhizomeResearch/embeddinggemma-2` under strict SHA-256 verification; vision and audio never download or instantiate;
  the returned 256-d unit-norm `bfloat16` vector matches upstream (cosine `>= 0.999` in `bfloat16`, `MAE <= 1e-4` in
  `float32`, truncated before float32 L2 normalization via `l2_norm`); and passing image or audio inputs raises a
  `ValueError` naming the required `modalities=` reload call.

### CUJ 2: Full Multimodal Embedding in Native `bfloat16` and Multi-GPU `vmap`

- **Given:** A user installs `meristax[multimodal]` and holds text, a non-square PIL image, a 44.1 kHz or 16 kHz PCM16
  WAV clip, and pre-decoded `(frames, timestamps_s)` video frames.
- **When:** The user loads `model = mxmm.embeddinggemma2(pretrained=True, device=sharding)` (using single-device
  placement or replicated `NamedSharding(mesh, PartitionSpec())` for data-parallel `jax.vmap`), prepares padded
  `EmbeddingGemma2Input` values via `prepare_input` / `collate_inputs` (optionally calling `inputs.astype(jnp.bfloat16)`
  or passing `dtype="bfloat16"` to halve host-to-device audio transfer bytes), and executes `eqx.filter_jit` +
  `jax.vmap` (optionally calling `with_attention_implementation(model, "cudnn")` on GPU).
- **Then:** Text, `uint8` images/video, and audio run in native `bfloat16` across all towers out of the box; cuDNN
  accelerates the 16-layer vision tower using sequence-length masks (4 bytes per image) while text and audio remain on
  `"xla"`; vision compiles at most 5 static executables per `(batch_size, dtype, inference, checkpoint)` signature
  across aspect ratios; `jax.lax.map` frame chunking bounds video VRAM; and passing `dtype=jnp.float16`, `.mp4`/`.mp3`
  paths, `(3, H, W)` float images, or `> 8,192` tokens raises actionable `ValueError`s.

### CUJ 3: Selective-Subset Fine-Tuning, Multi-Tower LLRD, Probing, and Quantization Round-Trip

- **Given:** An engineer adapts EmbeddingGemma 2 on image-text retrieval using LoRA/QLoRA or full/partial fine-tuning
  (`dtype=jnp.float32, inference_mode=False`).
- **When:** The engineer loads `model = mxmm.embeddinggemma2(pretrained=True, modalities=("text", "vision"))`, applies
  `LLRDConfig` or `partial_ft_last_k_blocks`, runs `mxft.make_linear_probe(model, ...)` or
  `mxft.extract_features(model, inputs)` (and optionally token-level probing via
  `FeatureSpec("features", "BTC", "all", "mean_token", mask_field="inputs.attention_mask", mask_polarity="valid")`),
  targets towers via `TargetSpec` / `multimodal.*` tags (or quantizes via Design 03 `mxq.weight_plan`), runs steps with
  call-time `checkpoint=True`, saves via `save_model(out_dir, model, model.model_config)`, and reloads via
  `meristax.from_pretrained(out_dir)`.
- **Then:** Audio weights never download. `make_linear_probe` keeps `text_model.embedding_projection` intact because it
  is not tagged `"head"`. `depth_scope` keeps text (`0..23`) and vision (`0..15`) LLRD schedules, trailing norms, and
  uniform-LR PEFT groups disjoint while preserving LoRA+ `lora_A`/`lora_B` label prefixes and `multimodal.*` tags in
  `GroupSpec.tags`. Inner `inference is False` chunk rematerialization bounds attention backward memory to `O(Bq * L)`,
  where `Bq` is the attention query block size. `extract_features` uses `default_feature_spec()` (`__call__`) rather
  than `<bos>`. `from_pretrained(out_dir)` reconstructs the text + vision model identically.

### CUJ 4: Modular ONNX Export via `jax2onnx` and ORT Verification

- **Given:** A deployment engineer wants standard ONNX graphs for ORT CPU/GPU.
- **When:** The engineer loads `model = mxmm.embeddinggemma2(pretrained=True, dtype=jnp.float32)` (`"xla"` attention,
  `inference=True`) and exports `encode_vision`, `encode_audio`, and `encode_with_embeds` (accepting optional soft-token
  masks for multi-item streams, or `encode_text` for text-only deployments) via `jax2onnx.to_onnx(..., opset=18)` or
  `models/export_embeddinggemma2_onnx.py`.
- **Then:** Every modular graph stays under protobuf's 2 GiB limit, contains zero `remat2` ops, passes
  `onnx.checker.check_model`, and matches JAX outputs on ORT CPU (`atol <= 1e-4`) with zero host embedding or splicing
  code. `"cudnn"` attention or non-standard quantized array leaves fail fast with actionable `ValueError`s.

### CUJ 5: Unified Zero-Framework Helpers Across AST, SAM 3.1, and TIPS on Python 3.12–3.14

- **Given:** A user installs `meristax` (plus `meristax[tokenizers]` for tokenizers) on Python 3.12–3.14 with zero
  `torch`, `torchaudio`, `tensorflow`, `tensorflow-text`, `ftfy`, or `regex`.
- **When:** The user preprocesses WAV audio for AST (`meristax.audio.io`), tokenizes text for SAM 3.1 and TIPS inside
  JAX-free host workers, and loads a TIPS text encoder via its named factory (`tips_*_text(pretrained=True)`).
- **Then:** AST matches TorchAudio fbank within `5e-4` (and end-to-end AST model outputs within `5e-4`), SAM 3.1 matches
  `clip_tokenizer_reference.json` identically, TIPS runs on Rust `tokenizers` across Python 3.12–3.14, importing host
  helpers never imports JAX, and every published TIPS checkpoint has a named factory.

### CUJ 6: Maintainer Conversion, Pinned Parity Verification, and Ungated Hub Publishing

- **Given:** A maintainer has access to ungated `google/embeddinggemma-2` and `--group reference`
  (`transformers>=5.18`).
- **When:** The maintainer runs `models/embeddinggemma2.py`, validates fixtures with `models/validate_references.py`,
  previews cards with `models/hub_publish.py --dry-run`, and publishes `RhizomeResearch/embeddinggemma-2`.
- **Then:** Native `bfloat16` tensors convert without upcasting to `float32`, all 1,376 upstream keys map strictly into
  `text/`, `vision/`, and `audio/`, the Hub card shows composite `mxmm.embeddinggemma2(pretrained=True)` usage rather
  than disconnected sub-tower loads, `_hub_manifest.json` pins immutable 40-char SHAs and SHA-256 digests, and offline
  CI plus `reference_parity` suites pass.

## Technical Plan (Architecture)

### High-Level Architecture and Data Flow

```text
Package Import DAG (A ──► B means "A imports B", matching Design 03; verified by test_import_firewall.py)

  meristax.finetune  /  meristax.quantize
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
        ├──► (if images/video) encode_vision [ONNX Seam 1 -> (S, 512), ~640 MiB fp32]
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

### 1. Package Topology, Import Firewall, and Optional Extras

- **`meristax.multimodal` layout (JAX-free host path outside `models/`):**
  - `src/meristax/multimodal/__init__.py`: PEP 562 `__getattr__` lazy re-exports of JAX-free symbols from sibling
    `preprocessing.py`; never imports `jax`, `equinox`, or `models/`.
  - `src/meristax/multimodal/preprocessing.py`: sibling host module (mirroring `src/meristax/audio/io.py` and
    `src/meristax/language/tokenizers.py`) so importing `meristax.multimodal.preprocessing` or
    `from meristax.multimodal import prepare_input` never executes `src/meristax/multimodal/models/__init__.py`.
  - `src/meristax/multimodal/models/__init__.py`: standard `pkgutil.iter_modules` auto-export (alias `mxmm`).
  - `src/meristax/multimodal/models/embeddinggemma2/`: pure-JAX modules (`model.py`, `text.py`, `vision.py`,
    `audio.py`), importing `EmbeddingGemma2Input` and `EmbeddingGemma2PreprocessingSpec` one-way from
    `...preprocessing`.
- **Lazy `src/meristax/language/__init__.py`:** Convert to PEP 562 `__getattr__` lazy exports (matching
  `src/meristax/__init__.py`) so importing `SentencePieceTokenizer`, `ClipBpeTokenizer`, or `load_tokenizer_json` in
  `xylax` Grain workers never imports JAX or mutates `_MODEL_REGISTRY`.
- **Registry and import firewall:** Add
  `if registry_modality in (None, "multimodal"): import meristax.multimodal.models` to
  `src/meristax/registry.py:_import_builtin_models` (zero new `register_model` parameters or public registry flags).
  Enforce acyclic imports and JAX-free host helpers in `tests/multimodal/test_import_firewall.py`.
- **Consolidated `pyproject.toml` dependencies and extras (Stage A):**
  - Add `"ml-dtypes>=0.5.0"` explicitly to `[project.dependencies]` (imported directly by `preprocessing.py` and
    `models/_conversion.py`, ensuring `test:minimum-dependencies` pins it directly).
  - Add `tokenizers = ["tokenizers>=0.22.2"]` and `multimodal = ["meristax[tokenizers]", "pillow>=11.1.0"]`
    (self-referencing `[tokenizers]` so version pins are never duplicated).
  - Retire `[audio]`, `[clip]`, and `[language]`; keep `[extras]` and `[torch]`.
  - Bump `[dependency-groups].reference` to `transformers>=5.18.0`; update
    `[tool.ty.analysis].allowed-unresolved-imports` and `.gitlab-ci.yml` (`test:extra:tokenizers`,
    `test:extra:multimodal`, and `publish.needs` at `.gitlab-ci.yml:196-198` on Python 3.12–3.14;
    `test:reference-parity` on `--extra multimodal`).

### 2. Shared `meristax.core` and `meristax.finetune` Primitives

- **Reuse `eqx.nn.RMSNorm` and `eqx.nn.LayerNorm` (`src/meristax/core/layers/norm.py`):** `eqx.nn.RMSNorm` (in
  `equinox>=0.13.3`) supports `use_weight=affine, use_bias=False`, is already `_NORM_REGISTRY["rmsnorm"]`, and is
  already registered in `src/meristax/finetune/peft/scale_shift.py` (`ScaleShift` / SSF folding). Add a 3-line
  `rms_norm(norm: eqx.nn.RMSNorm, x: jax.Array) -> jax.Array` helper beside `layer_norm` (`norm.py:21-23`), explicitly
  casting `x.astype(jnp.float32)` before `_apply_module_last_dim` and casting back to `x.dtype` (insulating minimum-dep
  `equinox==0.13.3` and `ScaleShiftWrapper`). Reuse `eqx.nn.LayerNorm(dim, eps=1e-6, use_weight=True, use_bias=False)`
  plus `layer_norm` for the audio stem's bias-free `LayerNorm` layers.
- **Shared 1D vector-module dispatch and compute-dtype inspection (`src/meristax/core/layers/_apply.py` and
  `src/meristax/core/_quantize.py`):** Lift `finetune/peft/_common.py:call_base` into `core/layers/_apply.py` as
  `_call_vector_module(module, x, *, key=None, inference=None)` (invoking `module(x, key=key, inference=inference)` only
  when `_needs_key(module)` is `True`, else `module(x)`), shared by `ClippableLinear.__call__` and
  `peft/_common.py:call_base` so wrapped linears work uniformly across plain `eqx.nn.Linear`, non-dropout and dropout
  PEFT wrappers, and Design 03 `_ResolvedLayer`. Add `_layer_compute_dtype(module)` beside it, unwrapping `.base` and
  `.layer` iteratively in a `while` loop and delegating to `meristax.core._quantize.logical_weight_dtype(module.weight)`
  (extended with `if is_fixed_code_weight(weight): return logical_weight_dtype(weight.base)` so plain arrays, PEFT
  wrappers, `QArray`, `FakeQuantized`, `_FixedCodes`, and `_ResolvedLayer` share one dtype-resolution path without
  importing `lignax`, `quantize`, or `finetune`).
- **Shared `chunked_attention` and `_fused_attention` upgrades (`src/meristax/core/layers/attention.py`):**
  - Lift `meristax.vision.models.sam3.tracker._chunked_attention` into `core/layers/attention.py` as
    `chunked_attention(q, k, v, allowed=None, *, chunk_size, scale=None, inference: bool | None = True)`:
    - Bypasses padding and `jax.lax.map` whenever `query_len <= chunk_size`, and skips `jnp.pad` whenever
      `query_len % chunk_size == 0` (eliminating dummy-query padding waste and `lax.pad` ops on divisible buckets).
    - Supports native GQA / multi-query attention (MQA, `q_heads % kv_heads == 0`) via reshaped einsum without repeating
      KV tensors in HBM.
    - Supports both key-only `(..., 1, K)` and query-indexed `(..., Q, K)` masks (chunked along `Q`, `False`-padded only
      when `query_len % chunk_size != 0`).
    - Accumulates `Q @ K^T` logits and `jax.nn.softmax(..., where=allowed)` in `float32`, then casts weights back to
      `v.dtype` before `weights @ v` (following [precision.md](../precision.md)'s cast-back convention so `weights @ v`
      stays in `bfloat16` rather than promoting to `float32`).
    - Wraps the per-chunk body in `jax.checkpoint` **strictly when `inference is False`** (never `not inference`, which
      would trigger on default `inference=None` and emit `remat2` in ONNX; rejects traced or non-`bool | None`
      `inference`).
    - Reused in `sam3/tracker.py`, `embeddinggemma2/text.py`, and `embeddinggemma2/vision.py`.
  - In `_fused_attention`: reject `head_dim > 128 or head_dim % 8 != 0` on `implementation == "cudnn"` (checked
    **after** the `bfloat16`/`float16` dtype guard), and add `scale: float | None = None` forwarded to
    `jax.nn.dot_product_attention` (so vision `scaling = 1.0` does not silently default to `1 / sqrt(64) = 0.125`).
    Vision cuDNN reuses `_fused_attention`'s existing, `lengths == 0`-safe `key_value_seq_lengths` fast path (4 bytes
    per image vs. `1.14 GiB` dense mask, already mutually exclusive with `allowed`), paired with per-block zeroing of
    padded token outputs (`out * valid[:, None]`), avoiding redundant `query_seq_lengths` plumbing and `q_len == 0`
    cuDNN kernel edge cases.
- **Promoted `static_table` (`src/meristax/core/paths.py`) and RoPE reuse (`src/meristax/core/layers/rotary.py`):**
  Promote `_static_table` (compile-time property evaluated under `jax.ensure_compile_time_eval()`) from
  `src/meristax/vision/layers/posemb.py` to `core/paths.py:static_table` beside `computed_value_settings` (which hashes
  static fields of `_has_computed_tables = True` modules into model/bundle identity). Reuse `make_1d_rotary_factors` +
  `apply_rotary` for 1D text RoPE and `RotaryFactors` + `apply_rotary` for Vision 2D axial RoPE.
- **Canonical tagging via `tagged()` and generic `core/tags.py` rules:**
  - In `src/meristax/core/tags.py:canonical_tags_for_path` and `CANONICAL_TAGS`, add generic MLP support for `"ffn1"`,
    `"ffn2"`, `"gate"`, `"up"`, and `"down"` (`mlp.{gate,up,down}` and `block.mlp.{gate,up,down}`, with `"gate"` and
    `"up"` also carrying `mlp.hidden`/`block.mlp.hidden`), plus list `"embedding.stem"` and
    `"multimodal.{text,vision,audio,projector}"` in `CANONICAL_TAGS` (leaving `"tabular.encoder"` /
    `"tabular.tokenizer"` intact for `TabPFN`, since `EmbeddingGemma2` uses no bare `"encoder"`/`"tokenizer"` fields).
  - Apply `"multimodal.{text,vision,audio,projector}"` via existing `meristax.core.parameters.tagged(...)` directly on
    `EmbeddingGemma2`'s `text_model`, `vision_tower`, `audio_tower`, and inner `projector` fields,
    `tagged("embedding", "embedding.token")` on pre-block `text_model.ple`, and `tagged("embedding", "embedding.stem")`
    on pre-block `audio_tower.stem`. Because `_module_tags` walks the full PyTree path, these tags survive `LinearProbe`
    and PEFT wrappers without hardcoding model field names in `core/tags.py`, and match both `labels.py` and
    `HeadPlusNormConfig(include_embeddings=True)` without custom embedding predicates.
- **Tower-scoped LLRD, uniform-LR PEFT, and partial fine-tuning
  (`src/meristax/finetune/{config,tags,labels,recipes,masks}.py`):**
  - Add `depth_scope: str | None = None` to `ParamInfo`, derived inside `finetune/tags.py:make_param_info` solely from
    each leaf's `"multimodal.{text,vision,audio}"` module tag (`None` for single-stack models; `ValueError` if a leaf
    carries more than one tower tag).
  - In `labels.py`: key `all_depths` and `selected_depths` by `depth_scope` (`dict[str | None, tuple[int, ...]]`) so
    `max_depth` computes independently per tower; in `_location_label` place `"multimodal.projector"` (`"projector"`)
    after `"embedding.*"` and before `"norm"`/`"bias"` (so projector norm and linear stay grouped together), prefixing
    with `{depth_scope}_` when `info.depth_scope is not None` (`text_block_00_decay`, `vision_projector_decay`, and
    under LLRD PEFT `lora_B_text_block_00_decay`, `lora_B_vision_projector_decay`); and in `_label_base`
    (`labels.py:159-176`) under `_uniform_learning_rates(config)`, emit `f"{scoped}_{info.depth_scope}"` when
    `info.depth_scope is not None` else `scoped`. Because `scoped` covers PEFT methods, QAT+PEFT `quant_latent_*`,
    `quant_scale`, and `quant_zero_point`, this preserves LoRA+ `lora_A`/`lora_B` label prefixes, scopes PEFT and
    quantization scale/zero-point groups per tower (preserving `multimodal.*` in `GroupSpec.tags`), keeps single-tower
    labels byte-identical, and composes orthogonally with Design 03's `quant_latent_*` prefixes.
  - In `recipes.py` and `masks.py`: group depths by `info.depth_scope` across `partial_ft_last_k_blocks` (validating
    `1 <= k <= max(len(d) for d in depths_by_scope.values())` for integer `k` before per-scope clamping
    `min(k, len(d))`, and computing `max(1, len(d) // 3)` per scope for `k="one_third"`), `partial_unfreeze`
    (`_last_fraction_depths` per scope), `_block_selector` (matching `(info.depth_scope, info.depth)` pairs rather than
    flat integers), and `_trailing_norm_paths` (per scope). In `masks.py`, preserve `L130-140`'s existing order
    (`_paths_in_depth_range` first, then `selected.intersection_update(_target_paths(...))` so single-tower behavior
    stays unchanged), selecting each active `depth_scope`'s top block inside `_paths_in_depth_range` when
    `depth_range is None` (while keeping union-of-depths validation for explicit `(start, stop)`), and resolving
    `_surgical_paths` per active `depth_scope` in `mode == "surgical"`.
- **`FeatureSpec.mask_polarity`, dotted `mask_field`, and `default_feature_spec()`
  (`src/meristax/finetune/{config,serialization,feature_extraction}.py`):**
  - Add `mask_polarity: Literal["padding", "valid"] = "padding"` to `FeatureSpec` (the contract pairing an endpoint
    path, output layout such as `"BC"`/`"BTC"`, token selection, pooling, and optional mask field), validating
    `mask_polarity in {"padding", "valid"}` in `FeatureSpec.__post_init__`. In `finetune/serialization.py`, emit
    `"mask_polarity"` in `_feature_spec_to_payload`, and in `_feature_spec_from_payload` verify
    `isinstance(payload["value"], dict)` and copy `dict(payload["value"])` with default `"mask_polarity": "padding"`
    before `_require_fields` (without mutating the input dict) so existing `FineTuneBundle` directories holding
    version-2 `FeatureSpec` payloads decode without error. Honor `mask_polarity` in `_masked_mean`, `_last_valid_token`,
    and `_attention_pool_explicit`.
  - Relax `FeatureSpec.mask_field` validation (`config.py:184`) and `_resolve_spec_mask`
    (`feature_extraction.py:513-529`) to accept dotted attribute paths
    (`all(p.isidentifier() for p in field.split("."))`, traversing attributes such as `"inputs.attention_mask"` on
    structured `NamedTuple` arguments).
  - Consult optional `model.default_feature_spec()` inside `extract_features` when `feature_spec is None` and
    `pool == "auto"`, eliminating silent `<bos>` `"cls"` fallback on models whose pooled readout lives on `__call__`.

### 3. `EmbeddingGemma2` Pure-JAX Architecture and Public Interface

#### Public Interface

```python
class EmbeddingGemma2Input(NamedTuple):
    input_ids: Int[Array, "L"]
    attention_mask: Bool[Array, "L"]  # True = valid
    pixel_values: UInt8[Array, "I N_img 768"] | Float[Array, "I N_img 768"] | None = None
    image_position_ids: Int[Array, "I N_img 2"] | None = None
    video_pixel_values: UInt8[Array, "F N_vid 768"] | Float[Array, "F N_vid 768"] | None = None
    video_position_ids: Int[Array, "F N_vid 2"] | None = None
    audio_features: Float[Array, "A T_max 128"] | None = None
    audio_mask: Bool[Array, "A T_max"] | None = None  # True = valid

    def astype(self, dtype: npt.DTypeLike) -> "EmbeddingGemma2Input": ...  # casts floating media fields only


class EmbeddingGemma2(eqx.Module):
    @property
    def modalities(self) -> tuple[str, ...]: ...
    @property
    def model_config(self) -> dict[str, Any]: ...  # derived dynamically from live attached towers
    def default_feature_spec(self) -> FeatureSpec: ...  # FeatureSpec("__call__", "BC", "all", None)

    def encode_vision(
        self, pixel_values, pixel_position_ids, *, checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "S_max 512"]: ...
    def encode_audio(
        self, audio_features, audio_mask, *, checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "A_out 512"]: ...
    def encode_with_embeds(
        self, input_ids, attention_mask, vision_embeds=None, video_embeds=None, audio_embeds=None, *,
        vision_mask=None, video_mask=None, audio_mask=None,
        truncate_dim: int | None = None, checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "D"]: ...
    def encode_text(
        self, input_ids, attention_mask, *, truncate_dim: int | None = None,
        checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "D"]: ...
    def features(
        self, inputs: EmbeddingGemma2Input, *, frame_chunk_size: int | None = None,
        checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "L 768"]: ...
    def __call__(
        self, inputs: EmbeddingGemma2Input, *, truncate_dim: int | None = None,
        frame_chunk_size: int | None = None, checkpoint: bool = False, key=None, inference=None
    ) -> Float[Array, "D"]: ...
```

All modules are unbatched (`jax.vmap` batches), accept `key: PRNGKeyArray | None = None, inference: bool | None = None`,
and invoke every linear layer via `meristax.core.layers._apply._apply_linear` with distinct `site=` keys so PRNG keys
split cleanly when a linear is replaced by a dropout-enabled PEFT wrapper. Forward passes never read raw `.weight` for
computation; to match upstream dtype casting at the vision and audio tower entries (avoiding `lax.conv_general_dilated`
mixed-dtype `TypeError`s on default `float32` `prepare_input` audio and silent `float32` upcasting of `[0, 1]` images),
a shared private helper `_layer_compute_dtype(module)` in `meristax.core.layers._apply` unwraps `.base`/`.layer`
iteratively and delegates to `meristax.core._quantize.logical_weight_dtype(module.weight)` without importing `lignax`
(working across float, PEFT, `FakeQuantized`, `_FixedCodes`, `_ResolvedLayer`, and Design 03 mixed-precision `QArray`
models; no public `.dtype` property is exposed on `EmbeddingGemma2`, matching [precision.md](../precision.md)). Modules
store zero aliased leaves, honor call-time `checkpoint: bool = False` across all three towers (matching
[precision.md](../precision.md#gradient-checkpointing) and [01-sam3.md](01-sam3.md) without mutating PyTree state or
PEFT `base_digest`), and reject `jnp.float16` inputs or parameters at entry. Non-trained stored arrays (`layer_scalar`,
clip bounds) use `meristax.core.parameters.buffer()` (excluding them from `trainable_mask` and optimizer weight decay)
and are read via `jax.lax.stop_gradient(buf).astype(x.dtype)` (blocking gradients and preventing `float32` buffers from
promoting `bfloat16` activations).

#### Component Details

- **Component 1 — `EmbeddingGemma2TextModel` (`text/`):**
  - 24-layer bidirectional Gemma 4 backbone (`vocab_size = 262144`, `dim = 512`, `embedding_dim = 768`,
    `intermediate_size = 2048`, `num_heads = 4`, `sliding_window = W = 512`, `rms_norm_eps = 1e-6`, `ple_dim = 512`) in
    5:1 alternation (20 sliding layers `head_dim = 256, num_kv_heads = 2, theta = 10_000`; 4 full layers at indices
    `5, 11, 17, 23` with `head_dim = 512, num_kv_heads = 1, theta = 1_000_000`).
  - `token_embedding` scaled via `embeds * jnp.asarray(self.dim ** 0.5, dtype=embeds.dtype)` (matching upstream
    `bfloat16` `22.625` rounding without promoting `(L, 512)` to `float32`); projection-only `ple`
    (`tagged("embedding", "embedding.token")`, `Linear(512 -> 24 * 512)` scaled by `dim**-0.5` + `eqx.nn.RMSNorm(512)`)
    produces `(L, 24, 512)` from `inputs_embeds` alone.
  - Attention uses `scaling = 1.0`, affine Q/K `eqx.nn.RMSNorm`, unscaled V `eqx.nn.RMSNorm(use_weight=False)`, and
    `make_1d_rotary_factors` + `apply_rotary` (omitting `implementation` so cuDNN switches target vision only):
    - *Sliding layers (`20` blocks):* Inclusive bidirectional band `|q - k| <= W` (`W = 512`, `1,025` keys wide,
      matching upstream `sliding_window + 1`). Static trace-time dispatch runs direct masked banded attention whenever
      `L * L <= ceil(L / Bq) * Bq * (Bq + 2W)` (where query block size `Bq = 256`, covering `L <= 1,402` and saving up
      to 80× attention-pair FLOPs at `L = 64`), and `O(L * (Bq + 2W))` block-local sliding-window attention (with
      `inference is False` chunk remat) for `L > 1,402`.
    - *Full layers (`4` blocks):* Shared `core.layers.attention.chunked_attention` (`chunk_size = 512`, native MQA,
      `inference is False` remat).
  - Each block (`norm1`, `post_attn_norm`, `norm2`, `post_mlp_norm`) runs Attention -> GeGLU MLP (`gate`, `up`, `down`,
    approximate GeLU) -> PLE residual gate
    (`residual + post_norm(projection(gelu(input_gate(x), approximate=True) * ple_i))`) ->
    `* stop_gradient(layer_scalar).astype(x.dtype)`.
  - Final `eqx.nn.RMSNorm(512)` + **`embedding_projection: Linear(512 -> 768)`** (never named `head`, so
    `make_linear_probe` never deletes it and LoRA/hashing treat it as part of the pretrained backbone) produces
    `features()` output `(L, 768)`. Masked mean pooling in `float32` over `attention_mask` (`True = valid`), static
    `truncate_dim in {128, 256, 512, 768}` slice **before** float32 L2 normalization (via
    `meristax.core.ops._norm.l2_norm`, finite forward and gradient at zero/all-masked inputs), and standalone
    `truncate_embeddings(embeddings, dim)`.
- **Component 2 — `EmbeddingGemma2VisionTower` (`vision/`,
  `@register_model("embeddinggemma2_vision_tower", modality="multimodal")`):**
  - 16-layer bidirectional ViT (`dim = 768`, `intermediate_size = 3072`, `num_heads = 12`, `head_dim = 64`,
    `patch_size = 16`, `pooling_kernel_size = 3`, `position_embedding_size = 10240`, `theta = 100.0`, `out_dim = 512`).
  - Accepts either `uint8` `[0, 255]` patches (`x.astype(jnp.float32) * (2.0 / 255.0) - 1.0`) or floating `[0, 1]`
    patches (`2.0 * (x - 0.5)`), casting to `_layer_compute_dtype(self.patch_embed)` (matching upstream
    `Gemma4VisionPatchEmbedder`), applies `patch_embed` and `pos_embed` (`(2, 10240, 768)`, auto-tagged
    `embedding.patch` and `embedding.position` by `core/tags.py`, enabling `freeze_patch_embed=True` and bottom-of-stack
    LLRD, with clamped 2D embeddings zeroed on `(-1, -1)` pads), and runs 16 blocks with a dedicated leaf-free
    `_has_computed_tables = True` 1D `inv_freq` RoPE submodule (`spatial_dim = head_dim // 2`, recomposed in `float32`
    as `[pos_ids[..., 0] (x/W), pos_ids[..., 0] (x/W), pos_ids[..., 1] (y/H), pos_ids[..., 1] (y/H)]` and applied via
    paired `RotaryFactors` + `apply_rotary` across the two `head_dim // 2` halves). Each block (`norm1`,
    `post_attn_norm`, `norm2`, `post_mlp_norm`) uses attention with `scaling = 1.0`, affine Q/K + unscaled V
    `eqx.nn.RMSNorm(64)`, GeGLU MLP (`gate`, `up`, `down`), per-block zeroing of padded token outputs
    (`out * valid[:, None]`), and `implementation: AttentionImplementation = "xla"` (using `_fused_attention` with
    `scale=1.0` and existing `key_value_seq_lengths=valid_len` under `"cudnn"`, and shared `chunked_attention` with
    default `attention_chunk_size = 630 = 70 * 9` under `"xla"`, dividing all five NaFlex patch budgets evenly with zero
    query-padding FLOPs). Calling `EmbeddingGemma2VisionTower` or `encode_vision` under `implementation == "cudnn"`
    requires contiguous-prefix valid patches with `(-1, -1)` tail padding (satisfied by `preprocess_image` /
    `preprocess_video`; `"xla"` handles arbitrary mask positions).
  - **`O(N)` scatter-add 3×3 spatial pooler:** Validates `N_patches % (pooling_kernel_size ** 2) == 0`, computes
    `width_bins = jnp.maximum(lax.div(max_valid_x + 1, k), 1)` (JIT- and all-pad-safe),
    `kidx = lax.div(cx, k) + width_bins * lax.div(cy, k)` (where `cx, cy >= 0`, `k = self.pooling_kernel_size`),
    scatters valid float32 patch states into an `(S_max + 1, self.dim)` accumulator (routing `(-1, -1)` pads to sentinel
    index `S_max`, slicing `[:S_max]`), scales by `(self.dim ** 0.5) / (k ** 2)` in `float32`, and casts back to
    `inputs_embeds.dtype` before `projector` (`tagged("multimodal.projector")`: unscaled `eqx.nn.RMSNorm(self.dim)` ->
    `Linear(self.dim -> self.out_dim, use_bias=False)`). Returns a single tensor `Float[Array, "S_max 512"]` (padded
    rows zeroed), implements `default_feature_spec()` returning `FeatureSpec("__call__", "BTC", "all", None)` so
    standalone `extract_features(vision_tower, ...)` returns unpooled soft tokens, and provides weight-free `O(N)`
    sentinel-scatter helper `soft_token_mask(pixel_position_ids) -> Bool[Array, "S_max"]`.
- **Component 3 — `EmbeddingGemma2AudioTower` (`audio/`,
  `@register_model("embeddinggemma2_audio_tower", modality="multimodal")`):**
  - `ClippableLinear` wraps an inner `linear: eqx.nn.Linear` + four scalar `buffer()` bounds (`input_min`, `input_max`,
    `output_min`, `output_max` initialized to `±inf`), clamping input before `linear` and output after `linear` with
    `stop_gradient(bound).astype(x.dtype)`. Declares
    `@property def _needs_key(self) -> bool: return _needs_key(self.linear)` (using
    `meristax.core.layers._apply._needs_key`) and operates directly on 1D token vectors inside
    `__call__(self, x, *, key=None, inference=None)` via shared
    `_call_vector_module(self.linear, x, key=key, inference=inference)` (safe across plain `eqx.nn.Linear`, PEFT
    wrappers, and Design 03 `_ResolvedLayer` without nested `_apply_linear`).
  - Stem (`tagged("embedding", "embedding.stem")`) casts `audio_features` to `_layer_compute_dtype(self.layer0.conv)`
    (matching upstream `Gemma4AudioSubSampleConvProjectionLayer` and preventing `lax.conv_general_dilated` mixed-dtype
    `TypeError`s on default `float32` host STFT) and runs two sequential subsample stages, each executing
    `[zero masked frames -> stride-(2, 2), kernel-(3, 3), pad-1 bias-free Conv2d -> transpose (C, T', F') -> (T', F', C) -> bias-free eqx.nn.LayerNorm(eps=1e-6) via layer_norm -> ReLU -> decimate mask[::2]]`
    (`(1, T, 128) -> (128, (T + 1) // 2, 64)` then `(128, T', 64) -> (32, (T' + 1) // 2, 32)`), followed by permuting
    `(C, T'', F'') -> (T'', F'', C)`, flattening `(T'', 32, 32) -> (T'', 1024)`, and bias-free
    `input_proj(1024 -> 1024)`.
  - Dedicated leaf-free `_has_computed_tables = True` submodule computes the `(13, 1024)` sinusoidal relative-position
    table (`position_ids = 12..0`) via `@static_table`.
  - 12 USM Conformer blocks (`dim = 1024`, `num_heads = 8`, `head_dim = 128`, `conv_kernel_size = 5`): Macaron `0.5x`
    `ffn1` (`SiLU`) -> chunked local relative attention
    (`chunk = 12, context_left = 13 -> max_past = 12, context_right = 0 -> context_size = 24`,
    `q_scale = (hd**-0.5) / ln(2)`, `k_scale = ln(1 + e) / ln(2)`, `softplus(per_dim_scale)`, `logit_cap = 50.0`, direct
    `O(24 * A_out)` blocked boolean `allowed` mask `(num_blocks, 12, 24)` passed via
    `jax.nn.softmax(..., where=allowed)`, float32 `Q/K/V` attention cast back to `hidden_states.dtype` before `post`) ->
    LightConv (GLU + causal `eqx.nn.Conv1d(..., padding=((4, 0),), groups=1024, use_bias=False)` + `SiLU`) -> Macaron
    `0.5x` `ffn2` -> `out_norm` (named to match `core/tags.py:endswith("_norm")`, with defensive `min(1e10, finfo.max)`
    activation clamps before norms; `float16` is rejected at entry).
  - Biased `output_proj(1024 -> 1536)` -> `projector` (`tagged("multimodal.projector")`: unscaled `eqx.nn.RMSNorm(1536)`
    -> `Linear(1536 -> 512)`). Returns a single tensor `Float[Array, "A_out 512"]` (padded rows zeroed), implements
    `default_feature_spec()` returning `FeatureSpec("__call__", "BTC", "all", None)` so standalone
    `extract_features(audio_tower, ...)` returns unpooled soft tokens, and provides weight-free helper
    `soft_token_mask(audio_mask) -> Bool[Array, "A_out"]` (exact 2× stride-2 decimation `audio_mask[::2][::2]`, output
    length `((T + 1) // 2 + 1) // 2`).
- **Composite `EmbeddingGemma2` (`@register_model("embeddinggemma2", modality="multimodal")`):**
  - Fields: `text_model = tagged("multimodal.text")`, `vision_tower = tagged("multimodal.vision", default=None)`,
    `audio_tower = tagged("multimodal.audio", default=None)`, and static special-token IDs (`image_token_id = 258880`,
    `audio_token_id = 258881`, `video_token_id = 258884`, `pad_token_id = 0`). Constructor accepts plain JSON-primitive
    dicts; `model_config` derives dynamically from live attached towers.
  - Multi-item splicing: private `_encode_vision_frames` maps `encode_vision` over frames via
    `jax.lax.map(..., batch_size=frame_chunk_size)` (with `inference is False` per-frame remat). `encode_with_embeds`
    accepts either pre-compacted 2D `(M, 512)` or padded 3D `(K, S_max, 512)` soft-token streams alongside optional
    `vision_mask`, `video_mask`, and `audio_mask` (defaulting to all-valid when `None`). Before prefix-sum `Gather` +
    `Where` into `image_token_id`, `video_token_id`, and `audio_token_id`, any masked or multi-item padded stream
    (`I > 1`, `F > 1`, or `A > 1`) is compacted contiguously in `O(M)` via
    `dest = jnp.where(flat_mask, jnp.cumsum(flat_mask, dtype=jnp.int32) - 1, M)`, scattering
    `jnp.where(flat_mask[:, None], flat_embeds, jnp.zeros_like(flat_embeds))` into an `(M + 1, 512)` buffer sliced
    `[:M]` (discarding masked entries at sentinel index `M`).

### 4. Selective Modality Loading, Per-Component Hub Subfolders, and Factory Contract

`RhizomeResearch/embeddinggemma-2` (Apache 2.0, ungated, native `bfloat16`) uses Meristax's existing
`format_version = 1` per-component subfolder layout with zero changes to the checkpoint format, `_hub.py`, Design 02, or
Design 03:

| Subfolder | Manifest Variant               | Registered Architecture                       | Params | `bfloat16` Size                        | Subset Downloads                         |
| --------- | ------------------------------ | --------------------------------------------- | ------ | -------------------------------------- | ---------------------------------------- |
| `text/`   | `embeddinggemma2_text`         | `embeddinggemma2` (`vision=None, audio=None`) | 271.0M | ~517 MiB (+ 30.7 MiB `tokenizer.json`) | `text`: ~517 MiB                         |
| `vision/` | `embeddinggemma2_vision_tower` | `embeddinggemma2_vision_tower`                | 167.8M | ~320 MiB                               | `text+vision`: ~837 MiB                  |
| `audio/`  | `embeddinggemma2_audio_tower`  | `embeddinggemma2_audio_tower`                 | 305.6M | ~583 MiB                               | `text+audio`: ~1.07 GiB; full: ~1.39 GiB |

- **Why `text/` uses `architecture="embeddinggemma2"` while `vision/` and `audio/` use tower classes:** Storing `text/`
  as `EmbeddingGemma2(vision_tower=None, audio_tower=None)` makes
  `meristax.from_pretrained("RhizomeResearch/embeddinggemma-2", subfolder="text")` runnable as a text-only embedding
  model. When `embeddinggemma2(pretrained=True, modalities=...)` loads `("text", "vision")` or full
  `("text", "vision", "audio")`, it calls a small internal `_load_built_components(...)` helper in
  `src/meristax/serialization.py` (which `_load_built` delegates to in one line) that opens every requested component
  `_Checkpoint` header via `_open_source` first, enforces combined `max_tensor_count` and `max_total_array_bytes` via
  existing `meristax._safetensors.require_within_limits` plus combined `max_shard_count` via `limit_error` before
  allocating any array on device (while `_open_source` enforces per-component `max_file_bytes` and
  `max_metadata_bytes`), restores each component under `eqx.filter_eval_shape` (`strict=True`), and attaches the loaded
  `vision_tower` and/or `audio_tower` onto the loaded `text/` `EmbeddingGemma2` instance via
  `eqx.tree_at(..., is_leaf=lambda x: x is None)`.

#### Single Public Factory

```python
def embeddinggemma2(
    pretrained: bool = False,
    *,
    modalities: Sequence[str] = ("text", "vision", "audio"),
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    verify: VerifyMode | None = None,
    revision: str | None = None,
    limits: CheckpointLimits | None = None,
    **overrides,
) -> EmbeddingGemma2: ...
```

- **Validation and loading guarantees:** `embeddinggemma2` validates `modalities` strictly (rejecting bare `str`,
  `"video"`, or subsets missing `"text"`), rejects `dtype=jnp.float16`, enforces `build_model_variant`'s non-pretrained
  loading-option guard (rejecting `dtype`/`device`/`verify`/`revision`/`limits` when `pretrained=False`), rejects
  structural `**overrides` pre-fetch when `pretrained=True` ([02-pretrained-weights.md](02-pretrained-weights.md)),
  enforces pre-allocation cumulative `CheckpointLimits` via `_load_built_components`, and forwards `device=` uniformly
  across components (supporting single-device placements and replicated `NamedSharding(mesh, PartitionSpec())` for
  data-parallel `jax.vmap`; partitioned per-leaf tensor/FSDP sharding uses post-load `jax.device_put` with a per-leaf
  sharding PyTree).
- **Warm-cache verification:** Every subfolder stays below `STRICT_VERIFY_MAX_BYTES = 1 GiB`, so `verify="auto"` runs in
  `"strict"` mode per file (full ~1.39 GiB warm loads hash all three files sequentially; latency-sensitive callers can
  pass `verify="fast"` or set `MERISTAX_VERIFY=fast`).
- **Hub card and inventory plumbing:** Add optional `composite_factory = "meristax.multimodal.models:embeddinggemma2"`
  on `[repositories.<name>]` in `models/huggingface/repositories.toml` so `models/hub_publish.py:_usage` renders
  `embeddinggemma2(pretrained=True)` and selective `modalities=("text",)` examples on the Hub card, and
  `tests/test_model_variant_inventory.py` validates component variants against their parent composite factory. Add
  optional `input_spec: dict[str, Any] | None = None` to `models/_conversion.py:save_converted` (written only on
  `text/`), keeping `models/hub_publish.py:_inputs`'s existing JSON fallback untouched for
  `EmbeddingGemma2PreprocessingSpec`'s ~15 scalar fields.

### 5. Standalone JAX-Free Helpers, `EmbeddingGemma2PreprocessingSpec`, and `xylax` Alignment

All single-example helpers live in `src/meristax/multimodal/preprocessing.py` (outside `models/`, JAX-free):

- **`EmbeddingGemma2PreprocessingSpec` & `TASK_PROMPTS`:** Keep the 20 official task prompt templates in a separate
  `TASK_PROMPTS` mapping outside `EmbeddingGemma2PreprocessingSpec` so `.fingerprint()` hashes only numerical and
  tokenization invariants (tokenizer ID, special token IDs, 5 NaFlex soft-token budgets `(70, 140, 280, 560, 1120)`,
  default image `280` / video `140` budgets, 16 kHz HTK log-mel STFT parameters, video `max_frames = 32`). Persisted in
  `text/config.json["input_spec"]` for fingerprint-verified `xylax` parity.
- **Reused tokenizer & audio helpers:**
  - `EmbeddingGemma2Tokenizer` delegates verified Hub/URL/path loading, `_MAX_TOKENIZER_BYTES` (64 MiB), SHA-256 checks,
    `TOKENIZERS_PARALLELISM=false`, and `Tokenizer.from_buffer` to `meristax.language.tokenizers.load_tokenizer_json`.
  - `load_audio_wav` and `preprocess_audio` reuse `decode_pcm16_wav`, `mono_float32`, and pure-NumPy
    `resample_sinc_interp_hann` from `meristax.audio.io` (`allow_resample: bool = True` by default for 44.1/48 kHz WAVs,
    bit-exact pass-through at 16 kHz, strict `allow_resample=False` option; `.mp3`/`.flac` paths raise `ValueError`
    directing callers to `xylax`/`ffmpeg`), then compute the pure-NumPy 128-bin Hidden Markov Model Toolkit (HTK)
    log-magnitude STFT in `float32` (default `audio_pad_multiple = 128`).
- **Prompts, images, video, and `collate_inputs`:**
  - `format_query(text, task="Retrieval")` and `format_document(text, title=None)` require non-empty `text`;
    `prepare_input` raises `ValueError` if `task` or `title` is passed when `text is None` (pure image/audio/video) or
    if both `task` and `title` are passed together.
  - `preprocess_image` accepts `PIL.Image.Image` (converting non-RGB images via `.convert("RGB")`) or `uint8 (H, W, 3)`
    RGB NumPy arrays (rejecting float arrays or `(3, H, W)`; missing Pillow raises `ImportError` naming
    `meristax[multimodal]`), applies Pillow `BICUBIC` NaFlex resizing (`get_aspect_ratio_preserving_size` to multiples
    of 48 inside the chosen bucket `(70, 140, 280, 560, 1120)`), and emits unconverted **`uint8` `(N_max, 768)`**
    patches by default (optional floating `dtype=` scales by `/ 255.0` into `[0, 1]`, rejecting `float16` and
    non-`uint8` integers) plus `pixel_position_ids: int32[N_max, 2]` (`(-1, -1)` tail padding).
  - `preprocess_video` accepts pre-decoded RGB frames plus `timestamps_s` or `fps` and optional audio (rejecting
    `.mp4`/`.webm`), applying upstream uniform/truncate `max_frames = 32` framing, `add_timestamps: bool | None = None`
    (defaulting to `audio is not None`, matching upstream `processor_config.json`'s `add_timestamps = false` for
    visual-only video while automatically enabling rounded `MM:SS` timestamps and 1-second audio interleaving over one
    encoded soundtrack when `audio` is supplied).
  - `prepare_input` (caching default `EmbeddingGemma2Tokenizer()` via `@functools.lru_cache(maxsize=1)` when
    `tokenizer is None`) and `collate_inputs` emit `int32` text, unconverted `uint8` vision/video, and `float32` audio
    STFT by default (with optional `dtype=` and `EmbeddingGemma2Input.astype(dtype)` to halve host-to-device audio bytes
    in `bfloat16`) and provide explicit bucketing/`*_pad_multiple` controls (`text_pad_multiple = 64` default in
    `collate_inputs`, `audio_pad_multiple = 128`, vision buckets `(70..1120)`, `max_frames = 32`). Both validate the
    8,192-token budget (including text/vision/audio counts in the `ValueError` message on overflow) and exact
    placeholder-to-soft-token counts. When batching mixed-modality rows for `jax.vmap`, `collate_inputs` synthesizes
    all-padded dummy slots (`(-1, -1)` / `False`) and requires the loaded model's `modalities` to cover every modality
    present in the batch.

### 6. Modular ONNX Export and Conformance Integration

- **Modular ONNX seams (`models/export_embeddinggemma2_onnx.py` & `tests/interop/test_onnx_export.py`):**
  - Keep `src/meristax/` free of `jax2onnx`. Export three self-contained `< 2 GiB` opset-18 `float32` graphs
    (`vision_encoder.onnx` from `encode_vision`, `audio_encoder.onnx` from `encode_audio`, and `text_fusion.onnx` from
    `encode_with_embeds` with optional soft-token masks; or `text_model.onnx` from `encode_text` when
    `--modalities text`), defaulting to concrete `--batch-size 1` with static bucket axes (`L`, `N_max`, `T_max`) and
    supporting explicit `--batch-size dynamic` (`"B"`) without silent downgrades.
  - Fail fast on `"cudnn"` attention or quantized leaves (via
    `meristax.core._quantize.{has_quantized_nodes,has_unwrapped_quantized_nodes,is_resolution_wrapper}` without
    importing `lignax`), automatically switch to ONNX external data when an exported graph's protobuf serialization
    exceeds 2 GiB (e.g., under a single-graph custom configuration), and validate against ORT CPU
    (`atol = 1e-4, rtol = 0`).
  - Scale down `chunk_size` and `sliding_window` in tiny CI ONNX tests so both dense and multi-chunk `jax.lax.map`
    branches execute in offline CI.
- **Cross-cutting conformance (`MODEL_CASES`):** Register `EmbeddingGemma2` (using `EmbeddingGemma2Input`),
  `EmbeddingGemma2VisionTower`, and `EmbeddingGemma2AudioTower` in `tests/cases/model_cases.py`. Update
  `tests/finetune/test_feature_spec_model_coverage.py:98-100` to batch structured inputs via
  `jax.tree.map(lambda a, b: jnp.stack((a, b)), arg, arg)`, and update `tests/interop/test_onnx_export.py:113-159` to
  flatten `invocation.args` via `jax.tree.flatten` (handling optional `None` fields cleanly because JAX treats `None` as
  empty subtrees), expand each array leaf along axis 0 when `case.onnx_batched`, export a flat-leaf wrapper
  reconstructing `treedef.unflatten(flat_leaves)`, and feed flat NumPy leaves to ORT.

### 7. Pre-3.0.0 Zero-Framework Helper Unification (AST, SAM 3.1, TIPS — Stage A)

- **AST (`src/meristax/audio/io.py`):** Replace `torch`/`torchaudio` with pure-NumPy `resample_sinc_interp_hann`
  (`lowpass_filter_width = 6`, `rolloff = 0.99`) and pure-NumPy Kaldi log-power fbank (per-frame
  `remove_dc_offset = True` only, never global mean subtraction). Export `decode_pcm16_wav`, `mono_float32`, and
  `resample_sinc_interp_hann` for `meristax.multimodal.preprocessing`. Relax AST's spectrogram `intermediate_tolerance`
  in `tests/data/reference_provenance.json` from `0.0` to `5e-4`, update `tests/audio/test_preprocessing_parity.py` to
  feed pure-NumPy `preprocess_ast_waveform` outputs end-to-end into AST (verifying logits within `5e-4`), and check
  multi-rate (`8 / 22.05 / 44.1 / 48 kHz -> 16 kHz`) resampling parity against a deterministic
  `tests/data/ast_resampling_reference.npz` fixture generated via `torchaudio.functional.resample` prior to retiring
  `[audio]` (so `pyproject.toml` holds zero `torchaudio` dependency).
- **SAM 3.1 (`src/meristax/language/tokenizers.py:ClipBpeTokenizer`):** Replace `ftfy`, `regex`, and the pure-Python BPE
  loop with Rust `tokenizers.Tokenizer` built from packaged `bpe_simple_vocab_16e6.txt.gz` (or `path=`) plus stdlib
  `html.unescape` and `unicodedata.normalize("NFC")`. Verify exact integer-ID parity against
  `clip_tokenizer_reference.json` and `sam31_image_reference.npz` before retiring `[clip]` (dropping only `ftfy`
  mojibake repair, matching `transformers.CLIPTokenizerFast`).
- **TIPS (`src/meristax/language/tokenizers.py` & `src/meristax/language/models.py`):**
  - Before removing `[language]`, run a Python 3.12 + `tensorflow-text` bootstrap step in
    `models/tips_text.py --convert-tokenizer` converting `text/sentencepiece.model` -> `text/tokenizer.json` and
    verifying exact integer-ID parity against `tensorflow_text.SentencepieceTokenizer`.
  - Stage the byte-identical pinned `tips_vitb14_hr` (`vision/`) and `tips_vitb14_hr_text` (`text/`) checkpoints from
    `RhizomeResearch/tips-vitb14-hr` beside `text/tokenizer.json` (required by `models/hub_publish.py:plan_repository`;
    identical weight SHA-256 digests mean Hub LFS/Xet uploads zero weight bytes; `text/sentencepiece.model` is removed
    on `HEAD` while older releases remain pinned by 40-char SHA; `_hub_manifest.json` advances commit SHAs for
    `tips_vitb14_hr`, `tips_vitb14_hr_text`, and `tokenizers.sentencepiece_tips`). Update
    `models/huggingface/repositories.toml` SAM 3.1 (`L300`) and `[families.tips]` (`L412-413`, `L432`, `L444`) card
    prose and snippets so all six TIPS repo cards accurately reference `meristax[tokenizers]` and
    `RhizomeResearch/tips-vitb14-hr`'s `text/tokenizer.json` (without claiming `text/tokenizer.json` lives inside the
    five non-restaged TIPS repos).
  - Rewrite `SentencePieceTokenizer` on shared `load_tokenizer_json` (retaining `.download()`, raising an actionable
    `ValueError` on binary `.model` inputs, preserving ASCII lowercasing and `int32` `(token_ids, padding_mask)` with
    `1 = padding`), and replace `tests/data/tiny_sentencepiece.model` with `tests/data/tiny_sentencepiece.json`.
  - Add the six named TIPS text factories (`tips_vits14_hr_text`, `tips_vitb14_hr_text`, `tips_vitl14_hr_text`,
    `tips_vitso400m14_hr_text`, `tips_vitg14_hr_text`, `tips_vitg14_lr_text`) via `_TIPS_TEXT_REGISTRY`, closing the
    sole factory-less gap in [pretrained.md](../pretrained.md) and `tests/test_model_variant_inventory.py`.

### 8. Conversion Pipeline, Parity Fixtures, and Three-Stage Ordered Rollout

- **Conversion (`models/_conversion.py` & `models/embeddinggemma2.py`):** Fix `to_numpy` for PyTorch `bfloat16` via
  `uint16` -> `ml_dtypes.bfloat16` view; add optional `input_spec=` to `save_converted`. `models/embeddinggemma2.py`
  pins `google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e`, verifies upstream `model.safetensors` and
  `tokenizer.json` SHA-256 digests, maps all 1,376 `bfloat16` tensors strictly into `text/` (413), `vision/` (211), and
  `audio/` (752) with reload bit-identity, and generates pinned `.npz` parity fixtures (either inline or via
  `--references-only`) covering text/prompts, image, audio, video, MRL dims (`float32` `MAE <= 1e-4`, native `bfloat16`
  cosine `>= 0.999`), exact selective-subset equivalence, and preprocessing parity.
- **Three ordered, CI-green rollout stages:**
  - **Stage A (Pre-3.0.0 Helper Unification):** Run the Python 3.12 TIPS tokenizer conversion and full-component staging
    publish to `RhizomeResearch/tips-vitb14-hr`, verify all existing `--group reference` tests pass under
    `transformers>=5.18.0`, then land AST pure-NumPy `audio/io.py`, SAM 3.1 Rust `ClipBpeTokenizer`, TIPS Rust
    `SentencePieceTokenizer` + `tips_*_text` factories + lazy `language/__init__.py`, `_hub_manifest.json` /
    `repositories.toml`, and `pyproject.toml`/`.gitlab-ci.yml` extras cutover in one repository commit.
  - **Stage B (EmbeddingGemma 2 Offline Code & Converter):** Land `core`/`finetune`/`registry` primitives,
    `meristax.multimodal` + `preprocessing.py`, `EmbeddingGemma2`, `models/embeddinggemma2.py`,
    `models/export_embeddinggemma2_onnx.py`, and offline/ONNX/finetune/firewall tests.
  - **Stage C (Convert, Publish & Pin `RhizomeResearch/embeddinggemma-2`):** Convert weights, run
    `models/hub_publish.py --dry-run` then publish, and commit `_hub_manifest.json`, `repositories.toml`, license
    snapshot, upstream parity fixtures, and docs in one repository commit.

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

- **Pros:** Smaller Design 07 scope or retaining raw `.model` file loading for TIPS.
- **Cons:** Shipping `3.0.0` with `[audio]` (`torch`/`torchaudio`), `[language]` (TF unsupported on Python 3.13–3.14),
  and `[clip]` (`ftfy`/`regex`) freezes legacy framework extras under semantic versioning; custom `.model` protobuf
  parsing requires maintaining separate custom decoders for SentencePiece BPE and Unigram protobuf schemas, while adding
  the `sentencepiece` C++ wheel introduces a second native tokenizer dependency and still leaves `xylax` without
  `tokenizer.json`.
- **Reason for Rejection:** Stage A unifies all helpers onto Rust `tokenizers` and pure NumPy before `3.0.0` freezes.

### Precision, Execution, and Export Alternatives

#### Alternative G: Custom `RMSNorm` Class or Promoting Hub Weights to `float32`

- **Pros:** Custom `RMSNorm` mirrors PyTorch `pow(-0.5)`; `float32` Hub weights avoid load-time casting for full FT/ORT.
- **Cons:** Custom `@register_norm() class RMSNorm` collides with `_NORM_REGISTRY["rmsnorm"] = eqx.nn.RMSNorm` (which
  paired with `rms_norm` guarantees `float32` accumulation across `equinox>=0.13.3` and `ScaleShiftWrapper`); `float32`
  Hub weights double downloads to ~2.77 GiB and push `text/` and `audio/` above `STRICT_VERIFY_MAX_BYTES = 1 GiB`.
- **Reason for Rejection:** Reusing `eqx.nn.RMSNorm` via `rms_norm` avoids registry collisions, and native `bfloat16`
  Hub weights halve transfer size while callers needing `float32` pass `dtype=jnp.float32`.

#### Alternative H: Dense `one_hot` 3×3 Vision Pooling

- **Pros:** Mirrors upstream `Gemma4VisionPooler`'s explicit `one_hot` averaging matrix.
- **Cons:** Allocates `43.1 MiB` and executes `17.3 GFLOPs` per 10,080-patch image (~2,000× more FLOPs than `O(N)`
  scatter-add).
- **Reason for Rejection:** `O(N)` float32 scatter-add pooling matches `one_hot` within `2.38e-7`, cuts pooling FLOPs
  ~2,000×, and exports to ONNX opset-18 `ScatterND`.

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
  [export.md](../export.md) keep `src/meristax/` minimal and framework-independent.

## Risks & Mitigations

| Risk / Limit                                                                                            | Impact                                                                                                                                        | Mitigation                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Wide text attention (`head_dim = 256/512`) exceeds cuDNN `<= 128` limit                                 | Text backbone runs on XLA rather than cuDNN FlashAttention on GPUs.                                                                           | Trace-time dense/block-local dispatch (`L <= 1,402` vs `O(L * (Bq + 2W))`), native GQA/MQA, `bfloat16` `weights @ v`, and `inference is False` chunk remat keep throughput and VRAM bounded; cuDNN accelerates the 16-layer `head_dim = 64` vision tower.                                                                                        |
| Upstream `jax2onnx 0.19.0` `rem.py:147` and `pad.py:225` fail on symbolic `"B"`                         | Dynamic-batch `"B"` ONNX export fails when `lax.rem` or `lax.pad` runs on a symbolic batch dim (e.g., `pos_ids // 3` or audio block padding). | Use non-negative `lax.div` where inputs are clamped `>= 0`, set vision `attention_chunk_size = 630` and skip `jnp.pad` when `Q % chunk_size == 0`, default exporter CLI to concrete `--batch-size 1` (failing fast on `--batch-size dynamic` when `jax2onnx` raises), and fix `rem.py:147` / `pad.py:225` upstream per `AGENTS.md`.              |
| Unbucketed text/audio/video lengths trigger XLA recompilation overhead                                  | Repeated 744M-parameter compilations on every unique prompt or clip length.                                                                   | Expose explicit `text_pad_multiple = 64`, `audio_pad_multiple = 128`, 5 vision buckets `(70, 140, 280, 560, 1120)`, and `max_frames = 32` in `prepare_input` / `collate_inputs`.                                                                                                                                                                 |
| Stage A removes `[audio]`, `[clip]`, `[language]` extras and binary `.model` TIPS loading               | Breaks pre-3.0.0 callers pinning old extras or passing raw `.model` paths to `SentencePieceTokenizer`.                                        | `3.0.0` is unreleased; document exact migrations in [docs/migration-v3.md](../migration-v3.md), raise actionable `ImportError` / `ValueError` diagnostics naming `[tokenizers]` / `tokenizer.json`, and preserve older Hub commits by 40-char SHA.                                                                                               |
| Bumping `[dependency-groups].reference` to `transformers>=5.18.0`                                       | Upstream `transformers` API churn could break existing reference-parity or converter scripts.                                                 | Run all existing `--group reference` parity tests under `transformers>=5.18.0` before finalizing Stage A.                                                                                                                                                                                                                                        |
| AST `5e-4` spectrogram tolerance relaxation and `ftfy` removal in `ClipBpeTokenizer`                    | Slight FFT rounding drift in AST; broken mojibake text is no longer auto-repaired for SAM 3.1.                                                | Verify end-to-end AST model logits (feeding pure-NumPy spectrograms) stay within `5e-4` and test multi-rate resampling against the pre-cutover pinned `tests/data/ast_resampling_reference.npz` fixture; match `transformers.CLIPTokenizerFast` behavior and document mojibake caveat.                                                           |
| Integration with implemented Design 03 (`meristax.quantize`, `core/_quantize.py`, `finetune/labels.py`) | `_FixedCodes`, `quant_scale`/`quant_zero_point` labels, or `lignax` lazy-import checks could diverge on multimodal models.                    | Reuse `core._quantize` (`logical_weight_dtype` extended for `_FixedCodes`, plus `has_quantized_nodes`/`has_unwrapped_quantized_nodes`), scope `labels.py:_label_base`'s `scoped` branch per `depth_scope`, test real `mxq` workflows on tiny `EmbeddingGemma2`, and preserve `assert "lignax" not in sys.modules` in `test_distribution.py:176`. |
| `xylax` preprocessing or Hub multi-subfolder partial publish drift                                      | Subtle numerical mismatch between standalone helpers and `xylax`, or half-uploaded Hub commits.                                               | Pin `EmbeddingGemma2PreprocessingSpec.fingerprint()` in `text/config.json["input_spec"]`, run `models/hub_publish.py --dry-run`, and upload via single Hub commits per repo (`plan_repository` enforces complete staging).                                                                                                                       |

______________________________________________________________________

## Non-Functional Requirements

### Security and Privacy

- **Pinned supply-chain integrity:** `RhizomeResearch/embeddinggemma-2` (`text/`, `vision/`, `audio/`,
  `text/tokenizer.json`) and `RhizomeResearch/tips-vitb14-hr` (`text/tokenizer.json`) are pinned to immutable 40-char
  commit SHAs and per-file SHA-256 digests in `src/meristax/_hub_manifest.json`. `tokenizer.json` (30.7 MiB) stays under
  `_MAX_TOKENIZER_BYTES = 64 MiB`, and all three EmbeddingGemma 2 weight subfolders stay under
  `STRICT_VERIFY_MAX_BYTES = 1 GiB` (see §4 for warm-cache verification behavior).
- **Untrusted host-input resource bounds:** `preprocess_image` retains Pillow's default `Image.MAX_IMAGE_PIXELS`
  decompression-bomb guard; `load_audio_wav` / `preprocess_audio` reject empty, corrupt, or non-PCM16 WAVs
  (`ValueError`) and truncate raw waveforms at `max_length = 480_000` samples (30 s at 16 kHz -> up to `3,000` STFT
  frames -> up to `750` audio soft tokens); `preprocess_video` caps sampled frames at `max_frames = 32`; and
  `load_tokenizer_json(url=...)` enforces `http://` or `https://` URLs, the `_MAX_TOKENIZER_BYTES = 64 MiB` cap, and
  mandatory `expected_sha256` or server SHA-256 `ETag` verification before parsing.

### Performance, Precision, and Multi-GPU Scalability

- **Memory and compute budgets:** Attention backward memory is bounded to `O(L * (Bq + 2W))` for `L > 1,402` sliding
  layers and `O(chunk_size * L)` for full layers via `inference is False` chunk rematerialization (emitting zero
  `remat2` in ONNX); vision pooling avoids the `43.1 MiB` dense `one_hot` matrix; vision cuDNN attention uses 4-byte
  `key_value_seq_lengths`; and casting softmax weights to `v.dtype` keeps `weights @ v` in `bfloat16` (see §§2–3).
- **Multi-GPU & CI budgets:** `embeddinggemma2(..., device=sharding)` places all loaded towers uniformly onto single
  devices or replicated `NamedSharding(mesh, PartitionSpec())` for data-parallel `jax.vmap` (partitioned tensor/FSDP
  sharding uses post-load `jax.device_put`), and `EmbeddingGemma2Input` (`NamedTuple`) shards via `jax.device_put` under
  `jax.jit` + `jax.vmap` (`uint8` vision patches halve host-to-device transfer bytes vs. `bfloat16` and quarter them vs.
  `float32`). Static vision buckets `(70, 140, 280, 560, 1120)` cap XLA vision compilations to `<= 5` per
  `(batch_size, dtype, inference, checkpoint)` signature across aspect ratios. Offline CI uses tiny synthetic configs
  (`< 1 GiB` per xdist worker); full-weight parity runs under `@pytest.mark.reference_parity`.
- **Worker-process concurrency:** Shared `load_tokenizer_json` and `ClipBpeTokenizer` call
  `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before importing `tokenizers` so forked Grain and
  `pytest-xdist` workers avoid Rayon thread-pool deadlocks (unless `TOKENIZERS_PARALLELISM` is pre-set or `tokenizers`
  was already imported by the caller).

### Rollout and Rollback

- **Staged rollout:** Executed across the three ordered, CI-green stages defined in §8 (Stages A, B, and C).
- **Rollback:** Reverting Stage B has zero external side effects. Reverting Stage A or Stage C restores prior
  `_hub_manifest.json` pinned to immutable 40-char Hub commit SHAs, leaving published history intact.

______________________________________________________________________

## Additional Resources

- [docs/designs/01-sam3.md](01-sam3.md) — SAM 3.1 multi-component architecture and host/device boundary.
- [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md) — `format_version = 1` checkpoints, component
  subfolders, `_hub_manifest.json`, and `RhizomeResearch` publishing.
- [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) — `lignax` QAT, QLoRA/QDoRA/LoftQ, and packed
  checkpoint invariants.
- [docs/testing.md](../testing.md), [docs/export.md](../export.md), [docs/precision.md](../precision.md),
  [docs/stability.md](../stability.md), [docs/pretrained.md](../pretrained.md), and
  [docs/designs/SITEMAP.md](SITEMAP.md).
- Upstream [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)
  (`f9972ac22e696a105c482202646979e33e4b5a1e`, Apache 2.0) and
  [`huggingface/transformers`](https://github.com/huggingface/transformers) `embedding_gemma2` / `gemma4` reference
  implementations.
- Sibling data-pipeline specification: `xylax` `docs/designs/03-text-and-multimodal.md`.

## Future Improvements

- **Native `xylax` EmbeddingGemma 2 preset:** Consume `RhizomeResearch/embeddinggemma-2/text/tokenizer.json` and certify
  parity against `EmbeddingGemma2PreprocessingSpec` golden fixtures.
- **Quantized ONNX Q/DQ export:** Add INT8/INT4 Q/DQ ONNX export once reserved Design 04
  (`04-activation-quantization-and-onnx.md`) lands.
- **Hardware-accelerated kernels for `head_dim = 256/512`:** Integrate Pallas / FlashAttention kernels when JAX adds
  portable wide-head bidirectional sliding-window support without changing PyTrees or checkpoints.

______________________________________________________________________

## Detailed Implementation Plan

### Target Files to Create/Modify

#### Stage A: Pre-3.0.0 Zero-Framework Helper Unification (AST, SAM 3.1, TIPS, Extras)

##### 1. `src/meristax/audio/io.py` (Modify)

- **Proposed Changes:**
  - Remove `_require_audio_dependencies` (`torch`, `torchaudio`), update `AudioPreprocessingSpec.__post_init__`
    (`io.py:78`) to `"Only the 'sinc_interp_hann' resampler is supported."`, and require `snip_edges=True` in
    `__post_init__` (raising `ValueError` when `False`).
  - Promote `_decode_pcm16_wav` and `_mono_float32` to public `decode_pcm16_wav` (catching `wave.Error` and `EOFError`
    around `wave.open`/`readframes` and raising an actionable `ValueError` naming uncompressed 16-bit PCM WAV) and
    `mono_float32`.
  - Implement pure-NumPy
    `resample_sinc_interp_hann(waveform: np.ndarray, orig_freq: int, new_freq: int, *, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> np.ndarray`:
    validate `orig_freq`, `new_freq`, and `lowpass_filter_width` are positive non-`bool` `int`
    (`TypeError`/`ValueError`), `0.0 < rolloff <= 1.0`, and `waveform.ndim in (1, 2)`; return
    `(*waveform.shape[:-1], 0)` in `np.float32` on an empty time axis; return
    `np.array(waveform, dtype=np.float32, copy=True)` when `orig_freq == new_freq`; otherwise resample in `np.float32`
    to exact output length `math.ceil(new_freq * orig_len / orig_freq)`.
  - Implement pure-NumPy Kaldi log-power fbank matching `AudioPreprocessingSpec` within `5e-4`: `snip_edges=True`
    framing, per-frame `remove_dc_offset=True` (honoring `spec.remove_dc_offset` and `spec.subtract_mean`, never
    substituting global mean subtraction for per-frame DC removal), Kaldi left-replicated pre-emphasis
    (`x[0] - c * x[0]`, after DC removal and before windowing), non-periodic Hann window (`N - 1` denominator), Kaldi
    mel scale `1127 * ln(1 + f / 700)` (`high_frequency_hz <= 0 -> nyquist + high_frequency_hz`), and log floor
    `np.finfo(np.float32).eps`.
  - Export `decode_pcm16_wav`, `mono_float32`, and `resample_sinc_interp_hann` in `audio/io.py:__all__` (keeping
    `src/meristax/audio/__init__.py:__all__` restricted to its existing four AST symbols).
  - Rationale: retires the `audio` extra (~1.2 GiB in the CUDA reference environment) without modifying published AST
    checkpoints and avoids WAV/resampler duplication with `meristax.multimodal.preprocessing`.

##### 2. `src/meristax/language/__init__.py` (Modify)

- **Proposed Changes:** Convert eager model/tokenizer imports to PEP 562 `__getattr__` lazy exports (matching
  `src/meristax/__init__.py`) and add `load_tokenizer_json` plus the six `tips_*_text` factories to `__all__`.
  Rationale: keeps host tokenizer imports free of JAX and `_MODEL_REGISTRY` side effects.

##### 3. `src/meristax/language/tokenizers.py` (Modify)

- **Proposed Changes:**
  - Replace `_require_tensorflow_text` and `_require_clip` with `_require_tokenizers()`, calling
    `os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")` before importing `tokenizers` and raising `ImportError`
    naming `meristax[tokenizers]`.
  - Extract shared JAX-free
    `load_tokenizer_json(*, identifier: str | None = None, url: str | None = None, path: str | os.PathLike[str] | None = None, expected_sha256: str | None = None) -> tokenizers.Tokenizer`:
    validate source combinations and `expected_sha256` first, call `_require_tokenizers()` **before** any Hub or HTTP
    download (preserving fail-fast missing-extra behavior), preserve `_fetch_tokenizer`'s `http://`/`https://` +
    `_MAX_TOKENIZER_BYTES = 64 MiB` + `expected_sha256`/server-`ETag` SHA-256 checks, and catch PyO3 `Exception` from
    `Tokenizer.from_buffer` to raise an actionable `ValueError` naming `tokenizer.json` on binary `.model` inputs.
  - Rewrite `SentencePieceTokenizer` on `load_tokenizer_json` (retaining `.download()`): call `tokenizer.no_padding()`
    and `tokenizer.no_truncation()` on init, encode via `encode_batch(..., add_special_tokens=False)` (matching prior
    `add_eos=False, add_bos=False`), accept bare `str` (normalized to `[input_text]`) or `Sequence[str]`, validate
    `max_length > 0` (`ValueError`), preserve ASCII-only lowercasing (`s.encode("utf-8").lower().decode("utf-8")`), and
    return `int32` `(token_ids, padding_mask)` with `1 = padding` computed strictly from `len(encoding.ids)` (so `<unk>`
    ID `0` stays valid and empty input `[]` returns shape `(0, max_length)` `int32` arrays).
  - Rewrite `ClipBpeTokenizer` on Rust `tokenizers` loaded from packaged `bpe_simple_vocab_16e6.txt.gz` (or custom
    `path=`): `html.unescape` twice + `unicodedata.normalize("NFC")` + whitespace collapse + lowercase ->
    `Split(Regex(_CLIP_TOKEN_PATTERN), behavior="removed", invert=True)` ->
    `ByteLevel(add_prefix_space=False, use_regex=False)` -> `BPE(..., end_of_word_suffix="</w>")`, registering
    `_CLIP_START_TOKEN` and `_CLIP_END_TOKEN` via `tokenizer.add_special_tokens(...)` so literal special strings in
    input text emit single IDs matching prior `_bpe_cache`.
  - Rationale: unifies all tokenizers on Rust `tokenizers` across Python 3.12–3.14 with one shared SHA-256- and
    size-bounded loader.

##### 4. `src/meristax/language/models.py` (Modify)

- **Proposed Changes:** Add `_TIPS_TEXT_REGISTRY` and the six named factories (`tips_vits14_hr_text`,
  `tips_vitb14_hr_text`, `tips_vitl14_hr_text`, `tips_vitso400m14_hr_text`, `tips_vitg14_hr_text`,
  `tips_vitg14_lr_text`) built via
  `build_model_variant(..., allow_pretrained_overrides=False, pretrained_label="TIPS")`, and export all six in
  `src/meristax/language/models.py:__all__`. Rationale: closes the sole factory-less exception in
  [pretrained.md](../pretrained.md) and `tests/test_model_variant_inventory.py`.

##### 5. `models/tips_text.py`, `models/audio_preprocessing.py`, `models/huggingface/repositories.toml`, and `src/meristax/_hub_manifest.json` (Modify)

- **Proposed Changes:**
  - `models/tips_text.py`: keep
    `UPSTREAM_SPM_SHA256 = "4c40e7723348d5d9a3d3c2bdcec5120d97fb29edfe1bf118b4494bce02fc7624"` alongside updated
    `TOKENIZER_FILENAME = "tokenizer.json"` and `TOKENIZER_SHA256 = "<tokenizer.json sha256>"` at
    `models/tips_text.py:45-46`. Add `--convert-tokenizer`, `--output`, and `--expected-sha256` (defaulting to
    `UPSTREAM_SPM_SHA256`, verifying both upstream `sentencepiece.model` and local `tests/data/tiny_sentencepiece.model`
    by exact digest with zero unverified bypasses). Branch in `parse_args()` when `args.convert_tokenizer` is set:
    require `--output`, verify `args.tokenizer` against `args.expected_sha256`, and skip `resolve_checkpoints` and
    `pending_variants`. Convert via `transformers.convert_slow_tokenizer.SpmConverter` and assert `np.array_equal`
    parity against `tensorflow_text.SentencepieceTokenizer` on a fixed parity corpus (ASCII, uppercase, punctuation,
    Unicode, empty strings, long truncation, and `<unk>` tokens).
  - `models/audio_preprocessing.py`: add `--resampling-reference` mode (run before retiring `[audio]`) generating 1.0 s
    deterministic dual-tone `float32` waveforms (`0.35 * sin(2 * pi * 440 * t) + 0.15 * sin(2 * pi * 997 * t)`) at
    `8000, 22050, 44100, 48000` Hz, resampling each to `16000` Hz via
    `torchaudio.functional.resample(..., lowpass_filter_width=6, rolloff=0.99, resampling_method="sinc_interp_hann")`,
    and writing `tests/data/ast_resampling_reference.npz` with keys `input_{sr}` (`float32`, `(sr,)`) and
    `resampled_{sr}` (`float32`, `(16000,)`).
  - `models/huggingface/repositories.toml`: update `[tokenizers.sentencepiece_tips]` (`file = "text/tokenizer.json"`),
    `[families.sam31]` (`repositories.toml:300`), and `[families.tips]` (`repositories.toml:412-413,432,444`) card prose
    and snippets to reference `meristax[tokenizers]` and `RhizomeResearch/tips-vitb14-hr`'s `text/tokenizer.json`.
  - After landing Stage A code and `repositories.toml` edits, stage strictly `config.json` and `model.safetensors` for
    `tips_vitb14_hr` and `tips_vitb14_hr_text` (omitting `sentencepiece.model` and `.sha256` sidecars) plus
    `tokenizer.json` inside `artifact-staging/tips_stage/tips_vitb14_hr_text/` (zero weight re-uploads via Xet/LFS
    content deduplication), dry-run, and publish via
    `MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/tips_stage --expected-user <hf-user> --only tips-vitb14-hr`
    to advance `_hub_manifest.json` commit SHAs.
  - Rationale: lands TIPS JSON migration, pinned resampling references, and `[language]`/`[audio]` removal cleanly in
    one passing-CI Stage A commit.

##### 6. `pyproject.toml`, `uv.lock`, and `.gitlab-ci.yml` (Modify)

- **Proposed Changes:**
  - Add `"ml-dtypes>=0.5.0"` to `[project.dependencies]` (verifying conflict-free resolution alongside `jax==0.11.1` and
    `lignax==0.1.1` under `--resolution lowest-direct`, matching `.gitlab-ci.yml:95`).
  - In `[project.optional-dependencies]`, replace `audio`, `clip`, and `language` with
    `tokenizers = ["tokenizers>=0.22.2"]` and `multimodal = ["meristax[tokenizers]", "pillow>=11.1.0"]` (keeping
    `extras` and `torch`).
  - Bump `[dependency-groups].reference` to `transformers>=5.18.0`; replace `"ftfy.**"`, `"regex.**"`,
    `"tensorflow.**"`, `"tensorflow_text.**"`, and `"torchaudio.**"` with `"tokenizers.**"` in
    `[tool.ty.analysis].allowed-unresolved-imports`; relock with `.devenv/profile/bin/uv lock`.
  - In `.gitlab-ci.yml`, replace `test:extra:{audio,language,clip}` (and update `publish.needs` at
    `.gitlab-ci.yml:196-198`) with `test:extra:tokenizers` (`MERISTAX_TEST_OPTIONAL_EXTRA=tokenizers`, running
    `tests/language/test_tokenizers.py`) and `test:extra:multimodal` (`MERISTAX_TEST_OPTIONAL_EXTRA=multimodal`, running
    `tests/language/test_tokenizers.py tests/vision/test_io.py` in Stage A, extended with
    `tests/multimodal/test_preprocessing.py` in Stage B) across Python `["3.12", "3.13", "3.14"]`, and switch
    `test:reference-parity` from `--extra audio --extra clip` to `--extra multimodal`.
  - Rationale: establishes the v3 zero-framework extras matrix with direct `ml-dtypes` coverage and keeps Stage A CI
    green before `tests/multimodal/` exists.

#### Stage B: Core/Fine-Tuning Hooks, `meristax.multimodal`, `EmbeddingGemma2`, and Converter

##### 7. `src/meristax/core/layers/norm.py`, `src/meristax/core/layers/_apply.py`, `src/meristax/core/_quantize.py`, and `src/meristax/finetune/peft/_common.py` (Modify)

- **Proposed Changes:**
  - `norm.py`: add `rms_norm(norm: eqx.nn.RMSNorm, x: jax.Array) -> jax.Array` beside `layer_norm`, casting
    `x.astype(jnp.float32)` before `_apply_module_last_dim` and casting back to `x.dtype` (no new norm class, no edits
    to `_NORM_REGISTRY`, `scale_shift.py`, or `core/layers/__init__.py:__all__`).
  - `_quantize.py`: extend `logical_weight_dtype` (`_quantize.py:234-250`) with
    `if is_fixed_code_weight(weight): return logical_weight_dtype(weight.base)` so fixed-code tuned weights resolve
    their compute dtype alongside `QArray`, `FakeQuantized`, and plain arrays without importing `quantize` or `lignax`.
  - `_apply.py` & `peft/_common.py`: lift `peft/_common.py:call_base` into `core/layers/_apply.py` as
    `_call_vector_module(module, x, *, key=None, inference=None)` (passing `key` and `inference` only when
    `_needs_key(module)` is `True`) and reuse it in `peft/_common.py` and `ClippableLinear.__call__`. Add
    `_layer_compute_dtype(module: Any) -> jnp.dtype` in `_apply.py` that iteratively unwraps `.base` then `.layer` in a
    `while` loop and delegates directly to `meristax.core._quantize.logical_weight_dtype(module.weight)` (safe across
    plain `jax.Array`, PEFT wrappers, `QArray`, `FakeQuantized`, `_FixedCodes`, and `_ResolvedLayer` without importing
    `lignax`, `quantize`, or `finetune`).
  - Rationale: reuses `eqx.nn.RMSNorm` and `core._quantize.logical_weight_dtype` without duplicating quantization dtype
    logic, and centralizes 1D vector-module dispatch and wrapper-safe compute-dtype inspection in
    `core/layers/_apply.py`.

##### 8. `src/meristax/core/layers/attention.py` and `src/meristax/vision/models/sam3/tracker.py` (Modify)

- **Proposed Changes:**
  - Lift `meristax.vision.models.sam3.tracker._chunked_attention` into `core/layers/attention.py` as
    `chunked_attention(q, k, v, allowed=None, *, chunk_size: int, scale: float | None = None, inference: bool | None = True)`
    accepting `(*leading, heads, seq, head_dim)` inputs (`core/layers/__init__.py:__all__` unchanged):
    - Validate `if inference is not None and not isinstance(inference, bool): raise TypeError(...)` (rejecting traced
      JAX booleans and invalid types while allowing default `inference=None` without enabling `jax.checkpoint`),
      `if isinstance(chunk_size, bool) or chunk_size <= 0: raise ValueError(...)`, and
      `q_heads % kv_heads != 0 -> ValueError`.
    - Default `scale = head_dim ** -0.5` when `scale is None`.
    - Bypass padding and `jax.lax.map` when `Q <= chunk_size`, and skip `jnp.pad` whenever `Q % chunk_size == 0`
      (`pad_q == 0`).
    - Support native GQA/MQA (broadcasting `allowed` head axis `1` or `q_heads` across `q_heads // kv_heads` groups),
      key-only `(..., 1, K)` and query-indexed `(..., Q, K)` masks (`False`-padding query rows on `Q` only when
      `pad_q > 0` and slicing `[:Q]`), float32 logits and `jax.nn.softmax(..., where=allowed)` cast to `v.dtype` before
      `weights @ v`, and `jax.checkpoint` enabled strictly when `inference is False`.
  - In `sam3/tracker.py`: retain `_ATTENTION_CHUNK_QUERIES = 1024` (monkeypatched by
    `tests/vision/test_sam3_tracker.py:152`) and call
    `chunked_attention(q, k, v, allowed=(jnp.arange(k.shape[1]) < key_lengths)[None, None, :], chunk_size=_ATTENTION_CHUNK_QUERIES, inference=inference)`.
  - In `_fused_attention`: add `scale: float | None = None` forwarded to `jax.nn.dot_product_attention` (reusing
    existing `lengths == 0`-safe `key_value_seq_lengths`), and raise `ValueError` for
    `head_dim > 128 or head_dim % 8 != 0` on `"cudnn"` **after** the existing `bfloat16`/`float16` check at
    `attention.py:120-124` (preserving `tests/core/test_attention.py:568-580`).
  - Rationale: eliminates duplicated chunked attention, avoids `lax.pad` on divisible buckets, preserves `scale=1.0`
    vision parity under cuDNN with 4-byte sequence-length masks instead of `1.14 GiB` dense masks at the
    1,120-soft-token (10,080-patch) vision bucket, and keeps `inference=None`/ONNX free of `remat2`.

##### 9. `src/meristax/core/paths.py` and `src/meristax/vision/layers/posemb.py` (Modify)

- **Proposed Changes:** Move `_static_table` from `vision/layers/posemb.py` to `core/paths.py` as `static_table` and
  re-import it in `posemb.py`. Rationale: exposes the compile-time table property decorator beside
  `computed_value_settings` without importing `vision` internals.

##### 10. `src/meristax/core/tags.py` and `src/meristax/finetune/tags.py` (Modify)

- **Proposed Changes:**
  - In `core/tags.py`: add `"embedding.stem"`, `"mlp.gate"`, `"mlp.up"`, `"mlp.down"`, `"block.mlp.gate"`,
    `"block.mlp.up"`, `"block.mlp.down"`, `"multimodal.text"`, `"multimodal.vision"`, `"multimodal.audio"`, and
    `"multimodal.projector"` to `CANONICAL_TAGS` (leaving `"tabular.encoder"`/`"tabular.tokenizer"` untouched); in
    `_add_mlp_tags`, treat `"ffn1"`/`"ffn2"` as MLP containers (`mlp`, `block.mlp`) and map `"gate"` ->
    `("mlp.gate", "block.mlp.gate", "mlp.hidden", "block.mlp.hidden")`, `"up"` ->
    `("mlp.up", "block.mlp.up", "mlp.hidden", "block.mlp.hidden")`, `"down"` -> `("mlp.down", "block.mlp.down")`.
  - In `finetune/tags.py`: derive `ParamInfo.depth_scope` inside `make_param_info` from
    `tags & {"multimodal.text", "multimodal.vision", "multimodal.audio"}` (raising `ValueError` if `len > 1`, stripping
    `"multimodal."` when `len == 1`, else `None`; `ParameterReport` / `TrainableReport` schema v1 unchanged); in
    `infer_role`, add `("embedding.stem", "embedding.stem")` alongside the other `"embedding.*"` entries
    (`tags.py:168-174`), place `"multimodal.projector"` immediately after `"head"` (before `"norm"`), place `"mlp.gate"`
    and `"mlp.up"` before `"mlp.hidden"`, and place `"mlp.down"` beside `"mlp.fc2"`.
  - Rationale: pairs generic path tagging with `core.parameters.tagged()` so tower tags survive wrappers and every
    GeGLU/stem/projector role is reachable.

##### 11. `src/meristax/registry.py` and `src/meristax/serialization.py` (Modify)

- **Proposed Changes:** In `registry.py`, import `meristax.multimodal.models` in `_import_builtin_models` for
  `(None, "multimodal")` (no new parameters or flags on `register_model`). In `serialization.py`, import `Sequence` from
  `collections.abc` (`serialization.py:20`) and add internal
  `_load_built_components(components: Sequence[tuple[Callable[[], eqx.Module], str]], *, revision, verify, limits, inference_mode, dtype, device, ignore_mismatched_head) -> tuple[eqx.Module, ...]`
  (no checkpoint format changes) that opens every requested component `_Checkpoint` header via `_open_source`, enforces
  combined `max_tensor_count` and `max_total_array_bytes` via existing `meristax._safetensors.require_within_limits`
  plus combined `sum(len(c.headers) for c in checkpoints) <= options.limits.max_shard_count` via `limit_error` when
  `len(checkpoints) > 1`, and restores each component via `_restore_built`; delegate `_load_built` to
  `cast(M, _load_built_components(((make, variant),), ...)[0])` so `ty check src` preserves generic `M`. Rationale:
  enables cold-process multimodal resolution and pre-allocation cumulative `CheckpointLimits` enforcement with zero
  loader duplication.

##### 12. `src/meristax/finetune/{config,labels,recipes,masks,feature_extraction,serialization}.py` and `docs/finetuning/api/` (Modify)

- **Proposed Changes:**
  - `config.py`: add `ParamInfo.depth_scope: str | None = None`, and add
    `FeatureSpec.mask_polarity: Literal["padding", "valid"] = "padding"` validated in `FeatureSpec.__post_init__`
    (rejecting unknown literals and rejecting `mask_polarity == "valid"` when `mask_field is None` with `ValueError`).
  - `labels.py`: key `all_depths` and `selected_depths` by `depth_scope`; order `_location_label` as
    `head -> depth -> embedding.* -> multimodal.projector ("projector") -> norm -> bias -> param` prefixed with
    `{depth_scope}_` when `info.depth_scope is not None`; in `_label_base` (`labels.py:159-176`) under
    `_uniform_learning_rates(config)`, return `f"{scoped}_{info.depth_scope}"` when `info.depth_scope is not None` else
    `scoped` (scoping PEFT, QAT+PEFT `quant_latent_*`, `quant_scale`, and `quant_zero_point` per tower).
  - `recipes.py`: scope `partial_ft_last_k_blocks` (integer `k` and `"one_third"`), `partial_unfreeze`,
    `_trailing_norm_paths`, and `_block_selector` (keyed by `(depth_scope, depth)`) per `depth_scope`.
  - `masks.py`: preserve `L130-140` selection order; select each active `depth_scope`'s top block inside
    `_paths_in_depth_range` when `depth_range is None`; scope `_surgical_paths` per active `depth_scope` when
    `mode == "surgical"`.
  - `feature_extraction.py`: honor `FeatureSpec.mask_polarity` in `_masked_mean`, `_last_valid_token`, and
    `_attention_pool_explicit` (`L1099-1140`); support dotted `mask_field` attributes (raising `ValueError` on missing
    intermediate attributes in `_resolve_spec_mask` at `L513-529`); call optional `model.default_feature_spec()` in
    `extract_features` when `feature_spec is None` and `pool == "auto"`, raising `ValueError` (matching `L751`) if it
    returns a non-`FeatureSpec`.
  - `serialization.py`: emit `"mask_polarity"` in `_feature_spec_to_payload` and decode via `isinstance(..., dict)` +
    non-mutating copy defaulting `"mask_polarity"` to `"padding"` in `_feature_spec_from_payload`.
  - Regenerate `docs/finetuning/api/` (`configs-plans.md`, `selectors-tags.md`, plus `heads-pooling.md` and
    `recipes-profiles.md` if touched docstrings change) via `docs/finetuning/generate_api_reference.py`.
  - Rationale: fixes multi-tower LLRD/PEFT/partial-FT/surgical scoping, token-level `attention_mask` polarity, and
    silent `<bos>` probe fallbacks without regressing single-tower behavior.

##### 13. `src/meristax/multimodal/__init__.py`, `src/meristax/multimodal/preprocessing.py`, `src/meristax/multimodal/models/__init__.py`, and `src/meristax/multimodal/models/embeddinggemma2/__init__.py` (Create)

- **Proposed Changes:**
  - `src/meristax/multimodal/__init__.py`: PEP 562 `__getattr__` lazy re-exports of `__all__` from sibling
    `preprocessing.py` (`EmbeddingGemma2PreprocessingSpec`, `TASK_PROMPTS`, `EmbeddingGemma2Input`, `PreprocessedVideo`,
    `EmbeddingGemma2Tokenizer`, `format_query`, `format_document`, `preprocess_image`, `load_audio_wav`,
    `preprocess_audio`, `preprocess_video`, `prepare_input`, `collate_inputs`). Never imports `jax`, `equinox`, or
    `models/`.
  - `src/meristax/multimodal/preprocessing.py` (JAX-free; uses `numpy.typing.DTypeLike` as `npt.DTypeLike`, never
    `jax.typing.DTypeLike`):
    - `EmbeddingGemma2PreprocessingSpec`: frozen dataclass holding `tokenizer_identifier="embeddinggemma2"`, special
      token IDs (`bos_token_id=2`, `eos_token_id=1`, `pad_token_id=0`, `boi_token_id=255999`, `image_token_id=258880`,
      `eoi_token_id=258882`, `boa_token_id=256000`, `audio_token_id=258881`, `eoa_token_id=258883`,
      `video_token_id=258884`), placeholder literals (`image_placeholder="<|image|>"`, `video_placeholder="<|video|>"`,
      `audio_placeholder="<|audio|>"`), `max_seq_length=8192`, `patch_size=16`, `pooling_kernel_size=3`,
      `supported_soft_tokens=(70, 140, 280, 560, 1120)`, `image_max_soft_tokens=280`, `video_max_soft_tokens=140`,
      `video_max_frames=32`, `video_fps=1.0`, `audio_sampling_rate=16000`, `audio_feature_size=128`,
      `audio_frame_length=320`, `audio_hop_length=160`, `audio_fft_length=512`, `audio_min_frequency=0.0`,
      `audio_max_frequency=8000.0`, `audio_mel_floor=1e-3`, `audio_max_samples=480000`, `audio_pad_multiple=128`;
      exposes `.to_dict()` (JSON primitives) and
      `.fingerprint() -> "sha256:" + sha256(json.dumps(to_dict(), sort_keys=True, separators=(",", ":")))`.
    - `TASK_PROMPTS: Mapping[str, str]`: exact 20 templates from `google/embeddinggemma-2`
      `config_sentence_transformers.json` (`BitextMining`, `Reranking`, `Retrieval`, `Retrieval-query`, `SearchQuery`,
      `query` -> `"task: search result | query: "`; `Classification`, `MultilabelClassification` ->
      `"task: classification | query: "`; `Clustering` -> `"task: clustering | query: "`; `CodeRetrieval`,
      `InstructionRetrieval` -> `"task: code retrieval | query: "`; `FactChecking` -> `"task: fact checking | query: "`;
      `PairClassification`, `STS`, `SentenceSimilarity`, `Summarization` -> `"task: sentence similarity | query: "`;
      `QuestionAnswering` -> `"task: question answering | query: "`; `Document`, `Retrieval-document`, `document` ->
      `"title: none | text: "`). `format_query(text: str, task: str = "Retrieval") -> str` returns
      `f"{TASK_PROMPTS[task]}{text}"`; `format_document(text: str, title: str | None = None) -> str` returns
      `f"title: {title if title is not None else 'none'} | text: {text}"`.
    - `EmbeddingGemma2Tokenizer(identifier: str | None = None, url: str | None = None, path: str | os.PathLike[str] | None = None, expected_sha256: str | None = None)`:
      defaults `identifier = "embeddinggemma2"` only when `identifier is url is path is None` (so `path=` and `url=`
      never collide with `identifier` in `load_tokenizer_json`), calls `no_padding()` and `no_truncation()`, and exposes
      `.encode(text: str, *, add_special_tokens: bool = True) -> list[int]`.
    - `preprocess_image(image, *, max_soft_tokens: int = 280, dtype: npt.DTypeLike | None = None) -> tuple[np.ndarray, np.ndarray, int]`:
      lazy Pillow import raising `ImportError` naming `meristax[multimodal]`; calls `.convert("RGB")` on non-RGB PIL
      images; applies exact upstream NaFlex `get_aspect_ratio_preserving_size` (`side_mult = 48`,
      `factor = sqrt(max_patches * 256 / (H * W))`, floor to `side_mult`, zero-side fallback clamped to
      `(max_patches // 9) * 48`, skipping Pillow `BICUBIC` resize when size is unchanged); HWC-within-patch flattening
      `(H, W, 3) -> (P_h, 16, P_w, 16, 3) -> transpose(0, 2, 1, 3, 4) -> (P_h * P_w, 768)`; `(x, y)`
      `meshgrid(..., indexing="xy")` position IDs tail-padded with `(-1, -1)` to `max_soft_tokens * 9`; returns `uint8`
      `[0, 255]` when `dtype is None` or `np.uint8`, divides by `255.0` into `[0, 1]` and casts when `dtype` is
      `np.float32`, `ml_dtypes.bfloat16`, or `np.float64`, and raises `ValueError` on `float16` or non-`uint8` integer
      dtypes.
    - `load_audio_wav(path, *, target_sample_rate: int = 16000, allow_resample: bool = True) -> np.ndarray` and
      `preprocess_audio(waveform, *, sample_rate: int = 16000, allow_resample: bool = True, max_length: int = 480000, audio_pad_multiple: int | None = 128, dtype: npt.DTypeLike = np.float32) -> tuple[np.ndarray, np.ndarray, int]`:
      reuses `meristax.audio.io.{decode_pcm16_wav,mono_float32,resample_sinc_interp_hann}` (`.mp3`/`.flac` raise
      `ValueError` directing to `xylax`/`ffmpeg`); left-pads both `waveform` and `sample_mask = np.ones(N, dtype=bool)`
      by `160` zeros (`False`), unfolds `size=321, step=160`, slices `frames = frames_to_process[..., :-1]` (`:320`)
      before length-320 periodic Hann window `0.5 - 0.5 * cos(2 * pi * n / 320)`, computes
      `np.abs(np.fft.rfft(frames, n=512, axis=-1))`, multiplies by Hz-space triangular HTK mel filterbank (`norm=None`,
      `mel_scale="htk"`, `triangularize_in_mel_space=False`, matching HuggingFace `mel_filter_bank`), computes
      `np.log(mel + 1e-3)` in `float64` cast to `dtype` (rejecting `float16`), builds frame-end mask
      `sample_mask[i * 160 + 320]`, zeroes masked frames, right-pads to `audio_pad_multiple` (`0.0`/`False`), and
      returns `(features, mask, num_soft_tokens)` where `num_soft_tokens = int(mask[::2][::2].sum())`
      (`((T_valid + 1) // 2 + 1) // 2`).
    - `PreprocessedVideo` (frozen dataclass holding `pixel_values`, `pixel_position_ids`, `num_soft_tokens_per_frame`,
      `timestamps_s`, `audio_features=None`, `audio_mask=None`, `num_audio_soft_tokens=None`) and
      `preprocess_video(frames, *, timestamps_s=None, fps=None, audio=None, audio_sample_rate=16000, max_frames=32, overflow_strategy="uniform", max_soft_tokens=140, add_timestamps: bool | None = None, dtype: npt.DTypeLike | None = None) -> PreprocessedVideo`:
      rejects `.mp4`/`.webm` paths; enforces `timestamps_s` vs. `fps` mutual exclusion (when both are `None`, keeps all
      frames prior to `max_frames` capping); resolves
      `add_timestamps = (audio is not None) if add_timestamps is None else add_timestamps` (matching upstream
      `processor_config.json`'s `add_timestamps = false` for visual-only video while auto-enabling timestamps when
      `audio` is passed, raising `ValueError` if `add_timestamps is False` with `audio is not None` or
      `add_timestamps is True` without `timestamps_s`/`fps`); caps frames via
      `np.linspace(0, len(indices) - 1, max_frames, dtype=int)` (`"uniform"`) or `[:max_frames]` (`"truncate"`);
      patchifies frames via `preprocess_image`; formats visual-only blocks as
      `"".join(f"<|image>{'<|video|>' * N}<image|>" for _ in range(F))` or timestamped blocks with `round(sec)` `MM:SS`
      prefixes and `" "`-separated 25-token/s (`audio_frame_boundary(1)`) audio chunks
      `MM:SS <|audio><|audio|>*k<audio|>` following each video frame in `[frame_sec, next_frame_sec)` (final second
      absorbing any remainder).
    - `prepare_input(*, text=None, images=None, video=None, audio=None, task=None, title=None, tokenizer=None, image_max_soft_tokens=280, video_max_soft_tokens=140, text_pad_multiple: int | None = None, audio_pad_multiple: int | None = 128, dtype: npt.DTypeLike | None = None) -> EmbeddingGemma2Input`:
      caches default `EmbeddingGemma2Tokenizer()` via `@functools.lru_cache(maxsize=1)` when `tokenizer is None`;
      rejects all-`None` inputs, rejects `task`/`title` when `text is None` or passed together; accepts single item or
      sequence for `images=`/`audio=` and raw frames or `PreprocessedVideo` for `video=`; when `text is None`,
      synthesizes `" "`-joined placeholders (`"<|image|>"`, `"<|video|>"`, `"<|audio|>"`) in `images -> video -> audio`
      order; when `text is not None`, applies `format_query`/`format_document` first and validates exact placeholder
      counts per supplied modality (raising an actionable `ValueError` showing `'<|image|> caption'` /
      `'query <|image|>'` on mismatch); expands placeholders, encodes with `add_special_tokens=True`
      (`<bos> ... <eos>`), and validates `<= 8,192` tokens.
    - `EmbeddingGemma2Input.astype(dtype: npt.DTypeLike)`: resolves `target = np.dtype(dtype)` via pure NumPy (accepting
      `np.float32`, `ml_dtypes.bfloat16`, and `jnp.bfloat16` without importing `jax`; rejecting `float16` and
      non-floating dtypes) and casts floating media fields only (preserving `uint8` image/video patches and int/bool
      fields).
    - `collate_inputs(examples: Sequence[EmbeddingGemma2Input], *, text_pad_multiple: int = 64, audio_pad_multiple: int = 128) -> EmbeddingGemma2Input`:
      rejects empty `examples`, mismatched `N_img`/`N_vid` patch-budget shapes, mixed floating dtypes, and rounded text
      length `> 8,192` with `ValueError`.
  - `src/meristax/multimodal/models/__init__.py`: `pkgutil.iter_modules` auto-export (documented alias `mxmm`).
  - `src/meristax/multimodal/models/embeddinggemma2/__init__.py`: exports `EmbeddingGemma2`, `EmbeddingGemma2Input`,
    `truncate_embeddings`, and `embeddinggemma2`.
  - Rationale: prevents host preprocessing imports from loading JAX, keeps the public surface minimal, and matches
    upstream token IDs, `uint8` NaFlex patches, and `float32` STFT inputs within the Stage C parity bar (`MAE <= 1e-4`).

##### 14. `src/meristax/multimodal/models/embeddinggemma2/{text,vision,audio,model}.py` (Create)

- **Proposed Changes:**
  - `text.py` (`EmbeddingGemma2TextModel`, 413 tensors):
    - Constructor / `model_config` keys & defaults: `vocab_size=262144`, `dim=512`, `embedding_dim=768`, `depth=24`,
      `intermediate_size=2048`, `num_heads=4`, `sliding_head_dim=256`, `sliding_num_kv_heads=2`, `full_head_dim=512`,
      `full_num_kv_heads=1`, `full_attention_interval=6`, `sliding_window=512`, `sliding_rope_theta=10_000.0`,
      `full_rope_theta=1_000_000.0`, `ple_dim=512`, `rms_norm_eps=1e-6`, `pad_token_id=0`,
      `mrl_dims=(128, 256, 512, 768)`, `sliding_window_block_size=256`, `full_attention_chunk_size=512`.
    - PyTree & bias flags: `token_embedding`, `ple = tagged("embedding", "embedding.token")` (`proj`
      `Linear(dim -> depth * ple_dim, use_bias=False)` scaled by `dim ** -0.5` with no `2 ** -0.5` blend scale, `norm`
      `eqx.nn.RMSNorm(ple_dim, eps=rms_norm_eps)`), 24 `blocks[i]` (`norm1`, `post_attn_norm`, `norm2`, `post_mlp_norm`,
      `attn.{q,k,v,proj}` all `use_bias=False` + `q_norm`/`k_norm`/`v_norm`, `mlp.{gate,up,down}` all `use_bias=False`,
      `ple_block.{input_gate,projection}` `dim -> ple_dim -> dim` `use_bias=False` + `post_norm`, `layer_scalar`
      `buffer()` shape `(1,)` initialized to `jnp.ones((1,))`), final `norm` `eqx.nn.RMSNorm(dim)`, and
      `embedding_projection` `Linear(dim -> embedding_dim, use_bias=False)`.
    - Block equations: scaled word embeddings `embeds * jnp.asarray(self.dim ** 0.5, dtype=embeds.dtype)`;
      `h = h + post_attn_norm(attn(norm1(h), ...))`; `h = h + post_mlp_norm(mlp(norm2(h)))` with GeGLU
      `down(jax.nn.gelu(gate(h), approximate=True) * up(h))`;
      `h = h + ple_block.post_norm(ple_block.projection(jax.nn.gelu(ple_block.input_gate(h), approximate=True) * ple_i))`;
      `h = h * jax.lax.stop_gradient(layer_scalar).astype(h.dtype)`; attention/pooling per §3.
    - `truncate_embeddings(embeddings, dim, *, allowed_dims: Container[int] = (128, 256, 512, 768))`: supports 1D/ND
      arrays, validates `dim in allowed_dims` and `dim <= embeddings.shape[-1]`, slices `[..., :dim]`, and re-normalizes
      in `float32` via `l2_norm` cast back to `embeddings.dtype` (`EmbeddingGemma2TextModel` validates against its own
      `self.mrl_dims` so tiny CI models validate against their own widths).
  - `vision.py` (`@register_model("embeddinggemma2_vision_tower", modality="multimodal")` `EmbeddingGemma2VisionTower`,
    211 tensors):
    - Constructor / `model_config` keys & defaults: `dim=768`, `out_dim=512`, `depth=16`, `intermediate_size=3072`,
      `num_heads=12`, `head_dim=64`, `patch_size=16`, `pooling_kernel_size=3`, `position_embedding_size=10240`,
      `rope_theta=100.0`, `rms_norm_eps=1e-6`, `attention_chunk_size=630`, `implementation="xla"`.
    - PyTree & bias flags: `patch_embed` `Linear(3 * patch_size ** 2 -> dim, use_bias=False)`, `pos_embed`
      `(2, position_embedding_size, dim)` looked up via
      `clamped = jnp.maximum(pixel_position_ids, 0); pos_embed[0, clamped[:, 0]] + pos_embed[1, clamped[:, 1]]` and
      zeroed on `padding_positions`, 16 `blocks[i]` (`norm1`, `post_attn_norm`, `norm2`, `post_mlp_norm`,
      `attn.{q,k,v,proj}` `use_bias=False` + `q_norm`/`k_norm`/`v_norm`, `mlp.{gate,up,down}` `use_bias=False`),
      leaf-free `_has_computed_tables = True` axial 2D RoPE submodule (`@static_table def inv_freq` with
      `spatial_dim = head_dim // 2`, building paired `float32` `RotaryFactors(..., layout="split_half")` of width
      `spatial_dim` for `[pos_ids[..., 0] (x/W), pos_ids[..., 0] (x/W), pos_ids[..., 1] (y/H), pos_ids[..., 1] (y/H)]`
      and applying `apply_rotary` to `t[..., :spatial_dim]` and `t[..., spatial_dim:]`), and
      `projector = tagged("multimodal.projector")` (unscaled `eqx.nn.RMSNorm(dim)`,
      `Linear(dim -> out_dim, use_bias=False)`).
    - Entry cast via `core.layers._apply._layer_compute_dtype(self.patch_embed)`, cuDNN `scale=1.0` +
      `key_value_seq_lengths`, `"xla"` `chunked_attention(..., chunk_size=self.attention_chunk_size)`, `O(N)`
      scatter-add spatial pooler validating `N_patches % (pooling_kernel_size ** 2) == 0` and scaling by
      `(self.dim ** 0.5) / (self.pooling_kernel_size ** 2)` cast back to `inputs_embeds.dtype` before `projector`,
      `default_feature_spec()`, and `O(N)` sentinel-scatter `soft_token_mask` per §3.
  - `audio.py` (`@register_model("embeddinggemma2_audio_tower", modality="multimodal")` `EmbeddingGemma2AudioTower`, 752
    tensors):
    - Constructor / `model_config` keys & defaults: `num_mel_bins=128`, `subsampling_conv_channels=(128, 32)`,
      `dim=1024`, `output_proj_dims=1536`, `out_dim=512`, `depth=12`, `num_heads=8`, `ffn_mult=4`,
      `residual_weight=0.5`, `conv_kernel_size=5`, `attention_chunk_size=12`, `attention_context_left=13`,
      `attention_context_right=0`, `attention_logit_cap=50.0`, `gradient_clipping=1e10`, `rms_norm_eps=1e-6`.
    - `ClippableLinear`: wraps bias-free `eqx.nn.Linear` + 4 scalar `()` `buffer()` bounds (`input_min`, `input_max`,
      `output_min`, `output_max`), `__call__(self, x, *, key=None, inference=None)` dispatching via
      `_call_vector_module`, `_needs_key` delegation.
    - `AudioSubsampleConvStem` (`tagged("embedding", "embedding.stem")`, 5 tensors): entry cast via
      `_layer_compute_dtype(self.layer0.conv)`, `layer0.{conv,norm}` and `layer1.{conv,norm}` (`use_bias=False` `Conv2d`
      \+ bias-free `eqx.nn.LayerNorm(eps=rms_norm_eps)`), `(C, T'', F'') -> (T'', F'', C)` flatten with
      `F'' = ((num_mel_bins + 1) // 2 + 1) // 2`, and bias-free `input_proj(F'' * subsampling_conv_channels[1] -> dim)`.
    - Leaf-free `_has_computed_tables = True` relative-position submodule computing `(context_size // 2 + 1, dim)`
      (`(13, 1024)`) via `@static_table`: `num_t = dim // 2`,
      `inv_timescales = jnp.exp(jnp.arange(num_t, dtype=jnp.float32) * (-math.log(10000.0) / max(num_t - 1, 1)))`,
      `positions = jnp.arange(context_size // 2, -1, -1, dtype=jnp.float32)[:, None]`,
      `jnp.concatenate([jnp.sin(positions * inv_timescales), jnp.cos(positions * inv_timescales)], axis=-1)`.
    - 12 USM Conformer `blocks[i]` (62 tensors/block = 744 tensors): **all 10** block linears are `ClippableLinear`
      wrapping bias-free `eqx.nn.Linear`s (`ffn1.{fc1,fc2}`, `ffn2.{fc1,fc2}`, `attn.{q,k,v,proj}`,
      `lconv.{linear_start,linear_end}`, 50 tensors/block) + 9 `eqx.nn.RMSNorm(dim, eps=rms_norm_eps)`
      (`ffn1.{pre_norm,post_norm}`, `ffn2.{pre_norm,post_norm}`, `pre_attn_norm`, `post_attn_norm`,
      `lconv.{pre_norm,conv_norm}`, `out_norm`) + 1 bias-free `lconv.depthwise_conv` (named `depthwise_conv` to match
      `core/tags.py:336` `"conv.depthwise"`, causal `padding=((conv_kernel_size - 1, 0),)`, `groups=dim`) + 1 bias-free
      `attn.relative_k_proj` + 1 `attn.per_dim_scale` `(head_dim,)` (`(128,)`).
    - Block equations: clamp `c = min(gradient_clipping, jnp.finfo(x.dtype).max)` applied before
      `ffn1/2.{pre_norm,post_norm}`, `pre_attn_norm`, `post_attn_norm`, `lconv.conv_norm`, and `out_norm`; `ffn`
      (`dim -> ffn_mult * dim -> dim`, `silu`, `residual_weight` `0.5` scaling); `lconv`
      (`linear_start: dim -> 2 * dim`, GLU `a * jax.nn.sigmoid(b)`, causal `depthwise_conv`, `conv_norm(clip(h))`,
      `silu`, `linear_end: dim -> dim`, `+ residual`); chunked relative attention in `float32`
      (`q = q_proj(x) * q_scale * jax.nn.softplus(per_dim_scale)`, `k = k_proj(x) * k_scale`, `v = v_proj(x)`, blocked
      `(num_blocks, chunk_size, H, D)` vs. overlapping `(num_blocks, context_size, H, D)` windows,
      `matrix_ac + _rel_shift(matrix_bd)` -> `softcap * tanh(logits / softcap)` with direct `O(24 * A_out)` 1D-index
      boolean `blocked_allowed` mask passed to `jax.nn.softmax(logits, axis=-1, where=blocked_allowed)` -> `@ v_ctx` ->
      slice `[:A_out]` -> cast to `x.dtype` -> `proj`).
    - Biased `output_proj(dim -> output_proj_dims, use_bias=True)` (2 tensors),
      `projector = tagged("multimodal.projector")` (unscaled `eqx.nn.RMSNorm(output_proj_dims)`,
      `Linear(output_proj_dims -> out_dim, use_bias=False)`, 1 tensor), `default_feature_spec()`, and
      `soft_token_mask(audio_mask) = audio_mask[::2][::2]` (`((T + 1) // 2 + 1) // 2`).
  - `model.py` (`@register_model("embeddinggemma2", modality="multimodal")` `EmbeddingGemma2` & `embeddinggemma2(...)`):
    - Constructor / `model_config` keys & defaults: `text_config: dict[str, Any] | None = None`,
      `vision_config: dict[str, Any] | None = None`, `audio_config: dict[str, Any] | None = None`,
      `image_token_id: int = 258880`, `audio_token_id: int = 258881`, `video_token_id: int = 258884`,
      `pad_token_id: int = 0` (plus `key`), with `model_config` deriving live dicts from attached towers (`None` for
      unloaded towers).
    - `tagged` tower fields, `modalities`, `default_feature_spec()`, 6 public forward methods (`__call__`, `features`,
      `encode_text`, `encode_vision`, `encode_audio`, `encode_with_embeds`), private `_encode_vision_frames`, per-item
      PRNG key splitting across `I`/`F`/`A`, `O(M)` masked compaction + prefix-sum splicing per §3, static `jnp.float16`
      and missing-tower `ValueError` guards, and single public factory `embeddinggemma2(...)` (normalizing `modalities`
      to canonical `("text", "vision", "audio")` subset order, pre-fetch override guard, `_load_built_components`,
      `eqx.tree_at(..., is_leaf=lambda x: x is None)`, single-device / replicated `NamedSharding` `device=` placement).
  - Rationale: implements EmbeddingGemma 2 with single-tensor subtower conformance, bounded activation memory, zero
    query-padding waste across all NaFlex vision buckets, reduced short-sequence attention FLOPs, and PEFT/Design 03
    compatibility.

##### 15. `models/_conversion.py` and `models/hub_publish.py` (Modify); `models/embeddinggemma2.py` and `models/export_embeddinggemma2_onnx.py` (Create)

- **Proposed Changes:**
  - `models/_conversion.py`: fix `to_numpy` for PyTorch `bfloat16` (`uint16` -> `ml_dtypes.bfloat16`) and add optional
    `input_spec: dict[str, Any] | None = None` to `save_converted` (explicit `input_spec` overrides catalog lookup when
    not `None`, else falls back to `meristax.catalog`).
  - `models/hub_publish.py`: add `composite_factory: str | None = None` to `Repository` (`L135-143`), allow
    `"composite_factory"` in `_check_keys` (`L302`), validate `"module:attr"` format (permitted only with `components`)
    in `load_catalog` (`L310-316`), forward it in `render_model_card` (`L478`), use comma-and joining for 3+ components
    at `L465-468`, and in `_usage` (`L932-966`) emit `from {module} import {fn}` + `model = {fn}(pretrained=True)` under
    `# Build the architecture...` while keeping per-subfolder `meristax.from_pretrained("{repo_id}", subfolder="{sub}")`
    lines under `# Or read the architecture from config.json.` (passing `ast.parse`, `_snippet_imports_resolve`, and
    `tests/test_hub_manifest.py:519-525`); keep `_inputs`'s existing JSON fallback untouched.
  - `models/embeddinggemma2.py`: strict 1,376-tensor native `bfloat16` converter staging
    `<staging>/embeddinggemma2_text/` (copying upstream `tokenizer.json` byte-identically and writing
    `config.json["input_spec"]`), `<staging>/embeddinggemma2_vision_tower/`, and
    `<staging>/embeddinggemma2_audio_tower/`, plus pinned `tests/data/embeddinggemma2_reference.npz` parity fixture
    generator (`--references-only`, storing pre-tokenized IDs, image/audio/video inputs, `f32_*` upstream `float32`
    outputs, and `bf16_*` upstream `bfloat16` outputs losslessly widened to standard NumPy `float32` for pure-NumPy
    `models/validate_references.py` `allow_pickle=False` compatibility).
  - `models/export_embeddinggemma2_onnx.py`: opset-18 `float32` ONNX exporter CLI with flags `--source` (default
    `"RhizomeResearch/embeddinggemma-2"`, Hub repo or local directory), `--revision` (optional), `--modalities` (default
    `"text,vision,audio"`), `--output-dir` (required), `--batch-size` (default `"1"`, accepting any positive integer or
    `"dynamic"` for symbolic `"B"`), `--text-len` (default `512`), `--vision-budget` (default `280`), `--audio-frames`
    (default `512`), `--truncate-dim` (optional `{128, 256, 512, 768}`, applied inside the exported wrapper), and
    `--verify-ort`. Emits:
    - `vision_encoder.onnx`: `(pixel_values, pixel_position_ids) -> (vision_embeds,)`
    - `audio_encoder.onnx`: `(audio_features, audio_mask) -> (audio_embeds,)`
    - `text_fusion.onnx`:
      `(input_ids, attention_mask, [vision_embeds, vision_mask, video_embeds, video_mask when "vision" is active], [audio_embeds, audio_mask when "audio" is active]) -> (embeddings,)`
      (or `text_model.onnx`: `(input_ids, attention_mask) -> (embeddings,)` for `--modalities text`).
    - Fails fast on `"cudnn"` attention, quantized leaves (via
      `meristax.core._quantize.{has_quantized_nodes,has_unwrapped_quantized_nodes,is_resolution_wrapper}`, covering
      `QArray`, `FakeQuantized`, `_FixedCodes`, and `_ResolvedLayer` without importing `lignax`), and symbolic `"B"`
      export errors (if `--batch-size dynamic` hits `jax2onnx 0.19.0`'s symbolic `lax.pad`
      `InconclusiveDimensionOperation`, raises an actionable `RuntimeError` chaining the original exception and
      directing the caller to pass an explicit integer `--batch-size`, never silently downgrading a dynamic request to
      `batch=1`); writes ONNX external data when a serialized graph exceeds `2 GiB`.
  - Rationale: keeps conversion, publishing, and ONNX export scripted under `models/` without coupling `src/meristax/`
    to external schemas or adding silent fallbacks.

#### Stage C: Hub Publication and Manifest Pinning

##### 16. `LICENSES/pretrained/embeddinggemma2-Apache-2.0.txt` (Create); `LICENSES/pretrained/README.md`, `pyproject.toml`, `models/huggingface/repositories.toml`, and `src/meristax/_hub_manifest.json` (Modify)

- **Proposed Changes:** Add Apache 2.0 license snapshot, index row (`Count = 3`), and alphabetical
  `"LICENSES/pretrained/embeddinggemma2-Apache-2.0.txt"` entry in `pyproject.toml:project.license-files` (between
  `dinov3-License.md` and `eupe-...`); in `models/huggingface/repositories.toml`, add `[collections]` entry
  `"Multimodal (EmbeddingGemma 2)"` (collection description `<= 150` chars), `[families.embeddinggemma2]` (`collection`,
  `pipeline_tag = "feature-extraction"`, `tags`, `usage` showing selective `modalities=("text",)`),
  `[repositories.embeddinggemma-2]` (`composite_factory = "meristax.multimodal.models:embeddinggemma2"`), and
  `[tokenizers.embeddinggemma2]`; publish via
  `MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/converted --expected-user <hf-user> --only embeddinggemma-2 --collections`
  to update `_hub_manifest.json` and sync the new Hub collection. `models/prefetch_reference_checkpoints.py` needs no
  code change: recording `"identifier": "embeddinggemma2_text"` and
  `"additional_identifiers": ["embeddinggemma2_vision_tower", "embeddinggemma2_audio_tower"]` in
  `tests/data/reference_provenance.json` makes `reference_variants()` prefetch all three subfolders automatically
  (fixtures store pre-tokenized IDs). Rationale: pins ungated Apache 2.0 checkpoints and tokenizer digests.

#### Cross-Stage Tests, Fixtures, Documentation, and `EGM.md` Sync

##### 17. Tests and Fixtures (Partitioned by Stage)

- **Stage A:**
  - *Create:* `tests/data/tiny_sentencepiece.json` (deleting `tests/data/tiny_sentencepiece.model`) and pre-cutover
    `tests/data/ast_resampling_reference.npz` (`8, 22.05, 44.1, 48 kHz -> 16 kHz` generated via
    `models/audio_preprocessing.py --resampling-reference --output-dir tests/data` before removing `audio`).
  - *Modify:* `tests/support/optional.py` (`require_extra(module: str, extra: str | tuple[str, ...])` checking
    membership when `extra` is a tuple); `tests/test_optional_dependencies.py` (remove
    `_require_clip`/`_require_tensorflow_text`, test `_require_tokenizers`); `tests/audio/test_io.py` (drop
    `require_extra("torchaudio", "audio")`, delete `test_missing_audio_extra_has_actionable_error` at `L127-145`, test
    pure-NumPy fbank/resampler and `wave.Error -> ValueError`); `tests/audio/test_preprocessing_parity.py` (remove
    `require_extra("torchaudio", "audio")`, assert pure-NumPy AST fbank/logits within `atol = 5e-4, rtol = 0` and
    multi-rate resampling against `ast_resampling_reference.npz` within `atol = 1e-4, rtol = 0`);
    `tests/language/test_tokenizers.py` (gate on `require_extra("tokenizers", ("tokenizers", "multimodal"))`,
    `tiny_sentencepiece.json`, pre-download extra check, `<unk>` ID `0` valid mask, and binary `.model -> ValueError`);
    `tests/vision/test_io.py:53,70` (update `require_extra("PIL.Image", ("extras", "multimodal"))` so
    `test:extra:multimodal` enforces Pillow); `tests/vision/test_sam3_reference.py:143-144` (gate on `tokenizers`
    instead of `ftfy`/`regex`); `tests/cases/model_variant_cases.py` (register `_TIPS_TEXT_REGISTRY`);
    `tests/test_model_variant_inventory.py:27` (`assert missing == set()`); `tests/cases/pretrained_cases.py:154`
    (attach `tips_vits14_hr_text`); `tests/test_pretrained_coverage.py:81-82` (remove `factory is None` exception);
    `tests/test_hub_manifest.py:156,447,460,526,724-741` (`tokenizer.json` and `tips_*_text` factories); and
    `tests/data/reference_provenance.json` (AST `intermediate_tolerance = 5e-4`, `ast_resampling_reference.npz` with
    `"generator": "models/audio_preprocessing.py --resampling-reference"` and
    `"upstream": {"repository": "pytorch/audio", "revision": "<torchaudio.__version__>", "checkpoint": "torchaudio.functional.resample:sinc_interp_hann"}`,
    drop stale `--extra audio` command text).
- **Stage B:**
  - *Create:* `tests/multimodal/__init__.py`, `tests/multimodal/test_import_firewall.py`,
    `tests/multimodal/test_preprocessing.py` (gating `tokenizers` via
    `require_extra("tokenizers", ("tokenizers", "multimodal"))` and `PIL` via
    `require_extra("PIL", ("extras", "multimodal"))`), and `tests/multimodal/test_embeddinggemma2.py` covering:
    - core numerics/parity (`jit`/`vmap`/`grad`, dense vs. block-local sliding-window crossover, `inference is False`
      chunk/frame remat gradients, `O(N)` scatter-add vs. `one_hot` 3×3 pooling, `uint8` vs. `[0, 1]` float vision,
      out-of-the-box `float32` audio STFT on `bfloat16` model via `_layer_compute_dtype`, `O(M)` masked compaction +
      prefix-sum splicing across `<video> ... <image>` and video+audio, MRL + zero-vector finite `bfloat16` gradients);
    - checkpoint/factory/precision guards (`jnp.float16` rejection, pre-allocation cumulative `CheckpointLimits` +
      combined `max_shard_count`, pre-fetch override guard, `model.model_config` `save_model`/`from_pretrained`
      round-trip, `with_attention_implementation(..., "cudnn")` vision-only `scale=1.0` + `key_value_seq_lengths` and
      `head_dim` guards);
    - finetune/PEFT/quantization/FeatureSpec (`depth_scope` LLRD, LoRA+-safe and `quant_scale`/`quant_zero_point`
      uniform-LR scoping, `partial_ft_last_k_blocks` integer & `"one_third"`, `partial_unfreeze`, `masks.py`
      `partial`/`surgical`, `make_linear_probe` preserving `embedding_projection`, `ClippableLinear` plain/PEFT-dropout/
      `mxq.weight_plan`/`mxq.call_resolved(..., checkpoint=True)`/`mxq.prepare_fixed_codes` + `save_model`/
      `from_pretrained` round-trip, `default_feature_spec()` on composite and subtowers, dotted
      `mask_field="inputs.attention_mask"` + `mask_polarity="valid"` probes).
  - *Modify:* `tests/core/{test_attention,test_norm,test_apply}.py` (direct unit tests for `chunked_attention`,
    `_fused_attention(..., scale=...)` + `head_dim` guard ordering, `rms_norm`, `_call_vector_module`, and
    `_layer_compute_dtype` across plain, PEFT, `QArray`, `FakeQuantized`, `_FixedCodes`, and `_ResolvedLayer`);
    `tests/test_optional_dependencies.py` (missing-Pillow `preprocess_image` naming `meristax[multimodal]`);
    `tests/cases/model_cases.py` (widen `ModelInvocation.args: tuple[Any, ...]` at `L46` and `extract_features`'s
    `*args: Any` at `L759`, **append** `embeddinggemma2`, `embeddinggemma2_vision_tower`, and
    `embeddinggemma2_audio_tower` at the end of `MODEL_CASES` to preserve existing `jr.PRNGKey(100 + index)` seeds, add
    `"embeddinggemma2"` to `TRANSFORM_CASES`); `tests/data/model_output_references.json` and
    `tests/data/model_structure_signatures.json` (regenerated); `tests/test_checkpoint_signature_stability.py` (3 tiny
    builders); `tests/test_reference_data.py` (3 `_OPERATOR_WEIGHTS` entries);
    `tests/finetune/test_feature_spec_model_coverage.py:98-100` (`jax.tree.map` batching);
    `tests/interop/test_onnx_export.py:113-159` (`jax.tree.flatten`/`treedef.unflatten`, `input_names` over
    `len(flat_args)`, modular seams `encode_vision`, `encode_audio`, `encode_with_embeds` with masks, `encode_text` with
    scaled-down `chunk_size`/`sliding_window`, zero `remat2`, `"cudnn"` rejection); and
    `tests/test_distribution.py:161-176` (`"meristax.multimodal"` wheel import check preserving `huggingface_hub` and
    `lignax` import isolation).
- **Stage C:**
  - *Create:* `tests/data/embeddinggemma2_reference.npz`.
  - *Modify:* `tests/data/reference_provenance.json` (`embeddinggemma2_reference.npz` with
    `"identifier": "embeddinggemma2_text"`,
    `"additional_identifiers": ["embeddinggemma2_vision_tower", "embeddinggemma2_audio_tower"]`, `"tolerance": 1e-4` for
    `f32_*` outputs evaluated with strict `<`, and `"bfloat16_tolerance": 5e-3` for `bf16_*` outputs);
    `tests/cases/pretrained_cases.py` (`PRETRAINED_FAMILY_PREFIXES` and `PRETRAINED_PATH_CASES` with
    `conversion_path = "huggingface-multimodal"`); `tests/cases/reference_cases.py` (`ReferenceCase` evaluator);
    `tests/test_reference_parity.py:97-108` (family set plus dedicated `@pytest.mark.reference_parity` test reading
    `"bfloat16_tolerance"`, casting JAX `bfloat16` outputs to `float32`, and asserting `MAE < 5e-3`, cosine `>= 0.999`,
    and selective-loading `np.array_equal` vs. full model); `tests/test_pretrained_coverage.py:52-70`
    (`"huggingface-multimodal"`); `tests/test_model_variant_inventory.py` (validate composite component variants via
    `CATALOG` `composite_factory`); `tests/test_hub_manifest.py` (`_modality` checking `family == "embeddinggemma2"` ->
    `"multimodal"` **before** `variant.endswith("_text")` at `L95-101`, staging `embeddinggemma2_text/tokenizer.json`,
    counts `130`/`139`, multi-component set, and `composite_factory` snippet assertions);
    `tests/test_distribution.py:15-33` (alphabetical `EXPECTED_LICENSE_FILES` entry); and
    `tests/test_package_metadata.py:58-68`.

##### 18. User Documentation and Per-Directory `EGM.md` Contracts (Partitioned by Stage)

- **Stage A:** Update `docs/audio.md`, `docs/audio_preprocessing.md` (replace the TorchAudio `[audio]` extra rationale
  and `--extra audio` commands with pure-NumPy Kaldi/sinc preprocessing), `docs/testing.md` (update
  `--extra audio --extra clip` at `L80` to `--extra multimodal` and the TIPS inventory test name at `L47`),
  `tests/data/README.md` (`L19-24` pure-NumPy AST preprocessing and `ast_resampling_reference.npz`), `docs/language.md`,
  `docs/sam3.md`, `docs/pretrained.md` (add `tips_*_text` factories), `docs/migration-v3.md`, `docs/stability.md`,
  `docs/getting-started.md`, `README.md`, and `EGM.md` under `src/meristax/`, `src/meristax/audio/`,
  `src/meristax/language/`, and `src/meristax/vision/models/sam3/` (including updating `docs-test:requires=...` fences
  to `tokenizers` / untagged offline AST).
- **Stage B:** Create `docs/multimodal.md` and `EGM.md` under `src/meristax/multimodal/`,
  `src/meristax/multimodal/models/`, and `src/meristax/multimodal/models/embeddinggemma2/`; update `docs/index.md`,
  `docs/export.md`, `docs/precision.md`, `docs/testing.md` (multimodal suites), `docs/finetuning/feature_specs.md`
  (`L166-169, 196-206` for `mask_polarity`, dotted `mask_field`, and multimodal families),
  `docs/finetuning/partial_full.md` (`L87-88` per-`depth_scope` trailing norms), `docs/finetuning/llrd.md` (tower-scoped
  prefixes), `docs/finetuning/api/{configs-plans,selectors-tags}.md` (plus `heads-pooling.md`/`recipes-profiles.md` if
  docstrings change), `docs/designs/SITEMAP.md`, and `EGM.md` under `src/meristax/`, `src/meristax/core/`,
  `src/meristax/core/layers/` (updating `EGM.md:238` for `head_dim` validation), `src/meristax/vision/layers/`,
  `src/meristax/vision/models/sam3/`, `src/meristax/finetune/`, and `src/meristax/finetune/peft/`.
- **Stage C:** Update `docs/pretrained.md` (listing `` `embeddinggemma2_text` ``, `` `embeddinggemma2_vision_tower` ``,
  and `` `embeddinggemma2_audio_tower` `` for `tests/test_catalog.py:271-275`), `README.md`, and `docs/multimodal.md`
  with final published Hub examples.

### Verification Plan

All Python commands run inside the repository's `devenv` shell (`devenv shell -- uv run ...`; see `AGENTS.md`):

- **Stage A verification:**
  - *Step 1 — Pre-cutover generation & reference parity (Python 3.12 before removing `[audio]`/`[language]`):*
    - Convert TIPS `tokenizer.json` and `tests/data/tiny_sentencepiece.json`:
      `devenv shell -- uv run --with tensorflow-text --with sentencepiece --with protobuf --with tokenizers --with "transformers>=5.18.0" python models/tips_text.py --convert-tokenizer --tokenizer <cached_spm.model> --output artifact-staging/tips_stage/tips_vitb14_hr_text/tokenizer.json && devenv shell -- uv run --with tensorflow-text --with sentencepiece --with protobuf --with tokenizers --with "transformers>=5.18.0" python models/tips_text.py --convert-tokenizer --tokenizer tests/data/tiny_sentencepiece.model --expected-sha256 <tiny_spm_sha256> --output tests/data/tiny_sentencepiece.json`
    - Generate `tests/data/ast_resampling_reference.npz`:
      `devenv shell -- uv run --extra audio python models/audio_preprocessing.py --resampling-reference --output-dir tests/data`
    - Verify existing `reference_parity` under `transformers>=5.18.0`:
      `MERISTAX_REQUIRE_REFERENCE_CACHE=1 devenv shell -- uv run --group reference --with "transformers>=5.18.0" --extra audio --extra clip pytest -m reference_parity tests/test_reference_parity.py tests/audio/test_preprocessing_parity.py tests/vision/test_sam3_reference.py -q`
  - *Step 2 — Cutover edits & TIPS Hub publish (after landing Stage A code, `repositories.toml`, `pyproject.toml`,
    `uv.lock`, `.gitlab-ci.yml`, and docs):*
    - Stage strictly `config.json` and `model.safetensors` for `tips_vitb14_hr` and `tips_vitb14_hr_text` alongside
      `tokenizer.json`, preview the card, publish, and clean up staging:
      `devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/tips_stage --only tips-vitb14-hr --dry-run && MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/tips_stage --expected-user <hf-user> --only tips-vitb14-hr && rm -rf artifact-staging/tips_stage`
  - *Step 3 — Post-cutover verification:*
    - Base environment (offline & optional-extra guards):
      `devenv shell -- uv run pytest tests/audio/ tests/language/ tests/test_optional_dependencies.py tests/test_model_variant_inventory.py tests/test_pretrained_coverage.py tests/test_reference_data.py tests/test_docs_snippets.py tests/test_hub_manifest.py -q`
    - Optional extras (`[tokenizers]` and `[multimodal]`) and lowest-direct resolution:
      `MERISTAX_TEST_OPTIONAL_EXTRA=tokenizers devenv shell -- uv run --extra tokenizers pytest tests/language/test_tokenizers.py -q && MERISTAX_TEST_OPTIONAL_EXTRA=multimodal devenv shell -- uv run --extra multimodal pytest tests/language/test_tokenizers.py tests/vision/test_io.py -q && devenv shell -- uv run --extra tokenizers pytest -m reference_parity tests/vision/test_sam3_reference.py::test_exemplar_placeholder_text_gives_the_reference_token_ids -q && devenv shell -- uv lock --resolution lowest-direct --dry-run`
    - Lint, format, types, shards, and wheel check:
      `devenv shell -- uv run ruff check src tests examples models && devenv shell -- uv run ruff format --check src tests examples models && devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests && devenv shell -- uv run ty check src && devenv shell -- uv run python tests/ci_shards.py validate && devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -q`
- **Stage B offline verification:**
  - Regenerate goldens and finetune API docs:
    `devenv shell -- uv run python models/generate_model_contract_references.py --source-revision <reviewed-revision> --force && devenv shell -- uv run python tests/test_checkpoint_signature_stability.py && devenv shell -- uv run python docs/finetuning/generate_api_reference.py`
  - Focused offline & multimodal extra tests:
    `devenv shell -- uv run pytest tests/core/test_attention.py tests/core/test_norm.py tests/core/test_apply.py tests/multimodal/test_embeddinggemma2.py tests/multimodal/test_import_firewall.py tests/interop/test_onnx_export.py tests/interop/test_prng_free_inference.py tests/test_checkpoint_signature_stability.py tests/test_reference_data.py tests/finetune/ -q && MERISTAX_TEST_OPTIONAL_EXTRA=multimodal devenv shell -- uv run --extra multimodal pytest tests/multimodal/test_preprocessing.py -q`
  - Lint, format, types, shards, API docs sync, distribution, and full offline suite:
    `devenv shell -- uv run ruff check src tests examples models && devenv shell -- uv run ruff format --check src tests examples models && devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests && devenv shell -- uv run ty check src && devenv shell -- uv run python tests/ci_shards.py validate && devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check && devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -q && devenv shell -- uv run pytest -q`
- **Stage C conversion, Hub publish, and upstream parity (`reference` group):**
  - *Step 1 — Update `LICENSES/pretrained/`, `pyproject.toml`, and `models/huggingface/repositories.toml`, then convert
    weights and generate `tests/data/embeddinggemma2_reference.npz`:*
    `devenv shell -- uv run --group reference --extra multimodal python models/embeddinggemma2.py --output-dir artifact-staging/converted`
  - *Step 2 — Record generated SHA-256 and array schema in `tests/data/reference_provenance.json`, then validate
    provenance and preview the Hub card:*
    `devenv shell -- uv run python models/validate_references.py && devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/converted --only embeddinggemma-2 --dry-run`
  - *Step 3 — Publish, sync Hub collections, clean staging, prefetch, and run `reference_parity` + ONNX ORT
    verification:*
    `MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging artifact-staging/converted --expected-user <hf-user> --only embeddinggemma-2 --collections && rm -rf artifact-staging/converted && devenv shell -- uv run python models/prefetch_reference_checkpoints.py && MERISTAX_REQUIRE_REFERENCE_CACHE=1 devenv shell -- uv run --group dev --group reference --extra multimodal pytest -m reference_parity tests/test_reference_parity.py tests/audio/test_preprocessing_parity.py tests/vision/test_sam3_reference.py -q && devenv shell -- uv run --group dev --extra multimodal python models/export_embeddinggemma2_onnx.py --output-dir artifact-staging/onnx --verify-ort && rm -rf artifact-staging/onnx`
  - *Step 4 — Offline release-integrity & distribution gates:*
    `devenv shell -- uv run pytest tests/test_pretrained_licenses.py tests/test_pretrained_coverage.py tests/test_hub_manifest.py tests/test_model_variant_inventory.py tests/test_catalog.py tests/test_package_metadata.py tests/test_docs_snippets.py -q && devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -q && devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
- **Parity bars:**
  - *EmbeddingGemma 2:* `float32` text, image, audio, video, and MRL outputs `MAE < 1e-4` (`f32_*` keys via
    `tests/test_reference_parity.py`); native `bfloat16` cosine similarity `>= 0.999` and `MAE < 5e-3` (`bf16_*` keys
    losslessly widened to `float32`, pinned under `"bfloat16_tolerance": 5e-3` in `reference_provenance.json` and
    checked by the dedicated `@pytest.mark.reference_parity` test); selective-loading bitwise equality
    (`np.array_equal`) vs. full model on shared-modality inputs; modular ONNX graphs pass `onnx.checker.check_model`,
    contain zero `remat2` ops, and match JAX `float32` outputs on ORT CPU within `atol = 1e-4, rtol = 0` (and
    `rtol = 1e-4, atol = 1e-5` in tiny `tests/interop/test_onnx_export.py` cases).
  - *AST:* pure-NumPy fbank and end-to-end AST logits match pinned upstream references within `atol = 5e-4, rtol = 0`;
    multi-rate resampling (`8, 22.05, 44.1, 48 kHz -> 16 kHz`) matches `tests/data/ast_resampling_reference.npz` within
    `atol = 1e-4, rtol = 0`.
  - *Tokenizers:* SAM 3.1 `ClipBpeTokenizer` matches `clip_tokenizer_reference.json` and `sam31_image_reference.npz`
    identically (`np.array_equal`, excluding `ftfy` mojibake repair); TIPS Rust `SentencePieceTokenizer` matches
    `tensorflow_text.SentencepieceTokenizer` token IDs and padding masks identically (`np.array_equal`) on the
    conversion parity corpus and `tiny_sentencepiece.json`.

______________________________________________________________________

*Drafted with EGM*
