# meristax.multimodal.models.embeddinggemma2

## Overview

Pure-JAX Equinox implementation of EmbeddingGemma 2: a 24-layer bidirectional Gemma 4 text backbone with projection-only
Per-Layer Embeddings (PLE), a 16-layer variable-aspect (NaFlex) vision tower with `O(N)` spatial 3×3 pooling, a 12-layer
Universal Speech Model (USM) Conformer audio tower with `ClippableLinear` buffers, a composite `EmbeddingGemma2` module
with `O(M)` masked soft-token compaction and prefix-sum splicing, and a single selective-loading factory
`embeddinggemma2(...)`.

## Interface

- `EmbeddingGemma2(text_config=None, vision_config=None, audio_config=None, *, image_token_id=258880, audio_token_id=258881, video_token_id=258884, pad_token_id=0, key)`
  \[model.py:EmbeddingGemma2\]: registered as `"embeddinggemma2"` with `modality="multimodal"`.
  - Fields: `text_model` (`tagged("multimodal.text")`), `vision_tower` (`tagged("multimodal.vision", default=None)`),
    `audio_tower` (`tagged("multimodal.audio", default=None)`).
  - Properties: `modalities -> tuple[str, ...]`, `model_config -> dict[str, Any]` (derived dynamically from attached
    towers). `default_feature_spec()` returns `FeatureSpec("__call__", "BC", "all", None)`.
  - Endpoints (all unbatched, taking `checkpoint: bool = False`, `key: PRNGKeyArray | None = None`,
    `inference: bool | None = None`):
    - `__call__(inputs, *, truncate_dim=None, frame_chunk_size=None, ...) -> (D,)`: L2-normalized embedding.
    - `features(inputs, *, frame_chunk_size=None, ...) -> (L, embedding_dim)`: projected token features.
    - `encode_text(input_ids, attention_mask, *, truncate_dim=None, ...) -> (D,)`.
    - `encode_vision(pixel_values, pixel_position_ids, ...) -> (S_max, dim)`.
    - `encode_audio(audio_features, audio_mask, ...) -> (A_out, dim)`.
    - `encode_with_embeds(input_ids, attention_mask, vision_embeds=None, video_embeds=None, audio_embeds=None, *, vision_mask=None, video_mask=None, audio_mask=None, truncate_dim=None, ...) -> (D,)`.
- `embeddinggemma2(pretrained=False, *, modalities=("text", "vision", "audio"), inference_mode=True, key=None, dtype=None, device=None, verify=None, revision=None, limits=None, **overrides) -> EmbeddingGemma2`
  \[model.py:embeddinggemma2\]: single public factory supporting selective modality loading over per-component Hub
  subfolders (`embeddinggemma2_text`, `embeddinggemma2_vision_tower`, `embeddinggemma2_audio_tower`).
- `EmbeddingGemma2VisionTower(...)` \[vision.py:EmbeddingGemma2VisionTower\]: registered as
  `"embeddinggemma2_vision_tower"` (`modality="multimodal"`); single-tensor `(S_max, out_dim)` forward,
  `default_feature_spec()` returning `FeatureSpec("__call__", "BTC", "all", None)`, weight-free `soft_token_mask`, and
  `VisionAxialRotaryEmbedding` (`_has_computed_tables = True`, `@static_table`).
- `EmbeddingGemma2AudioTower(...)` \[audio.py:EmbeddingGemma2AudioTower\]: registered as `"embeddinggemma2_audio_tower"`
  (`modality="multimodal"`); single-tensor `(A_out, out_dim)` forward, `default_feature_spec()` returning
  `FeatureSpec("__call__", "BTC", "all", None)`, weight-free `soft_token_mask`, `ClippableLinear` (`buffer()` bounds,
  `_act_quant_target_attr = "linear"`, `_call_batched`, `_call_vector_module`, and `_needs_key`), `AudioFeedForward` /
  `AudioLightConv1d` (implementing `_one_sided_input_children()` returning `("fc2",)` and `("linear_end",)`),
  `AudioSubsampleConvStem` (`tagged("embedding", "embedding.stem")`, `_one_sided_input_children()` returning
  `("input_proj",)`), and `AudioRelPositionalEncoding` (`_has_computed_tables = True`, `@static_table`).
- `EmbeddingGemma2TextModel(...)` and `truncate_embeddings(embeddings, dim, *, allowed_dims=(128, 256, 512, 768))`
  [text.py:EmbeddingGemma2TextModel, text.py:truncate_embeddings].
- `TextBlock` and `VisionBlock` expose their token and patch validity to reconstruction via `_quant_output_mask`.
  Preserve the output's token order and the singleton channel axis. `AudioBlock` already receives `valid_mask` at the
  subsampled resolution.
- `TextMLP` and `VisionMLP` declare `_quant_scale_bridges()` from `up` to `down`, so that scale migration in
  `meristax.quantize` can move scales between them; `gate` feeds the activation and is left out \[text.py:TextMLP,
  vision.py:VisionMLP\].

## Invariants

- Text projections and attention observers use the valid token rows, including local sliding windows and full-attention
  chunks [text.py:TextAttention]. Vision propagates valid patches before pooling and nonempty spatial cells afterward
  [vision.py:EmbeddingGemma2VisionTower]. Audio decimates the frame mask at each stride, pads blocked context and query
  ranges separately and passes observer validity through `ClippableLinear` [audio.py:AudioAttention]
  [audio.py:AudioSubsampleConvStem]. These masks do not change forward values.

- Every module rejects `jnp.float16` parameters and inputs (`ValueError`), validates `checkpoint: bool` and
  `inference: bool | None` (`TypeError`), and shares `jax.lax.map` frame/audio chunking with `inference is False`
  per-item rematerialization \[text.py:\_check_not_float16, text.py:\_check_checkpoint_flag,
  text.py:\_check_inference_flag, model.py:embeddinggemma2, model.py:EmbeddingGemma2.\_map_media_items\].

- All norms reuse `eqx.nn.RMSNorm` (via `rms_norm`) and bias-free `eqx.nn.LayerNorm` (via `layer_norm`) in `float32`;
  pooled MRL slicing happens before `float32` L2 normalization (`l2_norm`), yielding finite forward outputs and
  gradients on zero / all-masked inputs [text.py:\_l2_normalize_fp32]. In `pool_and_normalize`, select valid rows before
  summing in FP32. Padded rows contribute neither values nor gradients even when their features are nonfinite.

- Text sliding layers dispatch statically at trace time between direct banded attention
  (`L * L <= ceil(L / Bq) * Bq * (Bq + 2W)`) and `O(L * (Bq + 2W))` block-local sliding-window attention with
  `inference is False` chunk rematerialization; full layers use `chunked_attention`. Both `TextAttention` and
  `VisionAttention` declare `act_quant: AttentionActQuant | None` (initialized to `None`), forward it to
  `chunked_attention` / `_block_local_sliding_attention` (quantizing `q`/`k`/`v` before padding, masking padded tail
  rows when `pad_right > 0`, passing concrete `n_group = (q_heads * seq_len * win_len) // raw_scale.size`, and
  preserving string-identical StableHLO when `act_quant is None`), and reject `cudnn` with active `act_quant`
  [text.py:TextAttention, text.py:\_block_local_sliding_attention, vision.py:VisionAttention].

- `AudioAttention` declares the same `act_quant` field: `q`, `k`, `v` are quantized after blocking and context
  extraction, `q` once for both the content and the relative-position product, and the weights after the masked softmax
  with the allowed-context mask as `valid_mask`. `_product_operand_children()` returns `("relative_k_proj",)`, so
  `activation_plan(..., include_qkv_inputs=True)` adds `relative_k_proj.output_quantizer` and the projected position
  table reaches the relative-position product quantized [audio.py:AudioAttention].

- Only `VisionAttention` carries an `implementation` field, so `with_attention_implementation(model, "cudnn")` switches
  the vision tower only (using `scale=1.0`, 4-byte `key_value_seq_lengths`, and per-block padded-token zeroing) while
  text and audio remain on `"xla"` [vision.py:VisionAttention].

- Vision pooling maps unique valid `(x, y)` coordinates to fixed slots within each spatial cell. Only integer indices
  are scattered. Summing the gathered patches in spatial order in `float32` avoids GPU atomic rounding differences
  during rematerialization. Padding contributes zero and the divisor stays `pooling_kernel_size**2`
  [vision.py:EmbeddingGemma2VisionTower.\_pool_indices, vision.py:EmbeddingGemma2VisionTower.\_pool].

- The second convolution uses `mask[::2]`. The stem output and `soft_token_mask` take a single `mask[::4]` slice of the
  original mask for CUDA backward compilation [audio.py:\_subsample_mask].

- Vision and audio tower entries cast inputs to `_layer_compute_dtype(...)` so default `uint8` images and `float32`
  audio STFT features run on native `bfloat16`, PEFT-wrapped, and Design 03 quantized models without mixed-dtype
  failures \[vision.py:EmbeddingGemma2VisionTower.__call__, audio.py:AudioSubsampleConvStem.__call__\].

- Non-trained stored arrays (`layer_scalar`, `ClippableLinear` bounds) are declared with `buffer()` and read via
  `jax.lax.stop_gradient(...).astype(x.dtype)` [text.py:TextBlock, audio.py:ClippableLinear].

- `text_model.embedding_projection` is not tagged `"head"`, keeping it intact under `make_linear_probe`.

- `embeddinggemma2` enforces `modalities` validation (rejecting bare strings, `"video"`, subsets missing `"text"`, and
  non-pretrained `vision_config`/`audio_config` overrides contradicting `modalities`), non-pretrained loading-option
  guards, pre-fetch override guards, and cumulative pre-allocation `CheckpointLimits` through
  [../../../serialization.py:\_load_built_components] [model.py:embeddinggemma2].

## Side Effects

- Importing `model.py`, `vision.py`, or `audio.py` registers `"embeddinggemma2"`, `"embeddinggemma2_vision_tower"`, and
  `"embeddinggemma2_audio_tower"` in `meristax.registry._MODEL_REGISTRY`.
- `embeddinggemma2(pretrained=True, ...)` fetches only the requested components from `RhizomeResearch/embeddinggemma-2`
  through `meristax.serialization._load_built_components`. The `text/`, `vision/` and `audio/` checkpoints and
  `text/tokenizer.json` share one pinned commit.

## Verification

- Run:
  `devenv shell -- uv run pytest tests/multimodal/test_embeddinggemma2.py tests/interop/test_onnx_export.py -k embeddinggemma2 -q`
- After prefetching all three variants with `models/prefetch_reference_checkpoints.py`, run
  `MERISTAX_REQUIRE_REFERENCE_CACHE=1 devenv shell -- uv run pytest -n 0 -m reference_parity tests/test_reference_parity.py -k embeddinggemma2 -q`
  to compare native bfloat16 embeddings with the pinned Transformers fixture.
