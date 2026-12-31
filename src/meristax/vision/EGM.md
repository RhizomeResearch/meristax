# meristax.vision

## Overview

The vision modality contains registered image models, vision-specific layers, detection and query-segmentation training
utilities, image loading, post-processing and bounded PMT checkpoints. `__init__.py` lazily re-exports the host helpers
from `image_preprocessing.py` and `naflex.py` so data-loading workers can prepare images without initializing JAX or
Equinox. Import the model, layer, training and post-processing subpackages explicitly.

## Interface

### Subpackages

- [`detection`](./detection/EGM.md) provides box geometry, NMS, mask reconstruction and coordinate restoration.
- [`detection_training`](./detection_training/EGM.md) provides padded targets, task-aligned matching and losses.
- [`layers`](./layers/EGM.md): attention, convolution, patch, downsampling, positional-embedding,
  squeeze-and-excitation, transformer, feature pyramid, segmentation and wavelet layers. Registered families share the
  cross-registry resolver `get_layer`.
- [`models`](./models/EGM.md): registered architectures (`vit`, `convnext`, `deq`, `eomt`, `pmt`, `fastervit`,
  `iformer`, `lowformer`, `mlla`, `vssd`, `attnet`, `mobilenetv3`, `partialformer`, `reduceformer`, `shvit`, `sam3`,
  `libreyolo26`) and named preset factories, auto-exported through each module's `__all__`.
- [`query_training`](./query_training/EGM.md): JAX-native query matching, point sampling, and Mask2Former-style
  segmentation losses for EoMT and PMT outputs.

### Image preprocessing (`image_preprocessing.py`)

- `get_image_preprocessing_spec(variant)` uses the JAX-free `_libreyolo26.py` inventory shared with the factories.
  `ImagePreprocessingSpec(size, task, num_classes)` supports `to_dict`, `from_dict` and `fingerprint` for `rgb-v1`.
  `preprocess(image, *, dtype=np.float32)` takes nonempty HWC uint8 RGB input and returns
  `PreparedImage(pixels, transform)` with CHW pixels and `ImageTransform(original_size, scale, padding)`.
  `original_size` uses height, width order. `padding` uses x, y order and stores negative crop offsets for
  classification. Only classification needs Pillow from `meristax[extras]`. `ImageTransform.from_geometry` reads one
  Xylax evaluation letterbox record using the nominal isotropic scale.

### NaFlex host preprocessing (`naflex.py`, lazily re-exported by `__init__.py`)

- `NaFlexImage(patches, coords, grid_shape)`: `NamedTuple` PyTree for variable-aspect ViT patch sequences (`patches`
  `(..., N, C, ph, pw)` floating, `coords` `(..., N, 2)` int32 `(row, col)` with `(-1, -1)` padding, `grid_shape`
  `(..., 2)` int32 `(grid_h, grid_w)`), exposing `.valid_mask` (`True = valid` within `[0, grid_h) x [0, grid_w)`) and
  `.astype(dtype)` (casts `patches` to floating `dtype`, preserving `coords`/`grid_shape`). `[naflex.py:NaFlexImage]`
- `NaFlexPreprocessingSpec(patch_size=(16, 16), max_patches=256, mean=None, std=None, resampling="bicubic")`: frozen
  host-pipeline contract with `.to_dict()`, `.from_dict(payload)`, `.fingerprint() -> "sha256:..."`, and
  `.preprocess(image, *, dtype=np.float32) -> NaFlexImage`. `[naflex.py:NaFlexPreprocessingSpec]`
- `naflex_grid_size(height, width, *, patch_size=16, max_patches=256) -> (grid_h, grid_w)`: solves SigLIP 2's NaFlex
  scaling criterion (`max(1, ceil(H * s / ph)) * max(1, ceil(W * s / pw)) <= max_patches`) in exact integer arithmetic,
  guaranteeing `1 <= grid_h * grid_w <= max_patches` and exact transpose symmetry. `[naflex.py:naflex_grid_size]`
- `patchify_array(image, *, patch_size=16, max_patches=None) -> NaFlexImage`: pure-NumPy channel-first floating
  `(C, H, W)` array to padded `NaFlexImage` (no Pillow required). `[naflex.py:patchify_array]`
- `preprocess_naflex(image, *, patch_size=16, max_patches=256, mean=None, std=None, resampling="bicubic", dtype=np.float32) -> NaFlexImage`:
  accepts a path, `PIL.Image.Image`, or `uint8 (H, W, 3)` RGB NumPy array; resizes with Pillow (`bicubic` or
  `bilinear`), scales to `[0, 1]`, optionally normalizes `(x - mean) / std` in float32, and packs into a padded
  `NaFlexImage` in `dtype`. `[naflex.py:preprocess_naflex]`
- `collate_naflex(examples, *, max_patches=None) -> NaFlexImage`: stacks unbatched `NaFlexImage` items into one padded
  batch, tail-padding shorter items with zero patches and `(-1, -1)` coords. `[naflex.py:collate_naflex]`

### Image loading (`io.py`)

- `load_image(path: str | os.PathLike[str], mean=None, std=None, size=None, center_crop=False) -> [3, H, W]`: reads an
  RGB image with Pillow, scales to `[0, 1]` float32, optionally center-crops to a square, resizes bilinearly to
  `size x size`, normalizes with `mean` / `std` when both are given, and returns channel-first. `[io.py:load_image]`

### Sampling operations (`ops.py`)

- `upsample_nearest(x)` repeats the final two axes twofold, preserving leading dimensions and dtype.
  `[ops.py:upsample_nearest]`

- `roi_align(features (C, H, W), boxes (N, 4), output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False) -> (N, C, out_h, out_w)`:
  `torchvision.ops.roi_align`'s CUDA kernel for one image, with `(x1, y1, x2, y2)` boxes multiplied by `spatial_scale`;
  samples outside the map read the border pixel. `[ops.py:roi_align]`

- `resize_bilinear(x (..., H, W), size) -> (..., out_h, out_w)`: float32 resize that matches
  `torch.nn.functional.interpolate(mode="bilinear", align_corners=False)` on CUDA, including its float32 sample
  positions. `[ops.py:resize_bilinear]`

- `resize_bilinear_antialias(x (..., H, W), size) -> (..., out_h, out_w)`: float32 resize that matches
  `torch.nn.functional.interpolate(mode="bilinear", align_corners=False, antialias=True)`: each axis uses a triangle
  filter widened by its downscale factor, and upscaling is plain bilinear. `[ops.py:resize_bilinear_antialias]`

- `grid_sample(features (C, H, W), points (N, 2)) -> (N, C)`: `torch.nn.functional.grid_sample` with bilinear
  interpolation, `align_corners=False` and zero padding, for `(x, y)` points in `[-1, 1]`. `[ops.py:grid_sample]`

### Segmentation post-processing (`segmentation.py`)

- `QueryMaskPrediction` (protocol with `class_logits`, `mask_logits`) and `QuerySegmentationOutput` (protocol with
  `final`, `auxiliary`): the prediction view shared by EoMT, PMT, and `query_training`.
  `[segmentation.py:QueryMaskPrediction]`, `[segmentation.py:QuerySegmentationOutput]`
- `PanopticPrediction(class_ids, segment_ids)`: class and segment maps; `num_classes` and `-1` mean void.
  `[segmentation.py:PanopticPrediction]`
- `resize_mask_logits(mask_logits, size)`: half-pixel bilinear resize of `(Q, H, W)` logits before the sigmoid.
  `[segmentation.py:resize_mask_logits]`
- `semantic_scores(mask_logits, class_logits, *, output_size=None) -> (K, H, W)` and `semantic_class_map(...)`: softmax
  class probabilities without the no-object column, combined with sigmoid masks. `[segmentation.py:semantic_scores]`,
  `[segmentation.py:semantic_class_map]`
- `semantic_crop_origins(scaled_size, crop_size)` and
  `merge_semantic_crops(crop_scores, origins, scaled_size, output_size)`: evenly spaced sliding-window crops and their
  averaged merge. `[segmentation.py:semantic_crop_origins]`, `[segmentation.py:merge_semantic_crops]`
- `restore_panoptic_mask_logits(mask_logits, *, padded_size, resized_size, output_size)`: upsample, remove right and
  bottom padding, resize to the original size. `[segmentation.py:restore_panoptic_mask_logits]`
- `panoptic_predictions(mask_logits, class_logits, *, stuff_classes, mask_threshold=0.8, overlap_threshold=0.8) -> PanopticPrediction`:
  assigns query masks to thing instances and merged stuff regions. `[segmentation.py:panoptic_predictions]`
- Mask operations on boolean `(N, H, W)` masks, all fixed-shape:
  - `iom_matrix(a, b)` (intersection over the smaller area, 0 when either mask is empty) and `iou_matrix(a, b)` (0 when
    both are empty). `[segmentation.py:iom_matrix]`, `[segmentation.py:iou_matrix]`
  - `non_greedy_iom_nms(masks, threshold)`, for masks sorted by decreasing score, where a suppressed mask still
    suppresses later ones, and `greedy_iom_nms(masks, scores, candidates, threshold)`, where only kept masks suppress
    and ranking uses a stable sort. `[segmentation.py:non_greedy_iom_nms]`, `[segmentation.py:greedy_iom_nms]`
  - `boxes_from_masks(masks)` (xyxy extents, zeros when empty) and `remove_overlaps(masks)` (each pixel to the first
    mask covering it, for masks sorted by decreasing priority). `[segmentation.py:boxes_from_masks]`,
    `[segmentation.py:remove_overlaps]`
- Internal helpers used by the query models: `_query_attention_mask` (per-query stochastic attention mask in
  query/prefix/patch/suffix order; only the query-to-patch block is masked) and `_anneal_mask_probabilities` (polynomial
  per-block mask retention). `[segmentation.py:_query_attention_mask]`, `[segmentation.py:_anneal_mask_probabilities]`

### PMT checkpoints (`pmt_checkpoint.py`)

- `save_pmt_checkpoint(path, model, *, state=None, mask_state=None) -> Path` and
  `load_pmt_checkpoint(path, template, *, state=None, limits=None) -> (PMT, state, PMTMaskState)`: full encoder and
  decoder snapshots. The loaded model's `backbone_digest` is set to the digest of its loaded encoder.
  `[pmt_checkpoint.py:save_pmt_checkpoint]`, `[pmt_checkpoint.py:load_pmt_checkpoint]`
- `save_pmt_decoder(...)` and `load_pmt_decoder(...)`: decoder-only artifacts bound to exact encoder arrays.
  `[pmt_checkpoint.py:save_pmt_decoder]`, `[pmt_checkpoint.py:load_pmt_decoder]`. All four functions take
  `path: str | os.PathLike[str]` and pass it unchanged to `save_model`, `inspect_checkpoint` and `load_weights`.

### Encoder identity (`_encoder_identity.py`)

- `encoder_array_digest(encoder) -> str` computes the SHA-256 hex digest used for PMT `backbone_digest` and
  `base_digest`. After `clear_compute_keys` it hashes each array path, shape, dtype and row-ordered value bytes via
  `iter_host_bytes`. For `QArray`, `FakeQuantized` and standalone quantizers it uses the path and
  `iter_quantized_bytes(..., include_values=True)`, so equivalent packed and unpacked weights match. It includes
  computed table settings (RoPE and Swin), nonzero `num_suffix_tokens` (ViT-5's trailing registers) and the path and
  `canonical_compute_descriptor` of each compute layer. Policy and backend affect cache identity. Ephemeral keys, mesh
  placement and stream chunking do not. `[_encoder_identity.py:encoder_array_digest]`,
  `[../core/paths.py:computed_value_settings]`, `[../core/_quantize.py:iter_quantized_bytes]`

## Invariants

- Importing `meristax.vision`, `meristax.vision.image_preprocessing` or `meristax.vision.naflex` never imports `jax`,
  `equinox`, `huggingface_hub`, `lignax`, `torch`, `tensorflow`, or `meristax.vision.models`
  (`[__init__.py:__getattr__]`). `preprocess_naflex` lazily imports Pillow, raising `ImportError` naming the `extras`
  extra when absent, and rejects float arrays, CHW arrays, mismatched `mean`/`std`, non-positive `std`, invalid
  `resampling`, and non-floating `dtype` (`[naflex.py:preprocess_naflex]`, `[naflex.py:_require_pillow]`).
  `NaFlexPreprocessingSpec.from_dict` rejects unknown and missing required fields, and `collate_naflex` rejects empty
  inputs, non-`NaFlexImage` items, mismatched patch shapes or dtypes, and `max_patches` below the longest item
  (`[naflex.py:NaFlexPreprocessingSpec.from_dict]`, `[naflex.py:collate_naflex]`).
- `load_image` raises `ValueError` when only one of `mean` / `std` is given, and requires Pillow, raising an
  `ImportError` naming the `extras` extra when it is missing. `[io.py:load_image]`
- `roi_align` with `sampling_ratio <= 0` takes `ceil(roi_size / output_size)` samples per bin and axis, evaluated
  against a static maximum of `ceil(H / out_h)` by `ceil(W / out_w)` with masking, so it matches torchvision for boxes
  no larger than the map and samples larger boxes with that maximum. `roi_align` and `grid_sample` compute coordinates
  and weights in float32 and return the dtype of `features`; gradients reach `features` and, through the interpolation
  weights, the boxes or points. `[ops.py:roi_align]`, `[ops.py:_bin_weights]`, `[ops.py:grid_sample]`
- `semantic_scores`, `semantic_class_map` and `panoptic_predictions` expect nonempty `(Q, H, W)` mask logits and
  `(Q, K + 1)` class logits whose last column is no-object, and raise `ValueError` otherwise. `resize_mask_logits` only
  requires a `(Q, H, W)` shape and a positive size, so it accepts an empty `Q`. Class softmax and mask sigmoid are
  computed in float32. `[segmentation.py:_validate_logits]`, `[segmentation.py:semantic_scores]`,
  `[segmentation.py:semantic_class_map]`, `[segmentation.py:panoptic_predictions]`,
  `[segmentation.py:resize_mask_logits]`
- `panoptic_predictions` requires unique stuff classes in `[0, K)` and thresholds in `[0, 1]`.
  `[segmentation.py:panoptic_predictions]`
- `semantic_crop_origins` raises `ValueError` when a crop size is not positive or the scaled image is smaller than one
  crop. `restore_panoptic_mask_logits` raises `ValueError` when a size is not positive or `resized_size` exceeds
  `padded_size` on either axis. `[segmentation.py:semantic_crop_origins]`,
  `[segmentation.py:restore_panoptic_mask_logits]`
- `merge_semantic_crops` raises `ValueError` unless `crop_scores` is 4-D with one crop per origin and the scaled and
  output sizes are positive. It checks on the host that crops stay inside the scaled image and cover every pixel (an
  uncovered pixel would spread NaN through the final resize); origins must therefore be static.
  `[segmentation.py:merge_semantic_crops]`
- `_anneal_mask_probabilities` requires equal nonempty start/end lists, each end after its start, and positive power;
  probabilities become exactly zero at the end step rather than when the float32 quotient reaches one.
  `_query_attention_mask` keeps a mask only when `uniform < probability`, so probability zero never keeps a mask.
  `[segmentation.py:_anneal_mask_probabilities]`, `[segmentation.py:_query_attention_mask]`
- PMT checkpoints: BatchNorm PMT requires its `eqx.nn.State` and raises `pass state=` without it; a stateless PMT takes
  `None` or the empty state and rejects a nonempty one; the mask state length must equal the decoder depth.
  `[pmt_checkpoint.py:_model_state]`, `[pmt_checkpoint.py:_mask_state]`
- Loading builds the expected `model_config` from the template (`[pmt_checkpoint.py:_configuration]`: `kind`,
  `base_digest`, PMT config, group count, masked attention, `backbone_id`, `input_view`, `class_ontology`, feature
  endpoint, prefix tokens, patch size, positional configuration, and, only for a decoder-owned RoPE, `decoder_rope`) and
  passes it as `load_weights(expected_model_config=)`, the only configuration check, which names the differing keys
  before any tensor is read. `[pmt_checkpoint.py:_load]`
- Full loads read the recorded `base_digest` through `inspect_checkpoint`, require the loaded encoder digest to equal it
  (`do not match the base_digest recorded in config.json`), and set `backbone_digest` to it. Decoder-only artifacts
  require a bound `backbone_id` (not `"unbound"`) and the template's encoder digest.
  `[pmt_checkpoint.py:load_pmt_checkpoint]`, `[pmt_checkpoint.py:save_pmt_decoder]`,
  `[pmt_checkpoint.py:load_pmt_decoder]`
- `encoder_array_digest` pulls arrays to the host and must run outside traced functions.
  `[_encoder_identity.py:encoder_array_digest]`
- Global conventions for the subtree: modules are unbatched, forward endpoints take `key: PRNGKeyArray | None = None`
  and run keyless under `inference=True` (except masked-attention query models), and string layer names resolve through
  the registries in [`layers`](./layers/EGM.md).

## Side Effects

- `load_image` and `preprocess_naflex` (when given a path) read image files from disk. `[io.py:load_image]`,
  `[naflex.py:preprocess_naflex]`
- `save_pmt_checkpoint` and `save_pmt_decoder` write a checkpoint directory at exactly `path` through
  `meristax.serialization.save_model` (`config.json`, `model.safetensors`, and `state.safetensors` for BatchNorm PMT).
  Loading reads through `inspect_checkpoint` and `load_weights` with optional `CheckpointLimits` and writes nothing.
  `[pmt_checkpoint.py:save_pmt_checkpoint]`, `[../serialization.py:save_model]`
- `encoder_array_digest` reads values on the host. Large partitioned arrays stream by rows from locally addressable
  shards, so the process needs access to the full array. `[../_safetensors.py:_host_chunks]`
- Importing `meristax.vision.models` or `meristax.vision.layers` mutates the global model and layer registries (see the
  child contracts).

## Verification

- `devenv shell -- uv run pytest tests/vision/test_detection.py tests/vision/test_libreyolo26.py tests/multimodal/test_import_firewall.py -n 0 -q`
- Run:
  `devenv shell -- uv run pytest tests/vision/test_io.py tests/vision/test_naflex.py tests/vision/test_ops.py tests/vision/test_eomt.py tests/vision/test_pmt.py tests/vision/test_query_training.py tests/vision/test_models.py tests/vision/test_attention.py tests/vision/test_convolution.py tests/vision/test_segmentation.py tests/vision/test_sam3_tiny_reference.py::test_antialiased_resize_matches_torch tests/test_optional_dependencies.py::test_load_image_missing_pillow_names_extras_extra tests/test_optional_dependencies.py::test_vision_preprocess_naflex_missing_pillow_names_extras_extra tests/multimodal/test_import_firewall.py -q`
- `tests/vision/test_sam3_tiny_reference.py::test_antialiased_resize_matches_torch` is the only test of
  `resize_bilinear_antialias`, `tests/test_optional_dependencies.py` covers the missing-Pillow `ImportError` of
  `load_image` and `preprocess_naflex`, and `tests/multimodal/test_import_firewall.py` guards the JAX-free import
  boundary of `meristax.vision` and `meristax.vision.naflex`.
