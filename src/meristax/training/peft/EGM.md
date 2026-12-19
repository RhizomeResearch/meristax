# meristax.training.peft

## Overview

Parameter-efficient fine-tuning (PEFT) methods implemented as Equinox wrapper modules. Each method has a frozen config
dataclass, an `apply_*` function that resolves a `TargetSpec` against canonical parameter tags and swaps target modules
for wrappers with `eqx.tree_at`, and, where the math allows, merge/unmerge functions that fold the learned delta back
into the base weights. LoRA-family and adapter methods also produce and consume portable `FineTuneBundle` deltas, which
the parent package's `serialization.py` writes to disk. Methods: LoRA (plus rsLoRA, PiSSA, static rank masks, AdaLoRA,
LoRA-FA, RandLoRA, EVA init, FourierFT), DoRA, bottleneck/parallel adapters, AdaptFormer, adapter banks and
AdapterFusion, OFT/BOFT orthogonal adapters, IA3, VeRA, scale/shift (SSF), prefix tuning, prompt tuning (soft prompts,
VPT, P-Tuning v2), and BitFit.

## Interface

- `PEFTConfig`: union alias of
  `LoRAConfig | DoRAConfig | AdapterConfig | OrthogonalAdapterConfig | FourierFTConfig | PromptConfig | PrefixConfig | ScaleShiftConfig | IA3Config | VeRAConfig`
  (excludes `BitFitConfig`, `AdaptFormerConfig`, `AdapterBankConfig`, `AdapterFusionConfig`, `EVAInitializerConfig`, and
  `CalibrationSpec`) [\_\_init\_\_.py:PEFTConfig]
- Package exports: public names of `adapters`, `bitfit`, `dora`, `ia3`, `lora`, `merge`, `prefix`, `prompts`,
  `scale_shift`, and `vera`. `architecture_hash`, `lora_config_to_dict`, `iter_dora_modules`, `strip_prefixes`, and
  `iter_prefix_attentions` are only in their module `__all__`; `base`, `_common`, and `_compat` are not re-exported
  [\_\_init\_\_.py:\_\_all\_\_]
- `_common._BatchedPEFTMixin` enables batched dispatch when the base supports it. The outer wrapper folds the site key
  once. `call_base` uses `_apply_linear(..., site=None)` for a batched base and multidimensional input and otherwise
  `_call_vector_module`. `apply_last_axis` uses the caller's site and flattened leading axes. `wrapper_keys` routes
  adapter and base randomness. `call_with_mode` and `accepts_keyword` handle layers with different signatures.
  [\_common.py:\_BatchedPEFTMixin] [\_common.py:apply_last_axis] [\_common.py:call_base] [\_common.py:wrapper_keys]
- `_common.resolve_module_targets` maps selected leaves to their owning modules and records fused QKV paths.
  `ModuleTargets.is_fused_qkv` uses a cached set of tagged paths and accepts a `qkv` path component.
  `check_base_free=False` permits compute conversion inside `DoRALinear.base`. `wrap_targets` splits a key in sorted
  path order. Already wrapped targets keep their places in the key stream. It skips those targets and empty builds,
  rejects overlapping parent and child replacements and installs the remaining wrappers with `replace_at_paths`.
  [\_common.py:resolve_module_targets] [\_common.py:ModuleTargets] [\_common.py:wrap_targets]
  [../../core/paths.py:replace_at_paths]
- Private helpers in `_compat.py`, besides `hash_inexact_pytree` (whose `tagger` parameter decides through
  `is_head_leaf` which head leaves a hash without `include_head` skips): `bundle_get_path` resolves a delta path with
  the stable bundle error, `hash_json` hashes a JSON payload into the `sha256:` fingerprints that plans and bundles
  store, `is_head_path` recognizes classifier-head paths, `is_head_leaf` gives a leaf to the head by its tagger's `head`
  tag (by `is_head_path` without a tagger), `is_linear_like` accepts callable modules with dense inexact 2-D weights and
  unpacked 2-D `QArray` or `FakeQuantized` weights, excluding quantized `eqx.nn.Embedding`. `linear_weight` requires
  dense weights. `require_dense_linear_weight`, `linear_weight_shape`, `linear_weight_dtype`, and `linear_bias` validate
  linear-like modules, `linear_state` and `linear_from_state` encode and decode the stable Equinox linear-layer state,
  and `validate_logical_parameter_schema` canonicalizes a logical-ID to feature-width schema
  [\_compat.py:hash_inexact_pytree] [\_compat.py:bundle_get_path] [\_compat.py:hash_json] [\_compat.py:is_head_path]
  [\_compat.py:is_head_leaf] [\_compat.py:is_linear_like] [\_compat.py:linear_weight]
  [\_compat.py:require_dense_linear_weight] [\_compat.py:linear_weight_shape] [\_compat.py:linear_weight_dtype]
  [\_compat.py:linear_bias] [\_compat.py:linear_state] [\_compat.py:linear_from_state]
  [\_compat.py:validate_logical_parameter_schema]
- `get_path` follows attribute, mapping and index components. `iter_wrappers` stops at the outermost matches and
  `map_wrappers` applies their replacements together via `replace_at_paths`. `map_wrappers_innermost_first` also maps
  nested matches in a wrapper's `base` before the wrapper itself. [base.py:iter_wrappers] [base.py:map_wrappers]
  [base.py:map_wrappers_innermost_first]

### LoRA family (`lora.py`)

- Configs: `LoRAConfig` (rank 8, alpha 16, target tags `attention.qkv`/`attention.proj`), `RsLoRAConfig`, `PiSSAConfig`,
  `StaticRankMaskedLoRAConfig`, `AdaLoRAConfig`, `LoRAFAConfig`, `RandLoRAConfig`, `AdaLoRAMetadata`, `CalibrationSpec`,
  `EVAInitializerConfig`, `FourierFTConfig` (target tags `attention.qkv`/`attention.proj`, like `LoRAConfig`)
  [lora.py:LoRAConfig] [lora.py:RsLoRAConfig] [lora.py:EVAInitializerConfig] [lora.py:FourierFTConfig]
- Wrappers: `LoRALinear` (`lora_A (rank, in)`, `lora_B (out, rank)`, optional `rank_mask`, `base_weight_delta`,
  `projection_segments`), `LoRAMergedLinear` (fused QKV marker), `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`,
  `AdaLoRAModule` (with `orthogonality_loss`) [lora.py:LoRALinear] [lora.py:LoRAFALinear] [lora.py:RandLoRALinear]
  [lora.py:FourierFTLinear] [lora.py:AdaLoRAModule]
- `apply_lora`, `apply_adalora`, `apply_lora_fa`, `apply_randlora`,
  `apply_eva_lora(model, config, *, activation_artifacts, key, ...)`, `apply_fourierft` [lora.py:apply_lora]
  [lora.py:apply_eva_lora] [lora.py:apply_fourierft]
- `merge_lora` / `unmerge_lora` (all LoRA-family wrappers, listed once in `_LORA_FAMILY_TAGS`) and per-family
  `merge_lora_fa`, `unmerge_lora_fa`, `merge_randlora`, `unmerge_randlora`, `merge_fourierft`, `unmerge_fourierft`
  [lora.py:merge_lora] [lora.py:unmerge_lora] [lora.py:\_LORA_FAMILY_TAGS]
- `extract_lora_delta(model, ...) -> FineTuneBundle`, `load_lora_delta(base_model, bundle)`, `strip_lora(model)`
  [lora.py:extract_lora_delta] [lora.py:load_lora_delta] [lora.py:strip_lora]
- `iter_lora_modules`, `iter_adalora_modules`, `iter_lora_fa_modules`, `iter_fourierft_modules`,
  `iter_randlora_modules`, `lora_rank_groups`,
  `apply_lora_rank_pattern(model, rank_pattern, *, strict=True, final=False)` [lora.py:lora_rank_groups]
  [lora.py:apply_lora_rank_pattern]
- `architecture_hash` uses SHA-256 over inexact leaf paths, shapes and dtypes plus logical quantized headers.
  `check_architecture_hash` raises `FineTuneBundleError` on a mismatch and skips bundles without a hash.
  `hash_inexact_pytree` treats each quantized weight or standalone quantizer as one node. Value hashes additionally
  stream `iter_host_bytes` or `iter_quantized_bytes` and include computed table settings. Logical-ID-only hashes use
  paths terminated by a zero byte. Eligible packed embedding tables match their unpacked forms.
  [lora.py:architecture_hash] [lora.py:check_architecture_hash] [\_compat.py:hash_inexact_pytree]
- `lora_config_to_dict` records every `TargetSpec` field including `expected_logical_ids`, encoding callables by name.
  `_common.metadata_strings` converts wrapper metadata. [lora.py:lora_config_to_dict] [\_common.py:target_spec_to_dict]
  [\_common.py:metadata_strings]

### Other methods

- `DoRAConfig(norm_impl="auto")` selects factored row norms for quantized weights and dense norms for float weights.
  `DoRALinear` rejects dense norms on quantized bases. For `ComputeLinear` it calls the bias-free base through the
  configured backend. A frozen `QArray` is decoded separately for the norm inside a local checkpoint whose policy saves
  only `REMAT_SAVE_NAME`. `DoRAMergedLinear` marks fused projections. [dora.py:DoRALinear] [dora.py:apply_dora]
  [dora.py:merge_dora] [dora.py:iter_dora_modules]
- Adapters: `AdapterConfig`, `ParallelAdapterConfig`, `AdaptFormerConfig` (presets `safe_default` and `paper_chen2022`,
  the latter with `activation="relu"`, `scale_init=0.1` and `scale_trainable=False`), `AdapterBankConfig`,
  `AdapterFusionConfig`, `OrthogonalAdapterConfig`; modules `BottleneckAdapter`, `AdaptFormerAdapter`,
  `SerialAdapterBlock`, `OutputAdapterModule`, `ParallelAdapterBlock`, `AdaptFormerBlock`, `AdapterFusion`,
  `OrthogonalLinear` [adapters.py:AdapterConfig] [adapters.py:OrthogonalLinear] [adapters.py:AdapterFusion]. Only delta
  loading constructs `SerialAdapterBlock` [adapters.py:\_wrapper_from_entry]
- Adapter functions: `apply_adapters`, `add_adapter`, `set_active_adapter`, `configure_adapter_bank`,
  `apply_adapter_fusion`, `adapter_fusion_trainable_spec`, `apply_adaptformer`, `apply_orthogonal_adapters`,
  `merge_orthogonal_adapters`, `unmerge_orthogonal_adapters`, `extract_adapter_delta`, `load_adapter_delta`,
  `strip_adapters`, `iter_adapter_wrappers`, `iter_orthogonal_adapters` [adapters.py:apply_adapters]
  [adapters.py:add_adapter] [adapters.py:configure_adapter_bank] [adapters.py:extract_adapter_delta]
  [adapters.py:load_adapter_delta]. With one active adapter at a site, `apply_adapter_fusion` stores every adapter name
  at that site as active, dropping the earlier selection. Sites match on path parts only, so a `SerialAdapterBlock` at a
  block path never matches `after_mlp`, and no matching site raises `ValueError` [adapters.py:apply_adapter_fusion]
  [adapters.py:\_fusion_active_names]
- IA3: `IA3Config`, `IA3Linear`, `apply_ia3`, `merge_ia3`, `iter_ia3_modules` [ia3.py:IA3Linear] [ia3.py:apply_ia3]. The
  forward pass takes the output width from its base's output, so segmented IA3 runs over a base another method wrapped;
  the public `scale_vector()` still reads the 2-D weight of a linear-like base and raises `TypeError` for a wrapped base
  [ia3.py:IA3Linear.\_\_call\_\_] [ia3.py:IA3Linear.scale_vector]
- VeRA: `VeRAConfig`, `VeRALinear`, `apply_vera`, `merge_vera`, `strip_vera`, `iter_vera_modules` [vera.py:VeRALinear]
  [vera.py:apply_vera]
- Scale/shift: `ScaleShiftConfig` (presets `safe_default`, `paper_lian2022_vit` with `axis="channel"` so the Conv patch
  embedding is scaled per embedding channel as SSF does, `convnet`), `ScaleShift`, `ScaleShiftWrapper`,
  `apply_scale_shift`, `merge_scale_shift`, `iter_scale_shift_wrappers` [scale_shift.py:ScaleShiftConfig]
  [scale_shift.py:apply_scale_shift] [scale_shift.py:merge_scale_shift]. `apply_scale_shift` raises `ValueError` before
  wrapping when `config.axis` contradicts the axis a selected layer's type was registered with in
  `register_affine_output` (the `"feature"` default on convs and 2-D norms); `merge_scale_shift` keeps the same check
  for directly built or bundle-loaded wrappers, through the shared MRO lookup `_registered_affine_type`
  [scale_shift.py:\_check_output_axis] [scale_shift.py:\_registered_affine_type]
- Prefix tuning: `PrefixConfig`, `PrefixTunedModel`, `PrefixAttention`, `PrefixProjection`, `apply_prefixes`,
  `strip_prefixes`, `iter_prefix_attentions` [prefix.py:PrefixTunedModel] [prefix.py:apply_prefixes]
- Prompt tuning: `PromptConfig`, `SoftPromptConfig`, `VPTShallowConfig`, `VPTDeepConfig`, `PTuningV2Config`,
  `PromptedModel` (`features`, `intermediate_features`, `forward_features`, `global_pool`, `__call__`), `apply_prompts`;
  `PromptConfig.base_mode` (`"auto"` default, `"inference"`, `"caller"`) and `init` (`"auto"` default,
  `"vpt_xavier_uniform"`, `"normal"`, `"from_embedding_if_available"`) [prompts.py:PromptConfig]
  [prompts.py:PromptedModel] [prompts.py:apply_prompts]
- BitFit: `BitFitConfig`, `bitfit_trainable_spec(config=None) -> TrainableSpec` (no wrapper; trainability only)
  [bitfit.py:bitfit_trainable_spec]

## Invariants

- `[_compat.py:hash_inexact_pytree]` streams the logical codes of a frozen packed embedding in row order. Equivalent
  unpacked tables retain their lineage. A changed scale invalidates the digest. Embeddings are never PEFT linear
  targets.

- Hyperparameters on wrappers (rank, alpha, scaling mode, dropout, `train_base`, `mergeable`, `merged`, projection
  segments, adapter names, active adapter) are `eqx.field(static=True)`, so changing one changes the treedef. Array
  leaves are factors and masks plus `OrthogonalLinear.unmerged_weight` (a full weight copy once merged),
  `FourierFTLinear.frequency_indices` (int32), `BottleneckAdapter.residual_scale`, and `AdaptFormerAdapter.scale`
  [lora.py:LoRALinear] [dora.py:DoRALinear] [adapters.py:SerialAdapterBlock] [adapters.py:OrthogonalLinear]
  [lora.py:FourierFTLinear] [adapters.py:BottleneckAdapter] [adapters.py:AdaptFormerAdapter]

- Every `apply_*`, `merge_*`, `unmerge_*`, and `strip_*` returns a new PyTree; inputs are not mutated. Module swaps use
  `eqx.tree_at`; `apply_prompts` instead wraps the whole model in `PromptedModel`, and `apply_prefixes` swaps attentions
  and then wraps the result in `PrefixTunedModel` [lora.py:apply_lora] [base.py:map_wrappers] [prompts.py:apply_prompts]
  [prefix.py:apply_prefixes]

- LoRA, LoRA-FA, AdaLoRA, RandLoRA and VeRA apply low-rank factors directly during training. With FP16 inputs and first
  factors, keep the rank projection and its cotangent in FP32, even with a wider second factor or unit scale. Otherwise
  a finite result can pass through an infinite intermediate. Dense products use the highest matmul precision.
  `delta_weight()` exposes the update in the adapter dtype. The merge path keeps the wider product through scaling and
  addition to the base. [lora.py:\_lora_accumulation] [lora.py:\_low_rank_update] [lora.py:\_low_rank_delta]
  [lora.py:AdaLoRAModule] [lora.py:RandLoRALinear] [vera.py:VeRALinear]

- Default zero updates come from zero LoRA/DoRA B or LoRA-FA B, RandLoRA basis scales, FourierFT coefficients, AdaLoRA
  singular values, VeRA output scales, bottleneck up projections and biases, and OFT skews. `AdapterFusion` initializes
  a zero query, random key projection and identity value. Initial attention is uniform before dropout. Distinct
  projected keys let gradients move the query on the first update. Delta entries persist all three projections and the
  dropout rate. [lora.py:\_init_lora] [vera.py:VeRAConfig] [adapters.py:\_init_linear] [adapters.py:\_cayley]
  [adapters.py:AdapterFusion] [adapters.py:\_adapter_fusion_state] [adapters.py:\_adapter_fusion_from_state]

- PiSSA solves an economy SVD over the selected logical output rows of a dense weight. It caps rank at the smaller
  matrix dimension, computes positive finite scaling `s` from this effective rank and splits `sqrt(singular_value / s)`
  between A and B. Factors round to the weight dtype. `freeze_residual` stores the negative scaled update, including
  active ranks and projection masks, as `base_weight_delta` and adds it to the base. `strip_lora` and loading undo or
  reapply the offset. `residual_handling="none"` leaves the base unchanged, so the update directly affects the initial
  output. Nonfinite inputs, stored factors or residuals fail. [lora.py:\_pissa_init] [lora.py:\_pissa_prepare]
  [lora.py:\_finite_initialization] [lora.py:strip_lora]

- EVA consumes raw activation rows, right singular vectors with singular values, or a feature covariance. Pinning
  `calibration` requires `CalibrationArtifact` entries matching the specified provenance. Centering subtracts the mean
  of raw observations and requires precomputed statistics to declare `centered=True`. Effective observations cap rank
  for raw rows and artifacts, subtracting one for centering. The score for each direction is squared singular value
  divided by total variance, using retained energy when the full trace is unavailable. Zero energy yields zero scores.
  Directions and solver inputs must be finite. [lora.py:\_eva_directions] [lora.py:\_eva_precomputed_directions]
  [../calibration.py:\_svd_variance_ratios]

- EVA reserves each per-layer minimum then merges descending scores up to the global budget and each layer's available
  directions and maximum. Exact ties use logical ID then component order. Rank zero leaves a layer unwrapped. The
  selected directions initialize A, B starts at zero. PiSSA and EVA solve in at least FP32, replicating explicitly
  partitioned matrix axes for dense decompositions. For explicitly sharded dense weights the factors recover the input
  partition on A and output partition on B, with rank replicated. [lora.py:\_eva_rank_allocation]
  [lora.py:apply_eva_lora] [lora.py:\_place_lora_factors] [../calibration.py:\_solver_matrix]

- LoRA scaling is `alpha / rank` for `alpha_over_r` and `alpha / sqrt(rank)` for `alpha_over_sqrt_r`; any other mode
  raises `ValueError`. Every LoRA-family wrapper, DoRA included, computes it on the host as a Python float from its
  static `rank`, `alpha`, and mode, so wrappers trace under `jit` and `eqx.filter_eval_shape`. `LoRALinear`,
  `LoRAFALinear`, `RandLoRALinear`, and `AdaLoRAModule` reject ranks below 1. `apply_adalora` applies the configured
  scaling mode, raises `ValueError` for a nonzero `config.dropout`, since `AdaLoRAModule` has no dropout path, and does
  not read `fan_in_fan_out`. `apply_randlora` does not read `config.dropout`. LoRA-FA requires finite positive alpha,
  finite nonnegative `gram_ridge` and dropout in `[0, 1)`. Its default `A_init="orthonormal_rows"` uses FP32 QR and
  requires rank at most the input width. Gaussian initialization permits more rows. [lora.py:\_scaling]
  [dora.py:DoRALinear] [lora.py:LoRALinear] [lora.py:LoRAFALinear] [lora.py:RandLoRALinear] [lora.py:AdaLoRAModule]
  [lora.py:apply_adalora] [lora.py:apply_lora_fa] [lora.py:apply_randlora] [lora.py:\_init_lora_fa_A]

- RandLoRA with `seed` set builds every wrapper's bases from `jr.PRNGKey(seed)`, so same-shape modules share bases; with
  `seed=None` each module uses its split subkey [lora.py:RandLoRALinear]

- Unsupported options raise `ValueError`: `apply_lora` with an init other than `kaiming_A_zero_B` or `pissa`,
  `apply_dora` with an init other than `kaiming_A_zero_B`, `apply_ia3` with an `axis` other than `"feature"`,
  `apply_lora_fa` and `apply_randlora` with `fan_in_fan_out=True`, `apply_prompts` with
  `PTuningV2Config(reparameterizer="mlp")`, and `apply_scale_shift` with a `config.axis` that contradicts the axis a
  selected layer's type was registered with in `register_affine_output` (checked before any wrapping)
  [lora.py:apply_lora] [dora.py:apply_dora] [ia3.py:apply_ia3] [lora.py:apply_lora_fa] [lora.py:apply_randlora]
  [prompts.py:\_validate_prompt_config] [scale_shift.py:\_check_output_axis]

- Every `apply_*` that takes a `TargetSpec` resolves it with the tagger it receives, else the one the model declares.
  The LoRA family, DoRA, IA3, VeRA, OFT, and scale/shift resolve it to the modules owning a selected `weight` or `bias`
  leaf (or `scale` for scale/shift), skipping standalone activation quantizers and loose arrays; when no module is left,
  they raise `ValueError` unless empty targets are allowed. Quantized weight children map to their logical owner via
  `logical_owner_slot`. EVA and AdaLoRA strip extra `layer` components of activation wrappers for artifact lookup and
  logical IDs. A buffer in a dense slot that a merge would rewrite disqualifies that module. A quantized slot remains
  eligible for a separate adapter despite its internal buffers. DoRA and OFT read base weights directly. Selecting a
  module below either wrapper for a different method fails, while reapplying the same method skips it.
  [\_common.py:resolve_module_targets] [\_common.py:\_check_base_is_free]

- `apply_adapters`, `add_adapter`, and `apply_adaptformer` instead map every selected leaf to its enclosing block (the
  path through the part after the innermost `blocks` or `block` part, else the leaf's parent with `ActQuantized`
  `"layer"` segments stripped) and check neither the leaf's owning module nor buffers; when every selected leaf maps to
  the model root, they raise `ValueError` unless `target.allow_empty` [adapters.py:\_target_block_paths]
  [adapters.py:\_block_path]. `apply_prefixes`, `apply_prompts`, and `apply_adapter_fusion` take no `TargetSpec` and no
  tagger: they select supported attentions, wrap the whole model, or match adapter sites by path parts
  [prefix.py:apply_prefixes] [prompts.py:apply_prompts] [adapters.py:apply_adapter_fusion]

- A target that is not linear raises `TypeError`. `apply_dora`, `apply_ia3`, and `apply_vera` accept any
  `is_linear_module` (`eqx.nn.Linear` or `ComputeLinear`); `OrthogonalLinear.__init__`, `apply_orthogonal_adapters`, and
  `_orthogonal_from_state` reject `is_compute_layer` bases with `ValueError` (directing callers to
  `meristax.quantize.strip_compute`); the LoRA family accepts any linear-like module (callable, with a two-dimensional
  inexact or unpacked `QArray`/`FakeQuantized` `weight`); `apply_scale_shift` wraps any module with a `weight`, `bias`,
  or `scale` leaf whose type's registered output axis, if any, matches `config.axis` (a mismatch raises `ValueError`).
  `ScaleShiftWrapper` overrides `_call_batched` (invoked only on feature-last linear outputs) to fold `site_key` and
  scale axis `-1` on feature-last outputs while keeping the channels-first convolution call. `LoRALinear`,
  `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`, `IA3Linear`, `VeRALinear`, `ScaleShiftWrapper`
  and `DoRALinear` support `(..., K)` inputs through batched dispatch. `apply_ia3` and `apply_orthogonal_adapters` take
  no key, and `apply_scale_shift` uses one only with `init="normal"`. [lora.py:apply_lora] [dora.py:apply_dora]
  [ia3.py:apply_ia3] [vera.py:apply_vera] [adapters.py:apply_orthogonal_adapters] [\_compat.py:is_linear_like]
  [ia3.py:\_target_linear_specs] [scale_shift.py:\_target_module_paths] [scale_shift.py:\_module_keys]
  [scale_shift.py:\_check_output_axis] [scale_shift.py:ScaleShiftWrapper.\_call_batched]

- Re-applying a method does not nest wrappers: the LoRA family, DoRA, VeRA, IA3, orthogonal adapters, and scale/shift
  skip a target that names or lies inside their own wrapper type, `apply_adapters` skips block wrappers and existing
  `OutputAdapterModule` sites, and `apply_adaptformer` skips `AdaptFormerBlock`s. `add_adapter` deliberately stacks: it
  adds a named adapter next to those already at a site [\_common.py:inside_wrapper] [vera.py:apply_vera]
  [scale_shift.py:apply_scale_shift] [adapters.py:apply_adapters] [adapters.py:apply_adaptformer]
  [adapters.py:add_adapter] [adapters.py:\_add_output_adapter_at_path]

- `apply_lora` and `apply_dora` mark fused QKV projections with `LoRAMergedLinear` and `DoRAMergedLinear`. With
  `target_kind="projection_segment"`, LoRA (including PiSSA), RandLoRA and EVA restrict updates to the named q/k/v
  output rows of fused projections. EVA uses `LoRAMergedLinear` when installing segments. The logical output width must
  divide evenly into three, including with a transposed base. Depth bounds and exclusions still apply. Separate q, k and
  v projections train their full selected widths. LoRA-FA, AdaLoRA and FourierFT reject explicit segment selections on
  fused projections. DoRA, VeRA and OFT have no segment masks. IA3 builds segments whenever q, k or v is named and
  leaves the other rows at scale one. [lora.py:\_lora_targets] [lora.py:\_whole_projection_paths]
  [lora.py:apply_eva_lora] [lora.py:\_projection_segments_for_target] [lora.py:\_mask_projection_segments]
  [\_common.py:qkv_projection_segments] [ia3.py:IA3Linear] [dora.py:apply_dora] [vera.py:apply_vera]
  [adapters.py:apply_orthogonal_adapters]

- Every PEFT wrapper base class (17 classes across `lora.py`, `dora.py`, `ia3.py`, `vera.py`, `adapters.py`,
  `scale_shift.py`, `prefix.py`, and `prompts.py`) declares `_is_peft_wrapper: ClassVar[bool] = True` so
  `meristax.serialization.save_model`, `meristax.quantize.weight_plan`, and `prompts._holds_peft_wrappers` detect PEFT
  wrappers without circular imports. Folding or merging into a quantized (`QArray` / `FakeQuantized`) base, PiSSA
  initialization on a quantized base, and loading a PiSSA `base_weight_delta` onto a quantized base raise `ValueError` /
  `FineTuneBundleError`. [\_common.py:require_linear_base] [lora.py:\_pissa_init] [dora.py:\_fold_dora]
  [adapters.py:OrthogonalLinear] [scale_shift.py:\_fold_scale_shift] [\_compat.py:hash_inexact_pytree]

- `merge` raises `ValueError` for a non-mergeable or already merged wrapper. A merged wrapper sets `merged=True` and
  returns `base(x)`. `unmerge` of an unmerged wrapper returns it unchanged. Additive LoRA folds and VeRA add the delta
  in the promoted dtype and cast only the combined weight to the base dtype. Low-precision LoRA unmerge can lose
  information. [lora.py:\_fold_delta] [vera.py:\_fold_vera] [adapters.py:OrthogonalLinear]

- `merge_lora`, `merge_lora_fa`, `merge_randlora`, `merge_fourierft`, and `merge_orthogonal_adapters` take
  `unwrap=False`; with `unwrap=True` each wrapper, merged already or not, becomes its base with the merged weight
  (PiSSA: residual plus trained update; OFT drops `unmerged_weight`) [\_common.py:unwrap_merged]

- `merge_lora`, `unmerge_lora`, and `strip_lora` handle stacks of LoRA-family wrappers innermost first: since each
  family delta adds to its base's output, a merge folds it into the innermost linear through any LoRA-family wrappers
  above it, and the per-family merges do the same over a LoRA-family base [lora.py:merge_lora] [lora.py:\_fold_delta]
  [base.py:map_wrappers_innermost_first]

- `merge_dora`, `merge_ia3`, `merge_vera`, and `merge_scale_shift` replace each wrapper with its folded base module:
  there is no `merged` flag and no unmerge. They raise `ValueError` for `mergeable=False` [dora.py:\_fold_dora]
  [ia3.py:\_fold_ia3] [vera.py:\_fold_vera]. A per-method merge whose wrapper's base is another method's wrapper (LoRA
  over DoRA included, since DoRA has no 2-D weight) raises `ValueError` pointing to `merge_peft`
  [\_common.py:require_linear_base]. `merge_scale_shift` folds into types declared with
  `register_affine_output(type, axis=...)`: `eqx.nn.Linear`, `ComputeLinear`, `LayerNorm`, `RMSNorm`, `DyT`, and
  `SimpleNorm` (vector outputs, `axis=None`, either wrapper axis), `eqx.nn.Conv`, `GroupNorm`, `LayerNorm2d`,
  `RMSNorm2d`, and `SimpleNorm2d` (`"channel"`), scaling `weight` and `bias` along their first axis. It raises
  `ValueError` for an unregistered type (`GRN`, `LayerScale`), a wrapper axis other than the registered one, a missing
  weight, a multi-axis norm weight, or a shift into a bias-free base that is not known to be zero: a nonzero eager
  shift, or any traced one (under `jax.jit` or `eqx.filter_eval_shape`); an eager zero shift folds
  [scale_shift.py:\_fold_scale_shift] [scale_shift.py:register_affine_output]

- `merge_peft(model)` raises `ValueError` on `SerialAdapterBlock`, `OutputAdapterModule`, `ParallelAdapterBlock`,
  `AdaptFormerBlock`, `PromptedModel`, `PrefixTunedModel`, or `PrefixAttention`, then replaces every wrapper in
  `MERGEABLE_PEFT_WRAPPERS` (the ten types with a `base`) by its folded base, folding a wrapper's base first, including
  mergeable wrappers nested deeper inside a matched wrapper's base, so stacks of any methods unwrap to the pre-PEFT tree
  structure. One table lists each wrapper type with its method tag and fold, built from `_LORA_FAMILY_TAGS` and
  `adapters._ADAPTER_BLOCKS`, and with the adapter, prompt and prefix wrappers that do not fold [merge.py:merge_peft]
  [merge.py:\_fold] [merge.py:\_MERGEABLE] [merge.py:\_UNMERGEABLE] [base.py:map_wrappers_innermost_first]

- Every linear wrapper (`LoRALinear`, `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`,
  `DoRALinear`, `IA3Linear`, `VeRALinear`, `OrthogonalLinear`) is called as `wrapper(x, *, key=None, inference=...)`;
  wrappers route these keywords to bases that need them. Each returns `x.dtype` for a floating `x`, merged or not, so
  FP32 parameters can run under FP16 activations. Preserve narrowing in fused forward and backward passes
  [\_common.py:as_activation]. `ScaleShiftWrapper` returns the dtype of its base's output
  [scale_shift.py:ScaleShiftWrapper]

- Dropout runs only when `dropout > 0` and `not inference`, and then requires a PRNG key (otherwise a `ValueError`
  naming the layer whose dropout lacked one, raised by `_common.dropout` for every adapter, prompt, prefix and head
  layer). The linear wrappers, adapter block wrappers and `PrefixAttention` default to `inference=None`, which counts as
  training; the other adapter modules default to `inference=True`.

- Unmerged LoRA and LoRA-FA and active DoRA use dropout only on the adapter input. The base sees the original input.
  LoRA and LoRA-FA split the key only when both the adapter and the base need it. With positive dropout the host sends
  one key per vector for ordinary dispatch, or a single site key for a batched wrapper. Training without the required
  key raises `ValueError`. Pass `inference=True` or use `disable_dropout` for deterministic evaluation.
  `set_dropout_rate` and `disable_dropout` cover all three wrappers outside `exclude`. The other linear wrappers and
  `ScaleShiftWrapper` have no adapter dropout. [lora.py:\_lora_inputs] [lora.py:LoRAFALinear] [dora.py:DoRALinear]
  [\_common.py:wrapper_keys] [\_common.py:wrapper_dropout] [../surgery.py:\_DROPOUT_RATES]

- `BottleneckAdapter`, `AdaptFormerAdapter`, `AdapterFusion`, and the adapter block wrappers expose `_needs_key` (own
  dropout, or an inner layer or base that needs a key) and hand their key, mode, and distinct site numbers to their
  inner linears through `apply_last_axis`. `AdapterFusion.attention_weights` takes keyword-only `key=None` and
  `inference=True` [adapters.py:BottleneckAdapter] [adapters.py:AdapterFusion.attention_weights]
  [adapters.py:SerialAdapterBlock]

- Wrappers around arbitrary layers (ScaleShift, adapter blocks, prefix models, and the blocks of a simple token model
  under `PromptedModel`) call them through `call_with_mode`: each of `key` and `inference` is passed when the layer's
  signature accepts it (a signature that cannot be read counts as accepting it), `key` even when it is `None` since many
  layers declare it without a default, `inference` only when it is not `None`, and neither when the caller's positional
  arguments already fill it; the layer runs once even when it raises [\_common.py:call_with_mode]
  [\_common.py:accepts_keyword] [prompts.py:\_run_prompted_blocks]. Dropping `inference=None` applies to wrapped layers
  only: `LinearProbe` and `LayerNormReadoutHead` pass `inference=None` on to their head
  (`call_with_mode(..., keep_none=True)`), which reads it as training, as in 2.8.1 [../heads.py:\_call_head]. For a
  Meristax ViT-like base, `PromptedModel` calls `base.features(..., token_transform=..., token_transform_key=...)` with
  `key` and `inference`, and `__call__` applies `base.head` through `_apply_linear` with `key` and `inference`; an AST
  base is embedded through its public `embed_tokens` at site 1 of the key [prompts.py:\_meristax_vit_features]
  [prompts.py:\_simple_token_features] [prompts.py:PromptedModel]

- AdapterFusion and prefix-attention logits use at least FP32 and return probabilities in activation dtype. AdaLoRA
  orthogonality loss and OFT orthogonality error use FP32. The OFT Cayley solve uses at least FP32 and casts back to the
  skew dtype. `OrthogonalLinear.effective_weight` multiplies in the promoted dtype. FourierFT uses an inverse DFT in at
  least complex64 and casts back to the coefficient dtype. Merges cast to the base weight dtype.
  [adapters.py:AdapterFusion] [prefix.py:PrefixAttention] [lora.py:AdaLoRAModule] [adapters.py:\_cayley]
  [adapters.py:OrthogonalLinear.effective_weight] [lora.py:FourierFTLinear.delta_weight]

- DoRA computes row norms and the magnitude-to-norm ratio in at least FP32. `norm_gradient="full"` differentiates
  through the norm and `"detached"` stops its gradient. `eps` must be positive and normal in this dtype. The initial
  magnitude must fit the base dtype. Zero rows have a finite norm derivative. Direct projection and norm share a
  rounding barrier for low-precision weights, and materialized weights reuse their direction for the norm. Unchanged
  low-precision layers with bias select the native projection to preserve fused rounding while retaining adapter
  gradients. A resolved weight with a direction of at most 2 MiB uses direct norms even in factored mode. The factored
  expansion uses the same adapter precision for the Gram and base cross products. Evaluate the entire layer in row tiles
  if any squared norm is nonfinite, tiny or below `1e-2 * (base_sq + delta_sq)`. Use at most 128 rows and target 2 MiB
  of directions, with a minimum of one row. Match decoded weight rounding before widening for the norm.
  [dora.py:DoRALinear] [dora.py:\_base_cross] [dora.py:\_factored_norm] [dora.py:\_init_magnitude]

- When the base attention has `implementation == "cudnn"`, `PrefixAttention` rejects active `self.base.act_quant` via
  `_check_cudnn_act_quant`, calls `_fused_attention` instead of `_unfused_dot_product_attention`, and rejects active
  attention dropout. On `"xla"`, `PrefixAttention` delegates SDPA to
  `meristax.core.layers.attention._unfused_dot_product_attention` (preserving `jnp.promote_types(..., jnp.float32)`
  accumulation and applying `self.base.act_quant`) and unwraps `qkv`/`proj` via `_unwrap_layer` and
  `_layer_compute_dtype` [prefix.py:PrefixAttention]

- Adapter linears, bottleneck `residual_scale`, AdaptFormer `scale`, and `ScaleShift` scale and shift are float32
  parameters; `BottleneckAdapter`, `AdaptFormerAdapter`, and `ScaleShift` cast their output back to the activation dtype
  [adapters.py:BottleneckAdapter] [adapters.py:AdaptFormerAdapter] [scale_shift.py:ScaleShift]
  [scale_shift.py:\_init_parameter]

- LoRA-FA freezes A with `stop_gradient` in all modes. The default `custom_vjp=True` accumulates the low-rank update in
  at least FP32. With `gradient_mode="corrected_v3"` a custom VJP on B alone right-multiplies its raw gradient by
  `pinv(A @ A.T + gram_ridge * I)` and divides by the LoRA scale twice. The correction matrix is computed in FP32. This
  VJP saves only the matrix and scale. `gradient_mode="frozen_A"` leaves B gradients raw. `custom_vjp=False` also
  disables automatic correction. For manual correction in `corrected_v3` mode call `corrected_B_gradient` once on a raw
  gradient, or let the optimizer apply the correction once. [lora.py:LoRAFALinear] [lora.py:\_lora_fa_correction_matrix]
  [lora.py:\_with_fa_gradient] [lora.py:\_fa_backward] [lora.py:\_correct_fa_gradient]

- `buffer` keeps frozen arrays out of trainability plans, `trainable_mask` and `weight_decay_mask`. These include VeRA
  bases, LoRA-FA `frozen_A` and `correction_matrix`, RandLoRA bases, PiSSA `base_weight_delta`, OFT `unmerged_weight`
  and fixed AdaptFormer `scale`. The forward pass stops gradients on frozen bases and fixed scales and returns no
  cotangent for the correction matrix. PiSSA and OFT read their offsets or original weights outside the forward pass.
  [vera.py:VeRALinear] [lora.py:LoRAFALinear] [lora.py:RandLoRALinear] [lora.py:LoRALinear]
  [adapters.py:OrthogonalLinear] [adapters.py:AdaptFormerAdapter]

- VeRA with `shared=True` reuses one basis pair across modules with the same rank, shape, dtype, and init
  [vera.py:\_shared_vera_bases]

- `apply_lora_rank_pattern` replaces disjoint mask and singular-value leaves in one traversal. Ordinary LoRA uses a
  persistent boolean rank mask. AdaLoRA zeros excluded singular values, allowing gradients there until `final=True`
  installs a persistent mask. Merged adapters must be unmerged before changing support.
  [lora.py:apply_lora_rank_pattern]

- Delta loading validates the method, recorded architecture hash and linear shapes. `load_delta` checks required fields
  via `_Entry`. LoRA-FA entries restore the frozen A, B, correction matrix, gradient settings and dropout rate,
  defaulting a missing rate to zero. `load_lora_delta` batches disjoint replacements but applies them before resolving
  an overlapping entry so later paths can refer to an installed wrapper. [lora.py:load_lora_delta]
  [lora.py:extract_lora_delta] [lora.py:check_architecture_hash] [../serialization.py:\_Entry]
  [adapters.py:load_adapter_delta]

- Adapter banks: more than one active adapter requires `allow_multiple_active=True`; `missing_adapter_policy` is `error`
  or `ignore`; `add_adapter` raises `ValueError` for an empty name, parallel placement, a block already wrapped in
  `ParallelAdapterBlock`, duplicate names, and banks that already have fusion [adapters.py:\_normalize_active_adapter]
  [adapters.py:configure_adapter_bank] [adapters.py:add_adapter]

- `[prefix.py:PrefixAttention]` forwards positive row validity to both projections. Observer masks prepend valid prefix
  rows to keys and values only. Queries keep their original sequence length.

- Prefix tuning supports attentions with `is_linear_module` (`eqx.nn.Linear` or `ComputeLinear`) `qkv` and `proj`,
  rejects targets other than `{attention.k, attention.v}` and `direct_kv=True`, and prepends an all-ones mask of width
  `num_prefix_tokens`. Rotary embedding is applied only to base tokens. Q, K and V come from the wrapped attention's own
  `_project_qkv` when it has one, so `PMDAttention` keeps its query and value biases and `MaskedKeyAttention` drops its
  key bias; other attentions project with `qkv` [prefix.py:\_validate_prefix_config]
  [prefix.py:\_is_supported_attention] [prefix.py:\_extend_mask] [prefix.py:PrefixAttention] [prefix.py:\_project_qkv]

- `PrefixConfig(depth="shallow")` wraps only the first supported attention [prefix.py:apply_prefixes].
  `PrefixAttention.state` is a float array leaf not declared as a buffer; `PrefixTunedModel` overwrites it from
  `prefixes` and `prefix_projections` on every `__call__` and `features()` [prefix.py:PrefixTunedModel]
  [prefix.py:\_sync_prefixes]

- Prompt tuning supports Meristax ViT-like models (a callable `features` with a `token_transform` parameter
  [prompts.py:\_is_meristax_vit_like]; insertion logic is shared in [prompts.py:\_prompt_layer_input]) and token models
  with `blocks` and either `token_embed` or `patch_embed` with `cls_token` (AST); `apply_prompts` and `features()` raise
  `ValueError` otherwise, so hierarchical backbones (FasterViT, MLLA, Vssd, PartialFormer, SHViT) and the Meristax
  `TextTransformerEncoder`/`CausalTextTransformer` (no `blocks`/`token_embed`) are rejected up front
  [prompts.py:\_check_supported_base]. Prompts are cast to the token dtype at use. `init="auto"` (the `PromptConfig`
  default, inherited by the VPT and P-Tuning v2 configs) resolves to `"vpt_xavier_uniform"` when the base's
  `patch_embed` has a `patch_size` and a `proj` (unwrapped through `core.layers._apply._unwrap_layer`) with
  `in_channels` (ViT, AST), and to `"normal"` otherwise. `"vpt_xavier_uniform"` draws float32 `U(-v, v)`,
  `v = sqrt(6 / (in_channels * prod(patch_size) + dim))`, independently per layer (KMnP/vpt vit_prompt/vit.py:56-70 at
  4410440; VPT's 3 is its RGB patch conv's `in_channels`, so AST uses 1), and raises `ValueError` without a patch
  projection. `"normal"` draws float32 `N(0, init_std**2)`. `"from_embedding_if_available"` (the `SoftPromptConfig`
  default) copies `token_embed.weight` rows in the embedding dtype, with the same rows for every layer, and falls back
  to `normal` when there is no token embedding [prompts.py:PromptedModel] [prompts.py:\_init_prompts]
  [prompts.py:\_patch_fan_in] [prompts.py:\_prompt_from_embedding]

- `PromptedModel.__check_init__` raises `ValueError` unless a shallow or `share_across_layers` model holds one prompt
  and a deep one holds one prompt per transformer layer (counted as `_prompt_count`, chunks unrolled), as VPT-deep's
  `num_layers - 1` extra arrays plus the first (vit_prompt/vit.py:66-68). `load_delta` therefore rejects a stale prompt
  bundle, and `_prompt_for_layer` indexes prompts without clamping. `eqx.tree_at`, partitioning and unflattening do not
  rerun the check [prompts.py:PromptedModel.\_\_check_init\_\_] [prompts.py:\_uses_one_prompt]

- `PromptedModel.features()` returns the prompted tokens as the base's `features()` would: before the final norm on
  ViT-like bases (`features` with `token_transform`) and on AST-like bases with `forward_features`, after it on other
  token bases. An AST-like base, one with a callable `embed_tokens` plus `patch_embed` and `cls_token`, embeds through
  `embed_tokens(x, key=site_key(key, 1), inference=...)`; a text model's `embed_tokens` table is not taken for this
  stage [prompts.py:\_has_patch_embedding_stage]. The embedding runs in the base's mode, so prompts follow the embedding
  as in VPT; site 0 of the call key stays reserved for the head that `__call__` applies with the same key. Block chunks
  unroll into their blocks, so deep prompts are counted and replaced per transformer layer; a chunk with a positional
  embedding or downsampler raises `ValueError` (shared check: [prompts.py:\_check_chunk_runs_layer_by_layer]).
  `forward_features()` returns the whole normalized sequence, prompts included (VPT's encoder output), as an array for
  every base. `global_pool` is the base's `global_pool`, or `"token"` without one. `__call__` resolves it with
  `_prompted_readout_type` (`"mean"`/`"mean_patch"` → `"avg"`, `""` keeps every non-prompt token, any other readout
  outside `token`/`cls_patch_mean`/`avg`/`avgmax`/`max` raises `ValueError` rather than classify a readout the base
  never applies) and applies it to `forward_features()` at the prompt layout shared with
  `meristax.training.feature_extraction` (`_token_layout`, `_layout_readout_pool`): `token` reads the CLS token (which
  follows the prompts under `before_all`/`input`) and averages it with the distillation token when the base has one
  (AST); patch readouts never include registers or the distillation token, and include prompts only when
  `exclude_prompt_tokens_from_pool=False`. It then applies `base.head_norm` when present and `base.head` through
  `_apply_linear` with the call's `key` and `inference`, and raises `ValueError` when the base has no head; use
  `features()` or `forward_features()` for headless bases. Prompt dropout (also inside the ViT `token_transform`, which
  ignores the mode `features` passes it) and the head, which runs outside the base, follow the call's `inference`. The
  base's `features` (ViT-like) or `embed_tokens` and token-model blocks run in the mode `_base_inference` resolves from
  `config.base_mode`. `"inference"` forces `inference=True`, which turns off the base's dropout, drop-path, AST
  positional dropout and train-time RoPE coordinate shift, jitter and rescale. This follows VPT's `train()`, which keeps
  the frozen embeddings and encoder of its prompt transfer types (including prompt+bias) in eval mode (KMnP/vpt
  vit_prompt/vit.py:89-100, vit_models.py:108-111 at 4410440); VPT's end2end baseline builds no prompted encoder and
  trains it in train mode (vit_models.py:28-38,173-174). `"caller"` passes the call's flag. `"auto"` (default) picks
  `"inference"` only for a base with a `patch_embed` that holds no wrapper from merge.py's mergeable or unmergeable PEFT
  wrapper lists, and `"caller"` otherwise. Text bases follow the call because P-Tuning v2 (THUDM/P-tuning-v2
  model/sequence_classification.py:110-111,226-227 at b1520c9) and Lester et al.'s prompt tuning (T5 dropout 0.1) train
  against the frozen encoder in train mode. The mode is resolved at every call, so wrappers added after `apply_prompts`
  count. Base leaves that a `TrainableSpec` trains without a wrapper are invisible to the model, so `prepare_training`
  switches an `"auto"` prompted model to `"caller"` only when its plan trains the whole base (rules in
  [../EGM.md](../EGM.md)) [../surgery.py:\_run_fully_trained_prompt_bases_in_call_mode]. Keys are split in the call's
  mode, so prompt-dropout masks do not depend on `base_mode`. A frozen base needs no key, and inference hands
  `token_transform` no prompt key, so prompted-ViT inference stages no PRNG primitives [prompts.py:PromptedModel]
  [prompts.py:\_base_inference]

- `PromptedModel.intermediate_features(..., indices=None, n_last_blocks=None, apply_norm=False)` returns the outputs of
  the selected transformer layers (chunks unrolled, counted by `_num_layers`) with prompts in place. They are before any
  norm unless `apply_norm=True`, which maps `base.norm` over each output and raises `ValueError` if the base has none.
  On ViT each output is the tokens the next layer's `token_transform` receives, plus the final output, so a chunk with a
  non-identity `posemb` or a `downsample` raises `ValueError`. On `NaFlexImage` inputs, `_meristax_vit_features` sets
  `insert_index` (`0` for `before_all`/`input`, `1` for `after_cls`) on its `token_transform` so `VisionTransformer`
  aligns the prompted valid-token mask, `forward_features()` and `intermediate_features(apply_norm=True)` zero padded
  slots after `base.norm`, and `__call__()` passes the prompted valid-token mask into `_layout_readout_pool` (zeroing
  padded head outputs when `global_pool == ""`) [prompts.py:PromptedModel.intermediate_features]
  [prompts.py:\_meristax_vit_features] [prompts.py:\_naflex_prompted_token_valid]
  [prompts.py:\_check_chunk_runs_layer_by_layer] [prompts.py:\_holds_peft_wrappers] [prompts.py:\_simple_token_features]
  [prompts.py:\_token_layers] [../feature_extraction.py:\_layout_readout_pool]
  [../feature_extraction.py:\_prompted_readout_type]

- `PEFTConfig` must equal the set of config types registered by the parent package's serialization codecs, which is
  checked at import time [\_\_init\_\_.py:PEFTConfig] [../serialization.py:\_validate_codec_config_families]

- Accepted but currently unused: `VeRAConfig.seed_required`, `DoRAConfig.magnitude_axis`, `LoRAConfig.weight_layout`,
  `init` on `AdaLoRAConfig`, `LoRAFAConfig`, and `RandLoRAConfig`, `EVAInitializerConfig.svd` and `allocation`,
  `ParallelAdapterConfig.branch` and `fusion`, `AdaptFormerConfig.placement`, and `OrthogonalAdapterConfig.eps`.
  `PiSSAConfig.svd` and `niter` are only validated and recorded in metadata, and PiSSA always runs a full SVD. No
  `apply_*` reads `train_head` on `IA3Config`, `ScaleShiftConfig`, `PrefixConfig`, `PromptConfig`, or
  `AdaptFormerConfig`; `save_delta` reads it only when such a config is passed as `spec` with `base_model` (without
  `base_model` it rejects any `spec` that is not a `TrainableSpec`) [lora.py:AdaLoRAConfig] [vera.py:VeRAConfig]
  [dora.py:DoRAConfig] [ia3.py:IA3Config] [scale_shift.py:ScaleShiftConfig] [prefix.py:PrefixConfig]
  [prompts.py:PromptConfig] [adapters.py:AdaptFormerConfig] [../serialization.py:\_trainable_spec]
  [../serialization.py:\_require_base_for_unrepresented_trainables]

## Side Effects

- Wrapper initialization uses caller keys, including PiSSA's per-layer fallback. Exceptions include explicit RandLoRA
  seeds, FourierFT without a key and placeholder keys during delta loading. [lora.py:RandLoRALinear]
  [lora.py:apply_fourierft] [lora.py:load_lora_delta] [adapters.py:\_bottleneck_from_state]
- EVA transfers singular values or eigenvalues for deterministic host-side allocation. PiSSA and EVA reduce finiteness
  checks on device. Eager checks transfer scalar results. Other host reads include VeRA key data stored in static
  fields, value hashing via streamed array chunks and eager checks for folding a shift into a bias-free base. A traced
  shift raises `ValueError`. [lora.py:\_eva_rank_allocation] [lora.py:\_finite_initialization]
  [vera.py:\_key_data_tuple] [scale_shift.py:\_fold_scale_shift] [\_compat.py:hash_inexact_pytree]
- On a thrown `numpy.linalg.LinAlgError` or `NotImplementedError`, PiSSA defaults to ordinary LoRA, emits
  `RuntimeWarning` and records `method="pissa_fallback"`. `fallback_init="none"` propagates the exception. Nonfinite
  results fail validation. EVA propagates solver errors. [lora.py:\_pissa_init] [lora.py:\_pissa_metadata]
  [lora.py:\_eva_directions]
- No disk or network I/O; bundles are in-memory `FineTuneBundle` objects [lora.py:extract_lora_delta]
  [adapters.py:extract_adapter_delta]

## Verification

- Run:
  `devenv shell -- uv run pytest tests/training/test_lora.py tests/training/test_labels.py tests/training/test_pissa.py tests/training/test_rank_masked_lora.py tests/training/test_dora.py tests/training/test_adapters.py tests/training/test_ia3.py tests/training/test_vera.py tests/training/test_scale_shift.py tests/training/test_prefix.py tests/training/test_prompts.py tests/training/test_peft_methods.py tests/training/test_peft_invariants.py tests/training/test_peft_wrapper_mapping.py tests/training/test_peft_compatibility_primitives.py tests/training/test_masks.py -q`
