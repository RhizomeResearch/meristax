# `auxinax.training`

## Overview

Plan-driven training subsystem compiling parameter-group rules, learning-rate schedules, mixed-precision/quantization
policies, EMA/SWA/Schedule-Free evaluation views, stateful and SAM/ASAM update steps, paired adapter methods, AdaLoRA
rank controllers, dense or Flora gradient accumulation, optimizer state migration, diagnostics, host offloading, and
single-file or multi-host array checkpoints.

## Interface

- Protocols & Plan Validation (`[_protocols.py]`, `[validation.py]`, `[groups.py]`):

  - Plan and group fields are read-only properties so frozen dataclasses such as Meristax's `TrainingPlan` satisfy the
    structural types. Auxinax consumes this metadata without writing to the plan [\_protocols.py:TrainingPlanProtocol].
  - `PyTree`, `GroupSpecProtocol`, `TrainingPlanProtocol`, `CombinableTrainingPlanProtocol` (`[_protocols.py:__all__]`).
  - `NormalizedPlan`, `validate_plan`, `plan_fingerprint` (`[validation.py:__all__]`). `[_fingerprint.py]` encodes
    static PyTree metadata (including `enum.Enum` values) and key paths for reproducible plan fingerprints.
  - `compile_groups`, `matches_rule`, `preview_groups`, `unmatched_rule_warnings` (`[groups.py:__all__]`), plus
    quantization routing terms `[groups.py:QUANT_PARAM_TERMS]` (`"quant.scale"`, `"quant.zero_point"`) and
    `[groups.py:QUANT_LATENT_TERMS]` (`"quant.latent"`, `"latent_weight"`).

- Configuration, Recipes & Schedules (`[config.py]`, `[recipes.py]`, `[schedules.py]`):

  - `SCHEMA_VERSION`, `OptimizerConfig`, `ScheduleConfig`, `SchedulePoint`, `GradientPolicy`, `AccumulationConfig`,
    `PrecisionConfig`, `PrecisionReport`, `StateQuantizationConfig`, `GroupRule`, `PlanGroup`, `CompiledGroup`,
    `EMAConfig`, `SWAConfig`, `SAMConfig`, `ASAMConfig`, `AdaLoRAControllerConfig`, `GaLoreConfig`, `AdafactorConfig`,
    `DionConfig`, `Dion2Config`, `Dion3Config`, `APOLLOConfig`, `MuonConfig`, `NorMuonConfig`, `AuroraConfig`,
    `PrismConfig`, `KronConfig`, `SOAPConfig`, `ShampooConfig`, `ScheduleFreeConfig`, `LoRAPlusConfig`,
    `ShardingPolicy`, `StateOffloadPolicy`, `LossBundle`, `OptimizerReport`, `OptimizerBundle`, `AccumulationState`,
    `LossScaleState`, `StepCounters`, `RNGStreams`, `TrainState`, `AveragingSourceView` (`[config.py:__all__]`,
    `[__init__.py:__all__]`), plus module `Literal` type aliases `ScheduleKind`, `StepCounter`, `NonFinitePolicy`,
    `Normalization`, `SAMNorm`, `ParameterRounding`, `PrecisionMode`, `StateCodecShorthand`, and `OptimizerName`
    (`[config.py]`).
  - `DEFAULT_NO_DECAY_TAGS`, `OptimizerRecipe`, `no_decay_rules`, `discriminative_adamw_rules`, `head_backbone_adamw`,
    `full_ft_adamw`, `partial_ft_adamw`, `linear_probe_adamw`, `lora_adamw` (with optional `eps=1e-6`),
    `adapters_adamw`, `prompts_adamw`, `bitfit_adamw`, `qat_group_rules`, `qat_adamw`, `qat_scale_only_adamw`,
    `bf16_mixed_precision`, `bf16_master_free_precision`, `bf16_split_master_precision`, `fp16_mixed_precision`
    (`[recipes.py:__all__]`).
  - `build_schedule`, `preview_schedule` (`[schedules.py:__all__]`).

- Dense accumulation retains the Optax `MultiStepsState` layout. It sums or averages in at least FP32, preserves complex
  gradients, and runs the inner optimizer only on completed windows. Named collectives execute on every participant and
  counters select the committed result. A nonfinite primary objective invalidates a guarded window even when its
  derivative is finite.

- `AccumulationConfig.flora_rank` enables a one-sided FP32 sketch for eligible real matrices. Other leaves (and any leaf
  marked `True` in `exclude_mask`, including `"quant.scale"` / `"quant.zero_point"` leaves via
  `OptimizerBundle.flora_exclude_mask`) accumulate densely in FP32 while preserving `None` leaves. A window stores a key
  used to regenerate its projections at the update boundary. `flora_multisteps` returns
  `GradientTransformationExtraArgs` forwarding `**extra_args`, and both compiled accumulation and the weighted
  loss-bundle step use this representation (`[flora.py]`).

- Optimizer Compilation, Transforms & Step Builders (`[builders.py]`, `[transforms.py]`, `[step.py]`,
  `[update_status.py]`):

  - `compile_optimizer`, `optimizer_from_plan`, `adamw_from_plan` (with `caution=False`), `adamw8_from_plan`,
    `galore_adamw_from_plan`, `apollo_adamw_from_plan`, `schedule_free_adam_from_plan`, `hybrid_aurora_adam_from_plan`,
    `hybrid_prism_adam_from_plan`, `hybrid_kron_adam_from_plan`, `muon_adam_from_plan`, `estimate_optimizer_state`
    (`[builders.py:__all__]`). All `*_from_plan` builders and recipes accept
    `state_quantization: StateQuantizationConfig | None`.
    `compile_optimizer(..., project_params_fn=..., project_params_takes_frozen=False)` binds an idempotent
    `(Trainable) -> Trainable` or dynamic `(Trainable, Frozen) -> Trainable` feasibility projector on `OptimizerBundle`
    (recording `"has_project_params_fn"` for strict restore and informational `"project_params_takes_frozen"` in
    `bundle.manifest()`) and exposes `OptimizerBundle.apply_updates`, `OptimizerBundle.apply_split_updates`, and
    `OptimizerBundle.codec_leaf_plans`.
  - `AlwaysSkipNonFiniteState`, `FreezeGroupsState`, `always_skip_nonfinite`, `clip_by_global_norm`, `freeze_groups`
    (`[transforms.py:__all__]`).
  - `init_train_state` (with optional `state_policy`), `init_accumulation_state` (with optional `bundle` or
    `exclude_mask`), `init_loss_scale_state` (`[step.py:init_loss_scale_state]`, re-exported in
    `[__init__.py:__all__]`), `init_rng_streams`, `init_step_counters`, `make_master_params`, `split_bf16_params`,
    `reconstruct_split_params`, `make_update_step`, `make_plan_update_step`, `make_master_update_step`,
    `make_plan_master_update_step`, `make_loss_scaled_master_update_step`, `make_plan_loss_scaled_master_update_step`,
    `make_stateful_loss_scaled_master_update_step`, `make_train_step`, `make_skip_attempt_step`,
    `make_loss_bundle_update_step`, `make_plan_loss_bundle_update_step`, `make_accumulating_loss_bundle_update_step`,
    `make_sam_step`, `make_stateful_sam_step`, `make_sam_train_step`, `make_leaf_state_aggregator`, `sam_cost_report`,
    `LeafStateReduction`, `ModelStateAggregator`, `SAMStepInfo`, `StatefulStepInfo`, `StatefulSAMStepInfo`,
    `AccumulatingLossBundleInfo` (`[step.py:__all__]`, `[_precision.py]`).
  - `UpdateStatus`, `validate_accumulation_complete` (`[update_status.py:__all__]`).

- Controllers, Evaluation, Diagnostics, Offload & Checkpoints (`[adalora.py]`, `[averaging.py]`, `[evaluation.py]`,
  `[diagnostics.py]`, `[offload.py]`, `[serialization.py]`, `[array_storage.py]`, `[state_migration.py]`,
  `[reconfigure.py]`):

  - `AdaLoRAController`, `AdaLoRAState`, `make_adalora_controller`, `adalora_triplet_importance`, `allocate_rank_mask`
    (`[adalora.py:__all__]`).
  - `AveragingState` (`[__init__.py:__all__]`), plus submodule exports `averaging_enabled`, `default_eval_view`,
    `eval_views`, `make_averaging_eval_fn`, `wrap_with_averaging` (`[averaging.py:__all__]`) and `EvalFn`
    (`[config.py:EvalFn]`, imported by `[averaging.py]`); `EvaluationView`, `bind_evaluation_view`
    (`[evaluation.py:__all__]`).
  - `StateLeafSummary` (with `codec_id`, `group_axis`, `fallback_reason`), `OptimizerStateMemorySummary`,
    `OptimizerStateMemoryEstimate`, `optimizer_state_memory_summary`, `estimate_optimizer_state_memory`,
    `low_precision_update_metrics` (accepting `master_residuals=None` for 24-bit split spacing), `codec_state_health`
    (`[diagnostics.py:__all__]`).
  - `with_state_offload`, `offload_optimizer_state`, `restore_offloaded_optimizer_state`, `state_offload_manifest`
    (`[offload.py:__all__]`).
  - `OptimizerStateCheckpoint`, `OptimizerStateRestoreError`, `state_manifest`, `make_state_checkpoint`,
    `make_step_state_checkpoint`, `step_state_from_checkpoint`, `restore_state_checkpoint`, `save_state_checkpoint`,
    `load_state_checkpoint` (`[serialization.py:__all__]`).
  - `ArrayCheckpointLimits`, `save_array_state_checkpoint`, `load_array_state_checkpoint`
    (`[array_storage.py:__all__]`).
  - `StatePolicy`, `CounterPolicy`, `OptimizerMigrationReport`, `StateTransferReport`, `reconfigure_optimizer`,
    `transfer_optimizer_state` (`[state_migration.py:__all__]`, re-exported by `[reconfigure.py:__all__]`).

- `compile_optimizer(convolution_spec=...)` accepts an explicit layout tree or an Equinox routing mode. Muon, NorMuon
  and original PRISM support Fourier kernels. Aurora, Dion/Dion2/Dion3, GaLore and APOLLO support groupwise flattening
  or delegation. The manifest records matrix axes, convolution layouts and delegated leaves by logical parameter ID
  under `method_config["convolution_routes"]`. [Routing guide](../../../docs/research/profiles.md#convolution-kernels)

- `compile_optimizer(method=...)` and `OptimizerRecipe.method` accept typed projected, tensor, hybrid, Schedule-Free and
  paired adapter methods. `Dion3Config` serializes and forwards the Gram recurrence, symmetric kernel and polar dtype
  choices. `LoRAPlusConfig` controls the A/B ratio and anchor. Grouped AdamW derives per-group Magma keys from the
  compiler key. Projected plans enable Magma only on explicit AdamW groups. The compiler rejects Magma when the chosen
  plan has no implementation for it.

- A `ScheduleFreeConfig` given with an `adamw`-named `OptimizerConfig` compiles with `b1=0.0`, because `sf_b1` is the
  method's momentum (`[builders.py:_resolve_method]`); ScheduleFree+ and a config named `schedule_free_adam` keep their
  `b1`. Passed as `method=` over a recipe written for another optimizer, it keeps the recipe schedule's warmup and sets
  `end_lr_ratio=1.0` unless `schedule=` is given (`[builders.py:compile_optimizer]`).

- `[adapter_optim.py]` binds `AdapterPair` logical IDs with their forward scale. `LoRAFAConfig.gradient_input` selects
  whether the optimizer applies the frozen-A correction or the model already supplied corrected gradients.
  `LoRAProConfig` uses FP32 dense-equivalent Adam moments for each pair. The zero-B shortcut depends on the current
  factors, including when a fresh optimizer is initialized from trained adapters.

- `AdaLoRATriplet` and `AdaLoRAFactorState` support per-weight importance and cadence on applied updates. The
  orthogonality penalty is a model loss and lives in Meristax. Composite checkpoints include optional rank state.

- `estimate_optimizer_state_memory` and `compile_optimizer` share `[builders.py:_uses_traced_state_estimate]` so both
  use abstract initialization on the final wrapped `tx.init` (summed via `tree_state_nbytes`) whenever
  `state_quantization.enabled` is `True`, as well as for `[builders.py:_TRACED_STATE_FAMILIES]`, `kron_adam`,
  multi-step/Flora accumulation, explicit convolution routes, mixed group optimizers, forced-FP32 quantizer overrides
  over non-FP32 `precision.moment_dtype`, and groups with `freeze_after_steps`. A conflicting Kron dtype override
  requires single-step, unmixed, unfrozen Kron without Flora, state quantization or convolution routes. Adjust only
  traced real factors (`float32` or `bfloat16`). Keep complex64 and wrapper state intact. Distinguish model fields from
  optimizer slots when classifying `projection`, `mu` and `v`. Single-step plain unmixed AdamW without enabled codecs
  uses per-leaf models (`[state_estimation.py]`, honoring `group_forces_fp32_moments` and counting `1 B/elem` for BF16
  split-master `int8` residuals and `0 B` for `>= float32` leaves); `StateLeafSummary` preserves `codec_id`,
  `group_axis`, and `fallback_reason`, detects `mixed_placement` across multi-buffer `EncodedStateLeaf` children while
  conserving `replicated_bytes + globally_sharded_bytes + unsharded_bytes == total_bytes`, and
  `bytes_by_addressable_device` counts actual JAX buffer sizes for each local shard, including replicas. Logical totals
  use dtype itemsize even on a backend with sub-byte device storage. `OptimizerReport.warnings` flags large-leaf shape
  fallbacks. For `CompandedCodec` on a named partition known at compile time, check both `mu` and `nu` for sharded-axis
  halos (`local_extent % group_size != 0`). `codec_state_health` is JIT-safe and SPMD-aware (`lax.psum` over
  `partition_axes`), handling `AxisType.Explicit` halo resharding, packed odd-width bit-packed leaves (`pad_last > 0`),
  and multi-axis block/channel scale shapes while reporting non-finite value/scale counts, zero/floor-clamped scale
  fractions, all-zero group fraction, and optional `split_residual_saturation_fraction`. Use the same
  `[../optim/codecs.py:_scale_bounds]` as Companded and Blockwise8 to count scales at or below the storage floor. FP16
  scales above `2**-24` can still be subnormal. `low_precision_update_metrics` evaluates split-master survival strictly
  in normal FP32 range so subnormal updates and subnormal half-spacings (`ls <= -119`) never flush under XLA DAZ/FTZ or
  LLVM bitcast-to-`fcmp` rewrites. Complex Adam stores a real squared magnitude. Measured reports count shard bytes on
  each addressable device, including replicas. Attribute `by_group` through the compiled group labels. Shared counters
  and position-indexed slots may have no group, so sum the full leaf table for total storage. Diagnostics and migration
  share state traversal and path encoding in `[_state_tree.py]` (treating `EncodedStateLeaf` as an atomic leaf unit).

## Invariants

- Plan alignment, quantization routing, and group-spec rules (`[validation.py:validate_plan]`,
  `[groups.py:compile_groups]`, `[state_estimation.py:group_forces_fp32_moments]`,
  `[builders.py:_validate_complex_plan_compatibility]`, `[adapter_optim.py:adapter_transform]`): `trainable`, `frozen`,
  `labels`, and `identities` must share an identical PyTree structure (`None` as leaf); every active trainable leaf must
  be `jnp.inexact` (errors report path and dtype) with `frozen is None`, no active `"quant.frozen"` leaves when `lignax`
  is loaded, a non-`"frozen"` group label in `group_specs`, and a unique `logical_id`; no group may match both
  `QUANT_PARAM_TERMS` and `QUANT_LATENT_TERMS` (`ValueError`); `*_no_decay` specs require `weight_decay == False`
  (`GroupRule` cannot re-enable decay on undecayed plan groups); `DEFAULT_NO_DECAY_TAGS` intentionally omits
  `"quant.scale"` and `"quant.zero_point"` so specificity-gated defaults in `compile_groups` do not shadow `priority=0`
  quantizer-specific user overrides. Groups matching `QUANT_PARAM_TERMS` (`"quant.scale"`, `"quant.zero_point"`) default
  to zero-decay FP32-moment `"adamw"` across all 18 optimizer families (ignoring broad rules for
  `optimizer`/`weight_decay` while honoring quantizer-specific rules, using `adam_b1` / `adam_nesterov` on hybrids and
  single-outer `averaging_mask` on `schedule_free_adam`, excluding them from Flora sketching and from SAM/ASAM
  perturbation unless `perturb_quant_params=True`, and reporting `"adamw_fp32_moments"` in
  `OptimizerReport.state_policies` when overriding non-FP32/quantized/non-AdamW configs). `GroupRule` adds
  `terms_any: tuple[str, ...] = ()` (case-insensitive multi-term matching, mutually exclusive with `role`/`tag`;
  quantizer-specific iff every term is in `QUANT_PARAM_TERMS`), `forbidden: bool = False` (rejects active matching
  groups in `compile_groups`, mutually exclusive with `required=True` and all modifiers, excluded from empty-group
  `matched_rule_names` and `unmatched_rule_warnings`), and finite positive non-`bool` `lr_multiplier` validation.
  `GroupRule.freeze_after_steps` and `freeze_after_fraction` resolve against `total_updates` and insert one outer
  `freeze_groups` wrapper (pure `jnp.where` upstream of clipping and `always_skip_nonfinite`, preserving
  `MultiTransformState`, `ScheduleFreeState`, and `AdapterState`) only when at least one group freezes; paired
  `LoRA-FA`/`LoRA-Pro` factors cannot route to `"adamw"` or carry mismatched `LoRA-Pro` freeze horizons (`ValueError`).
  `[builders.py:_build_grouped_schedule_free_transform]` requires participating Schedule-Free groups to freeze together
  while `sf_b1` changes. Their shared interpolation coefficient would otherwise move a frozen evaluation view. Distinct
  horizons are valid after annealing and for AdamW partitions, including quantizer groups. Store their effective
  `adam_b1` in the method manifest. Stage transfers compare both AdamW betas and reset incompatible moments and bias
  correction, preserving independently compatible Schedule-Free or Kron state. `[builders.py:_build_research_transform]`
  keeps one joint `AdapterState` for the native groups. A LoRA-Pro pair stores its dense moments at B. With AdamW
  overrides the compiler chains that update with `MultiTransformState`, passing the native directions through one
  identity partition. The joint clock advances while any native group is active. Each AdamW partition has independent
  bias correction and schedule state. `OptimizerConfig.caution=True` (`C-AdamW`) supports `"adamw"` and `"adamw8"` with
  real trainable leaves, real `precision.moment_dtype` and `use_magma=False`. It excludes quantizer groups from cautious
  masking in both the factorized and partitioned paths. Both paths use `[builders.py:_group_moment_storage]` to select
  FP32 moments for quantizer parameters and, with codecs enabled, groups matching `keep_fp32_tags`.
  `_FactorizedAdamWState` supports mixed moment storage when all groups are AdamW or AdamW8 with no Magma or freeze
  horizons. Forward `axis_name` into `adamw` only when `use_magma=True`. `StateQuantizationConfig` delegates to an
  immutable `StateCodec` (`codec="companded"` default, `"split"`, `"blockwise"`, or a `StateCodec` instance; `from_dict`
  uses closed dispatch for built-ins and rejects `lignax_qspec` / unknown custom codecs with actionable errors);
  `fallback_dtype=None` inherits `precision.moment_dtype`, `adamw8_from_plan` enforces `enabled=True` with
  `Blockwise8Codec`, and enabled `StateQuantizationConfig` rejects complex trainable plans at compile time and surfaces
  codec `state_policies` ahead of `NorMuonConfig`/convolution labels. The compiler permits complex trainable leaves for
  plain AdamW (`caution=False`, without `StateQuantizationConfig`) and the Aurora, PRISM, Muon, NorMuon and Kron hybrids
  without `StateQuantizationConfig`. Kron groups apply Kron to every leaf. The other matrix/Adam hybrids delegate
  complex leaves to Adam. Other compiler families reject complex trainable parameters during validation.

- `[config.py:KronConfig]` records the canonical `preconditioner_mode` in the method manifest. Changing geometry
  restarts the Kron factors and momentum age without disturbing compatible AdamW partitions. In
  `[state_migration.py:_group_transfers]`, keep the first-fit flag with inherited factors. Restart a group that mixes
  new and fitted factors. A one-to-one relabel carries the advanced key, while splits and merges use separate
  destination streams. Fold the new plan fingerprint into fresh Kron and AdamW keys on a change of plan.

- For real losses on complex parameters, `[step.py:_euclidean_gradients]` conjugates
  [JAX cotangents](https://docs.jax.dev/en/latest/301/cookbook.html#complex-numbers-and-differentiation) exactly once
  before accumulation, SAM perturbations or optimizer updates. Use `[step.py:_value_and_grad]` for step helpers. The
  observed differentiation hook supplies unmodified JAX cotangents alongside its observations. Direct
  `OptimizerBundle.update` calls take Euclidean gradients from the caller.

- Schedule clocks, fail-closed config variants, projected updates, and evaluation views (`[config.py:ScheduleConfig]`,
  `[config.py:OptimizerBundle]`, `[builders.py:_SCHEDULE_CLOCK_STATES]`,
  `[builders.py:_require_optimizer_schedule_clock]`, `[builders.py:_apply_gradient_policy]`,
  `[averaging.py:wrap_with_averaging]`, `[averaging.py:make_averaging_eval_fn]`, `[averaging.py:_require_initialized]`):
  `ScheduleConfig.total_steps` counts intervals of `steps_per_interval` updates while `total_updates`
  (`total_steps * steps_per_interval`) drives `OptimizerReport.total_steps`, SWA start steps, `freeze_after_fraction`
  resolution, and default previews; `step_counter="attempt"` advances `ScaleByScheduleState`, `_FactorizedAdamWState`,
  and `FreezeGroupsState.freeze_count` on rejected/skipped attempts and is forbidden (`NotImplementedError`) for
  Schedule-Free Adam, GaLore, APOLLO, Adafactor, Dion/Dion2/Dion3, SOAP, Shampoo, LoRA-FA and LoRA-Pro, whose
  learning-rate counts also drive optimizer state. Several `Literal`-typed config options fail closed
  (`ScheduleConfig(step_counter="micro")`, `GradientPolicy(nonfinite="raise")`, non-default `AccumulationConfig`
  remainder/reduction/finite policies, `PrecisionConfig` with `update_compute_dtype != float32` or
  `cast_back != "nearest"`, `GaLoreConfig(basis_method != "svd")`, and non-`"adamw"` `fallback_optimizer` on
  `APOLLOConfig`/`MuonConfig`). `MuonConfig` and `NorMuonConfig` use `beta1` and `ns_iters`; `MuonConfig.from_dict` also
  reads the earlier field names. `OptimizerBundle` never retains `plan.frozen`;
  `(project_params_fn, project_params_takes_frozen)` is validated via `_validate_projection_mode` across
  `compile_optimizer`, `OptimizerBundle`, `wrap_with_averaging`, and `make_averaging_eval_fn`. `OptimizerBundle.update`
  (and `update_with_status`) pops `"frozen"`, forwards it only when `project_params_takes_frozen=True` and EMA/SWA or
  Schedule-Free is active (raising `ValueError` if omitted), and discards it otherwise; `OptimizerBundle.apply_updates`
  resolves default `stochastic` from `precision_config.parameter_rounding` and applies `_apply_validated_projection`
  (threading `frozen` and `takes_frozen`) when `project_params_fn` is set and Schedule-Free is not active. Enabled
  EMA/SWA wrappers require current parameters on `update`, forward `frozen` to inner `ScheduleFreeState` transforms when
  active, project iterates at most once for `source_view in {None, "optimizer"}` when Schedule-Free is inactive, and
  project resolved `"ema"`/`"swa"` views in `eval_params` (which requires host execution outside `jax.jit` with
  `count > 0`); `eval_params(..., view="optimizer")` returns `params` verbatim before calling `eval_fn`, custom 3-arg
  `EvalFn` callbacks remain supported when `project_params_takes_frozen=False`, and `bind_evaluation_view` forwards
  `frozen=plan.frozen`.

- Precision, split-master storage, accumulation, quantization PRNG, window-atomic `model_state`, and CUDA-graph-safe
  step commits (`[_precision.py:validate_precision]`, `[_precision.py:split_bf16_params]`,
  `[_precision.py:reconstruct_split_params]`, `[transforms.py:always_skip_nonfinite]`, `[transforms.py:freeze_groups]`,
  `[step.py:init_rng_streams]`, `[step.py:make_leaf_state_aggregator]`, `[step.py:_check_accumulation_guard]`,
  `[step.py:_commit_update]`, `[step.py:_commit_model_state_and_advance]`, `[step.py:_make_sam_core]`):
  `PrecisionConfig.accumulation_dtype` must equal `AccumulationConfig.accumulate_dtype`; `master_params="split"`
  (`bf16_split_master_precision`, reporting `mode="master_split_bf16"`, `master_param_dtypes=("int8",)`,
  `cast_back="split_bf16_int8"`) stores 1 B/elem `int8` half-shifted ULP residuals on BF16 leaves (`None` on
  `>= float32` leaves), allows `parameter_rounding in ("nearest", "stochastic")`, requires
  `master_param_dtype == float32` and at least one BF16 trainable leaf, rejects FP16/complex leaves,
  `ScheduleFreeConfig`, and BF16 QAT latent weights (via plan tags, `.weight`+`.quantizer` wrappers, or passive
  `lignax.roles`), and rejects direct-parameter step helpers (including `make_sam_step`, `make_stateful_sam_step` and
  `LossBundle` helpers) plus non-split standalone optimizer states (`HyperballState`, `SodaState`, `ScaleByPionState`).
  `OptimizerBundle.update` fails closed when `master_residuals` is omitted under split mode and reconstructs 24-bit
  weights for decoupled weight decay, projection, EMA, and SWA (with step-0 EMA/SWA seeded from 24-bit reconstructed
  weights in `init_train_state`); `make_train_step` and `make_sam_train_step` (one accumulation step, perturb visible
  BF16 weights and commit the second gradient to the split weights) perform Paired-Delta commits via
  `apply_split_updates`, while RNG-free master helpers (`make_master_update_step`,
  `make_loss_scaled_master_update_step`) accept deterministic split rounding and reject stochastic split rounding.
  `parameter_rounding="stochastic"` under `master_params="never"` requires at least one BF16 trainable leaf and an owned
  rounding stream in the step. Wider trainable leaves may coexist with BF16. FP16 leaves require a different policy.
  Both split and master-free parameter rounding use `GradientPolicy.resolve_partition_axes()`. Fold in the resolved
  partition indices only. Inferred and explicit partitions must produce identical draws and replicas must agree given
  the same input and root key. `RNGStreams` carries four required streams
  `(forward, sam, stochastic_rounding, quantization)` with `quantization` derived via `fold_in(root, 0x5155414E)` so the
  other three remain bit-identical; `pass_quantization_key=True` passes `quantization_key` by keyword without
  `inspect.signature` reflection, replays it identically across SAM Pass 1 and Pass 2, advances `rng.quantization` on
  finite committed microbatches, and never pre-folds `axis_index`. Loss-scaled and stateful master step builders require
  `gradient_policy.nonfinite="skip"` when `accumulation.steps > 1` (`NotImplementedError`), and unpacked
  `make_stateful_loss_scaled_master_update_step` rejects `accumulation.steps > 1` with
  `state_policy="optimizer_step_aggregate"` (`ValueError`); `model_state_aggregator` requires
  `state_policy="optimizer_step_aggregate"` (`ValueError`); `make_accumulating_loss_bundle_update_step` rejects
  `_LeafStateAggregator` configs with `step_update != "replace"` (`ValueError`) and validates the normalized primary
  loss, aggregated model state, averaged gradients, projected weights and optimizer slots even under `nonfinite="none"`.
  `init_train_state` allocates distinct zeroed `pending_model_state` templates (when `accumulation.steps > 1`,
  `model_state is not None`, and `state_policy in (None, "optimizer_step_aggregate")`) and distinct zero
  counters/masters so `TrainState` is safely donatable via `donate_argnums`. BF16/FP16 observers have FP32 pending
  buffers, including on restore via `step_state_from_checkpoint`. Leaf reductions cast to the committed dtype at the
  boundary. Both composite factories (`make_train_step`, `make_sam_train_step`) require the frozen tree as the third
  positional step input across JIT and thread it dynamically into `optimizer.update_with_status` /
  `optimizer.apply_updates` when `project_params_takes_frozen=True` (via internal `takes_frozen_arg=True`); all 12
  non-composite parameter-updating step builders reject `project_params_takes_frozen=True` with `ValueError` via
  `_require_unary_projection` ahead of precision or closure warnings. `_plan_loss` inspects
  `getattr(plan, "frozen", None)` via zero-import `_frozen_has_quantized_payload` (`type(node).__module__` matching
  `"lignax"` with at least one concrete array leaf) and emits a `UserWarning` (with `_AUXINAX_SKIP_FILE_PREFIXES`)
  advising composite steps when quantized arrays would be closed over. Only SAM needs the plan at construction for its
  perturbation mask. Window-atomic commits taint `acc.all_finite` on any rejected mid-window microbatch (including raw
  nonfinite gradients in frozen groups and observer-only failures), reset window-pending state only when the window
  actually closes (`next_microsteps == 0`) to stay aligned with `optimizer_state` on boundary candidate-overflow
  rollback, and honor `freeze_model_state_after_steps`. Step commits, `always_skip_nonfinite`, `freeze_groups`,
  `_LeafStateAggregator`, and EMA/SWA updates select via `_select_scalar` (direct `jax.lax.select` when shapes and
  dtypes match, falling back to `jnp.where`) without top-level `jax.lax.cond` (and with zero `while` loops on
  `accumulation.steps == 1` projected steps), while finiteness guards (`always_skip_nonfinite`, `_tree_all_finite`) use
  `_tree_inexact_all_finite` to skip non-inexact leaves (such as `int8` split residuals) at trace time and combine
  shape-cached `@jax.jit` checks via `jnp.all(jnp.stack(...))`. Finiteness and acceptance require agreement across
  declared parameter-partition axes (`[step.py:_agree_across_axes]`).

- Checkpoint trust boundaries and schema compatibility (`[serialization.py:load_state_checkpoint]`,
  `[serialization.py:make_step_state_checkpoint]`, `[serialization.py:_compatibility_view]`,
  `[_checkpoint_tree.py:_FIELD_SCHEMA_DATACLASSES]`, `[_checkpoint_tree.py:_strict_json_equal]`,
  `[array_storage.py:_prepare_array_load]`, `[array_storage.py:_schema_without_scalar_values]`,
  `[array_storage.py:_reject_symlinked_parents]`, `[array_storage.py:_open_checkpoint_file]`): `load_state_checkpoint`
  refuses to unpickle unless `trusted=True` (`OptimizerStateRestoreError`); `make_step_state_checkpoint` stores optional
  `adalora_state`; split-master checkpoints require `master_params` (and `rng` when `parameter_rounding="stochastic"`).
  `EncodedStateLeaf` encodes under `"encoded_state_leaf"` schema kind recording `codec_id`, `role`, `logical_shape`, and
  JSON-canonical `metadata` checked via `_strict_json_equal` (`1 != True`), while `_schema_without_scalar_values` strips
  `"value"` only on `"scalar"` nodes so `"value"` keys inside codec `metadata` are preserved; `array_storage.py`
  supports `ml_dtypes` (FP8/FP4/E8M0) raw NPY serialization using raw byte shards (`array_storage.py:_write_shard`,
  `array_storage.py:_load_piece`) and template dtype descriptors and cross-mesh restore. `RNGStreams` (4 required
  fields) and `StepCounters` retain `"dataclass"` schema kind in `_FIELD_SCHEMA_DATACLASSES`; other registered PyTrees
  (including 0-child registered PyTrees such as `lignax.DynamicQuantizer`, `eqx.nn.Identity`, and custom non-dataclass
  PyTrees) encode via one unified `definition.node_data() is not None` `"registered_pytree"` branch in
  `_checkpoint_tree.py` with `definition.unflatten(...)` restoration. Recurse one level at a time, checking child keys,
  nested dictionaries and encoded moment metadata. Export independent copies of nested method descriptors. Check the
  format identifier (`auxinax.training.optimizer_state` or `auxinax.training.array_state`) independently of the version.
  An identical version number does not make different formats interchangeable. `3.0.0` uses a clean `SCHEMA_VERSION = 1`
  / `_VERSION = 1` baseline (removing pre-PyPI Rollfast `1.x` and `2.x` manifest/schema backfill shims and duplicate
  manifest alias keys): strict manifest restore checks canonical `_COMPATIBILITY_FIELDS` (`optimizer`, `schedule`,
  `gradient_policy`, `accumulation`, `precision`, `sharding`, `state_offload`, `state_quantization`, `method_config`,
  `ema`, `swa`, `eval_params_kind`, `eval_views`, `default_eval_view`, `has_project_params_fn`;
  `"project_params_takes_frozen"` is informational). Array checkpoint I/O rejects symlinked parent directories
  (`_reject_symlinked_parents`) and opens checkpoint files with `O_NOFOLLOW` + `S_ISREG`, enforces
  `ArrayCheckpointLimits` and SHA-256 checksums before NPY header parsing, requires gapless shard grids, and enforces
  cross-process generation agreement. Compare materialized counters with the manifest on array save and strict restore.
  For composite state, `[update_status.py:_validate_window_position]` also requires the observer and optimizer window
  positions to agree within the configured range. Check supplied components during initialization and when packaging
  step checkpoints. Skip tracers and shape-only templates. Standalone weighted windows own their gradient counter. A
  closed composite window cannot hold a valid pending observer. When aggregating model state across microbatches,
  require a proposal on every call. Explicit aggregate initialization checks for a valid observation in a finite partial
  window. Failed windows and policies without aggregation can have an empty buffer. The template supplies structure and
  placement, so ignore its initial counter values. Share stitched host buffers among replicas with the same destination
  bounds. Exchange participant status after local restore as well as read, write and publication. Restoring to a
  concrete uncommitted single-device template keeps the leaf movable for the next sharded JIT call. Array checkpoints
  index typed PRNG keys by logical key coordinates. The trailing key-word dimension belongs to each shard's payload.
  Both concrete and shape-only templates supply the typed key dtype for reconstruction.

- `always_skip_nonfinite` guards both input gradients and inexact leaves of the candidate direction and optimizer state.
  All parameter-updating factories use `_commit_update`. Split storage keeps both halves for zero deltas. An explicit
  projection may still change a frozen coordinate. Commit both copies only when `status.update_applied` and the final
  vote permit it. Direct helpers use the optimizer guard. Guarded steps add a joint vote. They check the projected
  visible parameters, master parameters and completed optimizer state across parameter shards. An accumulating window
  can carry an invalid gradient marker up to its boundary. Exclude the reset dense or Flora buffer from the completed
  vote. Keep any EMA or SWA slots in that vote. Materialize the final scalar with `optimization_barrier` before
  selecting between candidate and previous state to bound compiler work on large trees. Preserve the previous state on
  candidate rejection, including guard diagnostics, and advance only the applicable attempt clocks. A guard rejection on
  an invalid accumulated gradient still updates the guard diagnostics. A bad primary loss or unscaled gradient backs off
  dynamic loss scaling. An invalid optimizer slot or observer with a finite objective and gradients does not.

- All loss-bundle builders require a single-step optimizer. Share `_reduce_microbatches` with SAM. Accumulate gradient
  numerators and totals before dividing once, widening small counts to at least INT32. For fixed scan or restore
  layouts, supply `loss_template` to `init_accumulation_state` and the same `model_state_aggregator` as the step. The
  initializer reads only tree metadata, shapes and dtypes from the template. Window reset keeps those buffers and
  invalidates pending state.

- Standalone weighted windows carry their config as static PyTree metadata. Strict array restore checks the separately
  recorded `external_accumulation_config` against the template.

- Mixed-precision steps preserve FP16 narrowing and its transpose under GPU compilation (`[step.py:_cast_step_leaf]`).
  The private observed differentiation hook in `_make_stateful_master_step` pairs gradients with operand observations.
  Its benchmark caller votes on loss, state and observations separately, so a rejected finite gradient cannot trigger
  loss-scale backoff.

- Staged transfers resolve indexed and parameter-shaped storage via logical IDs, including `ScheduleFreeState` per-leaf
  trees (`z`, `weight_sum`, `lr_max`, `scheduled_lr`). Projected moments and their coordinates transfer together.
  `state_migration.py` unwraps nested `FreezeGroupsState` (and normalizes plain AdamW
  `_FactorizedAdamWState <-> MultiTransformState` transitions, including cross-family migrations from `"adamw"` source
  groups such as hybrid QAT -> AdamW E2E-QP, resetting mismatched clocks cleanly) so `same_layout`, `EMA`/`SWA` buffers,
  and `AlwaysSkipNonFiniteState` survive adding/removing `freeze_after_steps`, emitting `"freeze_schedule"` in
  `report.clock_behavior` only when freeze horizons are observed and seeding newly added `freeze_count` via
  `[state_migration.py:_extract_global_step_counter]` under `"continue_global_step"`. Match counters by their state type
  and local group path. Ignore the final learning-rate transform's chain index when optional decay moves it. Preserve
  the path of any nested matrix and Adam partitions. Keep a one-to-one AdamW group's rounding key with its moments even
  when an independent Kron group changes its update rule. Keep floating slots named `count` or `freeze_count` as
  parameters. Ignore paused groups when seeding a new schedule. Switching from an attempt clock to an applied-update
  clock requires an unambiguous algorithm age. Report an ambiguous reset in `mismatch_reasons`. `EncodedStateLeaf`
  transfers and offloads atomically: `offload.py` evaluates `min_bytes` against `leaf.nbytes` and moves all child
  buffers together while preserving per-buffer reference shardings, and `state_migration.py` verifies `codec_id`,
  `role`, `logical_shape`, `metadata()`, and child buffer shapes/dtypes (`strict=True` raises `ValueError`;
  `strict=False` resets the leaf and records a `codec mismatch` reason in `report.mismatch_reasons`). Clock reports
  distinguish groups that restart from groups that keep their counts. Match quantizer roles as well as IDs. Starting a
  new scale or zero-point in a shared Adam group resets that group's moments and bias-correction counter together.
  Independent clocks can continue. After all strict compatibility checks pass, `reconfigure_optimizer` (and delegating
  `transfer_optimizer_state`) emits a `UserWarning` (via `_AUXINAX_SKIP_FILE_PREFIXES`) if `project_params_fn` is
  dropped or `project_params_takes_frozen` changes between stages. The finite guard shares the step helpers'
  parameter-partition agreement rule.

## Side Effects

- Import-time PyTree registration (`[config.py:LossBundle]`, `[config.py:AccumulationState]`,
  `[config.py:StepCounters]`, `[config.py:RNGStreams]`, `[config.py:TrainState]`): Registers frozen dataclasses in JAX's
  global PyTree node registry at import time.

- Filesystem checkpoint I/O (`[serialization.py:save_state_checkpoint]`, `[serialization.py:load_state_checkpoint]`,
  `[array_storage.py:save_array_state_checkpoint]`, `[array_storage.py:load_array_state_checkpoint]`): Writes/fsyncs
  atomic pickle files or multi-rank `.{name}.generations/{generation}/rank-*/*.npy` shard directories and JSON
  manifests, and reads checkpoint files from disk.

- Device-host transfers, collectives & warnings (`[offload.py:offload_optimizer_state]`,
  `[offload.py:restore_offloaded_optimizer_state]`, `[evaluation.py:bind_evaluation_view]`,
  `[averaging.py:_require_initialized]`, `[update_status.py:validate_accumulation_complete]`,
  `[schedules.py:preview_schedule]`, `[adalora.py:AdaLoRAController.rank_report]`, `[step.py:_agree_across_axes]`,
  `[array_storage.py:save_array_state_checkpoint]`, `[array_storage.py:load_array_state_checkpoint]`,
  `[step.py:_check_direct_precision]`, `[step.py:_plan_loss]`, `[state_migration.py:reconfigure_optimizer]`,
  `[serialization.py:make_state_checkpoint]`): Transfers arrays/counters between device and host via `jax.device_get` /
  `jax.device_put`, runs SPMD and multi-host collectives (`jax.lax.psum`, `process_allgather`, `broadcast_one_to_all`),
  queries `importlib.metadata.version("auxinax")` in `OptimizerBundle.manifest()`, and emits `UserWarning` via
  `warnings.warn` when master parameters or loss scaling are bypassed, when plan-closing step helpers close over
  `lignax`-backed quantized `plan.frozen` arrays, or when staged reconfiguration drops or flips parameter projection
  mode.

## Verification

- Run the plan and step tests together with their mesh and research-profile checks:

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest \
      tests/training tests/test_multidevice_cpu.py tests/test_research_profiles.py tests/test_convolution.py
  ```
