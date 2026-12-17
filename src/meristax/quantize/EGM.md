# meristax.quantize

## Overview

Quantization of Equinox models on top of `lignax` (`>=0.3.0,<0.4.0`): weight, activation, and low-precision hardware
compute plans (`ComputeLinear`), activation calibration, post-training weight quantization (GPTQ, block reconstruction,
scale migration, mixed precision), tuning of fixed codes, and QLoRA initialization. `lignax` owns formats, quantizers,
compute policies/kernels, and the solvers for one array; this package finds the arrays in a model, observes their
inputs, and puts the results back.

Callers import it as `import meristax.quantize as mxq`. `import meristax` imports neither this package nor `lignax`.
`[__init__.py]` lists the public names; every module with a leading underscore is private, and its `__all__` lists the
names that other modules of the package use.

Modules, each importing only from the lines above it:

| Module                                                         | Role                                                                        |
| -------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `_plan.py`                                                     | Types of projections, weight plans, rounding and reading of weights         |
| `_resolve.py`, `_fixed.py`                                     | Forward pass of quantized models, trainable scales over fixed codes         |
| `_placement.py`, `_report.py`                                  | Device placement and sharding, finite JSON reports, health check            |
| `_compute.py`                                                  | Low-precision hardware compute plans, inspection, preparation, and backends |
| `_paths.py`                                                    | Logical paths, leaves by path, plan matching, model digest                  |
| `_bias.py`                                                     | Rounds biases to the grid of an integer accumulator                         |
| `_adaround_math.py`                                            | Pure math of the reconstruction: rounding variable, Adam, Fisher sketch     |
| `_act_plan.py`                                                 | Activation plans, installation and removal of activation quantizers         |
| `_configs.py`                                                  | Settings of the post-training stages                                        |
| `_collector_rt.py`                                             | Statistics from inside a forward pass, batch loop, merge over hosts, DEQ    |
| `_input_sums.py`                                               | Sums over input vectors in bounded chunks; knows nothing about models       |
| `_dataflow.py`                                                 | Use-def graph of a traced model; knows nothing about quantization           |
| `_qlora_stream.py`, then `_loftq.py`                           | Layer selection, SVD and adapters for both QLoRA methods; LoftQ             |
| `_topology.py`                                                 | What the graph says about projections: shared inputs, bridges, trunks, MACs |
| `_block_stream.py`                                             | Runs a stack of blocks one block at a time from a host cache                |
| `_calibrate.py`                                                | Activation ranges                                                           |
| `_input_stats.py`                                              | Input statistics of weights, as a bundle or through a visitor               |
| `_migrate.py`, `_ptq.py`, `_reconstruct.py`, `_sensitivity.py` | Scale migration, GPTQ, learned rounding, sensitivity scores                 |
| `_cloq.py`, `_allocate.py`                                     | CLoQ; choice of formats within a budget                                     |
| `_pipeline.py`                                                 | All stages in one call                                                      |

## Interface

Conventions that hold for all functions below:

- `fn(model, *batch)` runs the model. An element of `batches` that is a plain `tuple` is unpacked; any other batch (a
  `NamedTuple` too) is one argument. If `fn` fails on a `list`, `[_collector_rt.py:add_call_hints]` adds a note.
  `batches` is an iterable or a function that returns one.
- `device` is where blocks or layers are staged to compute. New leaves go to the device and sharding of the ones they
  replace, except for the QLoRA functions, whose result is on `device` if it is given.
- `allow_stale` accepts statistics of other parameter values. `allow_nonconverged_deq` accepts a `DEQBlock` of which
  more than 10% of the solves do not converge, or one diverges.
- Reports are frozen dataclasses. All but `ActivationPlanReport` have `to_dict()` (finite JSON) and `summary()` (plain
  text).

### Weight plans

- `weight_plan(model, spec, *, target=None, min_in_features=64, allow_conv=False, include_head=False, include_embeddings=False, tagger=None) -> lignax.QuantPlan`
  `[_plan.py:weight_plan]` selects `eqx.nn.Linear.weight`, and with `allow_conv` the weights of `eqx.nn.Conv` and
  `eqx.nn.ConvTranspose`, grouped or not.
  - Both store `(out, in / groups, *kernel)`, so one code path serves them. Test for `[_plan.py:CONV_TYPES]` or
    `[_plan.py:PROJECTION_TYPES]` instead of naming the classes.
  - Excludes `WeightNormLinear`, everything inside PEFT wrappers, and the tags in `[_plan.py:_ALWAYS_EXCLUDED_TAGS]`.
  - On a convolution, `Channel((-1,))` becomes `Channel(tuple(range(-(ndim - 1), 0)))`, so that a scale covers one
    output channel. Convolutions are skipped if the spec has `Block` or `Block2D` scales `[_plan.py:adapt_conv_spec]`.
  - Returns one `lignax.Rule` per adapted spec with escaped literal paths, so plans are small and serializable. Raises
    `ValueError` on quantized weights, and with the reasons if nothing matches.
  - `[_plan.py:select_weights]` is the one place that decides. It returns the plan, and by path the reason why each
    other weight stays in float: `peft_wrapper`, `conv_disabled`, `non_projection` (such as `eqx.nn.Embedding`),
    `excluded_tag`, `head`, `embedding`, `target_mismatch`, `min_in_features`, `conv_spatial_block` or
    `incompatible_layout` (such as blocks that do not divide the width). `[_plan.py:weight_leaves]` yields the
    candidates: float leaves named `weight` with two axes or more, so no biases and no scales of norms.

### Activation plans and calibration

- `ActivationSite(path, kind, spec, asymmetry_reason)`, `ActivationPlan(sites, asymmetry)`,
  `ActivationPlanReport(matched, skipped)` `[_act_plan.py]`. `kind` is `"input"`, `"output"`, `"q"`, `"k"`, `"v"` or
  `"probs"`; the paths are `<module>.quantizer`, `<module>.output_quantizer` and `<attention>.act_quant.<kind>`.
- `activation_plan(model, spec, *, target=None, allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, include_conv_outputs=False, asymmetry="auto", min_in_features=1, tagger=None) -> ActivationPlan`
  `[_act_plan.py:activation_plan]`
  - Selects the inputs of `Linear`, `Conv` and `ConvTranspose` projections, the `act_quant` sites of every module with
    that field, and with `include_conv_outputs` the results of the selected convolutions. A module names its inner
    projection with `_act_quant_target_attr` (`ClippableLinear`); a PEFT wrapper around a projection is wrapped as a
    whole.
  - `include_qkv_inputs` adds the `q`, `k` and `v` slots, and the result of each projection that its parent names in
    `_product_operand_children()`, because it multiplies another activation there (`AudioAttention.relative_k_proj`).
    This is an ordinary `"output"` site, whatever `include_conv_outputs` says. Results are always two-sided.
  - On the channels-first arrays of a convolution, a dynamic scale per token, `Channel((-1,))`, becomes one per
    position. Raises `ValueError` with the reasons if nothing matches.
  - `asymmetry="auto"` uses a one-sided integer range for attention probabilities, and for inputs that a module declares
    through `_one_sided_input_children()`, and rewrites `spec.range` to match. The others are `"from_spec"` and
    `"symmetric_only"`.
- `explain_activations(model, plan, *, tagger=None) -> ActivationPlanReport` gives the reason for each skipped site,
  such as `conv_outputs_excluded`, or `qkv_inputs_excluded` for the `q`, `k` and `v` slots and results that are product
  operands. `unsupported_attention` marks a module whose class name contains `attention`, that has no `act_quant` field,
  and that holds no other module named so, since a block around attention layers computes no product of its own.
- `prepare_activations(model, plan) -> M` installs dynamic quantizers, and refers static and learned specs to
  `calibrate_activations`. `strip_activations(model) -> M` removes all activation quantizers.
- `calibrate_activations(model, plan, fn, batches, *, mode="static", method="minmax", percentile=99.99, num_candidates=100, max_histogram_channels=4096, allow_unobserved=False, allow_nonconverged_deq=False, align_biases=True, device=None) -> tuple[M, CalibrationReport]`
  `[_calibrate.py:calibrate_activations]`
  - `mode` is `"static"` or `"learned"` and decides the quantizer, whatever range the spec declares. `method` is
    `"minmax"`, or `"percentile"` or `"mse"` from a histogram that is collected in the same pass.
  - With `device`, sites inside streamable stacks are observed one block at a time, and the rest with one more pass of
    the model where it is.
  - Every range includes zero. A method that clips a range to nothing keeps the observed range and logs a warning.
  - Raises on NaN or Inf, and on sites that never run unless `allow_unobserved` leaves them in float.
  - With `mode="static"` and `align_biases`, the result goes through `align_biases`.
- `align_biases(model) -> M` `[_bias.py:align_biases]` rounds biases to multiples of `input scale * weight scale`, in
  `float32` like ONNX Runtime. `QLinearConv` and `QGemm` do so anyway, so an aligned bias is the same number on integer
  and float kernels. An unaligned one differs by up to half a step, which moves values across rounding boundaries of the
  next quantizer.
  - Changes the `float32` bias of an `ActQuantized` `Linear`, `Conv` or `ConvTranspose` with a static input quantizer
    with one scale, and a single-level `QArray` weight with one scale per tensor or output channel. Other layers, and
    biases beyond `int32` codes, stay as they are. A changed bias stays on its devices, with its sharding.
  - Bias correction and alignment are independent. Correction moves a bias to remove the mean error of a quantized
    weight, so it comes first, and alignment then rounds the corrected bias. This is the order of `quantize_ptq`, whose
    health summary and drift describe the aligned model. Weights that are quantized after a static calibration need a
    call of `align_biases` by the user.
- `CalibrationReport(mode, method, batches_processed, sites, deq_stats={})`,
  `SiteCalibrationStats(path, observed, sample_count, min_val, max_val, scale, zero_point, eps_clamped, clip_min=None, clip_max=None, clipping_fraction=None, valid_mask_active=False, zero_row_fraction=None)`.

### Input statistics

- `collect_input_stats(model, fn, batches, *, plan=None, stats=("hessian_full",), max_stats_device_bytes=1 << 30, conv_chunk_bytes=64 << 20, allow_unobserved=False, allow_nonconverged_deq=False, device=None) -> InputStatsBundle`
  `[_input_stats.py:collect_input_stats]`. `stats` names any of `"hessian_full"` (`lignax.ptq.InputStats`),
  `"hessian_diag"`, `"act_abs_max"` and `"act_minmax"`. Activation quantizers are ignored. Blocks are streamed only if
  `device` is given.
- `InputStatsBundle(model_digest, stats_requested, shared_groups, bridges, sites, deq_stats, report)`;
  `SiteInputStats(input_stats, hessian_diag, act_abs_max, act_min, act_max, act_abs_mean_valid=True)`;
  `StatsCollectionReport(sites, deq_stats, num_waves)`;
  `SiteStatsReport(logical_path, physical_path, sample_count, valid_mask_active, zero_row_fraction, skip_reason, macs_per_example=None, shift_cancellation_warning=False)`.
  `skip_reason` is `unsupported_layer`, `stacked_weight`, `grouped_conv`, `non_zero_padding_conv`
  `[_topology.py:unsupported_reason]` or `unobserved`.
- A transposed convolution counts as one with a stride of one that reads its input with zeros between the pixels, as
  Equinox computes it `[_input_sums.py:PatchLayout]`. Its Hessian contains these zeros; its MACs do not.
- `DEQConvergenceStats(total_examples, non_converged_count, mean_depth, max_depth, max_residual_error, non_converged_fraction)`
  `[_collector_rt.py:DEQConvergenceStats]` is the value type of `deq_stats`, by path of the `DEQBlock`, in
  `CalibrationReport`, `StatsCollectionReport`, `InputStatsBundle`, `WeightPTQReport` and `CLoQReport`.

### Scale migration

- `migrate_scales(model, stats_or_fn, batches=None, *, config="smoothquant", plan=None, allow_empty=False, allow_stale=False, allow_nonconverged_deq=False, device=None) -> tuple[M, InputStatsBundle | None, MigrationReport]`
  `[_migrate.py:migrate_scales]` moves per-channel scales, and with `"repq_ln"` shifts, across bridges without changing
  the function that the model computes.
  - Statistics it needs `[_migrate.py:_NEEDED_STATISTIC]`: `act_abs_max` for `"smoothquant"`, `hessian_full` and a
    `plan` for `"awq"`, `act_minmax` for `"repq_ln"`.
  - Given a bundle, it also returns the bundle for the new model; given `fn`, it returns `None` in its place.
  - Bridges that leave a norm come first, then those between two projections. Changes stay pending in
    `[_migrate.py:_Rescaling]` until the end, so each parameter is rounded to its dtype once.
- `transport_input_stats(stats, transforms, *, new_model_digest, expected_model_digest=None, allow_stale=False) -> InputStatsBundle`
  applies `x -> (x - shift) / scale` to statistics. A shift invalidates magnitudes, extrema and a diagonal Hessian
  without its full one.
- `MigrationReport(method, bridges, model_digest_before, model_digest_after)`;
  `BridgeMigrationEntry(upstream_path, downstream_paths, physical_path, kind, status, skip_reason, scale_min=None, scale_max=None, scale_p99=None, num_clamped_channels=0, shift_folded=False, shift_cancellation_warning=False)`
  `[_topology.py:BridgeMigrationEntry]`. `kind` is `"affine"` if a shift can move too (from a norm with a bias into
  projections with a bias that read no zeros around or between pixels), otherwise `"multiplicative"`; `status` is
  `"eligible"`, `"migrated"` or `"skipped"`.
- Skip reasons, by the place that decides:
  - trace `[_topology.py:_norm_bridges]`: `weightless_norm`, `open_consumer_fanout`, `other_downstream_input`,
    `parameter_read_elsewhere`;
  - layers at the ends `[_topology.py:_endpoint_problem]`: `peft_wrapped`, `already_quantized`,
    `finite_clippable_bounds`, `grouped_conv`, `stacked_weight`, `untargeted_downstream`;
  - method `[_migrate.py:mark_unusable_bridges]`: `shift_not_absorbed` (`"repq_ln"`);
  - formats and statistics `[_migrate.py:_Migration.skip_reason]`: `upstream_rows_share_scale` (`"awq"`),
    `no_input_statistics`.

### Weight quantization

- `quantize_weights(model, plan, *, fn=None, batches=None, stats=None, config=None, device=None, compute_dtype=None, allow_stale=False, allow_nonconverged_deq=False) -> tuple[M, WeightPTQReport]`
  `[_ptq.py:quantize_weights]`
  - Takes `fn` with `batches`, or `stats`, or neither. `method="gptq"` and `magr` need one of them,
    `error_prop_alpha > 0` needs `fn`. With `stats`, weights are fitted to the inputs of the float model. With `fn`, a
    weight in a streamed stack is fitted to what the quantized blocks before it produce. Weights that one pass observes,
    such as those of one block or all weights outside of streamed stacks, do not see each other's errors.
    `error_prop_alpha > 0` changes this within streamed blocks (see [Invariants](#invariants)).
  - `plan` selects the weights, so `config.spec` must be `None` or equal to it, and layer filters are rejected.
  - Each group of weights with a common input is factored once `[_ptq.py:factor_hessian]`, and each weight is solved on
    its own `[_ptq.py:solve_gptq]`. `apply_cloq` uses the same solver. Its programs compile once per shape of weight.
  - Grouped convolutions have no Hessian and are always rounded. `config.unobserved_weights` decides about other weights
    without one `[_ptq.py:_check_observed]`.
  - `bias_correction="auto"` corrects biases if mean inputs exist, except for plain GPTQ
    `[_ptq.py:_resolve_bias_correction]`. Rows named by `_quant_masked_bias_slices()` stay as they are.
- `WeightPTQReport(leaves, skipped_unobserved_paths, deq_stats, health_summary)`;
  `LeafWeightPTQEntry(logical_path, physical_path, execution_mode, fallback_reason, method_effective, sample_to_dim_ratio=None, damping_applied=None, cholesky_retries=0, error_prop_alpha_effective=0.0, rtn_proxy_mse=None, ptq_proxy_mse=None, bias_correction_applied=False, bias_correction_skip_reason=None, magr_linf_before=None, magr_linf_after=None)`.

### Block reconstruction

- `reconstruct_blocks(model, plan, fn, batches, *, config=None, warm_start=None, activation_plan=None, loss_fn=None, key=None, device=None, compute_dtype=None) -> tuple[M, ReconstructionReport]`
  `[_reconstruct.py:reconstruct_blocks]` learns whether each weight rounds up or down, one block after the other. Scales
  stay those of the initial weights, which come from `warm_start` (a quantized version of `model`) or from rounding to
  nearest.
  - A block whose loss with hard rounding is above the initial one, or whose training diverges, keeps its initial codes
    (`"rolled_back"`).
  - `config.non_sequential` decides about weights outside of streamed blocks.
  - The model must be float, and only one JAX process may run. Weights of stacks that the first batch shows cannot be
    streamed fall under `config.non_sequential`, and it is an error if no stack is left, unless `config.allow_empty` is
    set. There is no whole-model fallback: a stack that exceeds the host cache, or whose blocks a later batch connects
    in another way, raises `BlockStreamUnavailable`.
- `ReconstructionReport(blocks, non_sequential_mode, non_sequential_paths)`;
  `BlockReconstructionEntry(block_path, loss_kind, iters, initial_loss, final_soft_loss, final_hard_loss, hard_rounding_gap, fraction_near_binary, wall_time_s, status)`.

### Mixed precision

- `score_sensitivity(model, candidates, *, fn=None, batches=None, loss_fn=None, stats=None, fisher=None, metric="hessian_trace", target=None, min_in_features=64, allow_conv=False, include_head=False, include_embeddings=False, candidate_filter=None, allow_zero_sensitivity=False, allow_stale=False, allow_nonconverged_deq=False, tagger=None, device=None) -> lignax.allocate.SensitivityTable`
  `[_sensitivity.py:score_sensitivity]` scores each candidate spec of each weight, one group per weight by logical path.
  Costs are `storage_bits`, and `weight_bitops` if data or statistics give the number of calls. `metadata["skipped"]`
  names the weights that the metric cannot score.
- `allocation_to_quant_plan(model, alloc, table, candidates) -> lignax.QuantPlan`
  `[_sensitivity.py:allocation_to_quant_plan]` turns the result of a `lignax.allocate` solver into a plan.

### Pipeline

- `quantize_ptq(model, fn=None, batches=None, *, weights=None, activations=None, migration=None, reconstruct=None, loss_fn=None, fisher=None, target=None, tagger=None, device=None, compute_dtype=None, key=None, allow_nonconverged_deq=False, measure_stage_drift=False) -> tuple[M, PTQPipelineReport]`
  `[_pipeline.py:quantize_ptq]`
  - Stages: `"migration"`, `"allocation"` (with a `MixedPrecisionConfig`), `"weights"`, `"reconstruction"`,
    `"activations"`. `"awq"` migration runs after the allocation, because it needs the chosen formats.
  - With `reconstruct`, the `"weights"` stage only makes the initial weights of the streamed blocks, without bias
    correction.
  - Options are checked before the model runs on a batch. Checks that depend on the structure of the model use an
    abstract trace of the first batch, and the formats that an allocation chooses are checked after it. An argument that
    no stage uses is an error.
  - Each stage owns the checks that need no data, and runs them itself too: `[_calibrate.py:plan_calibration]`,
    `[_ptq.py:check_weights]`, `[_reconstruct.py:plan_reconstruction]`, `[_migrate.py:mark_unusable_bridges]`. Add a new
    check there, not in the pipeline. `quantize_weights` accepts a weight that does not run on the first batch, because
    a later one may reach it; the pipeline passes it as `unobserved`, and the error then asks for a first batch that
    uses most of the model.
  - For an allocation, `[_pipeline.py:_plan_weights]` selects the weights once, `[_allocate.py:plan_choices]` finds the
    candidates that fit them, and `[_sensitivity.py:score_choices]` scores these on the current model, whose weights an
    earlier migration may have changed.
- `explain_ptq(model, fn=None, sample_batch=None, *, weights=None, activations=None, migration=None, target=None, tagger=None) -> PTQTopologyReport`
  `[_pipeline.py:explain_ptq]` reports what `quantize_ptq` would find, from one abstract trace or, without `fn`, from
  the module tree alone.
- `PTQPipelineReport(stages_executed, topology, migration, allocation, weight_ptq, reconstruction, activation_calibration, health_summary, stage_drift)`;
  `to_provenance_dict()` leaves out the topology and is meant for the provenance of `save_model`.
  `PTQTopologyReport(traced, shared_groups, bridges, sequential_trunks, windowed_paths, deq_paths, state_index_paths, weight_site_count, activation_site_count, unselected_weights)`
  `[_topology.py:PTQTopologyReport]`.
- `unselected_weights` maps the weights that the settings leave in float to the reasons of `select_weights`, or to
  `not_in_plan` for a ready-made plan. The summaries of both reports count the reasons. Weights that a stage leaves in
  float later, such as with `unobserved_weights="skip"`, are in the report of that stage.

### QLoRA initialization

- `apply_loftq(model, plan, lora_config, *, num_iters=1, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None) -> M`
  `[_loftq.py:apply_loftq]` alternates quantization and SVD of the weight error. Needs dynamic ranges and
  `rounding="nearest"`. The SVD has a program of its own, which compiles once per shape for any `num_iters`.
- `apply_cloq(model, plan, lora_config, *, fn=None, batches=None, stats=None, quantized_base=None, base_method="gptq", percdamp=0.01, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None, allow_stale=False, allow_nonconverged_deq=False) -> tuple[M, CLoQReport]`
  `[_cloq.py:apply_cloq]` fits adapters that minimize the output error on calibration data: an SVD of the weight error
  whitened by the Cholesky factor of the input Hessian. The base is quantized here, or given as `quantized_base`.
- `CLoQReport(leaves, base_mode, deq_stats)` with `base_mode` `"float_quantized"` or `"quantized_base"`;
  `LeafCLoQEntry(logical_path, physical_path, damping_applied, cholesky_diag_min, cholesky_diag_max, whitened_residual_norm, whitened_error_norm, relative_base_residual, lora_A_max_abs, lora_B_max_abs)`.
- Rules for both `[_qlora_stream.py:select_qlora_layers]`:
  - Weights in the LoRA target and the plan get an initialized adapter; those only in the plan are quantized; those only
    in the target get a standard float adapter.
  - `lora_config` must be exactly `LoRAConfig` or `RsLoRAConfig`, with `init="kaiming_A_zero_B"`, `alpha > 0`, and a
    rank that fits each matrix. `key` is required for `svd="lowrank"` and for standard float adapters.

### Low-precision hardware compute (`_compute.py`)

- `ComputeLinear` (re-exported from `meristax.core.layers._compute`) and `bind_compute_keys` (re-exported from
  `meristax.core._quantize`).
- `ComputeSite(path, kind, policy, weight_storage, in_features, out_features)`, `ComputePlan(sites)` (sorted by `path`,
  with `ComputePlan.merge(*plans, conflict="error" | "override")`), and
  `ComputePlanReport(matched, skipped, explanations)` (subclassing `Report`; overrides `to_dict()` with a deterministic
  `TypeError` repr fallback for custom `OperandQuantizer`s and implements `summary()`).
- `compute_plan(model, policy, *, target=None, min_in_features=256, min_out_features=256, include_head=False, include_embeddings=False, backend="native", tagger=None) -> ComputePlan`:
  selects linear projections (descending into `.base` on all PEFT wrappers except `OrthogonalLinear`), validates
  alignment and `QArray` compatibility statically via `lignax.compute.explain_policy` with synthetic
  `ShapeDtypeStruct((128, in_features), logical_weight_dtype(weight))` (zero GPU probes), rejects `lignax.QSpec` with
  `TypeError`, and raises `ValueError` with skip counts if 0 layers match. Ordered skip reasons: `peft_adapter`,
  `excluded_tag`, `head`, `embedding`, `target_mismatch`, `non_projection`, `already_compute`, `act_quant_conflict`,
  `reads_base_weight_unsupported`, `fake_quantized_weight`, `fixed_code_weight`, `packed_qarray_weight`,
  `below_min_in_features`, `below_min_out_features`, `incompatible_qarray_encoding`, `in_features_not_divisible`,
  `out_features_not_divisible_for_dgrad`, `unsupported_native_policy`.
- `explain_compute(model, policy_or_plan, *, sample_tokens=None, backend="native", capabilities=None) -> ComputePlanReport`:
  pure-Python dry-run inspector (zero JIT/GPU probes when `capabilities=None`); for a prebuilt `ComputePlan`, validates
  every site against `model` and returns `skipped={}`.
- `prepare_compute(model, policy_or_plan, *, backend="native", require_hardware=False, shard_axes=None, out_feature_axis=None, vmap_axes="coalesce") -> M`:
  accepts a bare `Policy` (applying `compute_plan` defaults) or a `ComputePlan`; installs `ComputeLinear` zero-copy.
  `shard_axes` and `out_feature_axis` accept scalars or `(path: str, layer) -> value` callables.
- `strip_compute(model) -> M`: restores plain `eqx.nn.Linear` zero-copy (preserving frozen `QArray` weights for ONNX
  export or `call_resolved`).
- `with_compute_backend(model, backend=None, *, require_hardware=None, shard_axes=_UNSET, out_feature_axis=_UNSET, vmap_axes=None) -> M`:
  updates runtime execution fields across all compute layers (scalar or `(path: str, layer) -> value` callables for
  `shard_axes`/`out_feature_axis`, validating mutual exclusion on the resulting pair); raises `ValueError` if `model`
  has 0 compute layers.

### Fixed codes and forward passes

- `prepare_fixed_codes(model, *, train_zero_points=False, min_scale=1e-8) -> M` and `freeze_codes(model) -> M`
  `[_fixed.py]` make the scales (and zero points) of single-level integer `QArray`s trainable while the codes stay
  fixed, and turn the result back into `QArray`s. Scales are clamped at `min_scale`; the gradient passes the clamp only
  if it pushes a scale back up. Only `call_resolved` can run such a model.
- `call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False) -> R` `[_resolve.py:call_resolved]` runs
  `fn` on quantized or compute models. When `has_compute_layers(model)` and `key is not None`, it rejects
  `partition_axes is not None` if any stochastic compute layer has `shard_axes is None` (`ValueError` directing callers
  to `with_compute_backend(..., shard_axes=...)` so contracting RHT signs are never corrupted) and binds compute keys
  via `bind_compute_keys(model, key)` without forwarding `partition_axes`, while stashing compute layers intact so
  compute-owned `QArray`s are never dequantized. Remaining unwrapped `QArray`/`FakeQuantized` weights resolve via
  `lignax.resolve` (`checkpoint=False`) or per-layer `_ResolvedLayer` (`checkpoint=True`), and packed `QArray`s are
  rejected.
- All Designs 03–05 public model-taking entry points (`weight_plan`, `activation_plan`, `explain_activations`,
  `prepare_activations`, `calibrate_activations`, `collect_input_stats`, `migrate_scales`, `score_sensitivity`,
  `allocation_to_quant_plan`, `quantize_weights`, `reconstruct_blocks`, `explain_ptq`, `quantize_ptq`, `apply_loftq`,
  `apply_cloq`, `prepare_fixed_codes`, `freeze_codes`) fail closed on active compute layers via
  `meristax.core._quantize.require_no_compute_layers`, directing callers to `strip_compute(model)`.

### Settings

Frozen dataclasses in `[_configs.py]`, checked on construction. Functions that also take a plan reject layer filters
that differ from their defaults.

- `WeightPTQConfig(spec=None, method="gptq", error_prop_alpha=0.0, actorder=True, percdamp=0.01, magr=False, magr_alpha=1e-4, magr_iters=200, bias_correction="auto", unobserved_weights="error", allow_conv=False, min_in_features=64, include_head=False, include_embeddings=False)`:
  `method` is `"rtn"`, `"mse"` or `"gptq"`; `unobserved_weights` is `"error"`, `"skip"` or `"rtn"`.
- `MigrationConfig(method="smoothquant", alpha=0.5, num_grid=20, scale_min=1e-3, scale_max=1e3, allow_empty=False)`.
- `MixedPrecisionConfig(candidates, metric="hessian_trace", avg_bits=None, max_bytes=None, budgets=None, allocator="lp_hull", candidate_filter=None, allow_zero_sensitivity=False, weight_config=WeightPTQConfig())`:
  exactly one budget; `metric` is `"hessian_trace"`, `"fisher_diagonal"` or `"sse"`; `allocator="milp"` supports several
  budgets and needs `lignax[milp]` (SciPy). `cost_budgets(total_params)` converts the budget to the cost units of the
  table.
- `ReconstructionConfig(loss="mse", num_steps=1000, micro_batch_size=16, scan_chunk=50, lr=1e-2, reg_weight=1e-2, fim_rank=16, activation_aware=False, non_sequential="skip", allow_empty=False, max_host_cache_bytes=4 << 30, memmap_dir=None)`.
- `ActivationPTQConfig(spec, mode="auto", method="mse", percentile=99.99, num_candidates=100, max_histogram_channels=4096, asymmetry="auto", allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, include_conv_outputs=False, allow_unobserved=False)`.

## Shared Internals

### Paths and plans (`_paths.py`, `_plan.py`)

- The **logical path** of a leaf leaves out the `layer` segments of `ActQuantized` and `_ResolvedLayer`
  `[_paths.py:logical_path]`. Statistics, reports and tables use it, so they are the same before and after
  `prepare_activations`. `physical_path` in a report is set only where the two differ `[_paths.py:physical_paths]`.
- `[_paths.py:detach_act_quant]` and `[_paths.py:reattach_act_quant]` take off all activation quantizers and put them
  back. Weight methods work on the detached model.
- `[_paths.py:planned_specs]`: `planned_specs(model, stripped_model, plan)` returns the spec of each weight by logical
  path. It matches rules against both spellings of a path, and rejects plans that select quantized weights, use
  stochastic rounding, do not fit a shape, or hold a rule that matches nothing. All weight methods go through it.
  `[_paths.py:plan_from_specs]` is the inverse.
- `[_paths.py:node_at]` reads a node by its path string. `[_paths.py:with_placed_leaves]` replaces arrays and moves the
  new ones to where the old ones are; `[_paths.py:with_leaves]` leaves them where they are.
- `[_paths.py:compute_model_value_digest]` is the identity of the parameter values that bundles and reports carry;
  `[_input_stats.py:require_matching_model]` compares it. With `device`, it hashes there, one leaf at a time.
- `[_plan.py:round_to_nearest]` quantizes one weight from its own range. It also accepts learned and fixed ranges, which
  `lignax.quantize` rejects.

### Statistics from a forward pass (`_collector_rt.py`)

- `[_collector_rt.py:emit]`: `emit(*arrays, reducer, tag, sink=None)` hands arrays to a `[_collector_rt.py:Reducer]`
  from inside `jit`, `vmap`, `jax.checkpoint` and control flow. It has no differentiation rule, so code that is
  differentiated must pass it `jax.lax.stop_gradient` values. Its primitive folds `vmap` axes into one batch axis, so
  `reducer.observe` sees all examples of a batch once, on the device, and only its result reaches `sink` on the host.
  `reducer.merge` must be associative and accept JAX and NumPy leaves. Reducers are frozen dataclasses because they are
  static parameters of the primitive.
- `[_collector_rt.py:harvest]` turns the results of `emit` into outputs of the function, for programs without callbacks.
  `HarvestError` reports an `emit` inside control flow.
- Counters are `uint32[..., 2]` pairs of low and high words, so they need no 64-bit mode `[_collector_rt.py:add_u64]`,
  `[_collector_rt.py:u64_to_int]`.
- `[_collector_rt.py:run_batches]` is the only loop over batches of a whole model. It runs `call_resolved` with
  `checkpoint=True`, waits for the callbacks, and shares errors and batch counts between JAX processes.
- `[_collector_rt.py:wrap_probed_deq_blocks]` lets a `DEQBlock` solve without probes, then runs the probed cell once at
  the fixed point. `[_collector_rt.py:deq_convergence]` judges the solves.
- `[_collector_rt.py:validate_probe_preconditions]` rejects packed weights and cuDNN attention that holds probes. Active
  dropout and unfused multi-branch convolutions are warnings, or errors for callers that compare several passes.
- Probes declare `_is_calibration_probe = True`, which makes the activation containers pass them the valid-token mask
  `[_calibrate.py:_RangeProbe]`, `[_input_stats.py:_InputProbe]`.

### Model structure (`_dataflow.py`, `_topology.py`)

- `[_dataflow.py:trace_marked]` traces `fn` abstractly with each module of interest inside a
  `[_dataflow.py:ModuleProxy]`, and returns a `[_dataflow.py:Graph]` with one `[_dataflow.py:Window]` per call. The
  proxy answers attribute reads and `isinstance` like the module.
- `[_input_stats.py:trace_first_batch]` is the entry point for all weight methods with data (`calibrate_activations`
  calls `trace_topology` itself). It checks the model, calls `[_topology.py:trace_topology]` on the first batch, and
  puts that batch back. One trace serves all stages of `quantize_ptq`: their private functions `solve_weights`,
  `learn_rounding`, `rescale_channels`, `observe_weights` and `score_choices` take its `topology`, which stays valid
  while only parameter values change. The public functions check their arguments, then call the same ones without it.
  `[_topology.py:static_topology]` works without a trace, and only finds declared bridges, stacks, the targeted weights
  inside `DEQBlock`s, and the paths of `StateIndex` nodes.
- `[_topology.py:TracedTopology]` holds the groups of weights with a common input, the `ScaleBridge`s, the `Trunk`s
  (stacks that can run one block at a time), and the MACs of each weight, in execution order.
- The analysis is conservative: what the trace does not prove is left out, or skipped with a reason.
- `[_topology.py:survey_model]` sees neither the layers inside `eqx.nn.Shared` nor subclasses of
  `[_plan.py:PROJECTION_TYPES]` with a `__call__` of their own. `weight_plan` does select their weights. Here they are
  `unsupported_layer`, and `WeightPTQConfig.unobserved_weights` decides about them.

### Block streaming (`_block_stream.py`)

- `[_block_stream.py:open_block_stream]`:
  `open_block_stream(model, fn, batches, trunk, *, device=None, max_host_cache_bytes=4 << 30, memmap_dir=None)` runs
  `fn` once per batch with the blocks disabled, to capture what they receive from outside. It traces again only for a
  batch whose `[_topology.py:trace_signature]` differs from that of the `Trunk`. The `BlockStream` it yields then gives
  each block (`load(k)`) and its inputs (`inputs(k, i)`), and takes its outputs in order (`advance(k, i, output)`).
- `[_block_stream.py:replay_block]` runs one block on cached inputs. It is a pure function of both, and probe tags are
  relative to the block, so blocks of the same structure share one compiled program. Use the module-level
  `replay_jitted`, or `observe_jitted` for a block with probes, because each new `eqx.filter_jit` compiles again.
  `BlockStream.advance_batches(k, block)` runs a block on all batches for the next one.
- `BlockStreamUnavailable` means that the stack cannot be streamed on these batches. Its subclass `HostCacheExceeded`
  means that the inputs do not fit in the host cache.

### Visiting input statistics (`_input_stats.py`)

- `[_input_stats.py:visit_input_stats]` passes statistics to a callback `visit(sites)` that returns new leaves by path.
  `collect_input_stats`, `quantize_weights`, `apply_cloq` and `score_sensitivity` are such callbacks.
  - Trunks run first: a block is observed, visited, and run again with its new leaves to make the inputs of the next
    block. The remaining weights follow with passes of the whole model. The model gets the new leaves of a trunk
    together at its end, because each replacement rebuilds the whole tree.
  - `read_only=True` saves the second run. `dual_stream=True` also runs the original model, and adds the
    cross-covariance and float mean of `[_input_stats.py:ObservedSite]` that error propagation needs.
- `ObservedSite.execution_mode` is `block_streamed`, `windowed_full_model`, `dag_symmetric_fallback` (whole model
  although `dual_stream` was asked for, so without error propagation) or `deq_converged_eval`. `fallback_reason` says
  why a weight was not streamed.
- Weights with a common input hold the **same** `SiteInputStats` object, and `[_input_stats.py:group_by_input]` groups
  by identity. Code that copies statistics per path silently loses the sharing, and then factors each Hessian several
  times.

### Placement, health and QLoRA (`_placement.py`, `_report.py`, `_qlora_stream.py`)

- `[_placement.py:place_like]` puts a new leaf where the old one was: with its sharding if the shape is the same,
  otherwise replicated.
- `[_placement.py:with_automatic_sharding]` converts arrays on meshes with explicit sharding (the default of
  `jax.make_mesh`), which the `lignax` solvers reject. Use it on everything that goes into a solver.
  `[_placement.py:stage]` also moves to the staging device.
- Report dataclasses inherit `to_dict()` from `[_report.py:Report]`.
- `[_report.py:audit_health]` runs `lignax.quantizer_health` on the result, in one compiled program for a model without
  2-bit weights, and raises if a scale is not finite. `solve_weights`, `reconstruct_blocks` and `quantize_ptq` call it;
  the last one reuses the summary of `solve_weights` if no stage follows. `[_report.py:to_finite_json]` raises on NaN
  and Inf.
- `[_qlora_stream.py:select_qlora_layers]` checks everything before the first layer is computed, and returns
  `[_qlora_stream.py:QLoRALayers]`. `truncated_svd`, `split_singular_values` and `attach_adapters` do the rest for both
  methods.

## Invariants

- **Imports:**
  - This package imports `meristax.core`, the `Placement` type of `meristax.serialization`,
    `meristax._safetensors._host_array` and `lignax`. It imports `meristax.finetune` only inside functions: for
    `target`, `apply_loftq` and `apply_cloq`.
  - It never imports a modality package, `meristax.onnx`, `optax` or `auxinax`, and reaches SciPy only through the MILP
    solver of `lignax`.
  - `meristax.finetune`, `meristax.serialization` and `meristax.onnx` never import this package; they use
    `meristax.core._quantize`.
  - `tests/quantize/test_pipeline.py::test_pipeline_imports_no_optional_package` checks the optional packages.
- **JAX APIs:** no `jax._src` imports. `emit` reads its debug effect from a traced public callback
  `[_collector_rt.py:DEBUG_EFFECTS]`.
- **Several JAX processes:** statistics are always merged over all processes, without an option to turn it off, and
  every process gets the same values. All of them must make the same calls with the same number of batches. If they read
  identical batches, means do not change and counts are multiplied. `reconstruct_blocks` refuses to run. Statistics that
  a visitor gets are bound to a device of each process, so JAX cannot combine them with weights that are spread over the
  processes. `quantize_weights`, `apply_cloq` and `score_sensitivity` (except for `"sse"` and with `fisher`) therefore
  reject such weights if they run the model `[_placement.py:require_own_copies]`. They accept them with the `stats` of
  `collect_input_stats`, which are on the host. Calibration of activations accepts them too.
- **Model digest:** built from wrapping sums of position-dependent hashes, because XLA has no XOR all-reduce. It does
  not depend on sharding, on the sign of zeros, on NaN payloads, or on the path segments of activation wrappers (arrays
  inside static and learned quantizers do count), and moves 8 bytes per leaf to the host. Changing it makes stored
  bundles unusable.
- **Error propagation:** with `error_prop_alpha > 0`, each group of weights with a common input is observed after the
  earlier groups of its block were quantized `[_input_stats.py:_StatsRun._windows]`. Observing a whole block at once
  would make several weights compensate the same error. Plain GPTQ observes a block once if its statistics fit in
  `max_stats_device_bytes`.
- **Declared bridges:** a class tells through `_quant_scale_bridges()` that a positive scale can move between two of its
  own projections (see [../core/layers/EGM.md](../core/layers/EGM.md)). A subclass that overrides a method of the
  declaring class has no bridge until it declares the hook again, because its forward pass may differ
  `[_topology.py:_declared_bridges_of]`.
- **Never streamed** `[_topology.py:_select_trunks]`, `[_topology.py:_build_trunk]`:
  - models that hold an `eqx.nn.StateIndex`, whose updates separate blocks would lose;
  - stacks that contain a `DEQBlock`, and stacks with fewer than two projections per block on average;
  - blocks that do not run exactly once each, run in control flow or under a named or nested `vmap`, capture traced
    values, get other parameters than the model holds, or whose outputs change on the way to the next block;
  - weights outside of a `tuple` or `list` of modules.
- **Nested stacks:** the inner ones win if they hold at least half of the targeted weights. Weights that are not
  streamed are observed with whole-model passes where the model is.
- **Fisher information** (`metric="fisher_diagonal"`, `loss="fim"`) needs a backward pass through the whole model where
  it is, also with `device`.
- **Single-use iterators** work only if one pass suffices. Streaming and several windows read `batches` again
  `[_collector_rt.py:require_replayable]`.
- **Host memory:** the arrays of an `InputStatsBundle` are NumPy arrays that the bundle owns, `4 * n**2` bytes for each
  group with a full Hessian, where `n` is `in_features`, or for a convolution `in_channels` times the size of the
  kernel. A visitor gets device arrays that are freed after the call unless it keeps them. Data from a callback must be
  copied before the callback returns, because it may alias a buffer of the runtime.
- **Compressed codes on GPUs:** on CUDA, XLA can return wrong codes if it fuses a conversion to a 2-bit dtype with a
  reduction, and cannot compile a scan that stacks sub-byte slices ending inside a byte. Compute losses and stack scan
  outputs with whole-byte codes, and convert them in a separate program. The `lignax` solvers do so, but a `jax.jit`
  around one merges its programs again: for 2-bit formats, this gave wrong codes for a weight of shape `(12, 8)` and
  crashed XLA for `(16, 64)`. So `[_ptq.py:solve_gptq]` compiles the solver as a whole only for other formats. Reading
  2-bit codes in a program that reduces them can also go wrong, so `audit_health` does the same,
  `compute_model_value_digest` first widens such leaves `[_paths.py:_widen_2_bit]`, and GPTQ, CLoQ, LoftQ and the
  reconstruction compute errors from weights that `[_plan.py:dequantize]` read in a program of its own. One program that
  quantized a `(384, 384)` weight to 2 bits and ran the SVD of LoftQ did not compile. Sensitivity scores and the search
  of `"awq"` round, read and reduce in one program that does not return the codes; for 2-bit weights, they gave the
  values of the CPU on a GPU.
- **Rounding to `bfloat16` under `jit`:** XLA may drop a conversion to `bfloat16` that is converted back in the same
  program. Where the rounding matters, return the `bfloat16` array from its program `[_plan.py:dequantize]`.
- **Storage cost:** codes are packed along the last axis, as `lignax` stores them. A 1x1 convolution has a last axis of
  length one, so its 2-bit and 4-bit codes take one byte each. `storage_bits` counts this, the scales, and all padding.
- **`_ResolvedLayer`** `[_resolve.py:_ResolvedLayer]`:
  - Exists only during `call_resolved(checkpoint=True)`. It declares `_is_resolution_wrapper = True`, passes
    `_needs_key` and static fields on to the layer, and raises an `AttributeError` that explains the problem if the
    model reads an array field such as `weight` directly.
  - Only array leaves pass `jax.lax.optimization_barrier`, and the checkpoint policy saves values named
    `REMAT_SAVE_NAME`.
  - `resolve_unwrapped(..., prefix=self.prefix)` keeps nested wrappers, and gives stochastic rounding the same draws as
    `checkpoint=False`.
  - `ActQuantized` stays outermost: QLoRA is `ActQuantized -> LoRALinear -> _ResolvedLayer -> Linear`, and QDoRA is
    `ActQuantized -> _ResolvedLayer -> DoRALinear -> Linear`. A wrapper that reads `self.base.weight` instead of calling
    `self.base` declares `_reads_base_weight = True`, so that it is wrapped as a whole.
  - Nothing inside `DEQBlock` or `DEQCell` is wrapped. Those weights are dequantized once, outside of the solver loop.

### Memory limits

| Limit                    | Default                     | Enforced by                                                               |
| ------------------------ | --------------------------- | ------------------------------------------------------------------------- |
| `max_stats_device_bytes` | 1 GiB                       | `_StatsRun` splits the weights into several passes; one group always runs |
| `conv_chunk_bytes`       | 64 MiB of `float32` vectors | `InputReducer` reads the inputs of all layers in chunks                   |
| `max_host_cache_bytes`   | 4 GiB                       | `_HostCache.reserve` raises `HostCacheExceeded`, before the batch runs    |
| `memmap_dir`             | none                        | Replaces the host cache limit; free disk space is checked                 |
| `max_histogram_channels` | 4096 per site               | `_RangeProbe` raises                                                      |

- `collect_input_stats` exposes the first two, `ReconstructionConfig` the next two. All other functions use the
  defaults.
- Two streams (error propagation, reconstruction) get half of the host cache each.
- If the host cache is too small, statistics and calibration continue with the whole model and log a warning.
  `reconstruct_blocks` raises.
- `memmap_dir` must be an existing directory and no symbolic link; tmpfs logs a warning. The stream works in a
  `meristax_ptq_*` subdirectory that it removes, also after an error.
- Nothing limits the inputs of a reconstructed block: those of all batches are on the device at once.
- Measured and estimated GPU memory of large models is in
  [Performance and Memory](../../../docs/designs/05-calibration-and-ptq.md#performance-and-memory).

## Verification

```bash
devenv shell -- uv run ty check src && \
devenv shell -- uv run pytest tests/quantize -q
```

These tests start processes of their own with 2 or 4 forced CPU devices, and pairs of JAX processes. To run only those
after a change to placement, the digest or the merge over hosts:

```bash
devenv shell -- uv run pytest tests/quantize -n 0 -q \
  -k "multidevice or sharding or sharded or four_devices or two_processes"
```

Changes to programs that run on the device also need a GPU, where sub-byte dtypes and fusions behave differently:

```bash
devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH JAX_DEFAULT_MATMUL_PRECISION=highest; uv run --with "jax[cuda12]==0.11.2" pytest tests/quantize -n 0 -q'
```

Run `tests/interop/test_onnx_quantized.py` after changes to installed quantizers or to the layout of quantized leaves.
The MILP test is skipped without SciPy; add `--with scipy` to `uv run`.
