# Activation Quantization and ONNX Export

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-17

______________________________________________________________________

## Overview

This specification extends Meristax's quantization stack (built on `lignax` in
[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)) with activation quantization, single-pass streaming
activation range calibration, quantized activation checkpoints, and a lazy ONNX export and verification subpackage
(`meristax.onnx`, aliased as `mxonnx`), using `lignax>=0.3.0,<0.4.0`. Throughout this document, `mxq` denotes
`meristax.quantize`, `mxft` denotes `meristax.finetune`, and `mxonnx` denotes `meristax.onnx`.

Background conventions across Meristax and its companion libraries:

- **Unbatched Equinox modules:** Meristax models and layers operate on a single unbatched example (`jax.vmap` adds batch
  axes externally); deep equilibrium (`DEQBlock`) layers run fixed-point `while_loop` iterations differentiated through
  `banax` (Meristax's companion implicit-differentiation solver library using `@eqx.filter_custom_vjp`).
- **`lignax` quantization core:** Pure-JAX library providing `QSpec` (pairing an `Encoding` of 1- or 2-level
  `ScaleLevel`s with a range estimator and rounding mode in `{"nearest", "stochastic", "floor"}`), `QArray` (frozen
  quantized weights stored live with `packed=False`, or bit-packed with `packed=True` and unpacked via
  `lignax.unpack_tree`), `FakeQuantized` (trainable master weight plus quantizer for quantization-aware training, QAT),
  and three quantizer nodes: stateless `DynamicQuantizer`, frozen `StaticQuantizer`, and `LearnedQuantizer` (storing a
  frozen positive `base_scale` $s_0$ and trainable normalized `raw_scale` $u$ with optional `[0, 1]` `raw_zero_point`
  for learned step-size quantization, `LSQ` and `LSQ+`).
- **`auxinax` training and `mxq.call_resolved`:** `auxinax` (`v3.0.0`) is Meristax's companion JAX optimizer and
  training-step library. At runtime, weight-quantized Meristax models execute inside `mxq.call_resolved` (which wraps
  projections in ephemeral `_ResolvedLayer` `jax.checkpoint` scopes saving only the named intermediate `REMAT_SAVE_NAME`
  so XLA dequantizes one weight matrix at a time; fixed-code scale tuning uses `_FixedCodes` from
  `mxq.prepare_fixed_codes` and finalizes via `mxq.freeze_codes`).

This design serves two audiences across Meristax's five modalities (vision, language, audio, tabular, and time-series,
plus multimodal compositions):

- **Machine learning engineers** who need standard 8-bit and 4-bit weight-and-activation (`W8A8` and `W4A8`)
  workflows—dynamic per-token/per-position activation quantization, calibrated static post-training quantization
  (`PTQ`), and calibrated `LSQ`/`LSQ+` QAT—paired with `safetensors` checkpoint persistence, pre-training ONNX
  compatibility checks, and verified ONNX deployment artifacts.
- **Researchers** who need composable activation sites on projections and attention matrix multiplies, configurable
  per-site symmetry and granularity rules, and official ONNX `QuantizeLinear`/`DequantizeLinear` (`Q/DQ`) graph lowering
  without modifying model definitions.

Meristax checks the `lignax.export_ops` contract on `ClosedJaxpr` graphs and tests installed exporters directly.
Explicit Q/DQ export requires both jax2onnx plugins. Fixed W4 layout changes require a separate capability (§6.3).

The architecture spans five connected surfaces:

- **Unified `lignax v0.3.0` prerequisite:** Consolidates Auxinax's partitioned `clip_latent(model, frozen=None, ...)`
  additions (in `auxinax` `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`) with full-range 8-bit
  activation presets in `lignax.presets`, fail-closed `lowering_context(mode="qdq")` JAX primitives
  (`lignax.dequantize_linear` and `lignax.quantize_dequantize_linear`) carrying `jax.vmap` batchers and symbolic batch
  (`"B"`) support, standalone 0D `()` `Tensor()` activation scales, `StaticQuantizer.from_range` /
  `LearnedQuantizer.from_range`, standalone `LearnedQuantizer` freezing in `lignax.convert(model)`, and explicit
  `LearnedQuantizer.__call__(..., n_group=...)`.
- **In-place `meristax.core` activation containers and scoped unfused XLA attention consolidation:** Adds `lignax`-free
  `ActQuantized(layer, quantizer, output_quantizer=None)` and `AttentionActQuant(q, k, v, probs)` containers, a
  batched-tensor dispatch hook (`_call_batched`) in `meristax.core.layers`, one shared unfused XLA scaled dot-product
  attention (`SDPA`) helper for non-chunked attention plus direct site wiring in `chunked_attention`, `EmbeddingGemma2`
  sliding attention, and the vision, tabular and audio attention layers that keep their own bodies, an
  inversion-of-control one-sided activation protocol (`asymmetry="auto"`), and full fine-tuning, PEFT, accounting, and
  digest integration.
- **Streaming O(1)-memory activation calibration (`mxq.calibrate_activations`):** Unifies static PTQ calibration and
  `LSQ`/`LSQ+` QAT range warm-start over an `Iterable` of batches via a batch-reducing `DebugEffect` primitive built on
  public JAX APIs (a few scalars for each per-tensor min-max observation), composing through `jax.jit`, nested
  `jax.vmap`, `jax.checkpoint`, `lax.map`, `lax.cond`, `DEQBlock`, and multi-host meshes.
- **Symmetric `config.json["quantization"]["activations"]` checkpoints:** Extends `format_version = 1` `config.json`
  with an optional `"activations"` manifest alongside optional `"weights"` (omitted on float checkpoints; weight-only
  checkpoints stay byte-identical), reconstructing containers directly from manifest paths with `dtype=` scale
  protection and `ignore_mismatched_head=True` pruning.
- **Lazy `meristax.onnx` (`mxonnx`) subpackage:** Provides `validate_onnx_profile` (supporting both pre-QAT recipe
  checks and strict pre-export checks), `export_onnx` (lifting `QArray.values` via `jax2onnx.StateInput` to prevent
  constant-folding and streaming >2 GiB external data via `onnx_ir.save`), and dual-pass ONNX Runtime `verify_onnx` with
  profiler-based `Q/DQ` fusion telemetry behind `meristax[onnx]`. Use separate environments for export and CUDA serving
  (§6.1).

See [calibration and PTQ](05-calibration-and-ptq.md) for observers, scale migration, reconstruction and mixed precision.
[Hardware compute](06-low-precision-compute.md) covers native and emulated layers, checkpoint storage and stripping
active compute policies before export.

## The Problem

The following five gaps describe the [weight-only implementation](03-core-qat-and-qlora.md) before activation
quantization and ONNX deployment. The [technical plan](#technical-plan-architecture) describes the current behavior.

- **Missing activation quantization sites and 1D `jax.vmap` projection dispatch:** Meristax lacked containers to
  quantize `eqx.nn.Linear` / `eqx.nn.Conv` inputs or attention matrix-multiply operands (`q`, `k`, `v`, post-Softmax
  `probs`). Because Meristax dispatches linear layers by `jax.vmap`-ing over 1D token vectors `(dim,)`, wrapping a 1D
  linear call directly turns per-tensor `DynamicQuantizer(Tensor())` into per-token scaling and distorts
  `LearnedQuantizer` `LSQ` gradient scaling (`n_group = x.size // raw_scale.size`) by $\sqrt{\text{seq\_len}}$. At the
  same time, unfused XLA attention is duplicated across `core.Attention`, `CrossAttention`, `PrefixAttention`,
  `chunked_attention`, and `EmbeddingGemma2` `TextAttention` (which switches to `_block_local_sliding_attention` above
  `seq_len = 1280`), while fused `implementation="cudnn"` bypasses XLA attention internals altogether.
- **Standalone activation quantizers break tagging, accounting, freezing, and checkpoint assumptions:**
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) handled quantizers only inside `FakeQuantized`. As
  standalone PyTree nodes:
  - Default path tagging classifies trailing `.scale` leaves as `"weight"`; Meristax's optimizer-group builder merges
    leaves sharing a label by intersecting their tag sets, which strips `"quant.activation"` if weight and activation
    scales share `"quant_scale"`; and anchored regularizers (`l2_sp_loss`, `ewc_loss`, `mixout_tree`) penalize
    `"quant.scale"` / `"quant.zero_point"` leaves.
  - Parameter accounting overcounts frozen `StaticQuantizer.scale` and `LearnedQuantizer.base_scale` buffers, while
    quantization fingerprints, delta lineage hashes, vision encoder cache digests, and model-merging guards ignore
    standalone quantizers (making zero-leaf `DynamicQuantizer` models indistinguishable from float models).
  - `lignax.convert(model)` skipped standalone `LearnedQuantizer` nodes. `meristax.serialization` required non-empty
    `"weights"`, cast `StaticQuantizer.scale` to `bfloat16` under `dtype=jnp.bfloat16`, lacked sub-byte `zero_point`
    host codecs for `StaticQuantizer`, and could not rebuild activation containers on reload.
- **No transform-safe streaming calibration or topology-aware asymmetry selection:** A 24-block Vision Transformer has
  over 100 activation sites. Uncalibrated zero initialization triggers step-0 `zero_init_scale` clipping collapse in
  `LSQ`/`LSQ+`, mutable Python observers fail under `jax.jit` and `jax.vmap`, and `jax.experimental.io_callback`
  (`IOEffect`) raises `NotImplementedError` inside `jax.checkpoint` and `DEQBlock`'s `banax` `@eqx.filter_custom_vjp`
  solver while unrolling `jax.vmap` into sequential per-example host callbacks. Furthermore, symmetric `int8` wastes
  nearly half of its 256 quantization bins on post-Softmax `[0, 1]` and post-GELU/SiLU one-sided activations, whereas
  path-name heuristics misclassify gated (`SwiGlu`) or normalized (NormFormer, ConvNeXt V2 Global Response
  Normalization) projections as one-sided.
- **Quantization boundaries can disappear.** Closing over raw weight codes lets JAX fold weight dequantization during
  tracing. The Q/DQ path needs lifted codes, explicit scale and zero-point shapes, batching rules and a converter with
  both Lignax plugins. The locked `jax2onnx 0.19.0` and the PyPI 0.20.0 wheel lack those plugins. A supported opset
  alone cannot establish provider coverage or integer execution.
- **Large model verification.** The [EmbeddingGemma 2 exporter](../../models/export_embeddinggemma2_onnx.py) and
  [export guide](../how-to/export.md) share the Meristax API. Large models need external initializers to stay below the
  protobuf size limit. Dumping the optimized model to inspect kernel selection can duplicate weights or exceed that
  limit. ORT's CPU default can also select `MatMulNBits` level 4, permitting reduced activation precision. Verification
  must separate graph errors, optimizer drift and actual kernel execution.

## Goals

- **Unified `lignax v0.3.0` prerequisite (`"lignax>=0.3.0,<0.4.0"`):**
  - Keep `import meristax`, pure-float `meristax.core`, and pure-float `meristax.onnx` exports free of eager `lignax`
    imports, and reconcile with Auxinax's `lignax v0.3.0` `clip_latent(model, frozen=None, ...)` contract in the shared
    library.
  - Ship `lignax.presets.{a8_dynamic_per_token, a8_static_per_tensor, a8_learned_per_tensor}`, fail-closed
    `lowering_context(mode="qdq")` JAX primitives with `jax.vmap` batchers and concrete-`QArray.values` trace guards,
    symbolic dimension safety, 0D `()` standalone `Tensor()` scales, `scale_ndim`-aware `onnx_lowering_params`,
    zero-inclusive `from_range`, `LearnedQuantizer.__call__(..., n_group=...)`, and standalone `LearnedQuantizer`
    conversion in `lignax.convert(model)`.
- **Scoped XLA attention consolidation and `meristax.core` activation containers:**
  - Share `_unfused_dot_product_attention` across `core.Attention`, `core.CrossAttention`, and
    `finetune.peft.prefix.PrefixAttention`, wire `_apply_act_quant` directly at the four sites in `chunked_attention`
    and `EmbeddingGemma2` `_block_local_sliding_attention` (the vision, tabular and audio attention layers with their
    own bodies use `_quantize_attention_operands` / `_quantize_attention_probs`), preserve string-identical lowered
    StableHLO when `act_quant is None`, and fail fast with `ValueError` when `implementation="cudnn"` meets active
    `act_quant`.
  - Add 3-field `ActQuantized(layer, quantizer, output_quantizer=None)` and 4-field `AttentionActQuant(q, k, v, probs)`
    in `meristax.core.layers` (requiring deterministic activation rounding independently of compute policies), add
    `_call_batched` in `core/layers/_apply.py`, preserve QLoRA/QDoRA `_ResolvedLayer` placement and bidirectional
    weight/activation and PEFT/activation order-invariance, and expose `activation_plan`, `explain_activations`,
    `prepare_activations`, and `strip_activations` with modality-agnostic `asymmetry="auto"`.
  - Integrate standalone activation quantizers across canonical tags, disjoint `quant_act_scale` /
    `quant_act_zero_point` optimizer labels, regularizer exclusions, conserved `TrainableReport` counts, lineage hashes,
    vision encoder cache digests, `utils.cost_analysis`, and model-merging guards.
- **Streaming O(1)-memory activation calibration (`mxq.calibrate_activations`):**
  - Capture per-site `(r_min, r_max, sample_count, nonfinite_count)` on-device via a batch-reducing `DebugEffect`
    primitive built on public JAX APIs (`method="minmax"` by default; `05-calibration-and-ptq.md` specifies the others),
    supporting `jit`, nested `vmap`, `jax.checkpoint`, `lax.map` with padded tail-row masking, `DEQBlock`, and active
    multi-host `process_allgather` reduction, returning `(calibrated_model, CalibrationReport)`.
- **Symmetric `safetensors` checkpoint persistence:**
  - Support optional `"weights"` and optional `"activations"` in `config.json["quantization"]` (`format_version = 1`,
    omitted on float checkpoints, keeping weight-only fingerprints identical to
    [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)), protecting `StaticQuantizer` dtypes on `dtype=`
    loads, validating sub-byte `zero_point` bounds on host, and pruning mismatched heads cleanly.
- **Lazy `meristax.onnx` (`mxonnx`) export, verification, and CLI unification:**
  - Ship `validate_onnx_profile` (with `allow_unconverted` for pre-QAT validation), `export_onnx`
    (`profile: Literal["auto", "plain_onnx", "onnx_qdq", "ort_cpu"] = "auto"`, `QArray.values` `StateInput` lifting,
    canonical `meristax.*` `metadata_props`, recursive >2 GiB external-data threshold detection, and `onnx_ir.save`
    staging), and dual-pass `verify_onnx` (path-based `onnx.checker`, Pass A `ORT_DISABLE_ALL` vs. Pass B
    `ORT_ENABLE_ALL` tolerances, and first-run ORT profiler `Q/DQ` fusion telemetry).
  - Migrate `models/export_embeddinggemma2_onnx.py` and `docs/how-to/export.md` onto `meristax.onnx`, and land offline
    `ClosedJaxpr` `Q/DQ` contract tests and synthetic `onnx.helper` fusion/parity tests in CI.

## Non-Goals

- **Residuals, general projection outputs and pre-softmax logits.** Quantize projection inputs by default.
  `include_conv_outputs=True` adds convolution results for ONNX Runtime's `QLinearConv`. With `include_qkv_inputs=True`,
  an explicitly declared product operand such as `AudioAttention.relative_k_proj` can also have its result quantized.
  Leave residual additions and pre-softmax logits in floating point. Activation sites use deterministic rounding.
  [Compute policies](06-low-precision-compute.md) control rounding in low-precision products separately.
- **Consolidating non-standard attention variants:** `tabular._scaled_dot_product_attention`, `vision.SQA`,
  `WindowedAttention`, `MMSA`, `SHSA`, `SHMA`, `ConvAttention`, and `EmbeddingGemma2` Conformer `AudioAttention` retain
  their own bodies and apply `act_quant` at their own four sites (§2.1). Kernel attention (`LinearAttention`,
  `RFAttention`, and `LinearAngularAttention`, whose optional `sparse_reg=True` softmax term stays in floating point),
  `AttentionPool`, and `AttentionPoolingClassifierHead` get no attention sites: their `Linear`/`Conv` projections still
  receive `ActQuantized`, and `explain_activations` reports as `unsupported_attention` every module whose class name
  contains `attention`, that declares no `act_quant` field and that holds no other such module: a block that only
  contains attention layers is not reported. The slots describe softmax attention (query-key product, softmax or
  sigmoid, weight-value product) and do not map onto kernel attention, whose products involve an intermediate `kᵀ v`
  state or sums over tokens; at best one of three products per layer would fuse. These products, and the two of the
  `VSSD` `Mamba2Mixer`, therefore stay `MatMul`/`Einsum` float kernels after export and appear in
  `verify_onnx(...).float_kernel_ops`. `docs/how-to/quantization.md` documents the limitation for users.
- **Outlier-resistant PTQ calibrators and cross-layer folding:** Histogram, percentile, and MSE range calibrators,
  `SmoothQuant`, `AWQ`, `RepQ-ViT`, `GPTQ`, `QEP`/`GPTAQ`, `MagR`, `AdaRound`/`FIMA-Q`, `CLoQ`, and mixed-precision
  allocation belong to `lignax` `02-calibration-and-ptq.md` and Meristax `05-calibration-and-ptq.md`.
- **Hardware-native low-precision compute wrappers:** `ComputeLinear` wrappers over `lignax.compute` (`FP8`, `MXFP8`,
  `NVFP4`/`MXFP4`), `config.json["quantization"]["compute"]`, and delayed-scaling `amax` history belong to
  `06-low-precision-compute.md`.
- **Unverified vendor compiler profiles or local `jax2onnx` monkey-patches:** Meristax CI runs ONNX Runtime CPU only;
  TensorRT, OpenVINO, and Qualcomm QNN compiler policies are out of scope, and `jax2onnx` changes are contributed
  upstream rather than patched in Meristax.

## Open Questions

All five architectural questions were resolved prior to implementation:

- **Question 1 (Resolved — `lignax.export_ops` × `jax2onnx` seam):** Ship unified `lignax v0.3.0` with fail-closed
  `lowering_context(mode="qdq")` primitives, `vmap` batchers, concrete-`values` trace guards, and `QArray.values`-only
  `jax2onnx.StateInput` lifting, detecting upstream support via `jax2onnx` `PLUGIN_REGISTRY` primitive membership. See
  [Technical Plan §1](#1-coordinated-lignax-v030-contract-and-jax2onnx-stateinput-lowering),
  [Alternative A](#alternative-a-freezing-lignax-v011-export_ops-without-shipping-lignax-v012), and
  [Alternative B](#alternative-b-declaring-jax2onnxstateinput-on-all-qarray-leaves-scale-and-zero_point-alongside-values).
- **Question 2 (Resolved — Activation container placement and QLoRA lattice):** Place `lignax`-free `ActQuantized` and
  `AttentionActQuant` containers in `meristax.core.layers` while keeping `_ResolvedLayer` strictly around the inner
  weight-owning projection. See
  [Technical Plan §2](#2-in-place-meristaxcore-activation-containers-and-qlora-safe-wrapper-lattice),
  [Alternative C](#alternative-c-root-level-actquantizedmodelbase-activations-sidecar-wrapper), and
  [Alternative D](#alternative-d-placing-_resolvedlayer-outside-actquantizedlayerloralinear).
- **Question 3 (Resolved — Transform-safe streaming calibration):** Use an on-device batch-reducing `DebugEffect`
  primitive built on public JAX APIs paired with zero-inclusive fitted ranges and active multi-host reduction rather
  than a custom `ClosedJaxpr` control-flow rewriter. See
  [Technical Plan §4](#4-streaming-o1-memory-activation-calibration-mxqcalibrate_activations) and
  [Alternative E](#alternative-e-custom-closedjaxpr-control-flow-rewriter-and-multi-method-calibrator-algebra-in-lignax-v012).
- **Question 4 (Resolved — Checkpoint schema symmetry):** Store `"activations"` directly alongside optional `"weights"`
  in `config.json["quantization"]` inside `meristax.serialization`, reconstructing containers from manifest entry paths
  with zero auxiliary wrapper lists. See
  [Technical Plan §5](#5-symmetric-safetensors-checkpoint-persistence-configjsonquantization) and
  [Alternative F](#alternative-f-storing-separate-attention_sites-and-projection_wrappers-lists-or-splitting-activationmanifest-across-repositories).
- **Question 5 (Resolved — ONNX subpackage and profile surface):** Expose `meristax.onnx` (`mxonnx`) behind
  `meristax[onnx]` (omitting CPU `onnxruntime`) with three concrete profiles (`"plain_onnx"`, `"onnx_qdq"`, `"ort_cpu"`)
  and safe `"auto"` resolution rather than a speculative vendor-boolean DSL. See
  [Technical Plan §6](#6-unified-lazy-meristaxonnx-mxonnx-package-and-dual-pass-verification),
  [Alternative G](#alternative-g-hosting-onnx-export-inside-meristaxquantize-or-bundling-cpu-onnxruntime-in-meristaxonnx),
  and [Alternative H](#alternative-h-speculative-multi-field-onnxtargetprofile-vendor-dsl).

## Critical User Journeys (CUJs)

### CUJ 1: Zero-Calibration Dynamic W8A8 / W4A8 Quantization Across Modalities

- **Given:** An engineer has a pretrained Meristax model (such as `dinov2_vits14_reg`, `convnext_tiny`, or
  `tips_vitb14_hr_text`) and wants dynamic per-token/per-position activation quantization paired with 8-bit or 4-bit
  weights without a calibration dataset.
- **When:** The engineer builds `w_plan = mxq.weight_plan(model, lignax.presets.w8_per_channel, allow_conv=True)`,
  converts weights via `q_model = lignax.convert(lignax.prepare(model, w_plan))`, builds
  `a_plan = mxq.activation_plan(q_model, lignax.presets.a8_dynamic_per_token)`, inspects matched and skipped sites with
  `mxq.explain_activations(q_model, a_plan)`, and applies `w8a8 = mxq.prepare_activations(q_model, a_plan)`.
- **Then:**
  - `explain_activations` lists every targeted `Linear` and `Conv` projection and attention site, its adapted `QSpec`
    (channel-axis reduction `Channel(reduce_axes=(-ndim,))` on channels-first `Conv`, unsigned asymmetric `uint8` with
    `MinMax` range on `probs` and one-sided post-activation projections), and any unsupported leaf attention modules
    (`unsupported_attention`).
  - `ActQuantized._call_batched` hands `DynamicQuantizer` the full multi-dimensional token matrix rather than a 1D
    vector, preserving per-token (`Channel(reduce_axes=(-1,))`) or per-example (`Tensor()`) scaling.
  - For a ViT, `mxq.call_resolved(w8a8, lambda m: jax.vmap(lambda x: m.features(x, inference=True))(images))` executes
    deterministically with `key=None`. For TIPS text, map over both token IDs and padding masks. Use the same batched
    forward function in `mxonnx.export_onnx(w8a8, fn, inputs=...)` and `mxonnx.verify_onnx` to check ONNX Runtime CPU
    parity against JAX. Dynamic activation grids resolve `profile="auto"` to `"plain_onnx"`.
  - Preparing activations first (`a_model = mxq.prepare_activations(model, a_plan)`) and then building a fresh
    `mxq.weight_plan(a_model, ...)` produces the identical PyTree structure and numerical outputs.

### CUJ 2: Streaming Static W8A8 Calibration on ViT and Long-Context `EmbeddingGemma2`

- **Given:** An engineer wants a static `W8A8` `Q/DQ`-ready model (`dinov2_vits14_reg`, or `EmbeddingGemma2` evaluated
  at `seq_len = 2048 > 1280` so sliding layers execute `_block_local_sliding_attention`) calibrated on 512 samples
  streamed in batches of 32.
- **When:** The engineer builds
  `a_plan = mxq.activation_plan(q_model, lignax.presets.a8_static_per_tensor, asymmetry="auto")` and runs
  `cal_model, report = mxq.calibrate_activations(q_model, a_plan, fn, batches, mode="static")` with a caller-jitted
  `fn(m, *batch)` that passes `inference=True` inside `jax.vmap` (setting `allow_unobserved=True` when calibrating a
  single tower of `EmbeddingGemma2`).
- **Then:**
  - `activation_plan` selects unsigned asymmetric `uint8` (`[0, 255]`) for attention `probs`, bare `Mlp.fc2`,
    `AudioFeedForward.fc2.linear` / `AudioLightConv1d.linear_end.linear`, and ConvNeXt V1 `pwconv2`, while keeping
    `SwiGlu.w3`, `EmbeddingGemma2` `TextMLP.down` / `VisionMLP.down`, NormFormer `Mlp.fc2`, and ConvNeXt V2 `pwconv2`
    symmetric `int8`.
  - `_emit_p` reduces extrema and counts on-device across `jax.vmap`. Each per-tensor min-max observation transfers a
    few scalars. Both `chunked_attention` and `_block_local_sliding_attention` exclude padded tail query rows and masked
    attention positions. Calibration combines summaries across hosts when `jax.process_count() > 1`.
  - Every `StaticQuantizer` receives zero-inclusive 0D `()` FP32 scales and full-range integer codes eligible for ONNX
    `QuantizeLinear`, and `report.to_dict()` records per-site `sample_count`, `min_val`, `max_val`, `scale`,
    `zero_point`, and `eps_clamped`.

### CUJ 3: Joint Weight + Activation LSQ/LSQ+ QAT and Hybrid PEFT + Activation QAT

- **Given:** A researcher wants to run joint `W4A8` or `W8A8` `LSQ`/`LSQ+` QAT (using `lignax.prepare` on weights) or
  `QLoRA`/`QDoRA` + learned activation scales (using `lignax.convert` followed by `mxft.apply_lora` / `apply_dora`) on a
  Vision Transformer with `auxinax` (`v3.0.0`) and layer-wise learning-rate decay (`LLRD`).
- **When:** The researcher warm-starts activation quantizers via
  `qat_model, report = mxq.calibrate_activations(prepared_model, a_plan, fn, init_batches, mode="learned")`, builds
  `ft_plan = mxft.prepare_finetune(qat_model, ...)`, compiles the optimizer via
  `auxinax.finetune.compile_optimizer(ft_plan, total_steps=steps, project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)`
  with optional `GroupRule(tag="quant.activation", lr_multiplier=...)`, passes `ft_plan.frozen` to the step, trains via
  `mxq.call_resolved(qat_model, loss_fn, key=quant_key, checkpoint=True)`, and converts the trained model with
  `lignax.convert`. For adapters follow the
  [deployment rules](#24-tags-optimizer-labels-regularizers-accounting-and-lineage-digests) for floating or frozen
  quantized weights.
- **Then:**
  - `LearnedQuantizer.from_range` initializes `base_scale` from observed activation extrema (avoiding step-0
    `zero_init_scale` collapse), and `chunked_attention` / `_block_local_sliding_attention` pass full logical `n_group`
    so chunked and unchunked `LSQ` step-size gradients match.
  - Activation `raw_scale` and `raw_zero_point` leaves land in disjoint `quant_act_scale` and `quant_act_zero_point`
    groups preserving both `"quant.scale"`/`"quant.zero_point"` (default zero-decay FP32 AdamW in `auxinax`) and
    `"quant.activation"`, while `l2_sp_loss`, `ewc_loss`, and `mixout_tree` skip all quantizer parameters.
  - `TrainableReport` conserves `trainable_params + sum(frozen_by_label.values()) == total_params` (frozen `base_scale`
    counts as `0`), `_ResolvedLayer` wraps only the inner weight-owning projection (avoiding extra `LoRALinear` adapter
    matmul recomputation under `checkpoint=True`), partitioned `lignax.clip_latent(trainable, frozen)` clamps standalone
    `LearnedQuantizer` parameters at every step, and a single `lignax.convert(model)` freezes both
    `FakeQuantized -> QArray` and `LearnedQuantizer -> StaticQuantizer`.

### CUJ 4: Symmetric `safetensors` Checkpoint Save, `bfloat16` Reload, and Head Pruning

- **Given:** An engineer holds a converted activation-only model (`StaticQuantizer` or zero-leaf `DynamicQuantizer`) or
  a joint `QArray` + `StaticQuantizer` model.
- **When:** The engineer saves with `meristax.serialization.save_model`, inspects with `inspect_checkpoint`, and reloads
  with `meristax.from_pretrained(..., dtype=jnp.bfloat16)` or
  `meristax.from_pretrained(..., num_classes=10, ignore_mismatched_head=True)` (or `load_weights(template, ...)`).
- **Then:**
  - `config.json["quantization"]` writes `"activations"` alongside optional `"weights"` (omitted on float checkpoints;
    weight-only checkpoints remain byte-identical to [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)).
  - `inspect_checkpoint` validates `StaticQuantizer` shard headers (including widened sub-byte `zero_point`) and
    unpacked `CheckpointLimits` before reading tensor bytes.
  - `from_pretrained(..., dtype=jnp.bfloat16)` reconstructs `ActQuantized` and `AttentionActQuant` containers first,
    applies `"weights"`, preserves the stored `StaticQuantizer.scale` dtype, casts unquantized float leaves and updates
    `QArray.compute_dtype` to `"bfloat16"`, and under `ignore_mismatched_head=True` reverts any resized top-level or
    composite `ActQuantized` head to a fresh float head while pruning orphaned checkpoint head tensors.

### CUJ 5: Pre-QAT ONNX Validation, >2 GiB Export, and Dual-Pass ORT Verification

- **Given** a W8A8 model or a weight-only W4 model with symbolic batch size `"B"`, check the intended CPU encoding
  before training with `mxonnx.validate_onnx_profile(qat_model, "ort_cpu", opset=21, allow_unconverted=True)`. Resolve
  the reported issues. This projects the converted grids without checking an installed runtime.
- **When** the model is converted, export with
  `mxonnx.export_onnx(converted, fn, inputs=[("B", 3, 224, 224)], output_path=out, profile="ort_cpu", opset=21)`. For
  fixed W4 projections also test `optimize_w4=True` with a compatible converter. Verify with two batches of different
  sizes, each a tuple of inputs.
- **Then** inspect the saved graph, its provenance and the report.
  - Check that the exporter lifts nonempty codes into fixed state, counts serialized constant bytes and stages external
    initializers when needed. Repeat the path-based checks on a float encoder larger than 2 GiB.
  - Compare Pass A (unoptimized ORT vs JAX) and Pass B (optimized ORT vs Pass A). Recheck the intended serving accuracy
    setting when it differs from `"0"`.
  - Request `require_qdq_fusion=True` only when a quantized kernel is expected. Check each target's executed kernel
    counts, including remaining float products. One successful fusion does not demonstrate coverage of a whole model.

### CUJ 6: Fail-Fast Diagnostics on Invalid Configurations

- **Given:** A user combines incompatible options or skips a required lifecycle step.
- **When:** The user sets `implementation="cudnn"` on a model with active `act_quant`, passes a narrow-int or `Block`
  static activation spec or `bfloat16` `Conv` at `opset < 22` to a `Q/DQ` profile, requests `profile="onnx_qdq"` when
  `jax2onnx` lacks registered `lignax.*` `Q/DQ` plugins, omits `inference=True` inside `fn`, calibrates with an
  unvisited tower (`allow_unobserved=False`) or `NaN` batch, calls `export_onnx(..., output_path=None)` above
  `external_data_threshold`, or passes unconverted `LearnedQuantizer`, `_FixedCodes`, packed dense weights or a
  quantized model containing PEFT wrappers to `save_model` or `export_onnx`. Eligible packed embedding lookups can be
  saved but must be unpacked before export.
- **Then:** Every case raises an explicit `ValueError` (or `RuntimeError` / `ImportError` naming `meristax[onnx]` or
  `onnxruntime` / `onnxruntime-gpu`) listing every offending site path and exact remediation (`lignax.convert`,
  `mxq.freeze_codes`, `lignax.unpack_tree`, `with_attention_implementation(model, "xla")`, or `output_path=`), with zero
  silent fallback.

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts document the concrete functions, signatures, error types, private helpers, and
module invariants implementing this design. This specification does not repeat them:

- [src/meristax/EGM.md](../../src/meristax/EGM.md): symmetric `"weights"` / `"activations"` `safetensors` checkpoints
  (`meristax.serialization`), `StaticQuantizer` host codecs, `dtype=` scale protection, `ignore_mismatched_head`
  pruning, and top-level package topology (`quantize`, `onnx`).
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md): canonical `"quant.activation*"` tags (`core.tags`), lazy
  activation quantizer predicates, `ActQuantized` path stripping, standalone quantizer accounting, and structural/ value
  hashing (`core._quantize`).
- [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md): `lignax`-free `ActQuantized` and
  `AttentionActQuant` containers and the `_quantize_attention_operands` / `_quantize_attention_probs` helpers
  (`_quantize.py`), `_call_batched` dispatch (`_apply.py`), `is_one_sided_activation` (`activation.py`),
  `Mlp._one_sided_input_children` (`ffn.py`), and `_unfused_dot_product_attention`, `chunked_attention`, and cuDNN
  guards (`attention.py`).
- [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md): `activation_plan`, `explain_activations`,
  `prepare_activations`, `strip_activations`, streaming O(1)-memory `calibrate_activations` (`_emit_p`),
  `_ResolvedLayer._call_batched` and `ActQuantized` recursion in `call_resolved`, and `apply_loftq` guards.
- [src/meristax/onnx/EGM.md](../../src/meristax/onnx/EGM.md): lazy `meristax.onnx` (`mxonnx`) facade,
  `validate_onnx_profile`, `StateInput`-lifted `export_onnx` with >2 GiB external-data staging, and dual-pass
  `verify_onnx` with ORT profiler `Q/DQ` fusion telemetry.
- [src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md) and
  [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md): disjoint `quant_act_scale` /
  `quant_act_zero_point` optimizer labels, regularizer quant-scale exclusions, `_BatchedQuantHeadMixin`,
  `TrainableReport` conservation, `ActQuantized`-aware PEFT/surgery/delta serialization, and `PrefixAttention`
  delegation.
- [src/meristax/vision/EGM.md](../../src/meristax/vision/EGM.md),
  [src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md), and
  [src/meristax/multimodal/models/embeddinggemma2/EGM.md](../../src/meristax/multimodal/models/embeddinggemma2/EGM.md):
  `encoder_array_digest`, `MaskedKeyAttention` zero-probe stripping, `ConvNeXtBlock` / `AudioFeedForward` /
  `AudioLightConv1d` `_one_sided_input_children`, `ClippableLinear` `_call_batched`, the one-sided declarations and
  `act_quant` slots of the vision layers, `AudioSubsampleConvStem` and `AudioAttention`, and `EmbeddingGemma2`
  `TextAttention` / `VisionAttention` / `_block_local_sliding_attention` activation sites.
- [src/meristax/tabular/layers/EGM.md](../../src/meristax/tabular/layers/EGM.md) and
  [src/meristax/vision/models/sam3/EGM.md](../../src/meristax/vision/models/sam3/EGM.md): `act_quant` slots of the
  tabular attention layers, SAM 3 packed-memory attention forwarding with its cuDNN guard, and
  `SegmentationHead._one_sided_input_children`.

Because Meristax `v3.0.0` is unreleased (and `lignax` is pre-1.0), this design makes direct cleanups where needed
(removing unused callable hook arguments from `lignax.export_ops.lowering_context`, splitting weight vs. activation
predicates in `meristax.core._quantize`, and migrating `models/export_embeddinggemma2_onnx.py` onto `meristax.onnx`)
without legacy shims.

### End-to-End Lifecycle and Package Import DAG

```text
float or W-quantized model
  │
  ├── mxq.activation_plan(model, spec, asymmetry="auto") ─► ActivationPlan
  │     └── mxq.explain_activations(model, plan)         ─► ActivationPlanReport (matched / skipped)
  │
  ├── Dynamic (zero data):
  │     mxq.prepare_activations(model, plan)             ─► ActQuantized / AttentionActQuant (DynamicQuantizer)
  │
  ├── Static PTQ or Calibrated LSQ/LSQ+ QAT (O(1) streaming over Iterable batches):
  │     mxq.calibrate_activations(model, plan, fn, batches, mode="static" | "learned", method="minmax")
  │       ├─ mode="static"  ─► StaticQuantizer (0D/keepdims FP32 scales) + CalibrationReport
  │       └─ mode="learned" ─► LearnedQuantizer (LSQ/LSQ+) + CalibrationReport
  │              └─ mxft.prepare_finetune ─► auxinax.finetune.compile_optimizer(..., total_steps=steps, project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)
  │                   └─ mxq.call_resolved(..., key=quant_key, checkpoint=True) ─► lignax.convert ─► StaticQuantizer
  │
  ├── Checkpoint I/O (format_version=1, symmetric optional "weights" & "activations"):
  │     meristax.serialization.save_model ─► config.json["quantization"] + safetensors
  │       └─ inspect_checkpoint / from_pretrained(dtype=..., ignore_mismatched_head=...) / load_weights
  │
  └── Unified ONNX Pipeline (lazy leaf subpackage meristax.onnx / mxonnx):
        mxonnx.validate_onnx_profile(model, profile, opset=..., allow_unconverted=...)
          └─ mxonnx.export_onnx(model, fn, inputs=..., output_path=..., profile="auto", opset=...)
                └─ mxonnx.verify_onnx(out, model, fn, sample_batches)
```

Meristax preserves a strict one-way package import DAG with zero `lignax` or ONNX imports on pure-float paths:

```text
meristax.onnx (mxonnx: lazy leaf; NEVER imported by top-level meristax or quantize)
  ├──(lazy)──► jax2onnx, onnx, onnx_ir, onnxruntime
  ├──(lazy, gated on has_quantized_nodes(model))──► lignax
  └──► meristax.{_io, core._quantize}

meristax.quantize (mxq: weight_plan, activation_plan, explain_activations, prepare_activations,
                   strip_activations, calibrate_activations, call_resolved, apply_loftq)
  ├──► lignax
  ├──(lazy)──► meristax.finetune.peft.{_common, _compat, lora}
  ├──(lazy)──► meristax.serialization (compare_ptq)
  └──► meristax.core.{layers._quantize, layers.activation, _quantize, parameters, tags} ──(lazy)──► lignax

meristax.finetune.*
  └──► meristax.core.{layers._quantize, layers._apply, layers.attention, parameters, tags, _quantize}

meristax.serialization / _safetensors / _hub / utils
  └──► meristax.core.{layers._quantize, paths, tags, _quantize}      (NEVER imports finetune, quantize, or onnx)

meristax.core.layers.{_quantize, _apply, activation, attention, ffn}
  └──► equinox, jax only                                             (ZERO lignax, vision, or multimodal imports)
```

### 1. Coordinated `lignax v0.3.0` Contract and `jax2onnx` `StateInput` Lowering

How `jax2onnx.StateInput` prevents weight constant-folding while folding scale initializers:

```text
converted model (QArray + StaticQuantizer)
  │
  ├── 1. Under lowering_mode == "qdq", walk model (is_leaf=is_qarray): collect non-empty QArray.values only (dedup by id(q.values))
  │        -> StateInput(array=q.values, name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)
  │      jax2onnx matches each StateInput.array by object identity inside Partial(_traced_entry, model), replaces it
  │      with a JAX Tracer during make_jaxpr (blocking EvalTrace constant-folding), and re-attaches the array as a
  │      non-overridable ONNX initializer (overridable=False). allow_unused_state=True permits multi-tower models
  │      when fn traces a single tower. Scale/zero_point fold to scalar, vector or blocked constants. Under
  │      lowering_mode == "plain_onnx", prepare integer or frozen floating weights (§6.3) without StateInput.
  │
  ├── 2. Wrap jax.tree_util.Partial(_traced_entry, model):
  │        _traced_entry(m, *xs):
  │          resolved = resolve_unwrapped(m)  # resolve QArray weights outside the batch map
  │          return fn(resolved, *xs)           # fn runs jax.vmap over batch ("B"): primitives shift axis via batcher
  │
  ├── 3. with lignax.export_ops.lowering_context(mode=lowering_mode):  # around the call: jax2onnx traces
  │        jax2onnx.to_onnx(partial_entry, inputs=inputs, state=state_inputs,  # @onnx_function bodies later
  │                         allow_unused_state=True, opset=opset, return_mode="ir")
  │        ├── mode="plain_onnx": arithmetic for built-in nearest-rounded activations, including MX (§6.3)
  │        └── mode="qdq":
  │              lignax.dequantize_linear           ─► PrimitiveLeafPlugin ─► ONNX DequantizeLinear
  │              lignax.quantize_dequantize_linear  ─► PrimitiveLeafPlugin ─► ONNX QuantizeLinear + DequantizeLinear
  │
  └── 4. Stamp meristax.* on ir_model.metadata_props -> stream via onnx_ir.save (external data if >= 1.8 GiB)
```

#### 1.1 Unified `lignax v0.3.0` Core Additions

Consolidating Auxinax Spec `02`'s partitioned `hygiene.py` / `roles.py` updates (including
`clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)` for partitioned
`(trainable, frozen)` trees with standalone `LearnedQuantizer`) into one `lignax v0.3.0` release, Spec `04` requires:

- **Full-range 8-bit activation presets (`lignax.presets`):**
  - `a8_dynamic_per_token`: full-range `int8`, `Channel(reduce_axes=(-1,))`, `range=lignax.absmax`,
    `rounding="nearest"`.
  - `a8_static_per_tensor`: full-range `int8`, `Tensor()`, `range=lignax.fixed`, `rounding="nearest"`.
  - `a8_learned_per_tensor`: full-range `int8`, `Tensor()`, `range=lignax.learned()`, `rounding="nearest"`.
- **Fail-closed `"qdq"` lowering mode and JAX primitives (`lignax.export_ops`):**
  - Update `lignax.export_ops.lowering_context(mode: Literal["default", "plain_onnx", "qdq"] = "default")`, dropping
    unused `dequantize=` and `qdq=` callable arguments.
  - Register `lignax.export_ops.dequantize_linear_p` (`name="lignax.dequantize_linear"`, operands
    `(codes, scale[, zero_point])`, static params `has_zero_point`, `axis`, `block_size`, `out_dtype`) and
    `lignax.export_ops.quantize_dequantize_linear_p` (`name="lignax.quantize_dequantize_linear"`, operands
    `(x, scale[, zero_point])`, static params `has_zero_point`, `qmin`, `qmax`, `code_dtype`, `axis`, `block_size`,
    `out_dtype`), where canonical `axis` is either `None` or a non-negative integer in `[0, ndim)`, alongside
    `lignax.export_ops.MIN_ONNX_OPSET` and `lignax.export_ops.onnx_lowering_params`.
  - Implement `def_impl`, `def_abstract_eval`, and `batching.primitive_batchers` returning `(out, x_bdim)` with
    `new_axis = None if axis is None else (axis + 1 if x_bdim <= axis else axis)` when `scale`/`zero_point` are
    unbatched, raising `ValueError` if `scale` or `zero_point` is mapped under `mode == "qdq"`.
  - Keep `mode == "default"` on differentiable `numerics.fake_quant`. Use `mode == "plain_onnx"` for inference. Under
    `mode == "qdq"`, fail closed with `ValueError` on:
    1. Non-`jax.core.Tracer` `QArray.values` in `QArray.dequantize()` (catching missing `StateInput` lifting instead of
       silently constant-folding weights under `EvalTrace`), while eliding `jax.lax.stop_gradient` so no spurious
       `Identity` node precedes `DequantizeLinear`.
    1. Any `QArray` or `StaticQuantizer` rejected by `_prepare_onnx_lowering(..., is_activation=...)`.
    1. Any `DynamicQuantizer` (pointing to `mode="plain_onnx"`) or `LearnedQuantizer` (pointing to
       `lignax.convert(model)`).
- **Symbolic dimensions, 0D `Tensor()` scales, `scale_ndim` `Channel` lowering, and standalone `LearnedQuantizer`:**
  - Relax `compute_blocked_view` and `_onnx_shapes_match` so unreduced/broadcast axes accept symbolic dimension
    expressions (`_DimExpr`, such as `"B"` or `"T"`), requiring concrete `int` strictly on block-grouped or
    channel-indexed axes.
  - Guard `LearnedQuantizer.__call__` against symbolic shapes and add `*, n_group: int | None = None` (requiring a
    positive Python `int` when passed) so chunked attention supplies full logical cardinality for `LSQ` gradient
    scaling.
  - Emit canonical **0D `()` scalars** for standalone `Tensor(reduce_axes=None)` `StaticQuantizer` and
    `LearnedQuantizer` nodes (avoiding rank inflation on modules called at varying input ranks), while keeping
    `_validate_static_scale_structure` unchanged for keepdims trailing `Channel(reduce_axes=...)` scales of rank
    `s_ndim`.
  - Add `scale_ndim: int | None = None` to
    `onnx_lowering_params(encoding, ndim, *, rounding="nearest", is_activation=False, scale_ndim=None)` so a trailing
    keepdims `Channel` scale of rank `s_ndim <= ndim` (`len(reduce_axes) == s_ndim - 1`, leaving one negative axis
    `neg_kept` in `[-s_ndim, -1]`) resolves `axis = ndim + neg_kept` and squeezes `s_ndim - 1` singleton axes to 1D
    `(C,)` both offline (from `scale.ndim` / `base_scale.ndim`) and at trace time.
  - Require `scale_dtype in {"float32", "float8_e8m0fnu"}` (`min_opset >= 24` for `float8_e8m0fnu`), and when
    `is_activation=True` reject narrow integer formats and `Block` / `Block2D` granularities.
  - Add zero-inclusive `StaticQuantizer.from_range(r_min, r_max, spec)` and
    `LearnedQuantizer.from_range(r_min, r_max, spec)` (clamping `r_min <= 0 <= r_max` when `not symmetric`), and extend
    `lignax.convert(tree)` to freeze standalone `LearnedQuantizer -> StaticQuantizer` (preserving `"nearest"` or
    `"floor"` rounding with `range=lignax.fixed`, and raising `ValueError` if `rounding == "stochastic"`).

**Q/DQ eligibility.** Use the largest applicable operator-set floor in this table. The minimum for the entire model can
be higher. A supported operator type still needs a compatible IR version and a runtime kernel (§1.2 and §6.5).

| Code or feature                     | Minimum opset | Conditions                                                                 |
| :---------------------------------- | :------------ | :------------------------------------------------------------------------- |
| `int8`, `uint8`                     | 18            | Meristax minimum for per-tensor and per-channel grids.                     |
| `float8_e4m3fn`, `float8_e5m2`      | 19            | FP8 elements are eligible. E4M3FN scale storage is ineligible.             |
| `int4`, `uint4`, `int16`, `uint16`  | 21            | W4 CPU fusion also depends on the weight layout.                           |
| `Block(axis, size, reduce_axes=())` | 21            | Weights only, with the original rank preserved for scales and zero points. |
| BF16 `Conv` and `ConvTranspose`     | 22            | Applies to every profile, including float exports.                         |
| `float4_e2m1fn`                     | 23            | Check the target provider's FP4 kernels.                                   |
| `float8_e8m0fnu` scale              | 24            | Use FP32 for quantization and dequantization arithmetic.                   |
| `int2`, `uint2`                     | 25            | Requires converter support for two-bit codes.                              |

Eligible weights and static activations use one FP32 or E8M0 scale level with `Tensor()` or `Channel` retaining one
axis. Blocked weights are the additional case above. Stored narrow integer codes already satisfy their range. Integer
activations must use the full range. `QuantizeLinear` cannot request narrower saturation bounds. Reject non-nearest
activation rounding, dynamic activations, `Block2D`, multiple scale levels, codebooks and other integer widths under
both Q/DQ profiles. The separate `ort_cpu` restrictions are in §6.2.

#### 1.2 Upstream `jax2onnx` Pull Request Contract

The candidate `jax2onnx` build registers two lowerings by primitive name. Its `plugins/lignax/export_ops.py` reads the
Lignax operands and `plugins/_qdq_utils.py` implements the shared operator rules. No patching is required.

- **Q/DQ emission.** Cast the input to FP32 before `QuantizeLinear` when needed. Use the actual scale.
  - If `zero_point is None`, materialize a zero initializer with the code dtype and `scale.shape`. Pass it to both
    operators at every opset. This selects the quantized dtype and allows the tested ORT fusions. Leave
    `QuantizeLinear.output_dtype` unset.
  - For E8M0 scales set `QuantizeLinear.precision` and `DequantizeLinear.output_dtype` to FP32. For FP32 scales the
    defaults already have the required precision. Cast the dequantized result to the requested floating dtype only after
    the multiplication.
  - Emit the channel or block `axis` when present and `block_size` for supported weight grids at opset 21 or above.
- **Graph placement for integer kernels.** For W8A8, jax2onnx restores the adjacency of both `DequantizeLinear` operands
  to the product. Weight-only W4 has a separate constant requirement (§6.3).
  - A two-operand `jnp.einsum` with one contracted axis (the attention equations, alone or under `jax.vmap`) and a
    batched `lax.dot_general` lower to `MatMul` instead of `Einsum`, which ORT does not fuse.
  - `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`, `Slice`, and `Gather` move above a per-tensor
    `QuantizeLinear -> DequantizeLinear` pair, or onto the codes of a weight; a per-channel scale follows its axis
    through `Transpose` only.
  - The tested ORT CPU provider cannot fuse across a `Loop` boundary. A value dequantized before `jax.lax.map` or
    `jax.lax.scan` is dequantized inside the `Loop` body when the body passes it on unchanged. An activation is
    quantized again there, which is exact for one constant `float32` scale per tensor and keeps the chunk bodies of
    `chunked_attention` and `_block_local_sliding_attention` on integer kernels. A weight enters the body as its integer
    codes with their static shape, and a float `Gemm` bias is added after the product, so `Linear` layers called in a
    body fuse into `QGemm`. A weight that is rearranged between its dequantization and the loop stays float in the body.
    A body receives the constant scale and zero point of its quantizers as constants, so the same holds for a loop
    inside a loop body, such as the chunked attention of each frame that `EmbeddingGemma2` maps over.
- **ONNX IR version.** The tested `jax2onnx` converter uses `_ORT_SAFE_IR_VERSION = 10`. The
  [ONNX schema history](https://github.com/onnx/onnx/blob/v1.22.0/onnx/onnx.proto#L101-L114) introduces INT4/UINT4 in IR
  10, FLOAT4E2M1 in IR 11, FLOAT8E8M0 in IR 12 and INT2/UINT2 in IR 13. The checker accepts some newer element types
  with an older declared IR. For portable files use a converter that declares an IR covering every emitted type and
  confirm target runtime support. Plain arithmetic can avoid the newer stored types.
- **Decoupled plugin detection in `meristax.onnx`:** After calling
  `jax2onnx.plugins.plugin_system.import_all_plugins()`, `meristax.onnx` checks
  `{"lignax.dequantize_linear", "lignax.quantize_dequantize_linear"}.issubset(PLUGIN_REGISTRY)`, remaining independent
  of upstream `jax2onnx` file and module layout.

### 2. In-Place `meristax.core` Activation Containers and QLoRA-Safe Wrapper Lattice

#### 2.1 Structural Containers (`meristax.core.layers._quantize`)

Two `lignax`-free `eqx.Module` containers live in `meristax.core.layers._quantize`:

```python
class ActQuantized(eqx.Module):
    _accepts_valid_mask: ClassVar[bool] = True
    _is_act_quant_wrapper: ClassVar[bool] = True
    layer: Any
    quantizer: Any = tagged("quant.activation", "quant.activation.input")
    output_quantizer: Any = tagged("quant.activation", "quant.activation.output", default=None)

class AttentionActQuant(eqx.Module):
    _is_attention_act_quant: ClassVar[bool] = True
    q: Any = tagged("quant.activation", "quant.activation.q", default=None)
    k: Any = tagged("quant.activation", "quant.activation.k", default=None)
    v: Any = tagged("quant.activation", "quant.activation.v", default=None)
    probs: Any = tagged("quant.activation", "quant.activation.probs", default=None)
```

Invariants:

- `tagged(...)` (`meristax.core.parameters`) attaches semantic tags to all array leaves beneath each quantizer field.
- `ActQuantized` quantizes the layer input with `quantizer` and the layer result with `output_quantizer`; either may be
  `None` (adding no PyTree leaves). The constructor rejects two empty slots, nested `ActQuantized`, active compute
  layers and `spec.rounding == "stochastic"` (`ValueError`). `AttentionActQuant.__init__` rejects all-`None`
  `(q, k, v, probs)` and `rounding == "stochastic"`.
- `ActQuantized._needs_key` delegates to `_needs_key(self.layer)`, and `ActQuantized.__getattr__` /
  `_ResolvedLayer.__getattr__` delegate static projection attributes (`in_features`, `out_features`, `in_channels`,
  `out_channels`, `kernel_size`, `groups`, `use_bias`, etc.) through `core.layers._apply._unwrap_layer(self)`.
- Consolidated attention classes (`core.Attention`, `core.CrossAttention`, `EmbeddingGemma2` `VisionAttention` and
  `TextAttention`) declare `act_quant: AttentionActQuant | None` (initialized to `None` in `__init__`), producing zero
  PyTree leaves on float models.
- Softmax attention classes with their own bodies declare the same field and call
  `_quantize_attention_operands(act_quant, q, k, v)` immediately before the query-key product and
  `_quantize_attention_probs(act_quant, probs)` after the softmax and before dropout: vision `WindowedAttention`,
  `SHSA`, `SHMA`, `MMSA`, `SQA`, `ConvAttention`; tabular `Attention`, `CrossAttention`, `InContextAttention` (through
  `_scaled_dot_product_attention`, after the key/value head repeat) and `AttentionDecoder`; `EmbeddingGemma2`
  `AudioAttention`. Four sites differ from the consolidated layout:
  - `SHSA` and `SHMA` hold their operands channels-first (`(head_dim, tokens)` and `(heads, head_dim, tokens)`), so a
    per-token dynamic spec (`Channel(reduce_axes=(-1,))`) reduces over tokens there; use per-tensor specs for them.
  - `MMSA`'s `probs` slot holds the head-mixed weights after `attn_proj2`, the operand of the value product. A linear
    layer produces them, so they can leave `[0, 1]`; the unsigned asymmetric spec follows the calibrated range.
  - `AttentionDecoder` attends to the one-hot labels: its `v` slot quantizes them and its `probs` slot the weights
    averaged over heads, the two operands of its value product.
  - `ConvAttention`'s `probs` slot follows its softmax or sigmoid, and `AudioAttention` quantizes `q` once for both the
    content product and the relative-position product. The other operand of that product is the projected position
    table: `AudioAttention._product_operand_children()` names `relative_k_proj`, and `include_qkv_inputs=True` then
    quantizes its result (`relative_k_proj.output_quantizer`).
- SAM 3's packed memory attention forwards its `CrossAttention.act_quant` to `chunked_attention`; like the tabular
  layers, it rejects `implementation="cudnn"` while `act_quant` is active.

#### 2.2 QLoRA-Safe Wrapper Lattice and Batched-Tensor Dispatch

In [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), `_ResolvedLayer` wraps *inside* `LoRALinear.base`
on QLoRA (because `LoRALinear` only calls `self.base(x)`, so keeping `LoRALinear` outside `jax.checkpoint` avoids
recomputing adapter matmuls during backward) and *outside* `DoRALinear` on QDoRA (because `DoRALinear` reads
`self.base.weight` directly to compute row norms, saving only the base projection output tagged with `REMAT_SAVE_NAME`).
`ActQuantized` always sits outermost so input activations are quantized once over the full token matrix while preserving
both rematerialization invariants:

```text
Standard W + A (checkpoint=True):
  ActQuantized(quantizer=Static/Dynamic/Learned)
    └── .layer ─► _ResolvedLayer(jax.checkpoint)
                    └── .layer ─► eqx.nn.Linear(weight=QArray | FakeQuantized)

QLoRA + A (checkpoint=True):
  ActQuantized(quantizer=...)
    └── .layer ─► LoRALinear(lora_A, lora_B)              # outside jax.checkpoint (zero adapter recomputation)
                    └── .base ─► _ResolvedLayer(jax.checkpoint)
                                   └── .layer ─► eqx.nn.Linear(weight=QArray)

QDoRA + A (checkpoint=True):
  ActQuantized(quantizer=...)
    └── .layer ─► _ResolvedLayer(jax.checkpoint, REMAT_SAVE_NAME)
                    └── .layer ─► DoRALinear(magnitude, lora_A, lora_B)
                                    └── .base ─► eqx.nn.Linear(weight=QArray)
```

Batched-tensor dispatch in `meristax.core.layers._apply` (where `_apply_linear` applies nested `jax.vmap` across leading
axes, `_apply_module_last_dim` flattens leading axes into one `jax.vmap`, and `site: int = 0` disambiguates per-call
PRNG subkeys via `site_key`):

1. Both functions delegate to `_apply_vectors`. It checks `wants_batched_dispatch(module)` before `_needs_key` and 1D
   `jax.vmap`, forwarding the caller's `flatten_leading` policy and any `valid_mask` to batched modules that declare
   `_accepts_valid_mask`.
1. `ActQuantized._call_batched` quantizes the full `(..., in_features)` tensor once (`x_q = _apply_act_quant(...)`) and
   dispatches `self.layer` through `_apply_vectors` with that policy and mask, then applies `output_quantizer` to the
   full result. Direct `ActQuantized.__call__` handles unmapped callers (`eqx.nn.Conv` on `(C, *spatial)` or 1D vectors)
   with the same result quantization.
1. `_ResolvedLayer`, `ClippableLinear` (`EmbeddingGemma2` audio, which also declares `_act_quant_target_attr = "linear"`
   so `activation_plan` wraps `ClippableLinear.linear` after input clipping), and a shared field-free
   `_BatchedQuantHeadMixin` on the seven non-identity vector readout heads and `DenseFeatureAdapter` in
   `meristax.finetune.heads` (`_is_batched_dispatch` returning
   `has_quantized_activations(self) or has_compute_layers(self)`, folding `site_key(key, site, inference=inference)`,
   and delegating to `self(x, key=call_key, inference=inference)` through `peft/_common.py:apply_last_axis`) implement
   `_call_batched` without altering pure-float head traces or dropout PRNG splits.

#### 2.3 Bidirectional Order-Invariance Across Subsystems

`QuantPlan` and `ActivationPlan` compile against the model's current wrapper state (when `prepare_activations` runs
first, `weight_plan` is built afterward on the activation-prepared model, and `apply_loftq` raises an actionable
`ValueError` on stale pre-`ActQuantized` plans). Consistent with
[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), `weight_plan` always runs before PEFT, while
`activation_plan` / `prepare_activations` / `calibrate_activations` is bidirectionally order-invariant with both weight
quantization (`W <-> A`) and all 15 first-stage PEFT `apply_*` methods (`PEFT <-> A`):

| Subsystem / Call Site                          | Behavior Under `ActQuantized` & `AttentionActQuant`                                                                                                                                                                        |
| :--------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core._quantize` predicates                    | `has_quantized_weights` (`QArray`, `FakeQuantized`, `_FixedCodes`), `has_quantized_activations` (`ActQuantized`, `AttentionActQuant`, standalone quantizers), `has_quantized_nodes` (union).                               |
| Taggers, `TargetSpec`, & PEFT target discovery | Strip `_is_act_quant_wrapper`'s `"layer"` segment in `evaluate_tagger` (including float weights), `selectors`, `apply_eva_lora`, `apply_adalora`, and `adapters._block_path`; skip quantizers in target scans.             |
| `activation_plan` after PEFT                   | Descends through block/attention/root PEFT wrappers (`PromptedModel`, `PrefixAttention`, `*AdapterBlock`), skips adapter internals via PEFT tags, and wraps only projection-level PEFT wrappers (`Linear`/`Conv`).         |
| `MaskedKeyAttention` (`vision/layers`)         | Evaluates `qkv(0)` to strip additive key bias on masked tokens: strips **only** `is_act_quant_wrapper` before the zero-probe (keeping `_ResolvedLayer` around `DoRALinear` on `QDoRA + A`).                                |
| `PrefixAttention`, `prompts`, `surgery`        | Unwrap through `core.layers._apply._unwrap_layer` (traversing `.base` and `.layer`) and collapse `head.layer.*` / `head.quantizer.*` / `head.output_quantizer.*` paths to the enclosing `head` slot during `replace_head`. |
| `feature_extraction` & `AttentionPoolingProbe` | Guard on `has_unwrapped_quantized_weights` so float-weight activation-quantized models run directly without `mxq.call_resolved`.                                                                                           |
| `mxq.strip_activations(model)`                 | Unwraps all `ActQuantized` modules to `.layer` and resets `act_quant = None` on all attention modules.                                                                                                                     |

#### 2.4 Tags, Optimizer Labels, Regularizers, Accounting, and Lineage Digests

- **Canonical tags (`meristax.core.tags.CANONICAL_TAGS`):** Register `"quant.activation"` and
  `"quant.activation.{input,output,q,k,v,probs}"`. On any leaf inside a standalone activation quantizer
  (`ActQuantized.quantizer.*`, `ActQuantized.output_quantizer.*`, or `AttentionActQuant.*`), strip `"weight"`, `"bias"`,
  and projection-slot tags (`"attention.*"`, `"block.attention.*"`, `"mlp.*"`, `"block.mlp.*"`) so structural projection
  tags stay exclusively on projection weights while preserving block-depth (`"block"`, `"block.<N>"`), `"head"`,
  `"multimodal.*"`, and `"quant.*"` tags.
- **Disjoint LLRD-safe optimizer labels (`meristax.finetune.labels`):** Because Meristax's optimizer-group builder
  intersects `GroupSpec.tags` across leaves sharing a label, activation quantizer leaves receive dedicated label bases
  so `"quant.activation"` survives tag intersection on joint weight-and-activation QAT models:

| Leaf Scope                                     | Tags Emitted                                                               | Optimizer Label Base   | Weight Decay | Auxinax Routing Behavior                                                                    |
| :--------------------------------------------- | :------------------------------------------------------------------------- | :--------------------- | :----------- | :------------------------------------------------------------------------------------------ |
| Weight `FakeQuantized` `raw_scale`             | `{"quant.scale", ...}`                                                     | `quant_scale`          | Off          | Default zero-decay FP32 AdamW (`tag="quant.scale"`).                                        |
| Weight `FakeQuantized` `raw_zero_point`        | `{"quant.zero_point", ...}`                                                | `quant_zero_point`     | Off          | Default zero-decay FP32 AdamW (`tag="quant.zero_point"`).                                   |
| Activation `LearnedQuantizer` `raw_scale`      | `{"quant.scale", "quant.activation", "quant.activation.<site>", ...}`      | `quant_act_scale`      | Off          | Zero-decay FP32 AdamW **plus** `"quant.activation"` for separate activation-scale LR rules. |
| Activation `LearnedQuantizer` `raw_zero_point` | `{"quant.zero_point", "quant.activation", "quant.activation.<site>", ...}` | `quant_act_zero_point` | Off          | Zero-decay FP32 AdamW **plus** `"quant.activation"`.                                        |
| `StaticQuantizer` / `base_scale`               | `{"buffer", "quant.frozen", "quant.activation", ...}`                      | `None` (frozen)        | N/A          | Excluded from trainable masks, optimizer updates, EMA, and `mixout_tree`.                   |

- **Regularizers, accounting, digests, and PEFT deployment:**
  - Exclude `NEVER_TRAINABLE_TAGS` (`"buffer"`, `"peft.metadata"`, `"quant.frozen"`) alongside `"quant.scale"` and
    `"quant.zero_point"` leaves from `l2_sp_loss`, `ewc_loss`, `adapter_norm_loss`, `task_vector_norm_loss`, and
    `mixout_tree`.
  - Count standalone `LearnedQuantizer` `raw_scale` and `raw_zero_point` when trainable and count frozen
    `StaticQuantizer` leaves and `LearnedQuantizer.base_scale` as `0`, preserving
    `trainable_params + sum(frozen_by_label.values()) == total_params`.
  - Treat standalone activation quantizers as `is_leaf` nodes in structural-only `extract_quantization_fingerprint`,
    value-bearing `hash_inexact_pytree`, Parameterized Multi-Task (`PMT`) vision encoder feature-cache digests
    (`vision/_encoder_identity.py:encoder_array_digest`), and `utils.cost_analysis` (`merging` routines inherit
    rejection automatically via `has_quantized_nodes`).
  - For hybrid PEFT + activation QAT, both `mxft.save_delta` and `save_model` reject unconverted `LearnedQuantizer`
    leaves. With mergeable LoRA or DoRA on floating weights use `lignax.convert(mxft.merge_peft(trained))` before
    `save_model`. A merged wrapper left in place by `merge_lora` still prevents saving a quantized model.
  - For frozen `QArray` weights, use `converted = lignax.convert(trained)` and save a separate adapter delta. Preserve
    the final activation grids in the base. For QLoRA use `q_base = mxft.strip_lora(converted)` and `method="lora"`. For
    QDoRA replace each `mxft.DoRALinear` with its `.base` and use `method="dora"`. For either single-method model, call
    `save_model(base_dir, q_base, model_config)` and
    `mxft.save_delta(converted, delta_dir, base_model=q_base, method=method)`. Verify
    `mxft.load_delta(reloaded_q_base, delta_dir)` against the converted predictions. See the
    [adapter round trips](../../tests/quantize/test_peft.py).

### 3. Scoped Unfused XLA Attention Consolidation and Asymmetry Policy

#### 3.1 Non-Chunked Unfused SDPA Helper and Direct Chunked Attention Sites

```text
q (post q_norm & RoPE) ──► [act_quant.q] ──┐
                                           ├──► einsum(q, k, preferred_element_type=acc_dtype)
k (post k_norm & RoPE) ──► [act_quant.k] ──┘      │  (caller-exact scaling + optional float32 bias)
                                                  ▼
                                            softmax(logits, axis=-1, where=allowed).astype(out_dtype)
                                                  │
                                                  ▼
                                           [act_quant.probs]  (receives validity mask + full logical n_group)
                                                  │
                                                  ▼
                                            attn_drop(probs, inference=inference, key=key1)
                                                  │
v (pre-padding in sliding attn) ─► [act_quant.v] ─┴──► einsum(probs, v)
```

- **Shared non-chunked helper (`_unfused_dot_product_attention` in `core.layers.attention`):** Shared strictly across
  `core.Attention` (including `MaskedKeyAttention` and `PMDAttention`), `core.CrossAttention`, and
  `finetune.peft.prefix.PrefixAttention` (preserving `PrefixAttention`'s `jnp.promote_types(..., jnp.float32)` `float64`
  accumulation dtype and rejecting `implementation == "cudnn"` when `self.base.act_quant` is active).
- **Direct chunked sites (`chunked_attention` and `EmbeddingGemma2` `_block_local_sliding_attention`):** Call
  `_apply_act_quant` directly at the four sites without forcing divergent loop shapes through
  `_unfused_dot_product_attention`, preserving string-identical lowered StableHLO when `act_quant is None`. Both
  quantize `q`, `k`, and `v` once outside `jax.lax.map` (before zero-padding `k_pad`/`v_pad` in sliding attention), pass
  concrete full logical `n_group` into `LearnedQuantizer` (`(batch * q_heads * query_len * key_len) // raw_scale.size`
  in `chunked_attention`, which normalizes 3D/4D inputs to carry an explicit leading `batch` axis, and
  `(q_heads * seq_len * win_len) // raw_scale.size` in unbatched 3D `_block_local_sliding_attention`, raising
  `ValueError` on symbolic `_DimExpr`), and reject dynamic scales that reduce over or block the query axis, including
  per-tensor scales, and static or learned scales that vary along the query axis on `probs`. Quantizing once outside
  `jax.lax.map` costs no ONNX fusion: `jax2onnx` repeats per-tensor `float32` pairs inside the `Loop` body (§1.2), so
  neither site moves quantizers into its chunk body.
- **Fail-fast `cudnn` guard:** Both `with_attention_implementation(model, "cudnn")` and forward execution raise
  `ValueError` naming `with_attention_implementation(model, "xla")` when `act_quant` is non-`None`.

#### 3.2 `activation_plan` and Modality-Agnostic `asymmetry="auto"` Protocol

`meristax.quantize` shares `is_excluded_by_tags` and `TargetSpec` resolution between `weight_plan` and
`activation_plan`:

- `activation_plan(model, spec, *, target=None, allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, include_conv_outputs=False, asymmetry: Literal["auto", "from_spec", "symmetric_only"] = "auto", min_in_features=1, tagger=None) -> ActivationPlan`:
  - Defaults `include_attention_probs=True` (bounded `[0, 1]` post-Softmax tensor internal to attention) and
    `include_qkv_inputs=False` (avoiding redundant quantization after `qkv` projection unless post-RoPE quantization is
    requested), and raises `ValueError` summarizing filter reasons on 0 matches.
  - Skip Equinox `Linear(in_features="scalar")` as `scalar_input`. Its weight has a final dimension of one, but the
    activation reaches the projection as a scalar with no feature axis.
  - `include_conv_outputs=True` adds an `"output"` site (`<module>.output_quantizer`) on the result of every
    `eqx.nn.Conv` / `eqx.nn.ConvTranspose` whose input site is selected: the same filters apply to both, so a result
    site never exists without its input site. The result is two-sided whatever produced the input, so `"auto"` keeps the
    caller's symmetric `spec` there. The switch defaults to `False` because the extra quantizer costs accuracy and only
    pays off for runtimes that need both sides quantized (ONNX Runtime's `QLinearConv`).
  - `include_qkv_inputs=True` adds the same `"output"` site on a projection that its parent names in
    `_product_operand_children(self) -> tuple[str, ...]`: the result is an operand of a product, like `q`, `k` and `v`,
    and is reported as `qkv_inputs_disabled` / `qkv_inputs_excluded` otherwise.
  - Adapts channels-first `eqx.nn.Conv` / `eqx.nn.ConvTranspose` `(C, *spatial)` (`ndim = num_spatial_dims + 1`): maps
    dynamic `per_token()` (`Channel(reduce_axes=(-1,))`) to per-spatial-position channel reduction
    `Channel(reduce_axes=(-ndim,))`, keeps `Tensor()`, accepts static/learned per-channel
    `Channel(reduce_axes=tuple(range(-(ndim - 1), 0)))`, and skips incompatible `Block`/`Block2D`/`Channel` specs with
    recorded filter reasons.
  - Rewrites `spec.range` deterministically whenever `asymmetry` flips `symmetric` (across dynamic, static, and learned
    presets): `AbsMax <-> MinMax`, `Learned(init="absmax" | None) <-> Learned(init="minmax")` (resolving `init=None`
    explicitly to `"minmax"` or `"absmax"` on symmetry flips), `Fixed` unchanged, raising `ValueError` on incompatible
    `CustomRangeEstimator`.
- `explain_activations(model, plan) -> ActivationPlanReport`, `prepare_activations(model, plan) -> Model` (installing
  `DynamicQuantizer` directly and rejecting uncalibrated static/learned plans with `ValueError` pointing to
  `calibrate_activations`), and `strip_activations(model) -> Model`.

To keep `meristax.quantize` free of `vision` and `multimodal` imports while reclaiming the ~50% unused negative bins of
symmetric `int8` on post-Softmax and post-GELU/SiLU/ReLU distributions (halving step size $\Delta$, as in *LSQ+*
`arXiv:2004.09576`, and pairing unsigned `uint8` activations with signed `int8` weights),
`meristax.core.layers.activation` co-locates `is_one_sided_activation(fn)` alongside `_ACT_REGISTRY` /
`register_act(..., one_sided=...)`, and composite blocks implement an optional `lignax`-free hook
`_one_sided_input_children(self) -> tuple[str, ...]`:

| Site / Enclosing Module                                                                                        | `_one_sided_input_children()` / Condition                                                                                                                           | `"auto"` Effective Format & Range                            | Rationale                                                                                                                           |
| :------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| Attention `probs` (every `act_quant` slot)                                                                     | `include_attention_probs=True`                                                                                                                                      | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Post-Softmax or sigmoid weights; `MMSA`'s head-mixed weights can leave `[0, 1]` and rely on the calibrated range.                   |
| `Mlp` (`core/layers/ffn.py`)                                                                                   | Returns `("fc2",)` iff `isinstance(norm, Identity)` & one-sided                                                                                                     | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Post-GELU/SiLU/ReLU/ELU/HardSwish/Sigmoid; returns `()` on NormFormer.                                                              |
| `ConvNeXtBlock` (`vision/layers/convolution.py`)                                                               | Returns `("pwconv2",)` iff `isinstance(grn, Identity)` & 1-side                                                                                                     | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | ConvNeXt V1 has no GRN; ConvNeXt V2 GRN adds signed bias so returns `()`.                                                           |
| `AudioFeedForward`, `AudioLightConv1d` (`embeddinggemma2/audio.py`)                                            | Returns `("fc2",)` / `("linear_end",)` (`ClippableLinear` unwrap)                                                                                                   | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Post-SiLU / post-GLU-gate after `ClippableLinear` input clipping.                                                                   |
| `SEModule`, `SQA`, `MMSA`, `AudioSubsampleConvStem`, SAM 3 `SegmentationHead`                                  | Return `("fc2",)`, `("proj2",)`, `("attn_proj2",)`, `("input_proj",)`, `("instance_proj",)`                                                                         | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | The child reads a fixed ReLU (softmax for `MMSA`); a zero point at the lowest code also lets ORT fold that ReLU into `QLinearConv`. |
| `FasterNetBlock`, `ATConv`, `ShiftNeck`, `ShiftFFN`, `ConvNeXtOverlapStem`, `ConvPatchEmbed`, `SEPatchMerging` | Return `("pw_conv2",)`, `("kernel_gen",)`, `("expand",)`, `("conv2",)`, `("conv2",)`, `("conv2",)`, `("conv2", "conv3")` iff the configured activation is one-sided | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | The child reads the configured activation directly (`SEPatchMerging.conv3` through a squeeze-excite gate in `(0, 1)`).              |
| `SwiGlu`, `SwiGluFused`, `TextMLP`, `VisionMLP`, or custom modules                                             | Default `()` (no `_one_sided_input_children` match)                                                                                                                 | Symmetric `spec` unchanged                                   | Signed `up` branch makes gated products two-sided; custom modules may implement hook.                                               |
| `FloatFormat` (`FP8`) or `asymmetry="symmetric_only"`                                                          | `isinstance(fmt, FloatFormat)` or `"symmetric_only"`                                                                                                                | Symmetric (`MinMax -> AbsMax` if integer `"symmetric_only"`) | Floating formats are symmetric; `"symmetric_only"` forces all sites symmetric.                                                      |
| `asymmetry="from_spec"`                                                                                        | Any site                                                                                                                                                            | Verbatim `spec` unchanged                                    | Direct researcher override for custom symmetry experiments.                                                                         |

### 4. Streaming O(1)-Memory Activation Calibration (`mxq.calibrate_activations`)

```text
batches: Iterable[tuple[Array, ...]]
   │
   ▼  (caller passes jitted or unjitted fn(probed_model, *batch) with static inference=True)
mxq.call_resolved(probed_model, lambda m: fn(m, *batch))
   │
   ├─ at each ActQuantized / AttentionActQuant site:
   │    _RangeProbe(x, valid_mask=optional_mask)
   │      1. On-device float32 reduction along reduce_axes (ZERO activations transferred to host):
   │           min_val, max_val, sample_count, excluded_elements, nonfinite_count, row_count, zero_row_count
   │      2. emit(x, reducer=_RangeReducer, tag=site_path, sink=site_cb)  (binds _emit_p)
   │           - The vmap rule folds mapped axes into one batch and broadcasts unmapped inputs
   │           - One jax.debug.callback(..., ordered=False) per probe execution in a full-model pass
   │             (two float32 extrema, five 64-bit counts and one mask flag for per-tensor min-max sites)
   │      3. Return x unchanged
   │
   ▼  (after batches exhaust)
Host & multi-host finalizer:
   ├── If jax.process_count() > 1: process_allgather + global min / max / sum / sum across all hosts
   ├── Require np.all(sample_count > 0) per site (fail closed listing unobserved paths unless allow_unobserved=True)
   ├── Require nonfinite_count == 0 per site (always fail closed listing offending site paths)
   ├── Fit zero-inclusive ranges and call CalibratedParams.to_static_quantizer or .to_learned_quantizer
   └── Return (calibrated_model, CalibrationReport)
```

Signature and guarantees:

- `calibrate_activations(model, plan, fn, batches, *, mode: Literal["static", "learned"] = "static", method: Literal["minmax", "percentile", "mse"] = "minmax", allow_unobserved: bool = False, align_biases: bool = True, ...) -> tuple[Model, CalibrationReport]`:
  - **Biases on the accumulator grid (`align_biases(model) -> Model`):** an integer kernel (`QLinearConv`, `QGemm`)
    stores its bias as `int32` codes on the grid `s_x * s_w` of its accumulator, so ONNX Runtime rounds a float bias to
    that grid when it fuses the layer. The JAX model and the unoptimized ONNX graph add the bias as it is. The two
    accumulators then differ by up to half a step, enough to move a value across a rounding boundary of the next
    quantizer, and the error grows through the layers that follow (measured on tiny random models: FasterViT
    `opt_on_vs_opt_off` 3.4e-2 before, 1.1e-7 after; PartialFormer 1.4e-2 before, 3.3e-7 after). `align_biases` rounds
    the `float32` bias of an `ActQuantized(Linear | Conv | ConvTranspose)` to `rint(b / (s_x * s_w)) * (s_x * s_w)`.
    Require integer formats, FP32 scales, one static input scale and a `QArray` weight scale per tensor or output
    channel. Leave the bias unchanged if the product underflows, any code falls outside `int32` or the aligned values
    overflow. The change is at most half an accumulator step. Static calibration applies it to its result unless
    `align_biases=False`; `mode="learned"` does not, because training still moves the scales. The model changes, not the
    export: `export_onnx` stays a faithful lowering of the model it is given, so Pass A keeps comparing identical
    computations.
  - `method="minmax"` keeps the observed extrema. `"percentile"` and `"mse"`, and the arguments left out here, are
    specified in [05-calibration-and-ptq.md](05-calibration-and-ptq.md#32-activation-ranges). Unknown methods raise a
    `ValueError`.
  - **Zero `jax._src` imports and full transform compatibility:**
    `DEBUG_EFFECTS = jax.make_jaxpr(lambda: jax.debug.callback(lambda: None, ordered=False))().effects` obtains
    `DebugEffect` strictly via public JAX APIs, composing through `jax.jit`, nested `jax.vmap`, `jax.checkpoint`,
    `lax.map`, `lax.cond`, and `DEQBlock`'s `banax` `@eqx.filter_custom_vjp` fixed-point solver without `vmap` callback
    amplification. On-device reductions use `initial=jnp.inf`/`-jnp.inf` for empty batches and carry-aware `uint32`
    pairs for counts even when JAX x64 is disabled. After batches finish, `jax.effects_barrier()` flushes all unordered
    host callbacks. Multi-host synchronization combines counts across `process_allgather`. In `mode="static"`,
    `CalibratedParams.to_static_quantizer` sets `spec.range = lignax.fixed` and preserves the fitted scales and zero
    points.
  - **Block streaming.** With `device`, eligible blocks return their observations as outputs without callbacks. If a
    stack cannot be streamed or its probes cannot be harvested, log a warning, discard its partial summaries and observe
    it during the full-model pass. See [calibration and PTQ](05-calibration-and-ptq.md).
  - **Caller-managed JIT:** `calibrate_activations` does not wrap `fn` unconditionally in `jax.jit`, so static non-array
    arguments (`TabPFN(x, y, n_train)`) and variable-length inputs (`NaFlex`, text padding buckets) work without
    compile-cache thrashing while callers pass `jax.jit`-compiled `fn` for constant-shape batches.
  - **Validity at observation sites.** A projection passes its actual token or spatial validity to the calibration
    probe. Convolutions with a stride pass the output validity separately. Q uses query validity, K and V use key
    validity, and probability statistics intersect both with the attention mask. Chunked and windowed paths also exclude
    padding introduced by the kernel. These masks restrict measurements only. The model still owns the softmax mask and
    its numerical behavior. `_apply_act_quant` sends `valid_mask` only to probes, so frozen and learned quantizers keep
    their ordinary calling convention. Inspect `valid_mask_active`, `sample_count`, `excluded_elements` and
    `zero_row_fraction` for each site. A site with no propagated mask observes all elements.
  - **Unobserved towers.** Under `allow_unobserved=True`, unvisited sites are left unwrapped (never initialized with
    dummy ranges), and missing-PRNG-key `(TypeError, ValueError, RuntimeError)` errors append an `inference=True` hint.

### 5. Symmetric `safetensors` Checkpoint Persistence (`config.json["quantization"]`)

#### 5.1 Canonical JSON Envelope (`format_version = 1`, `schema_version = 1`)

`meristax.serialization` owns the `"activations"` JSON manifest directly (reusing `lignax.QSpec.to_dict()` /
`from_dict()` and `meristax._io.canonical_json`):

```json
{
  "format": "meristax.checkpoint",
  "format_version": 1,
  "quantization": {
    "schema_version": 1,
    "weights": {
      "schema_version": 1,
      "lignax_version": "0.3.0",
      "entries": { "blocks.0.attn.qkv.layer.weight": { "...": "..." } }
    },
    "activations": {
      "schema_version": 1,
      "lignax_version": "0.3.0",
      "entries": {
        "blocks.0.attn.qkv.quantizer": {
          "kind": "static",
          "spec": { "...": "..." },
          "scale_shape": []
        },
        "blocks.0.attn.act_quant.probs": {
          "kind": "static",
          "spec": { "...": "..." },
          "scale_shape": []
        }
      }
    },
    "fingerprint": "sha256:..."
  }
}
```

Invariants:

- The [checkpoint schema](03-core-qat-and-qlora.md#5-pure-numpy-host-streamed-packed-safetensors-checkpoints) requires
  `schema_version == 1`, `fingerprint`, and at least one of `"weights"`, `"activations"` or
  [`"compute"`](06-low-precision-compute.md#6-compute-checkpoints-and-identity-digests). Omit absent sections. Float
  checkpoints without any of these sections omit `"quantization"`. Reject unknown keys.
- Each `"activations"` entry stores `{"kind": "dynamic", "spec": ...}` (omitting `"scale_shape"`) or
  `{"kind": "static", "spec": ..., "scale_shape": [...]}` (`lignax.StaticQuantizer` supports single-level scales only).
- The `"activations"` section fingerprint hashes `canonical_json({"schema_version": 1, "entries": entries})` (prefixed
  with `"sha256:"`, excluding `"lignax_version"`), and whenever `"activations"` is present, top-level
  `config.json["quantization"]["fingerprint"]` equals
  `"sha256:" + sha256(canonical_json(sorted_section_pairs)).hexdigest()` (e.g., `[["activations", act_fp]]` or
  `[["activations", act_fp], ["weights", w_fp]]`). Include `["resident_packed", *paths]` in the sorted list for resident
  packed embedding lookups.

#### 5.2 Save, Inspect, and Load Pipeline

- **Save (`save_model`):** Triggered by `has_quantized_nodes(model)` (omit `"weights"` for activation-only checkpoints).
  Rejects unconverted `LearnedQuantizer`, `FakeQuantized`, `_FixedCodes`, packed weights outside supported embedding
  lookups, and **any** `_is_peft_wrapper` inside a quantized model (even when weights are float and only activations are
  quantized). Reuses `serialization.py`'s existing widened sub-byte zero-point proxy and host code validator on
  `StaticQuantizer.zero_point`.
- **Inspect and Load (`inspect_checkpoint`, `from_pretrained`, `load_weights`):**
  1. Validates `config.json["quantization"]`, shard headers against the recorded manifests (including zero-tensor
     `DynamicQuantizer` entries), stray headers, and unpacked `CheckpointLimits` (maximum tensor/shard/total byte guards
     from [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md)) before reading tensor payloads.
  1. **Pass A (Activations):** Reconstructs `ActQuantized` (`<P>.quantizer`, `<P>.output_quantizer`, grouped per
     projection so that one wrapper holds both) and `AttentionActQuant` (`<A>.act_quant.<site>`) containers from
     `"activations"` paths (raising `ValueError` on `load_weights` if a pre-wrapped template mismatches the manifest).
     Under `ignore_mismatched_head=True`, compares `checkpoint.tensors` shapes against template shapes across both
     top-level and composite head children (`head.linear`, `head.layers.*`, `head.fc*`): `from_pretrained` skips
     wrapping mismatched head projections, while `load_weights` unwraps `ActQuantized -> node.layer` before marking
     orphaned `head...layer.*` / `head...quantizer.*` / `head...output_quantizer.*` keys as pruned.
  1. **Pass B (Weights) & Host Streaming:** Applies `PlanManifest` over activation-wrapped paths, registers
     `StaticQuantizer` leaves in both `skip_dtype_cast` and `exact_dtype_names` (keeping exact wire dtypes under
     `dtype=` loads while updating `QArray.compute_dtype` and casting unquantized float leaves), and bounds-checks
     `StaticQuantizer.zero_point` on host before device placement.

### 6. Unified Lazy `meristax.onnx` (`mxonnx`) Package and Dual-Pass Verification

#### 6.1 Packaging and Lazy-Import Firewall

- `[project.dependencies]`: `"lignax>=0.3.0,<0.4.0"`.
- `[project.optional-dependencies]`: `onnx = ["jax2onnx>=0.19.0", "onnx>=1.20.0", "onnx-ir>=1.1.0"]`. The jax2onnx
  wheels for 0.19.0, 0.19.1 and 0.20.0 require `onnxruntime>=1.24.1` transitively. Its Python module overlaps with
  `onnxruntime-gpu`.
  [Use only one runtime distribution per environment](https://onnxruntime.ai/docs/get-started/with-python.html). The
  [export guide](../how-to/export.md) separates CPU verification from GPU serving. `verify_onnx` raises an `ImportError`
  naming both packages if it cannot import the runtime.
- `[dependency-groups].dev` sets `onnxruntime>=1.28.0` for verification, alongside `onnx>=1.20.0` and `onnx-ir>=1.1.0`.
  `[tool.ty.analysis].allowed-unresolved-imports`: add `"jax2onnx.**"`, `"onnx.**"`, `"onnx_ir.**"`, `"onnxruntime.**"`.
- `import meristax.onnx` leaves `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and `lignax` unloaded; pure-float
  `export_onnx` checks `has_quantized_nodes(model)` and leaves `"lignax" not in sys.modules`.

#### 6.2 Built-In ONNX Profiles and `validate_onnx_profile`

`OnnxProfileName = Literal["plain_onnx", "onnx_qdq", "ort_cpu"]`:

| Profile        | Lowering mode  | Offline scope                                                                                                                                                                    |
| :------------- | :------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"plain_onnx"` | `"plain_onnx"` | Float or arithmetic inference, including dynamic activations, NF4 and NVFP4. See §6.3 for weight storage.                                                                        |
| `"onnx_qdq"`   | `"qdq"`        | Encodings and opsets in §1.1. Cast after FP32 dequantization for FP16 or BF16 results.                                                                                           |
| `"ort_cpu"`    | `"qdq"`        | FP32-scaled 8-bit tensor/channel weights, 4-bit `Linear` weights (also blocked), FP32 compute for quantized weights and static full-range 8-bit activations with one FP32 scale. |

All profiles start at opset 18. The CPU profile rejects BF16 leaves. It helps select grids for CPU deployment. Only
verification with the actual provider establishes execution and fusion (§6.4).

```python
def validate_onnx_profile(
    model: eqx.Module,
    profile: OnnxProfileName = "onnx_qdq",
    *,
    opset: int = 21,
    allow_unconverted: bool = False,
) -> OnnxProfileReport: ...
```

`validate_onnx_profile` collects all violations in one offline pass (returning
`OnnxProfileReport(ok, profile, opset, required_opset, issues)` with `.raise_for_issues()` raising `ValueError`):

- For Q/DQ derive `required_opset` from Lignax's `MIN_ONNX_OPSET` for the code format, scale dtype and `block_size`.
  `QArray.compute_dtype` adds no floor because a half-precision result follows an FP32 `DequantizeLinear` and `Cast`.
  Dynamic activations require `plain_onnx` or calibration to static ranges.
- Reject active compute layers. Call `mxq.strip_compute(model)` to remove their compute policy before export. The
  verifier checks this precondition independently.
- Rejects `implementation == "cudnn"` on any attention module and `bfloat16` `eqx.nn.Conv` / `ConvTranspose`
  (`logical_weight_dtype(conv.weight) == jnp.bfloat16`) when `opset < 22`.
- Rejects `_FixedCodes`, `QArray(packed=True)`, PEFT wrappers on models with quantized weights or activations, and
  non-addressable multi-host arrays; rejects `FakeQuantized` and `LearnedQuantizer` when `allow_unconverted=False`, or
  projects them to post-`convert()` encodings using `scale.ndim` / `base_scale.ndim` when `allow_unconverted=True`.

#### 6.3 `export_onnx` and >2 GiB External-Data Staging

```python
def export_onnx(
    model: eqx.Module,
    fn: Callable[..., Any],
    *,
    inputs: Sequence[Any],
    output_path: str | os.PathLike[str] | None = None,
    profile: Literal["auto", "plain_onnx", "onnx_qdq", "ort_cpu"] = "auto",
    opset: int = 21,
    external_data_threshold: int = 1_932_735_283,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    model_name: str | None = None,
    optimize_w4: bool = False,
    **to_onnx_kwargs: Any,
) -> onnx.ModelProto | Path: ...
```

1. **Profile resolution and strict validation:** For quantized models other than explicit plain export, call
   `jax2onnx.plugins.plugin_system.import_all_plugins()` before checking `PLUGIN_REGISTRY`. `"auto"` selects
   `"onnx_qdq"` only when `has_quantized_nodes(model)` is `True`,
   `validate_onnx_profile(model, "onnx_qdq", opset=opset, allow_unconverted=False).ok` is `True`, and both `lignax.*`
   primitives are registered in `PLUGIN_REGISTRY`; otherwise `"auto"` resolves to `"plain_onnx"`. Explicit `profile`
   values enforce `validate_onnx_profile(..., allow_unconverted=False).raise_for_issues()` and raise `RuntimeError` if
   quantized nodes need missing `Q/DQ` plugins. Conversion failures propagate to the caller. A valid profile cannot
   establish provider coverage.
1. **Tracing (`fn(model, *inputs)`):** Pure-float models trace `jax.tree_util.Partial(fn, model)` directly without
   importing `lignax`. Quantized models call `jax2onnx.to_onnx` on `jax.tree_util.Partial(_traced_entry, model)` inside
   `with lignax.export_ops.lowering_context(mode=lowering_mode)` (entered around the export call rather than inside
   `_traced_entry`, because `jax2onnx` traces `@onnx_function` bodies after the outer trace returns), lifting
   deduplicated non-empty `QArray.values` via
   `StateInput(name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)` with `allow_unused_state=True`
   strictly under `lowering_mode == "qdq"` (so `jax2onnx` `StateInputs` finds all `StateInput` arrays as PyTree leaves
   without raising `StateCaptureError`), and trace with `return_mode="ir"`. Missing-PRNG-key errors append an
   `inference=True` hint.
1. **Plain inference.** `_prepare_codes` widens FP32-scaled integer weights and zero points with 2, 3 or 4 bits to 8-bit
   storage. This preserves the grid and avoids unsupported sub-byte `Identity` kernels. Wider integer weights with FP32
   scales keep their original storage. Other weights, including codebooks, MXFP and NVFP4, are dequantized once per
   `QArray` at compute precision before tracing. Budget for those larger weights. The original model and checkpoint
   remain unchanged.
   - Lignax preserves the static or dynamic grid for nearest-rounded activations. It keeps dynamic affine zero points in
     floating point until encoding, and uses powers of two and
     [ties-to-even rounding](https://onnx.ai/onnx/operators/onnx__Round.html) for
     [FP4](https://onnx.ai/onnx/technical/float4.html) and [FP8](https://onnx.ai/onnx/technical/float8.html). For E8M0
     the two normal factors `2^-63` and `2^-64` preserve scale `0x00` even on targets that flush subnormals. A nonfinite
     peak produces the invalid scale `0xFF` under
     [OCP MX 1.1 §6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf#page=16).
     This split protects the scale. Subnormal inputs can still be flushed by the backend. Custom quantizers need a
     traceable inference path.
1. **Integer CPU export.** Under `"ort_cpu"`, `_prepare_codes` shifts signed 8-bit weights and full-range signed 8-bit
   static activations to unsigned codes and zero points (+128), preserving each grid. Retain the calibrated activation
   scale and use `range=fixed` on the export copy even when `StaticQuantizer.from_parts` retained a symmetric range
   initializer. Shared code arrays are converted once. Scales and offsets belong to each use. Unsigned activations allow
   additional fusions and unsigned weights avoid
   [saturated pair sums on x86 without VNNI](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
   `"onnx_qdq"` keeps signed codes for engines that expect symmetric `int8`. Under `"ort_cpu"`, an
   `ActQuantized(eqx.nn.ConvTranspose)` whose input, kernel and result are quantized is replaced by the convolution that
   computes the same output. Insert zeros between neighbouring input positions when stride exceeds one. The input
   quantizer maps zero to zero, so it can run on the expanded input. For each axis use a stride-one `eqx.nn.Conv` with
   the same kernel, low padding `d * (k - 1) - p_low` and high padding `d * (k - 1) - p_high + output_padding`.
   Construct only the abstract layer shape to avoid allocating a second random kernel. This permits `QLinearConv` fusion
   on the tested CPU provider. Layers with `"SAME"`, `"SAME_LOWER"`, circular padding or padding that would crop the
   zero-filled input keep `ConvTranspose`. Restrict this substitution to the built-in Equinox `ConvTranspose`,
   `ConvTranspose1d`, `ConvTranspose2d` and `ConvTranspose3d` classes. Subclasses can override the call or the padding
   computation. Trace them as supplied. The fingerprint below still describes the caller's model.
1. **Fixed W4 layout.** Only explicit `profile="ort_cpu"` accepts `optimize_w4=True`. A missing
   `StateInput(allow_layout_change=...)` capability raises `RuntimeError`. Meristax passes that permission only for
   immutable, two-dimensional INT4/UINT4 code arrays and records `meristax.onnx.optimize_w4="true"` when requested. Both
   the caller's checkpoint and the exporter's default state contract retain their original layout. Clause K7 of
   `jax2onnx/docs/user_guide/state_inputs.md` defines the fixed-weight exception. K8 preserves metadata and K9 requires
   the same graph after removing payloads for two sets of state values with identical options.
   - jax2onnx proves private single use after attaching the state defaults. It can replace `DQ → Gemm(transB=1)`,
     `DQ → Transpose → MatMul` and `DQ → Transpose → Gemm(transB=0)`. It preserves any intervening elementwise cast. An
     unknown layout, mutable state, shared tensor or observable intermediate prevents the rewrite.
   - It transposes logical codes from `[N,K]` to `[K,N]` before packing, including odd lengths. Per-output vectors keep
     their order and the DQ axis moves from 0 to 1. Block scales and explicit zero points transpose with their codes and
     the blocked axis moves from 1 to 0. Output names, path metadata and symbolic shapes survive.
   - For a proven invariant carry through one or more loops, the sole code initializer and DQ move into the innermost
     consuming body. ONNX Runtime CPU 1.28.0 needs a visible constant for that product. Passing codes as a body input
     alone did not fuse, and dequantizing a lexical capture could fail at session construction. W8A8 keeps the existing
     carried-code path.
1. **Canonical provenance `metadata_props`:** Stamp `meristax.version`, `meristax.jax2onnx_version`,
   `meristax.model_class`, `meristax.onnx.profile` (resolved name), `meristax.onnx.lowering_mode`,
   `meristax.onnx.opset`, and—when quantized—`meristax.lignax_version` and `meristax.quantization.fingerprint`
   (`extract_quantization_fingerprint(model, include_compute_dtype=False)`), plus `meristax.onnx.external_data_file`
   when spilled.
1. **Recursive byte accounting and staging.** Sum each serialized occurrence of tensor data across initializers,
   attributes, subgraphs and functions, even when the IR reuses a tensor. At `external_data_threshold` (90% of the 2 GiB
   protobuf limit by default), require `output_path` and stage the graph alongside its
   [external data](https://onnx.ai/onnx/repo-docs/ExternalData.html). `onnx_ir.save(..., size_threshold_bytes=1024)`
   externalizes initializers larger than 1 KiB in the graph and its subgraphs. Attributes stay inline, so keep large
   weights in initializers. Emit the sidecar and its metadata only if the payload is non-empty. Replace the payload
   before the graph. Use a fresh directory when concurrent readers need a consistent pair. Smaller models use
   `onnx_ir.to_proto` in memory or `meristax._io.atomic_file` on disk. Remove stale sidecars after single-file writes.

#### 6.4 Dual-Pass `verify_onnx` with Profiler-Based `Q/DQ` Fusion Telemetry

```python
def verify_onnx(
    onnx_model_or_path: str | os.PathLike[str] | onnx.ModelProto,
    model: eqx.Module,
    fn: Callable[..., Any],
    sample_batches: Sequence[tuple[np.ndarray, ...]],
    *,
    providers: Sequence[str | tuple[str, dict[Any, Any]]] = ("CPUExecutionProvider",),
    rtol: float | None = None,
    atol: float | None = None,
    min_cosine_similarity: float | None = None,
    require_qdq_fusion: bool = False,
    rounding_margin: float = 1e-4,
    matmulnbits_accuracy_level: str | None = "0",
    intra_op_num_threads: int = 0,
) -> OnnxVerificationReport: ...
```

- **Structural & graph hygiene checks:** Run path-based `onnx.checker.check_model` (supporting >2 GiB external data
  without RAM copies), warn (`UserWarning`) if `< 2` batches are supplied on a graph with symbolic batch `"B"`, count
  raw `QuantizeLinear` / `DequantizeLinear` nodes, and assert zero leaked PRNG or rematerialization operators
  (`RandomUniform*`, `RandomNormal*`, `Bernoulli`, `Multinomial`, or custom `jax` domain ops).
- **Dual-pass ORT numerical parity (`OutputDiffStats` per output, raising `ValueError` on threshold failure):**
  - **Pass A (`opt_off_vs_jax`):** `GraphOptimizationLevel.ORT_DISABLE_ALL` vs. `fn(resolve_unwrapped(model), *batch)`
    (keeping pure-float `verify_onnx` free of `lignax` and `meristax.quantize` imports) — defaults to tight
    `rtol=1e-4, atol=1e-4` on both float and quantized models.
  - **Pass B (`opt_on_vs_opt_off`):** `GraphOptimizationLevel.ORT_ENABLE_ALL` (defaulting to
    `session.qdq_matmulnbits_accuracy_level="0"`) vs. Pass A — defaults to `rtol=1e-4, atol=1e-4` on pure-float models
    and `rtol=1e-2, atol=1e-2, min_cosine_similarity=0.999` when quantized nodes or metadata are present.
  - The report's `matmulnbits_accuracy_level` stores the requested option. `None` omits it, `"0"` sets zero explicitly,
    `"1"` requests FP32 and `"4"` permits INT8. Other settings raise `ValueError`. A serving session can use a different
    policy from the reference run. Compare task scores in both. The profiler confirms the selected operator, but the
    operator name cannot identify the internal arithmetic.
  - Use the same `intra_op_num_threads` on both sessions and the two optional shifted graphs. Zero requests the provider
    default. Select the serving count when checking real predictions. On DINOv2, changing CPU partitioning can alter
    unoptimized W8A8 results.
    [Disable spinning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) in the verifier so idle
    pools yield their cores during other passes. Keep timed serving sessions separate.
  - Run both comparisons one batch at a time with the two ORT sessions resident. Require identical shapes, exact
    discrete outputs and finite floating outputs. Compute absolute and relative maxima (relative denominator
    `max(abs(reference), 1e-12)`), element-weighted mean absolute error and RMSE, and the lowest per-batch cosine.
    Accumulate in bounded FP64 chunks. Require finite nonnegative tolerances and minimum cosine in `[-1, 1]`.
- **Rounding envelope (`rounding_margin`, `_rounding.py:shift_rounding_boundaries`):** JAX, ORT float kernels and ORT
  integer kernels order their floating-point operations differently, so a value on a rounding boundary of a
  `QuantizeLinear` takes either neighbouring code and the following layers amplify that step. Measured on the tiny
  `EmbeddingGemma2` audio export: one of 864 codes of one quantizer inside the `Loop` body differs (127 vs 126, its
  float input differing by 8.3e-7 relative between integer and float kernels), which becomes a 1.4e-2 `max_abs_diff` on
  31 of 96 output elements in Pass B, while the other sample batches match exactly; Pass A shows the same pattern on
  FasterViT (five of six inputs at 1e-7, one at 3.3e-2). A large model reaches boundaries on every input: the pretrained
  TIPS ViT-B/14 at 448 px sends 2.5e8 values per image through its quantizers, 242 of them within 1e-6 steps of a
  boundary, every batch of both passes needs the envelope, integer ONNX and JAX agree to a cosine similarity of 0.96 to
  0.97 with the same similarity to the float model (0.871 and 0.870), and two JAX evaluations of the same images, alone
  and in a batch of four, agree to 0.983. No output tolerance separates this from a defect, so the tolerances stay as
  they are. A floating output outside tolerance can still pass on a graph with `QuantizeLinear` when
  `‖candidate − reference‖₂ <= 2 * sqrt(‖g₊ − g‖₂² + ‖g₋ − g‖₂²)`. Here `g` is the unoptimized Pass A output. For `g₊`
  and `g₋` run the unoptimized graph with `x ± rounding_margin * scale` at eligible boundaries. Create the two
  additional sessions only on demand. Reuse the current batch's radii across passes. Reject changed shapes and nonfinite
  radii. Integer and boolean outputs always require exact agreement.
  - Traverse the main graph, nested subgraphs and function bodies. The input and scale must have the same known floating
    dtype (FP16, FP32 or FP64) and a known scale rank. Reshape channel scales along their axis. Skip blocked quantizers
    and cases with insufficient type or rank information. E8M0 scales are outside this shift rule.
  - The default margin of `1e-4` steps approximates FP32 disagreement at 8-bit code magnitudes (`255 * 4e-7`). Set
    `rounding_margin=0` for strict checks. The report records `rounding_margin`, `opt_off_vs_jax_rounding_batches` and
    `opt_on_vs_opt_off_rounding_batches`. An error within the envelope can also reflect a defect. Investigate frequent
    use and inspect `mxq.align_biases` (§4). A fixed margin can miss high-magnitude FP8 ties (§6.5).
  - For path-based models the shifted copies preserve external tensor references. The extra sessions resolve them with
    `session.model_external_initializers_file_folder_path`.
- **Profiler-based fusion checks.** Enable profiling for Pass B on Q/DQ graphs or when `require_qdq_fusion=True`.
  [End profiling](https://onnxruntime.ai/docs/api/python/api_summary.html) after the first optimized run. The temporary
  JSON scales with execution events. Count each node once by its operation, name, index, provider and enclosing
  execution chain. Revisit the children of repeated control-flow nodes because `If` can switch branches inside loops.
  Nodes with identical identities in sibling branches cannot be distinguished. Record `fused_quant_ops` across
  `{"MatMulIntegerToFloat", "QLinearMatMul", "MatMulInteger", "QLinearConv", "ConvInteger", "MatMulNBits", "QAttention", "QGemm"}`,
  `float_kernel_ops` across
  `{"Conv", "FusedConv", "ConvTranspose", "MatMul", "FusedMatMul", "Gemm", "FusedGemm", "Einsum"}` (the products and
  convolutions that still run in floating point, so a test can pin integer coverage), and `remaining_qdq_ops`
  (`QuantizeLinear` / `DequantizeLinear`, where boundary `QuantizeLinear` ops feeding `MatMulIntegerToFloat` remain by
  design).
- **Execution providers and evidence.** Require every named provider to be installed and to register on each session.
  Disable provider fallback on failure. Allow graph partitioning onto CPU. Report the optimized session's registered
  `session_providers` and the profiled operator counts per provider in `provider_ops`. Require at least one element
  across all compared outputs. With `require_qdq_fusion=True`, require at least one fused operator on a requested
  provider. A CPU kernel on an automatically appended provider cannot qualify a CUDA-only request.

#### 6.5 CPU qualification

The deployment boundary has three independent checks. Meristax validates the requested encoding, jax2onnx must lower it
without changing logical values, and the execution provider must run the intended products. The ONNX
[four-bit storage rules](https://onnx.ai/onnx/technical/int4.html),
[DequantizeLinear specification](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) and ORT
[MatMulNBits schema](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.MatMulNBits)
define the representation and accuracy options.
[The user guide](../how-to/export.md#verify-a-four-bit-linear-layer-on-cpu) shows the public controls.

The 2026-12-17 CPU run used a clean Python 3.12 environment with Meristax 3.0.0, Lignax 0.3.0, JAX 0.11.2, ONNX 1.22.0,
onnx-ir 1.2.0 and ONNX Runtime 1.28.0 at opset 21. The candidate jax2onnx build was based on `d2cc9bcf` with the
fixed-layout change `d5554824`. Its wheel reported 0.20.0 and had SHA-256
`2a10fd76011d8ab3011ac60ef6b75dbd7bec40bf735ae017c8c0360d0599d01f`. Install the candidate with its required
`onnx-ir>=1.2.0`. In a control using 1.1.0, an initializer inside a loop lost path metadata.

The 2026-12-18 rebuild tested local jax2onnx revision `83944140` (0.20.0, wheel SHA-256
`894e8aacef5285986f071aa041af769c2d907a7e563c1cf64fbd0b13c13d3cce`). On each of ORT 1.28.0 and 1.32.0, 265 targeted
jax2onnx tests and 205 Meristax interop and CLI tests passed, including the custom transposed convolution check. The two
runtimes also agreed across all 39 saved-index sessions below.

The exporter and runtime have different minimum requirements. With ONNX 1.20.1, JAX 0.11.2 and CPU ORT 1.24.1, the same
265 converter tests passed, but two Meristax dispatch checks failed. In
`test_fixed_w4_export_checks_layout_capability_and_dispatch`, per-output W4 on a `3 × 128` batch and in a loop over
`2 × 3 × 128` inputs executed `DequantizeLinear` followed by floating-point `Gemm` on 1.24.1 through 1.24.4. The grouped
G64 product already fused. Both per-output products used `MatMulNBits` on 1.25.0, 1.25.1, 1.26.0, 1.27.0, 1.28.0,
1.29.0, 1.30.0, 1.31.0, 1.31.1 and 1.32.0. See the
[per-channel path in the 1.25 selector](https://github.com/microsoft/onnxruntime/blob/v1.25.0/onnxruntime/core/optimizer/qdq_transformer/selectors_actions/qdq_selectors.cc#L630-L658).
These five synthetic cases do not qualify the full package below ORT 1.28, the development dependency floor.

A separate Python 3.12 environment with JAX 0.11.2 and ORT 1.32.0 used the
[PyPI 0.20.0 wheel](https://pypi.org/project/jax2onnx/0.20.0/#files) (SHA-256
`99f1ff68130da3ae02e26562d0f1c752f9bbef9c7b1b95914e94de81e099b7d6`). After `import_all_plugins()`, both Lignax registry
entries were absent. Its `StateInput` signature also lacked `allow_layout_change`. Pinning this version alone cannot
enable Q/DQ or W4 layout optimization.

In the [jax2onnx checkout](https://github.com/enpasos/jax2onnx) at the tested revision, inspect
`jax2onnx/converter/four_bit_weights.py` and the fixtures under `tests/extra_tests/`. `test_state_inputs_contract.py`
checks logical codes, padding, metadata and override behavior. `converter/test_qdq_utils.py` covers the dense consumers,
`framework/test_dequantize_placement.py` isolates loop placement and `test_lignax_qdq_export.py` verifies the Lignax
frontend. The [Meristax interop suite](../../tests/interop/test_onnx_quantized.py) adds missing-plugin, capability,
independent session, external-data and loaded-checkpoint checks.

In the Meristax checkout with those wheels installed, run the synthetic controls on an idle CPU. The second command also
needs Pillow, PyArrow, safetensors, the two snapshots used by [`ptq_comparison.py`](../../benchmarks/ptq_comparison.py)
and that script's `report.json` and four saved checkpoint directories. Keep the results directory on a disk with room
for temporary graphs.

```bash
JAX_PLATFORMS=cpu python -m benchmarks.onnx_quantized --repeats 50 > projections.jsonl
JAX_PLATFORMS=cpu python -m benchmarks.onnx_quantized --hub "$HUB" --encoder-results "$RESULTS" --use-saved-index > encoder.jsonl
```

[`onnx_quantized.py`](../../benchmarks/onnx_quantized.py) validates each serialized graph with shape inference enabled,
runs both verification passes, then times unprofiled sessions. A second session reopens exactly the same file, compares
first-batch outputs bit for bit and collects the execution trace. Only this bounded experiment saves an optimized graph
for node attributes. `requested_level="off"` disables optimizations. JSON `null` leaves the setting unset with
optimizations enabled. Load time includes ORT prepacking. The Linux resident and high-water figures cover the entire
process, including previously allocated JAX buffers. Use a separate process to attribute memory to a single model.

The encoder run checks the original encoder digest and the size and digest of each saved trial before loading it.
`source_sha256` identifies the original timm file. `checkpoint_sha256` identifies the fitted checkpoint inventory
(including the separately calibrated W8A8 model) and is `null` for float. `index_sha256` identifies the normalized FP32
corpus actually used by that run. Recomputing the index on a different backend can change its bytes. Every session
records `onnx_sha256` and the optional `external_sha256` for exactly the files it opened.

**Projection results.** Two input layouts (`16 × 384` and `2 × 8 × 384`), two outputs (384 without bias and 1152 with
bias) and three scale granularities (per output, K groups of 128 and 64) give 12 products. Each has one eligible
projection, so its fused MAC count follows directly from the measured input and output shapes.

| Requested setting | Observed MatMulNBits attribute | Original layout fused | Opted-in layout fused | Largest opted-in absolute error vs. optimizations off |
| ----------------- | ------------------------------ | --------------------- | --------------------- | ----------------------------------------------------- |
| Explicit zero     | 0                              | 2/12                  | 12/12                 | 2.15e-6                                               |
| FP32              | 1                              | 2/12                  | 12/12                 | 2.15e-6                                               |
| Unset             | 4                              | 2/12                  | 12/12                 | 0.01749                                               |
| Permit INT8       | 4                              | 2/12                  | 12/12                 | 0.01749                                               |

With optimizations off the largest JAX difference was 2.87e-6. At explicit zero the largest difference between layouts
was 2.15e-6. The separate `3 × 8 × 128` loop ran `Gemm` for the original W4 and W8 weight-only controls, `MatMulNBits`
for the opted-in W4 layout and `QGemm` for static W8A8. Each fused result came from a body with no other floating-point
product. These are dispatch and numerical checks on synthetic inputs.

The same controls on ONNX Runtime CPU 1.28.0 and 1.32.0 reproduced the table and all 13 opted-in W4 fusions, including
the loop. The
[1.32 session configuration](https://github.com/microsoft/onnxruntime/blob/v1.32.0/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h#L714-L717)
explains the unset level. A separate plain-export check ran 15 weight encodings and 12 static activation encodings with
the locked jax2onnx 0.19.0 and ORT 1.28.0, then with the candidate on both ORT versions. All passed. These results
establish the tested combinations only. FP4 and E8M0 Q/DQ kernels were still missing on both CPU versions.

**Grouped W4 compatibility.** The offline profile checks the encoding and opset independently of installed runtimes. For
portable CPU fusion select K blocks of 16, 32, 64, 128 or 256. With layout optimization, 512 and 1024 both failed at
session creation on ORT 1.28.0 and ran as `MatMulNBits` on 1.32.0. Older builds could
[return zeros](https://github.com/microsoft/onnxruntime/issues/28551). The
[1.31 CPU kernel](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc#L133-L136)
still restricts block size. The
[1.32 selector](https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/optimizer/qdq_transformer/selectors_actions/qdq_selectors.cc#L832-L847)
can use larger power-of-two blocks subject to shape checks. On ORT before 1.32, `verify_onnx` rejects large power-of-two
K blocks for CPU-only sessions with `ort_cpu` exports and `optimize_w4=True`. The check follows the untransposed right
operand of `MatMul` or `Gemm` within each graph body. A 512 block on axis zero of weights feeding `Gemm(transB=1)`
groups outputs and still runs as floating-point `Gemm` on 1.28. Use the default layout or verify on the deployment
runtime when targeting a newer server.

**FP8 halfway cases.** For static FP8 with FP32 scale `s`, Lignax and plain export multiply by the FP32 reciprocal. This
follows the
[current scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)
convention of applying a scaling factor. The [ONNX operator](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html)
uses division by `s`. For `x=700` and `s=448`, the quotient is the E4M3FN midpoint 1.5625. Q/DQ selects 1.5, while the
FP32 reciprocal places the product above the midpoint and selects 1.625. The ONNX reference evaluator and both tested
CPU runtimes reproduced this difference. Preserve the true scale in Q/DQ and select plain export when the JAX scaling
rule is required. At large E5M2 magnitudes a shift of `1e-4` steps can round away in FP32, so the verifier can reject a
real boundary difference. Compare operator outputs and task quality before changing tolerances.

At explicit zero the medians across the 12 cases for original and opted-in layouts were 6.58 and 6.06 ms to export, 0.32
and 0.52 ms to construct a session, and 176 and 61 microseconds per warm call (50 repetitions per case). Exports ran in
a shared process in that order, so the one-off export times include different cache effects.

**Pretrained encoder.** DINOv2 ViT-S/14 with four registers used 112-pixel CIFAR-10 images. The first 64 training
examples supplied calibration, the next 512 supplied the frozen float index, and the first 512 test examples supplied 32
batches of 16 queries. Predictions use a 10-neighbour vote on normalized CLS tokens, taking the smallest class ID on
ties. The four weight checkpoints are the
[repeatable GPU fits](../research/performance.md#quantized-encoder-comparison). The benchmark reused the saved GPU index
and labels after checking the file digest. A separate control recomputed the index on CPU and reproduced the counts
below. The benchmark defaults to recomputation for older runs without an index. Scores describe development data and
cannot establish a deployment quality margin on held-out data.

| Reloaded model       | Correct in JAX | Correct with default ORT | Decisions changed vs. JAX | Executed projection kernels |
| -------------------- | -------------- | ------------------------ | ------------------------- | --------------------------- |
| Float                | 319            | 319                      | 0                         | 48 Gemm                     |
| W8 RTN               | 312            | 316                      | 24                        | 48 MatMulNBits              |
| W4 GPTQ per output   | 302            | 298                      | 29                        | 48 MatMulNBits              |
| W4 GPTQ G128         | 315            | 319                      | 56                        | 48 MatMulNBits              |
| W4 GPTQ G64          | 302            | 313                      | 40                        | 48 MatMulNBits              |
| W8 RTN and static A8 | 336            | 337                      | 76                        | 48 MatMulIntegerToFloat     |

All 39 single-threaded CPU sessions on ORT 1.28.0 and 1.32.0 gave matching graph digests, operator counts, scores and
prediction-change counts. The W4 rows use `optimize_w4=True`. Without it only the per-output model fused. G128 and G64
left all 48 weight products in floating point. At explicit levels 0 and 1 every weight-only prediction matched its JAX
counterpart. At the provider default, level 4 changed dozens of predictions. It hurt per-output W4 accuracy and helped
the other weight-only fits. The static W8A8 run used min-max calibration at the default activation sites. On both
releases, all 32 W8A8 batches needed the rounding envelope in both passes. The lowest batch cosines were 0.94996 against
JAX and 0.95758 against unoptimized ORT. The floating and weight-only controls passed both checks on every batch without
the envelope. Compare task predictions explicitly whenever it is active.

For the fused models the 48 projections account for 23,441,965,056 MACs per batch, derived from 12 blocks, 16 images, 69
tokens and matrix dimensions `384 × {1152,384,1536}` plus `1536 × 384`. Attention's 24 products and the patch
convolution ran in float, adding 702,038,016 and 231,211,008 MACs. The fused share of these products was 96.17%. This
excludes elementwise work, normalization and positional interpolation. Compare latency, throughput and memory separately
on the deployment hardware.

**CPU timing control.** A separate fit of the same architectures ran in separate, single-threaded ORT processes pinned
to one logical CPU of a Ryzen 9 9950X3D on a shared Linux host. To isolate model loading from JAX and the profiler, each
process imported NumPy and ONNX Runtime, allocated one FP32 `[16,3,112,112]` standard normal input with NumPy seed 42,
constructed a session, warmed it three times and timed 32 calls. Peak RSS at load includes the Python process (about 51
MiB before session construction). Warm RSS is the resident size after inference. All models were single files with no
external data. The times describe this host and batch size only.

| Model and session                 | File bytes | Load ms | Load peak MiB | Warm MiB | Batch p50 ms | Batch p95 ms | Images/s |
| --------------------------------- | ---------- | ------- | ------------- | -------- | ------------ | ------------ | -------- |
| Float, optimizations off          | 88,539,925 | 79.2    | 199.5         | 316.3    | 214.1        | 218.4        | 74.6     |
| Float, default                    | 88,539,925 | 92.4    | 196.3         | 303.6    | 199.2        | 201.4        | 80.1     |
| G128, original layout, level 1    | 14,980,902 | 48.2    | 90.6          | 199.6    | 219.8        | 220.4        | 72.8     |
| G128, opted in, optimizations off | 14,975,240 | 25.6    | 81.3          | 208.6    | 235.4        | 237.6        | 68.4     |
| G128, opted in, level 1           | 14,975,240 | 60.2    | 93.8          | 196.1    | 199.6        | 204.4        | 79.9     |
| G128, opted in, default           | 14,975,240 | 62.4    | 93.9          | 198.0    | 177.5        | 189.8        | 90.0     |
| W8A8, optimizations off           | 25,079,345 | 31.7    | 92.1          | 390.6    | 238.5        | 239.2        | 67.1     |
| W8A8, default                     | 25,079,345 | 74.5    | 127.9         | 220.5    | 148.3        | 158.1        | 106.8    |

At level 1 the G128 layout change saved about 20 ms per batch relative to its original layout while adding about 12 ms
at load. Its warm median was close to the float control. The faster default session incurred the prediction changes
above. Recheck both the latency budget and the task margin on representative traffic.

#### 6.6 Mobile convolution coverage

Run `JAX_PLATFORMS=cpu python -m benchmarks.onnx_quantized --mobile` in the same environment. This offline control uses
the [MobileNetV3 implementation](../../src/meristax/vision/models/mobilenet.py) of
[Howard et al.](https://arxiv.org/abs/1905.02244) with GroupNorm. It exercises a residual block containing a 64-channel
depthwise 3×3 convolution and a 1×1 projection, then the full 11-block Small architecture with ten output classes.
Initialization and evaluation use seed 42. A separate seed 7 supplies min-max calibration. The inputs are standard
normal FP32 arrays with shapes `[2,64,8,8]` and `[2,3,32,32]`. These random weights and inputs exercise deployment
mechanics only.

The report lists each filter's input channels and per-output fan-in. A 64-channel floor selects both residual weights. A
fan-in floor of 64 keeps the projection and excludes the depthwise filter, whose fan-in is nine. Across the Small
network, these filters select 38 and 28 of 54 weights respectively. Grouping by 64 along the last axis leaves all 52
convolutional weights in float with reason `conv_spatial_block`, including pointwise kernels. G128 additionally excludes
the 576-input pre-logits matrix as `incompatible_layout`.

The deployment run explicitly includes every convolution and both dense matrices. It uses per-output round-to-nearest
weights and static per-tensor activation quantization at convolution inputs and outputs, with accumulator bias
alignment. All three checkpoints are saved and reloaded before checking the GroupNorm modules and deployment profile.

| Model             | GroupNorm modules preserved | Float checkpoint bytes | W4 checkpoint bytes | W8A8 checkpoint bytes | W8A8 CPU dispatch          |
| ----------------- | --------------------------- | ---------------------- | ------------------- | --------------------- | -------------------------- |
| Residual          | 2                           | 20,719                 | 7,942               | 9,980                 | 2 QLinearConv              |
| MobileNetV3-Small | 34                          | 6,126,564              | 1,327,029           | 1,700,114             | 52 QLinearConv and 2 QGemm |

Checkpoint sizes include metadata. W4 is a storage measurement here. The `ort_cpu` profile rejected every W4 convolution
with `ort_cpu_int4_non_linear`. Float and W8A8 passed both numerical checks. The W8A8 execution profile left no
floating-point convolution or dense product. The residual sum and GroupNorm remain in float.

On the CPU above, one warm-up and 50 measured calls in a single-threaded default session gave the following results. The
maximum absolute error against JAX with optimizations disabled was below 1.2e-6 across all four artifacts. Neither
verification pass needed the rounding envelope.

| Model                   | ONNX bytes | Load ms | Batch p50 µs | Batch p95 µs | Examples/s |
| ----------------------- | ---------- | ------- | ------------ | ------------ | ---------- |
| Residual float          | 34,957     | 2.4     | 40           | 45           | 49,181     |
| Residual W8A8           | 25,546     | 3.8     | 50           | 56           | 39,496     |
| MobileNetV3-Small float | 6,406,765  | 62.1    | 827          | 872          | 2,393      |
| MobileNetV3-Small W8A8  | 2,006,926  | 105.2   | 780          | 784          | 2,563      |

Despite complete product fusion, the residual block ran slower under W8A8. The full model's lower warm median also came
with a longer session startup. Repeat the measurement at the target resolution and evaluate trained weights before
choosing a serving policy.

**Trained classifier.** Use the [CIFAR-10 benchmark](../../benchmarks/mobile_cifar10.py) in a checkout with Auxinax,
PyArrow, Pillow, the plugin-capable exporter and a local
[dataset snapshot](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2). Run
`JAX_PLATFORMS=cpu python -m benchmarks.mobile_cifar10 OUTPUT --hub HUB` with a fresh output directory. The cache uses
`HUB/datasets--cifar10/snapshots/<revision>/plain_text`. The float model trains for ten epochs on the first 8,192
training images using Auxinax AdamW, warmup and cosine decay, horizontal flips and seed 42. The next 256 images
calibrate min-max activations. All 10,000 test images supply paired binary outcomes. Model, data and training settings
stay fixed across the comparisons.

| Reloaded model                           | Checkpoint bytes | JAX top-1 |            Optimized ORT top-1 |
| ---------------------------------------- | ---------------: | --------: | -----------------------------: |
| Float                                    |        6,126,564 |    37.61% |                         37.61% |
| W4 with 26 W8 exceptions below fan-in 64 |        1,350,501 |    37.48% | Rejected on 26 W4 convolutions |
| W8A8                                     |        1,700,114 |    37.63% |                         37.66% |

All 34 GroupNorm modules survived reload. The W8A8 session ran 52 `QLinearConv` and two `QGemm` kernels. On both ORT CPU
1.28.0 and 1.32.0 with one intra-op thread, 226 of 625 batches needed the rounding envelope in Pass A and 114 in Pass B.
Minimum batch cosines were 0.99974 and 0.99973 respectively. Optimized W8A8 and JAX differed on seven labels. The two
ORT versions matched on checkpoint and graph digests, fusion and scores.

Relative to optimized float inference, optimized W8A8 gained 221 correct answers and lost 216. The one-sided 95%
[paired score bound](08-recipe-comparison.md#splits-and-decision-rules) put the upper drop at 0.295 percentage points,
within the predeclared two-point budget. This short training run tests quantization loss for one checkpoint. A stronger
classifier or different input distribution needs a separate qualification.

#### 6.7 CUDA projection checks

Use a separate environment for each
[ONNX Runtime distribution](https://onnxruntime.ai/docs/get-started/with-python.html). The CPU exporter and CUDA runtime
must read the same graph. For a strict comparison against FP32 CPU JAX, disable
[TF32 on the CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32).
Disabling graph optimizations alone leaves the provider's matrix precision unchanged.

On 2026-12-18, the [projection example](../how-to/export.md#verify-a-four-bit-linear-layer-on-cpu) supplied a 128-input,
32-output linear layer and the first of two consecutive NumPy batches, each 16 × 128 FP32 with seed 42. The comparison
used JAX 0.11.2 on CPU, the second local exporter build in §6.5 at opset 21 and ORT 1.28.0 and 1.32.0 separately. Each
runtime used two intra-op threads and requested MatMulNBits accuracy level 1. The RTX 4080 ran the
`onnxruntime-gpu[cuda,cudnn]` wheels with CUDA 13 libraries preloaded using `onnxruntime.preload_dlls(directory="")`.
Both runtime versions gave the same profiled products.

| Graph                                                           | CPU           | CUDA with `use_tf32=0` |
| --------------------------------------------------------------- | ------------- | ---------------------- |
| W4 per output or G64, original layout                           | `Gemm`        | `Gemm`                 |
| W4 per output or G64, `optimize_w4=True`                        | `MatMulNBits` | `MatMulNBits`          |
| W8 per output and static per-tensor A8, `ort_cpu` or `onnx_qdq` | `QGemm`       | `Gemm`                 |

W8 used the W8 per-channel preset with RTN and the static A8 preset with automatic asymmetry, calibrated on 1,024
independent standard normal FP32 rows from NumPy seed 31248. With TF32 disabled, maximum absolute errors across the six
graphs on CUDA were 4.77e−7 against JAX and 3.58e−7 between optimization settings. Neither pass needed the rounding
envelope. All sessions also registered CPU, but the profiled products ran on CUDA. Requiring fusion on CUDA accepted
only the two optimized W4 graphs.

With `use_tf32` omitted or set to 1, the unoptimized CUDA session failed the default JAX tolerance on the first batch
for every graph. Maximum absolute differences ranged from 4.68e−4 to 6.84e−4. Keep a separate check at the deployment's
precision, including task quality. A fused operator name identifies dispatch. It does not specify the hardware
instruction sequence or predict end-to-end speed.

### Consolidated Public API Surface Across Packages

| Package                      | Public Addition / Change                                                                                                                                                                                                                                                                                                                                                     | Responsibility                                                                                                                              |
| :--------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `lignax` (`v0.3.0`)          | `presets.{a8_dynamic_per_token, a8_static_per_tensor, a8_learned_per_tensor}`, `export_ops.{lowering_context(mode="qdq"), dequantize_linear_p, quantize_dequantize_linear_p, onnx_lowering_params(..., scale_ndim=...), MIN_ONNX_OPSET}`, `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, `LearnedQuantizer.__call__(..., n_group=...)`, standalone `convert()` | Shared activation `QSpec` presets, fail-closed ONNX `Q/DQ` JAX primitives with `vmap` batchers & symbolic `"B"`, and standalone QAT freeze. |
| `meristax.core`              | `ActQuantized`, `AttentionActQuant`, `_call_batched`, `is_one_sided_activation`, `_one_sided_input_children`, `"quant.activation*"` tags, `has_quantized_weights` / `has_quantized_activations` / `has_quantized_nodes`                                                                                                                                                      | `lignax`-free activation containers, batched dispatch, IoC one-sided topology hook, non-chunked SDPA helper, and lazy predicates.           |
| `meristax.quantize` (`mxq`)  | `ActivationSite`, `ActivationPlan`, `ActivationPlanReport`, `CalibrationReport`, `SiteCalibrationStats`, `activation_plan`, `explain_activations`, `prepare_activations`, `strip_activations`, `calibrate_activations`, `align_biases`                                                                                                                                       | Modality-agnostic activation planning, dry-run reports, O(1)-memory public-API `DebugEffect` calibration, and unwrapping.                   |
| `meristax.finetune` (`mxft`) | `quant_act_scale` / `quant_act_zero_point` optimizer labels, regularizer quant-scale exclusions, `ActQuantized`-aware PEFT/heads/surgery/accounting/digests                                                                                                                                                                                                                  | Disjoint LLRD + Auxinax routing for activation scales, bidirectional PEFT order-invariance, and conserved `TrainableReport` accounting.     |
| `meristax.serialization`     | Symmetric optional `"weights"` & `"activations"` in `config.json["quantization"]`, `StaticQuantizer` host codecs, `dtype=` scale protection, and `ignore_mismatched_head` pruning                                                                                                                                                                                            | Cohesive activation manifest persistence, float/weight-only byte compatibility, and activation-only / joint `W+A` reload.                   |
| `meristax.onnx` (`mxonnx`)   | `OnnxProfileName`, `OnnxProfileIssue`, `OnnxProfileReport`, `OnnxVerificationReport`, `OutputDiffStats`, `validate_onnx_profile`, `export_onnx`, `verify_onnx`, `meristax[onnx]` extra                                                                                                                                                                                       | Offline pre-QAT/pre-export validation, `StateInput`-lifted `Q/DQ` & float export with >2 GiB external data, and dual-pass ORT verification. |

## Alternatives Considered

### Alternative A: Freezing `lignax v0.1.1` `export_ops` Without Shipping `lignax v0.1.2`

- **Pros:** Avoids a coordinated `lignax` patch release prior to locking `meristax`.
- **Cons:** `lignax v0.1.1` fails on symbolic batch `"B"` in `compute_blocked_view` and `LearnedQuantizer.__call__`,
  lacks `jax.vmap` batching rules for `axis` shifting, marks narrow-int and `Block` static activations and single-level
  `float8_e4m3fn` scales eligible for `QuantizeLinear`, under-caps `float8_e8m0fnu` at opset 21, keeps `stop_gradient`
  around `QArray.dequantize`, and skips standalone `LearnedQuantizer` in `convert()` and partitioned `clip_latent()`.
- **Reason for Rejection:** Consolidating these fixes with Auxinax Spec `02`'s additions into one `lignax v0.1.2` patch
  release establishes a self-contained primitive boundary for Meristax, Auxinax, and upstream `jax2onnx`.

### Alternative B: Declaring `jax2onnx.StateInput` on All `QArray` Leaves (`scale` and `zero_point` Alongside `values`)

- **Pros:** Treats every `QArray` array child uniformly during `StateInput` lifting.
- **Cons:** `jax2onnx 0.19.0` runs graph constant optimization before attaching `StateInput` defaults, leaving
  `to_onnx_canonical_param`'s `jnp.squeeze` / `jnp.reshape` ops as runtime `Squeeze` / `Reshape` nodes on `scale` and
  `zero_point`, which prevents ONNX Runtime from fusing `DequantizeLinear` into `MatMulIntegerToFloat` or `MatMulNBits`.
- **Reason for Rejection:** Lifting only non-empty `QArray.values` via `StateInput(..., overridable=False)` (paired with
  a fail-closed `Tracer` check in `QArray.dequantize` under `mode="qdq"`) prevents `EvalTrace` weight folding while
  allowing `scale` and `zero_point` to fold into 0D/1D constant initializers.

### Alternative C: Root-Level `ActQuantizedModel(base, activations)` Sidecar Wrapper

- **Pros:** Avoids replacing projection fields or adding `act_quant` fields on attention modules.
- **Cons:** Wrapping the root model breaks `isinstance(model, ...)` checks across `extract_features`, `replace_head`,
  `vision_block_depths`, and multi-endpoint models (`EmbeddingGemma2`, `Sam3`), detaches activation paths from block
  globs (`blocks.0.attn.*`), and leaves direct `model(x)` calls unquantized on float-weight models.
- **Reason for Rejection:** Minimal `lignax`-free `ActQuantized` and `AttentionActQuant` containers in
  `meristax.core.layers` preserve root model identity, block-local paths, and direct execution.

### Alternative D: Placing `_ResolvedLayer` Outside `ActQuantized(layer=LoRALinear(...))`

- **Pros:** Wraps each projection slot once at its outermost boundary under `call_resolved(..., checkpoint=True)`.
- **Cons:** Enclosing `LoRALinear` inside `jax.checkpoint` forces backward to recompute `lora_A`/`lora_B` adapter
  matmuls and activation quantization, breaking QLoRA FLOP conservation from
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md).
- **Reason for Rejection:** Keeping `_ResolvedLayer` strictly around the inner weight-owning projection preserves
  depth-invariant transient weight memory with zero extra adapter recomputation.

### Alternative E: Custom `ClosedJaxpr` Control-Flow Rewriter and Multi-Method Calibrator Algebra in `lignax v0.1.2`

- **Pros:** Threads calibration accumulators purely as functional JAX carries without side-effect primitives and defines
  a general calibrator interface in `lignax` upfront.
- **Cons:** Rewriting higher-order JAX primitives (`pjit`, `remat2`, `scan`, `cond`, `while_loop`, and `banax`'s
  `custom_vjp` fixed-point loops) couples Meristax to private JAX jaxpr internals across JAX releases, while freezing a
  multi-method calibrator protocol before designing `05-calibration-and-ptq.md` risks an early mismatch with histogram,
  MSE, and `RepQ-ViT` requirements.
- **Reason for Rejection:** A batch-reducing `DebugEffect` primitive transfers a few scalars for each per-tensor min-max
  observation, including inside control flow. Block streaming can collect outputs from straight-line calls while keeping
  the callback path available for unsupported control flow.

### Alternative F: Storing Separate `"attention_sites"` and `"projection_wrappers"` Lists or Splitting `ActivationManifest` Across Repositories

- **Pros:** Lists wrapped containers explicitly in `config.json` and exposes `ActivationManifest` in `lignax.plan`.
- **Cons:** Duplicate container lists can drift from manifest entry paths (`<P>.quantizer`, `<P>.output_quantizer`,
  `<A>.act_quant.<site>`), and placing `ActivationManifest` data classes in `lignax.plan` while keeping the Equinox
  extractor in `meristax.serialization` splits one concern across two repositories even though `lignax` has no
  activation containers.
- **Reason for Rejection:** Owning `"activations"` manifest extraction and reconstruction directly in
  `meristax.serialization` (reusing `lignax.QSpec.to_dict()` / `from_dict()`) eliminates cross-repo duplication and
  secondary drift surfaces.

### Alternative G: Hosting ONNX Export Inside `meristax.quantize` or Bundling CPU `onnxruntime` in `meristax[onnx]`

- **Pros:** Co-locates quantized export with `weight_plan` and installs an inference runtime via `meristax[onnx]`.
- **Cons:** Float models share the exact same ONNX export, >2 GiB external-data staging, and verification flow without
  needing `lignax`; bundling CPU `onnxruntime` conflicts with `onnxruntime-gpu` because both write to the `onnxruntime`
  module namespace.
- **Reason for Rejection:** A lazy leaf subpackage `meristax.onnx` (`mxonnx`) with
  `meristax[onnx] = ["jax2onnx>=0.19.0", "onnx>=1.20.0", "onnx-ir>=1.1.0"]` keeps pure-float exports `lignax`-free. The
  exporter currently brings in the CPU runtime. GPU serving can use the exported file without installing the converter.

### Alternative H: Speculative Multi-Field `OnnxTargetProfile` Vendor DSL

- **Pros:** Exposes boolean knobs (`allow_asymmetric_weights`, `allow_e8m0_scales`, custom format allowlists) for users
  encoding TensorRT, OpenVINO, or QNN rules.
- **Cons:** Zero CUJs require custom profile instantiation, Meristax CI cannot verify third-party vendor engines, and an
  11-field policy matrix adds dead configuration surface before upstream `jax2onnx` `Q/DQ` lowering ships.
- **Reason for Rejection:** Three concrete profile names (`"plain_onnx"`, `"onnx_qdq"`, `"ort_cpu"`) plus `"auto"` cover
  every verified ONNX and ORT CPU target without speculative fields.

### Alternative I: Pre-Softmax `logits` Quantization or Path-Name Asymmetry Heuristics

- **Pros:** Adds a fifth attention quantization site on `logits` and avoids block-level one-sided hooks via string
  matching on `"fc2"` / `"pwconv2"`.
- **Cons:** Quantizing pre-Softmax `logits` amplifies rounding noise exponentially inside `exp()` and breaks fused
  `Q/DQ` patterns, while string heuristics misclassify gated (`SwiGlu.w3`, `TextMLP.down`) and post-norm/post-GRN
  (`NormFormer`, ConvNeXt V2) two-sided inputs as unsigned.
- **Reason for Rejection:** `AttentionActQuant` targets only the four matmul operands `(q, k, v, probs)`, and
  `_one_sided_input_children()` inspects each owning block's actual norm/GRN/activation fields without breaching the
  `quantize -> core` import DAG.

## Risks & Mitigations

- **Upstream `jax2onnx` PR review and release sequencing:** Upstream maintainers may place `Q/DQ` plugins outside
  `jax2onnx/plugins/lignax/` or ship after Meristax `v3.0.0`. *Mitigation:* `meristax.onnx` checks `PLUGIN_REGISTRY` by
  primitive name (`"lignax.dequantize_linear"`, `"lignax.quantize_dequantize_linear"`) rather than module path,
  `profile="auto"` resolves cleanly to `"plain_onnx"` until the primitives are registered, and Meristax CI verifies the
  `ClosedJaxpr` primitive equations and synthetic `onnx.helper` ORT `Q/DQ` graphs offline.
- **ONNX Runtime CPU kernel coverage limits (`bfloat16`, `float4_e2m1fn`, `QLinearConv`):** ORT CPU lacks `FLOAT4E2M1`
  kernels and `DequantizeLinear` kernels for `float8_e8m0fnu` scales or `bfloat16` output, rejects `bfloat16` `Conv`
  below opset 22, and only fuses `Conv` into `QLinearConv` when output `QuantizeLinear` is also present (whereas `W8A8`
  `MatMul` fuses to `MatMulIntegerToFloat` and `Gemm` to `QGemm`). That `QuantizeLinear` must read the `Conv` result
  directly (past `Reshape` or `Transpose`, and past `Relu` only when its zero point is the lowest code), and a default
  session does not fuse a signed pair that more than one operator reads. By default activation sites quantize projection
  inputs only, and the convolutional backbones apply a norm, scale, or activation to a convolution's result before the
  next site, so with ORT 1.28 at opset 21 every `Conv` of the tiny model cases except one in `Sam3` runs in float.
  *Mitigation:* `"ort_cpu"` rejects `fp4_e2m1fn`, `float8_e8m0fnu`, and `bfloat16` offline in `validate_onnx_profile`;
  `DequantizeLinear-24` sets a float32 `output_dtype` for `"onnx_qdq"` `e8m0` exports and `bfloat16` results follow a
  float32 `DequantizeLinear` with `Cast`; and `verify_onnx` counts `MatMulIntegerToFloat` and `QGemm` alongside
  `QLinearMatMul`, `QLinearConv`, and `MatMulNBits`. `activation_plan(..., include_conv_outputs=True)` adds the
  convolution result site, and `"ort_cpu"` exports unsigned activation codes, which together put the convolutions of
  those backbones on `QLinearConv`.
- **ORT 1.27–1.32 rejects signed 8-bit activations ahead of layout operators at `opset >= 21`:** ORT rewrites adjacent
  INT8 `QuantizeLinear -> DequantizeLinear` pairs to UINT8 without updating the `output_dtype` it adds itself when it
  moves a `DequantizeLinear` across `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`, `Slice`, or `MaxPool`, and session
  creation fails with `output_dtype INT8 does not match y_zero_point type UINT8` (`microsoft/onnxruntime#34457`); ORT
  1.24–1.26 load the same file. Every attention site splits heads right after a quantizer, so signed `W8A8` exports
  (`"onnx_qdq"`; `"ort_cpu"` writes unsigned codes) would hit it. *Mitigation:* the `jax2onnx` placement rules in §1.2
  leave ORT nothing to move for the first five operators, so Pass B can use the default setting of
  `session.qdqisint8allowed`. If a custom model feeds a quantized activation to `MaxPool`, test unsigned CPU export or
  opset 20 where the rest of the graph permits it.
- **Per-example vs. per-batch `LSQ` gradient scaling under `jax.vmap`:** Evaluating an unbatched Meristax module inside
  `jax.vmap(model)(batch)` computes `n_group` per example rather than across `B * n_group`, scaling `LSQ`'s
  $1/\sqrt{N \cdot q_{\max}}$ step-size gradient multiplier by $\sqrt{B}$ relative to weight `LSQ`. *Mitigation:*
  Activation quantizer parameters route to dedicated `quant_act_scale` / `quant_act_zero_point` groups preserving
  `"quant.activation"`, documented in `docs/how-to/quantization.md` so callers can set an `auxinax`
  `GroupRule(tag="quant.activation", lr_multiplier=1 / sqrt(B))` when needed.
- **Multi-host SPMD calibration divergence:** Host callbacks execute per JAX process on local device shards, which would
  produce divergent scales across hosts if finalized locally. *Mitigation:* `calibrate_activations` all-gathers per-site
  summaries across processes via `process_allgather` and merges extrema, counts, mask flags and optional histograms
  before fitting ranges.
- **>2 GiB export and verification memory/disk bounds:** Constructing a >2 GiB `ModelProto` or writing
  `sess_options.optimized_model_filepath` into RAM-backed `/tmp` causes protobuf errors or OOM. *Mitigation:*
  `export_onnx` recursively sums tensor bytes on `onnx_ir.Model` and streams external data to `output_path.parent`, and
  `verify_onnx` uses path-based `onnx.checker` plus ORT's first-run execution profile JSON instead of
  `optimized_model_filepath`.
- **Min-max outlier sensitivity on Vision Transformers:** Min-max PTQ calibration captures extreme outlier/register
  tokens on `DINOv2`/`DINOv3` and unmasked padding tokens if `fn` feeds padded sequences to projections. *Mitigation:*
  Documented in `docs/how-to/quantization.md`, pointing users to `mode="learned"` `LSQ`/`LSQ+` QAT or dynamic per-token
  activations, or to the percentile, MSE, and `RepQ-ViT` calibration of `05-calibration-and-ptq.md`. Attention
  probability sites add to it on long sequences, where most of a row is below one step of an 8-bit grid over `[0, 1]`:
  on the pretrained TIPS ViT-B/14 at 448 px (1026 tokens) the cosine similarity between static min-max W8A8 features and
  floating-point features is 0.97 without probability sites and 0.88 with them.

______________________________________________________________________

## Non-Functional Requirements

### Performance, Memory, and Graph-Lowering Budgets

- **Zero inactive attention overhead:** `jax.jit(...).lower(...).as_text("stablehlo")` is string-identical before vs.
  after attention edits across `core.Attention`, `core.CrossAttention`, `PrefixAttention`, `chunked_attention`, and
  `EmbeddingGemma2` `TextAttention`/`VisionAttention` when `act_quant is None`.
- **O(1)-memory batch-reduced calibration:** For fixed shapes and site counts, summary memory is independent of dataset
  length. Each per-tensor min-max probe transfers a few scalars, and per-channel probes transfer $O(C)$ values. Count
  repeated calls inside loops separately. Histogram methods also store bins per scale. Account separately for the block
  stream's host cache when using `device`.
- **QLoRA + activation QAT memory and FLOP conservation:** Keeping `_ResolvedLayer` strictly around the inner
  weight-owning projection preserves depth-invariant transient weight memory without recomputing `LoRALinear` adapter
  matmuls during backward.
- **>2 GiB ONNX export and verification bounds:** `export_onnx` streams exports at or above `external_data_threshold`
  (`1_932_735_283` bytes) via `onnx_ir.save` without materializing a `ModelProto`; `verify_onnx` checks external-data
  files by path and profiles fusion from the first run's Chrome trace. Trace size scales with executed events.
- **Lazy-import firewalls and CI worker budget:** `import meristax` and pure-float `mxonnx.export_onnx` leave
  `"lignax" not in sys.modules`; `import meristax.onnx` leaves `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and
  `lignax` unloaded; all offline tests run within `pytest-xdist`'s ~4 GB per-worker budget across existing CI shards.

### Security, Validation, and Artifact Integrity

- **Fail-closed checkpoint validation:** `inspect_checkpoint` and `load_weights` enforce `CheckpointLimits`, validate
  packed/widened shard headers against `"weights"` and `"activations"` manifests before reading tensor payloads, reject
  unknown `config.json["quantization"]` keys and validate `StaticQuantizer.zero_point` headers. The loader checks
  zero-point values on host before device placement. Saving a quantized model rejects every `_is_peft_wrapper` and any
  unconverted QAT node.
- **File replacement.** Single-file `export_onnx` uses `meristax._io.atomic_file` and removes any stale sidecar.
  External-data exports stage in `output_path.parent` and replace `.onnx.data` before `.onnx`. A reader using the old
  header during replacement can observe new payloads. Version the directory for concurrent readers.
- **Dual-pass ONNX verification:** `verify_onnx` separates lowering verification (`ORT_DISABLE_ALL` vs. JAX at `1e-4`)
  from ORT optimization drift (`ORT_ENABLE_ALL` under the requested accuracy setting), asserts zero leaked PRNG/remat
  ops, and verifies fused quantized operator execution when `require_qdq_fusion=True`.

### Compatibility and Rollout

- **Float and weight-only checkpoint compatibility.** Plain float checkpoints omit `config.json["quantization"]`.
  Weight-only checkpoints without resident packed lookups keep `fingerprint == weights_manifest.fingerprint()`. See the
  [weight checkpoint contract](03-core-qat-and-qlora.md#5-pure-numpy-host-streamed-packed-safetensors-checkpoints).
- **Documentation and contract sync.** Follow the [maintenance rules](../../AGENTS.md#blueprints-specs-and-docs) for the
  affected `EGM.md` files, the [design index](SITEMAP.md), [export](../how-to/export.md),
  [quantization](../how-to/quantization.md) and [stability policy](../reference/stability.md). Retain coverage of
  min-max calibration limits, `asymmetry="auto"` and $\sqrt{B}$ activation `LSQ` LR scaling. Run
  `uv run python docs/reference/generate_api_reference.py --check` and the
  [offline examples](../dev/testing.md#testing-the-guides).

______________________________________________________________________

## Additional Resources

- Implementation contracts listed under [Implementation Contracts](#implementation-contracts).
- Meristax design specifications and guides: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), [docs/how-to/export.md](../how-to/export.md),
  [docs/how-to/quantization.md](../how-to/quantization.md), [docs/research/performance.md](../research/performance.md),
  and [docs/dev/testing.md](../dev/testing.md).
- Companion repository specifications (external sibling repositories): `lignax` `docs/designs/01-core-spine.md`,
  `auxinax` `docs/designs/01-quantization-routing-and-steps.md`, and `auxinax`
  `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`.
- ONNX operator and runtime references:
  - ONNX [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) and
    [DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) (opsets 18, 19, 21, 23, 24, 25:
    `float8_e8m0fnu` scale with mandatory `output_dtype`, `block_size`, `float4_e2m1fn`, `int2`/`uint2`) and ONNX `Conv`
    / `ConvTranspose` opset 22 (`bfloat16`).
  - ONNX Runtime
    [Q/DQ optimizer](https://github.com/microsoft/onnxruntime/blob/v1.28.0/onnxruntime/core/optimizer/qdq_transformer/selectors_actions/qdq_actions.cc)
    fusions (`MatMulIntegerToFloat`, `QLinearMatMul`, `QLinearConv`, `MatMulNBits`), execution profiling
    (`SessionOptions.enable_profiling`), and `session.qdq_matmulnbits_accuracy_level`.
- Reference papers:
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Rouhani et al., *Microscaling Data Formats for Deep Learning (MXFP8/MXFP4)*, 2023
    ([arXiv:2310.10537](https://arxiv.org/abs/2310.10537)).

## Future Improvements

Keep the optional `jax2onnx` minimum independent of the draft version. Before raising the minimum, install a distinct
published wheel in isolation, verify both Lignax plugin registrations and the fixed-state capability, then repeat the
interop, loop and encoder checks in §6.5. Keep the missing-capability test and the synthetic ONNX controls in CI.

### Alternatives that require different execution

These experiments need additional runtime behavior. The current affine export and verification paths do not provide it.

- **Long attention rows.** On [TIPS ViT-B/14](../how-to/quantization.md#attention-probabilities-on-long-sequences),
  leaving probabilities in float raised feature cosine similarity from 0.88 to 0.97.
  [AdaLog](https://arxiv.org/abs/2407.12951) searches for a logarithmic base
  ([implementation](https://github.com/GoatWu/AdaLog)). Compare against float and row-wise affine grids at fixed
  sequence lengths. Verify exact zeros on masked entries and error after multiplying by values. Test its post-GELU bias
  shift separately. A logarithmic code needs a matching decoder outside affine Q/DQ.
- **Activation drift.** [QuAR](https://arxiv.org/abs/2610.08358) uses
  [running channel statistics](https://github.com/chahh9808/QuAR) to adjust inputs to frozen quantizers. First measure
  drift on a frozen model using
  [paired activation traces](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). Consider
  adaptation only if a repeatable domain shift warrants mutable serving state. Compare with periodic offline
  recalibration on the same clean, shifted and recovered stream, including reset behavior and p95 latency.
- **Fused attention.** [SageAttention2](https://arxiv.org/abs/2411.10958) combines INT4 query-key and FP8
  probability-value products in [specialized kernels](https://github.com/thu-ml/SageAttention). Only pursue a backend if
  attention dominates the measured workload. Check masking, causal and unequal query and key lengths against
  [fused BF16](../research/performance.md#fused-attention). Include quantization and smoothing in latency and peak
  memory.
- **Cached decoding.** [KIVI](https://arxiv.org/abs/2402.02750) groups keys per channel and values per token
  ([implementation](https://github.com/jy-yuan/KIVI)). Revisit for a decoder that retains keys and values across calls.
  Compare predictions throughout generation, cache bytes per token, prefill time and p95 decode latency against a dense
  cache as context grows. If testing [LLM Compressor](https://github.com/vllm-project/llm-compressor) artifacts, hold
  their weights and
  [vLLM linear kernels](https://docs.vllm.ai/en/latest/api/vllm/model_executor/kernels/linear/mixed_precision/) fixed to
  isolate cache effects.
