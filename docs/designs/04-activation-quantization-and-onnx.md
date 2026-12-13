# Activation Quantization and ONNX Export

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-13

______________________________________________________________________

## Overview

This specification extends Meristax's quantization stack (built on `lignax` in
[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)) with activation quantization, single-pass streaming
activation range calibration, quantized activation checkpoints, and a lazy ONNX export and verification subpackage
(`meristax.onnx`, aliased as `mxonnx`), coordinated with a unified `lignax v0.1.2` patch release. Throughout this
document, `mxq` denotes `meristax.quantize`, `mxft` denotes `meristax.finetune`, and `mxonnx` denotes `meristax.onnx`.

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

A direct deliverable of this design is locking and verifying the `lignax.export_ops` primitive contract on Meristax
`ClosedJaxpr` graphs so an upstream pull request adding `Q/DQ` primitive plugins and opset-aligned ONNX IR version
selection (opset 23 or higher) can be submitted to `jax2onnx`.

The architecture spans five connected surfaces:

- **Unified `lignax v0.1.2` prerequisite:** Consolidates Auxinax's partitioned `clip_latent(model, frozen=None, ...)`
  additions (in `auxinax` `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`) with full-range 8-bit
  activation presets in `lignax.presets`, fail-closed `lowering_context(mode="qdq")` JAX primitives
  (`lignax.dequantize_linear` and `lignax.quantize_dequantize_linear`) carrying `jax.vmap` batchers and symbolic batch
  (`"B"`) support, standalone 0D `()` `Tensor()` activation scales, `StaticQuantizer.from_range` /
  `LearnedQuantizer.from_range`, standalone `LearnedQuantizer` freezing in `lignax.convert()`, and explicit
  `LearnedQuantizer.__call__(..., n_group=...)`.
- **In-place `meristax.core` activation containers and scoped unfused XLA attention consolidation:** Adds `lignax`-free
  `ActQuantized(layer, quantizer)` and `AttentionActQuant(q, k, v, probs)` containers, a batched-tensor dispatch hook
  (`_call_batched`) in `meristax.core.layers`, one shared unfused XLA scaled dot-product attention (`SDPA`) helper for
  non-chunked attention plus direct site wiring in `chunked_attention` and `EmbeddingGemma2` sliding attention, an
  inversion-of-control one-sided activation protocol (`asymmetry="auto"`), and full fine-tuning, PEFT, accounting, and
  digest integration.
- **Streaming O(1)-memory activation calibration (`mxq.calibrate_activations`):** Unifies static PTQ calibration and
  `LSQ`/`LSQ+` QAT range warm-start over an `Iterable` of batches via a batch-reducing `DebugEffect` primitive built
  solely on public JAX APIs (16 bytes transferred per per-tensor site per batch), composing through `jax.jit`, nested
  `jax.vmap`, `jax.checkpoint`, `lax.map`, `lax.cond`, `DEQBlock`, and multi-host meshes.
- **Symmetric `config.json["quantization"]["activations"]` checkpoints:** Extends `format_version = 1` `config.json`
  with an optional `"activations"` manifest alongside optional `"weights"` (omitted on float checkpoints; weight-only
  checkpoints stay byte-identical), reconstructing containers directly from manifest paths with `dtype=` scale
  protection and `ignore_mismatched_head=True` pruning.
- **Lazy `meristax.onnx` (`mxonnx`) subpackage:** Provides `validate_onnx_profile` (supporting both pre-QAT recipe
  checks and strict pre-export checks), `export_onnx` (lifting `QArray.values` via `jax2onnx.StateInput` to prevent
  constant-folding and streaming >2 GiB external data via `onnx_ir.save`), and dual-pass ONNX Runtime `verify_onnx` with
  profiler-based `Q/DQ` fusion telemetry behind `meristax[onnx]` (omitting CPU `onnxruntime` to avoid `onnxruntime-gpu`
  package conflicts).

Two planned companion specifications build on this foundation without changing its containers or checkpoint schema:
calibration collectors and cross-layer PTQ (`05-calibration-and-ptq.md`) and hardware-native low-precision compute
wrappers (`06-low-precision-compute.md`).

## The Problem

[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) delivered weight-only quantization (`QArray` and
`FakeQuantized`), QAT, QLoRA/QDoRA/LoftQ, and packed `safetensors` checkpoints, leaving five concrete gaps for
activation quantization and ONNX deployment:

- **Missing activation quantization sites and 1D `jax.vmap` projection dispatch:** Meristax has no containers to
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
  - `lignax.convert()` skips standalone `LearnedQuantizer` nodes, and `meristax.serialization` requires non-empty
    `"weights"`, casts `StaticQuantizer.scale` to `bfloat16` under `dtype=jnp.bfloat16`, lacks sub-byte `zero_point`
    host codecs for `StaticQuantizer`, and cannot rebuild activation containers on reload.
- **No transform-safe streaming calibration or topology-aware asymmetry selection:** A 24-block Vision Transformer has
  over 100 activation sites. Uncalibrated zero initialization triggers step-0 `zero_init_scale` clipping collapse in
  `LSQ`/`LSQ+`, mutable Python observers fail under `jax.jit` and `jax.vmap`, and `jax.experimental.io_callback`
  (`IOEffect`) raises `NotImplementedError` inside `jax.checkpoint` and `DEQBlock`'s `banax` `@eqx.filter_custom_vjp`
  solver while unrolling `jax.vmap` into sequential per-example host callbacks. Furthermore, symmetric `int8` wastes
  nearly half of its 256 quantization bins on post-Softmax `[0, 1]` and post-GELU/SiLU one-sided activations, whereas
  path-name heuristics misclassify gated (`SwiGlu`) or normalized (NormFormer, ConvNeXt V2 Global Response
  Normalization) projections as one-sided.
- **Incomplete `lignax.export_ops` × `jax2onnx` `Q/DQ` lowering contract:** Six gaps in `lignax v0.1.1` and
  `jax2onnx 0.19.0` block official ONNX `Q/DQ` export:
  1. Closing over concrete `QArray` leaves inside a traced function causes JAX's `EvalTrace` to constant-fold weight
     dequantization into dense float arrays, emitting zero `DequantizeLinear` nodes.
  1. `lignax.spec.compute_blocked_view` asserts `type(d) is int`, failing on symbolic batch `"B"` in
     `jax2onnx.to_onnx(..., inputs=[("B", ...)])`, and `LearnedQuantizer.__call__` evaluates `bool(x.size > 0)` on
     symbolic shapes.
  1. `lignax.export_ops` exposes plain Python functions without `jax.vmap` batching rules to shift `axis` when unbatched
     modules are vmapped over a batch axis.
  1. `onnx_lowering_params` permits narrow-integer and `Block` static activations and single-level `float8_e4m3fn`
     scales that ONNX `QuantizeLinear` cannot represent, under-caps `float8_e8m0fnu` scales at opset 21 instead of 23,
     and falls back silently to float ops instead of failing closed under `Q/DQ` export.
  1. Omitting `output_dtype` on `DequantizeLinear-23` with `float8_e8m0fnu` scales produces an invalid ONNX graph,
     omitting `y_zero_point` at opsets 18–20 defaults `QuantizeLinear` output to `uint8`, and mismatched
     `QArray.compute_dtype` inserts fusion-breaking `Cast`/`CastLike` nodes before `Gemm`/`Conv`/`MatMul`.
  1. `jax2onnx 0.19.0` hardcodes ONNX IR version 10, blocking opset 23 (`float4_e2m1fn`, `float8_e8m0fnu`, IR >= 11) and
     opset 25 (`int2`/`uint2`, IR >= 13).
- **Split float ONNX export scripts, >2 GiB protobuf limits, and unverified ORT fusion:** Float ONNX export currently
  spans `docs/export.md` snippets and `models/export_embeddinggemma2_onnx.py`, which rejects quantized checkpoints and
  builds in-memory `ModelProto` objects before checking protobuf's 2 GiB cap. On quantized graphs, ONNX Runtime's
  default `session.qdq_matmulnbits_accuracy_level="4"` downcasts activations during 4-bit-weight `MatMulNBits` fusion,
  and dumping `sess_options.optimized_model_filepath` to inspect `Q/DQ` fusion fails above 2 GiB while duplicating
  weights in temporary storage.

## Goals

- **Unified `lignax v0.1.2` prerequisite (`"lignax>=0.1.2,<0.2.0"`):**
  - Keep `import meristax`, pure-float `meristax.core`, and pure-float `meristax.onnx` exports free of eager `lignax`
    imports, and reconcile with Auxinax's `lignax v0.1.2` `clip_latent(model, frozen=None, ...)` contract into a single
    patch release.
  - Ship `lignax.presets.{a8_dynamic_per_token, a8_static_per_tensor, a8_learned_per_tensor}`, fail-closed
    `lowering_context(mode="qdq")` JAX primitives with `jax.vmap` batchers and concrete-`QArray.values` trace guards,
    symbolic dimension safety, 0D `()` standalone `Tensor()` scales, `scale_ndim`-aware `onnx_lowering_params`,
    zero-inclusive `from_range`, `LearnedQuantizer.__call__(..., n_group=...)`, and standalone `LearnedQuantizer`
    conversion in `lignax.convert()`.
- **Scoped XLA attention consolidation and `meristax.core` activation containers:**
  - Share `_unfused_dot_product_attention` across `core.Attention`, `core.CrossAttention`, and
    `finetune.peft.prefix.PrefixAttention`, wire `_apply_act_quant` directly at the four sites in `chunked_attention`
    and `EmbeddingGemma2` `_block_local_sliding_attention`, preserve string-identical lowered StableHLO when
    `act_quant is None`, and fail fast with `ValueError` when `implementation="cudnn"` meets active `act_quant`.
  - Add 2-field `ActQuantized(layer, quantizer)` and 4-field `AttentionActQuant(q, k, v, probs)` in
    `meristax.core.layers` (rejecting forward `rounding == "stochastic"` until `06-low-precision-compute.md`), add
    `_call_batched` in `core/layers/_apply.py`, preserve QLoRA/QDoRA `_ResolvedLayer` placement and bidirectional
    weight/activation and PEFT/activation order-invariance, and expose `activation_plan`, `explain_activations`,
    `prepare_activations`, and `strip_activations` with modality-agnostic `asymmetry="auto"`.
  - Integrate standalone activation quantizers across canonical tags, disjoint `quant_act_scale` /
    `quant_act_zero_point` optimizer labels, regularizer exclusions, conserved `TrainableReport` counts, lineage hashes,
    vision encoder cache digests, `utils.cost_analysis`, and model-merging guards.
- **Streaming O(1)-memory activation calibration (`mxq.calibrate_activations`):**
  - Capture per-site `(r_min, r_max, sample_count, nonfinite_count)` on-device via a batch-reducing `DebugEffect`
    primitive built on public JAX APIs (`method="minmax"` default seam for `05-calibration-and-ptq.md`), supporting
    `jit`, nested `vmap`, `jax.checkpoint`, `lax.map` with padded tail-row masking, `DEQBlock`, and active multi-host
    `process_allgather` reduction, returning `(calibrated_model, CalibrationReport)`.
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
    `ORT_ENABLE_ALL` tolerances, and kilobyte-scale ORT profiler `Q/DQ` fusion telemetry).
  - Migrate `models/export_embeddinggemma2_onnx.py` and `docs/export.md` onto `meristax.onnx`, and land offline
    `ClosedJaxpr` `Q/DQ` contract tests and synthetic `onnx.helper` fusion/parity tests in CI.

## Non-Goals

- **Residual-add, projection-output, pre-Softmax `logits`, and forward stochastic activation rounding:** Residual sums
  stay in floating point, projection-input sites cover targeted `Linear`/`Conv` (`Gemm`/`Conv`) inputs without double
  quantization, pre-Softmax `logits` quantization amplifies `exp()` error and breaks `Q/DQ` fusion, and stochastic
  activation rounding is deferred to backward low-precision compute (`06-low-precision-compute.md`).
- **Consolidating non-standard attention variants:** `tabular._scaled_dot_product_attention`, `vision.SQA`,
  `WindowedAttention`, `MMSA`, `SHSA`, `SHMA`, `ConvAttention`, `LinearAttention`, `LinearAngularAttention`,
  `RFAttention`, `EmbeddingGemma2` Conformer `AudioAttention`, and `AttentionPoolingClassifierHead` retain their own
  bodies (their `Linear`/`Conv` projections still receive `ActQuantized`, and `explain_activations` reports skipped
  attention modules).
- **Outlier-resistant PTQ calibrators and cross-layer folding:** Histogram, percentile, and MSE range calibrators,
  `Conv-BN` folding, `SmoothQuant`, `AWQ`, `RepQ-ViT`, `GPTQ`, `AdaRound`, `CLoQ`, and mixed-precision allocation belong
  to `lignax` `02-calibration-and-ptq.md` and Meristax `05-calibration-and-ptq.md`.
- **Hardware-native low-precision compute wrappers:** `QuantizedLinear` compute wrappers over `lignax` `dot_general`
  (`FP8`, `MXFP8`, `NVFP4`/`MXFP4`), `config.json["quantization"]["compute"]`, and delayed-scaling `amax` history belong
  to `06-low-precision-compute.md`.
- **Unverified vendor compiler profiles or local `jax2onnx` monkey-patches:** Meristax CI runs ONNX Runtime CPU only;
  TensorRT, OpenVINO, and Qualcomm QNN compiler policies are out of scope, and `jax2onnx` changes are contributed
  upstream rather than patched in Meristax.

## Open Questions

All five architectural questions were resolved prior to implementation:

- **Question 1 (Resolved — `lignax.export_ops` × `jax2onnx` seam):** Ship unified `lignax v0.1.2` with fail-closed
  `lowering_context(mode="qdq")` primitives, `vmap` batchers, concrete-`values` trace guards, and `QArray.values`-only
  `jax2onnx.StateInput` lifting, detecting upstream support via `jax2onnx` `PLUGIN_REGISTRY` primitive membership. See
  [Technical Plan §1](#1-coordinated-lignax-v012-contract-and-jax2onnx-stateinput-lowering),
  [Alternative A](#alternative-a-freezing-lignax-v011-export_ops-without-shipping-lignax-v012), and
  [Alternative B](#alternative-b-declaring-jax2onnxstateinput-on-all-qarray-leaves-scale-and-zero_point-alongside-values).
- **Question 2 (Resolved — Activation container placement and QLoRA lattice):** Place `lignax`-free `ActQuantized` and
  `AttentionActQuant` containers in `meristax.core.layers` while keeping `_ResolvedLayer` strictly around the inner
  weight-owning projection. See
  [Technical Plan §2](#2-in-place-meristaxcore-activation-containers-and-qlora-safe-wrapper-lattice),
  [Alternative C](#alternative-c-root-level-actquantizedmodelbase-activations-sidecar-wrapper), and
  [Alternative D](#alternative-d-placing-_resolvedlayer-outside-actquantizedlayerloralinear).
- **Question 3 (Resolved — Transform-safe streaming calibration):** Use an on-device batch-reducing `DebugEffect`
  primitive built on public JAX APIs paired with zero-inclusive `from_range` and active multi-host reduction rather than
  a custom `ClosedJaxpr` control-flow rewriter. See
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
- **When:** The engineer builds `w_plan = mxq.weight_plan(model, lignax.presets.w8_per_channel)`, converts weights via
  `q_model = lignax.convert(lignax.prepare(model, w_plan))`, builds
  `a_plan = mxq.activation_plan(q_model, lignax.presets.a8_dynamic_per_token)`, inspects matched and skipped sites with
  `mxq.explain_activations(q_model, a_plan)`, and applies `w8a8 = mxq.prepare_activations(q_model, a_plan)`.
- **Then:**
  - `explain_activations` lists every targeted `Linear` and `Conv` projection and consolidated attention site, its
    adapted `QSpec` (channel-axis reduction `Channel(reduce_axes=(-ndim,))` on channels-first `Conv`, unsigned
    asymmetric `uint8` with `MinMax` range on `probs` and one-sided post-activation projections), and any skipped
    non-standard attention modules.
  - `ActQuantized._call_batched` hands `DynamicQuantizer` the full multi-dimensional token matrix rather than a 1D
    vector, preserving per-token (`Channel(reduce_axes=(-1,))`) or per-example (`Tensor()`) scaling.
  - Evaluating `mxq.call_resolved(w8a8, lambda m: jax.vmap(lambda x: m.features(x, inference=True))(images))` executes
    deterministically with `key=None`; `mxonnx.export_onnx(w8a8, fn, inputs=...)` resolves `profile="auto"` to
    `"plain_onnx"`, and `mxonnx.verify_onnx` confirms ONNX Runtime CPU parity against JAX.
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
  - `_calibration_emit_p` reduces `(r_min, r_max, sample_count, nonfinite_count)` on-device across `jax.vmap` and
    transfers 4×32-bit scalars (16 bytes) once per per-tensor site per batch, excludes padded tail query rows and masked
    attention positions in both `chunked_attention` and `_block_local_sliding_attention`, synchronizes across hosts when
    `jax.process_count() > 1`, and keeps device memory O(1).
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
  `auxinax.finetune.compile_optimizer(ft_plan, ..., project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)`
  (optionally adding an `auxinax` `GroupRule(tag="quant.activation", ...)` learning-rate multiplier), trains inside
  `mxq.call_resolved(qat_model, loss_fn, key=quant_key, checkpoint=True)`, and prepares for deployment via
  `lignax.convert(mxft.merge_lora(qat_model))` when base weights are float, or `converted = lignax.convert(qat_model)`
  followed by `q_base = mxft.strip_lora(converted)`, `save_model(base_dir, q_base)`, and
  `mxft.save_delta(converted, delta_dir, base_model=q_base, spec=peft_only_spec)` when base weights are `QArray`.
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
    applies `"weights"`, preserves `StaticQuantizer.scale` in `float32`, casts unquantized float leaves and updates
    `QArray.compute_dtype` to `"bfloat16"`, and under `ignore_mismatched_head=True` reverts any resized top-level or
    composite `ActQuantized` head to a fresh float head while pruning orphaned checkpoint head tensors.

### CUJ 5: Pre-QAT ONNX Validation, >2 GiB Export, and Dual-Pass ORT Verification

- **Given:** An engineer wants to export either a float >2 GiB model (such as an `EmbeddingGemma2` encoder endpoint) or
  a quantized `W8A8`/`W4A8` ViT with symbolic dynamic batch `"B"` for ONNX Runtime CPU deployment, validating ONNX
  eligibility before running QAT.
- **When:** The engineer runs
  `mxonnx.validate_onnx_profile(qat_model, profile="ort_cpu", opset=21, allow_unconverted=True)` before training,
  converts after training, exports via
  `mxonnx.export_onnx(converted, fn, inputs=[("B", 3, 224, 224)], output_path=out, profile="ort_cpu", opset=21)`, and
  verifies via `report = mxonnx.verify_onnx(out, converted, fn, [batch_1, batch_3], require_qdq_fusion=True)`.
- **Then:**
  - `validate_onnx_profile(..., allow_unconverted=True)` checks projected post-`convert()` formats, granularities,
    dtypes, and opset floors across all weights, activations, and `Conv` layers in one offline pass before training.
  - `export_onnx` lifts non-empty `QArray.values` via `StateInput(..., overridable=False)` with
    `allow_unused_state=True`, stamps canonical `meristax.*` provenance on `ir_model.metadata_props`, recursively sums
    constant tensor bytes, and streams >1.8 GiB exports via `onnx_ir.save` into `<name>.onnx` + `<name>.onnx.data`
    without building an in-memory >2 GiB `ModelProto`.
  - `verify_onnx` checks structure via path-based `onnx.checker.check_model`, evaluates Pass A (`ORT_DISABLE_ALL` vs.
    JAX at `rtol=1e-4, atol=1e-4`) separately from Pass B (`ORT_ENABLE_ALL` pinning
    `session.qdq_matmulnbits_accuracy_level="0"` vs. Pass A), and parses ORT's kilobyte-scale execution profile JSON to
    confirm fused operators (`MatMulIntegerToFloat`, `QLinearMatMul`, `QLinearConv`, `MatMulNBits`) without serializing
    a >2 GiB optimized protobuf.

### CUJ 6: Fail-Fast Diagnostics on Invalid Configurations

- **Given:** A user combines incompatible options or skips a required lifecycle step.
- **When:** The user sets `implementation="cudnn"` on a model with active `act_quant`, passes a narrow-int or `Block`
  static activation spec or `bfloat16` `Conv` at `opset < 22` to a `Q/DQ` profile, requests `profile="onnx_qdq"` when
  `jax2onnx` lacks registered `lignax.*` `Q/DQ` plugins, omits `inference=True` inside `fn`, calibrates with an
  unvisited tower (`allow_unobserved=False`) or `NaN` batch, calls `export_onnx(..., output_path=None)` above
  `external_data_threshold`, or passes unconverted `LearnedQuantizer` / `_FixedCodes` / `QArray(packed=True)` / unmerged
  `_is_peft_wrapper` modules to `save_model` or `export_onnx`.
- **Then:** Every case raises an explicit `ValueError` (or `RuntimeError` / `ImportError` naming `meristax[onnx]` or
  `onnxruntime` / `onnxruntime-gpu`) listing every offending site path and exact remediation (`lignax.convert`,
  `mxq.freeze_codes`, `lignax.unpack_tree`, `with_attention_implementation(model, "xla")`, or `output_path=`), with zero
  silent fallback.

## Technical Plan (Architecture)

Because Meristax `v3.0.0` is unreleased (and `lignax` is pre-1.0), this design makes direct cleanups where needed
(removing unused callable hook arguments from `lignax.export_ops.lowering_context`, splitting weight vs. activation
predicates in `meristax.core._quantize`, and migrating `models/export_embeddinggemma2_onnx.py` onto `meristax.onnx`)
without legacy shims.

### End-to-End Lifecycle and Package Import DAG

```text
float or W-quantized model
  │
  ├── mxq.activation_plan(model, spec, asymmetry="auto") ─► ActivationPlan
  │     └── mxq.explain_activations(model, plan)         ─► ActivationPlanReport (matched / skipped / asymmetry)
  │
  ├── Dynamic (zero data):
  │     mxq.prepare_activations(model, plan)             ─► ActQuantized / AttentionActQuant (DynamicQuantizer)
  │
  ├── Static PTQ or Calibrated LSQ/LSQ+ QAT (O(1) streaming over Iterable batches):
  │     mxq.calibrate_activations(model, plan, fn, batches, mode="static" | "learned", method="minmax")
  │       ├─ mode="static"  ─► StaticQuantizer (0D/keepdims FP32 scales) + CalibrationReport
  │       └─ mode="learned" ─► LearnedQuantizer (LSQ/LSQ+) + CalibrationReport
  │              └─ mxft.prepare_finetune ─► auxinax.finetune.compile_optimizer(..., project_params_fn=lignax.clip_latent)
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
  ├──(lazy)──► meristax.finetune.peft.{_common, lora}
  └──► meristax.core.{layers._quantize, layers.activation, _quantize, parameters, tags} ──(lazy)──► lignax

meristax.finetune.*
  └──► meristax.core.{layers._quantize, layers._apply, layers.attention, parameters, tags, _quantize}

meristax.serialization / _safetensors / _hub / utils
  └──► meristax.core.{layers._quantize, paths, tags, _quantize}      (NEVER imports finetune, quantize, or onnx)

meristax.core.layers.{_quantize, _apply, activation, attention, ffn}
  └──► equinox, jax only                                             (ZERO lignax, vision, or multimodal imports)
```

### 1. Coordinated `lignax v0.1.2` Contract and `jax2onnx` `StateInput` Lowering

How `jax2onnx.StateInput` prevents weight constant-folding while folding scale initializers:

```text
converted model (QArray + StaticQuantizer)
  │
  ├── 1. Walk model (is_leaf=is_qarray): collect non-empty QArray.values only (dedup by id(q.values))
  │        -> StateInput(array=q.values, name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)
  │      jax2onnx matches each StateInput.array by object identity inside Partial(_traced_entry, model), replaces it
  │      with a JAX Tracer during make_jaxpr (blocking EvalTrace constant-folding), and re-attaches the array as a
  │      non-overridable ONNX initializer (overridable=False). allow_unused_state=True permits multi-tower models
  │      when fn traces a single tower. Closed-over scale/zero_point fold eagerly into 0D/1D constants.
  │
  ├── 2. Wrap jax.tree_util.Partial(_traced_entry, model):
  │        _traced_entry(m, *xs):
  │          with lignax.export_ops.lowering_context(mode=lowering_mode):
  │            resolved = lignax.resolve(m)     # outside jax.vmap: QArray.values is a Tracer -> binds dequantize_linear_p
  │            return fn(resolved, *xs)         # fn runs jax.vmap over batch ("B"): primitives shift axis via batcher
  │
  ├── 3. jax2onnx.to_onnx(partial_entry, inputs=inputs, state=state_inputs,
  │                       allow_unused_state=True, opset=opset, return_mode="ir")
  │        ├── mode="plain_onnx": float32 arithmetic avoiding lax.bitcast_convert_type (ONNX BitCast requires opset 26)
  │        └── mode="qdq":
  │              lignax.dequantize_linear           ─► PrimitiveLeafPlugin ─► ONNX DequantizeLinear
  │              lignax.quantize_dequantize_linear  ─► PrimitiveLeafPlugin ─► ONNX QuantizeLinear + DequantizeLinear
  │
  └── 4. Stamp meristax.* on ir_model.metadata_props -> stream via onnx_ir.save (external data if >= 1.8 GiB)
```

#### 1.1 Unified `lignax v0.1.2` Core Additions

Consolidating Auxinax Spec `02`'s partitioned `hygiene.py` / `roles.py` updates (including
`clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)` for partitioned
`(trainable, frozen)` trees with standalone `LearnedQuantizer`) into one `lignax v0.1.2` release, Spec `04` requires:

- **Full-range 8-bit activation presets (`lignax.presets`):**
  - `a8_dynamic_per_token`: full-range `int8`, `Channel(reduce_axes=(-1,))`, `range=lignax.absmax`,
    `rounding="nearest"`.
  - `a8_static_per_tensor`: full-range `int8`, `Tensor()`, `range=lignax.fixed`, `rounding="nearest"`.
  - `a8_learned_per_tensor`: full-range `int8`, `Tensor()`, `range=lignax.learned()`, `rounding="nearest"`.
- **Fail-closed `"qdq"` lowering mode and JAX primitives (`lignax.export_ops`):**
  - Update `lowering_context(mode: Literal["default", "plain_onnx", "qdq"] = "default")`, dropping unused `dequantize=`
    and `qdq=` callable arguments.
  - Register `dequantize_linear_p` (`name="lignax.dequantize_linear"`, operands `(codes, scale[, zero_point])`, static
    params `has_zero_point`, `axis`, `block_size`, `out_dtype`) and `quantize_dequantize_linear_p`
    (`name="lignax.quantize_dequantize_linear"`, operands `(x, scale[, zero_point])`, static params `has_zero_point`,
    `qmin`, `qmax`, `code_dtype`, `axis`, `block_size`, `out_dtype`), where canonical `axis` is either `None` or a
    non-negative integer in `[0, ndim)`.
  - Implement `def_impl`, `def_abstract_eval`, and `batching.primitive_batchers` returning `(out, x_bdim)` with
    `new_axis = None if axis is None else (axis + 1 if x_bdim <= axis else axis)` when `scale`/`zero_point` are
    unbatched, raising `ValueError` if `scale` or `zero_point` is mapped under `mode == "qdq"`.
  - Keep `mode == "default"` on differentiable `numerics.fake_quant` and `mode == "plain_onnx"` on `BitCast`-free float
    arithmetic. Under `mode == "qdq"`, fail closed with `ValueError` on:
    1. Non-`jax.core.Tracer` `QArray.values` in `QArray.dequantize()` (catching missing `StateInput` lifting instead of
       silently constant-folding weights under `EvalTrace`), while eliding `jax.lax.stop_gradient` so no spurious
       `Identity` node precedes `DequantizeLinear`.
    1. Any `QArray` or `StaticQuantizer` rejected by `_prepare_onnx_lowering(..., is_activation=...)`.
    1. Any `DynamicQuantizer` (pointing to `mode="plain_onnx"`) or `LearnedQuantizer` (pointing to `lignax.convert()`).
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
  - Require `scale_dtype in {"float32", "float8_e8m0fnu"}` (`min_opset >= 23` for `float8_e8m0fnu`), and when
    `is_activation=True` reject narrow integer formats and `Block` / `Block2D` granularities.
  - Add zero-inclusive `StaticQuantizer.from_range(r_min, r_max, spec)` and
    `LearnedQuantizer.from_range(r_min, r_max, spec)` (clamping `r_min <= 0 <= r_max` when `not symmetric`), and extend
    `lignax.convert(tree)` to freeze standalone `LearnedQuantizer -> StaticQuantizer` (preserving `"nearest"` or
    `"floor"` rounding with `range=lignax.fixed`, and raising `ValueError` if `rounding == "stochastic"`).

ONNX `Q/DQ` format, granularity, and opset eligibility matrix:

| Format / Scale Feature                      | `is_activation=False` (`DQ` weight)   | `is_activation=True` (`Q/DQ` act)     | Min ONNX Opset | Min ONNX IR | Notes                                                                                     |
| :------------------------------------------ | :------------------------------------ | :------------------------------------ | :------------- | :---------- | :---------------------------------------------------------------------------------------- |
| `int8` / `uint8` (full-range), FP32 scale   | Eligible (`Tensor`, `Channel`)        | Eligible (`Tensor`, static `Channel`) | 18             | 10          | Opset 18–20 materializes zero `zero_point` initializer when `zero_point is None`.         |
| `int8_narrow` / `int4_narrow`               | Eligible (codes already clamped)      | Ineligible (`ValueError` in `qdq`)    | 18 / 21        | 10          | ONNX `QuantizeLinear` lacks `qmin`/`qmax`; inserting `Clip` breaks `Q/DQ` fusion.         |
| `float8_e4m3fn` / `float8_e5m2`, FP32 scale | Eligible                              | Eligible (`Tensor`, static `Channel`) | 19             | 10          | Single-level `float8_e4m3fn` scale rejected; FP32 or `e8m0` scale required.               |
| `int4` / `uint4` (full-range), FP32 scale   | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 21             | 10          | Static `Block` activations remain ineligible; weight `Block` fuses to ORT `MatMulNBits`.  |
| `bfloat16` `Conv` / `ConvTranspose`         | N/A (dequantized input)               | N/A                                   | 22             | 10          | `Conv-22` added `bfloat16`; opsets 18–21 reject `bfloat16` `Conv` in ORT.                 |
| `float4_e2m1fn` / `float8_e8m0fnu` scale    | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 23             | 11          | Mandatory `output_dtype` on `DequantizeLinear-23` when `scale` is `e8m0` or `bf16`/`f16`. |
| `int2` / `uint2` (full-range), FP32 scale   | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 25             | 13          | Requires upstream `jax2onnx` dynamic `ir_version = max(10, min_ir_for_opset(opset))`.     |

#### 1.2 Upstream `jax2onnx` Pull Request Contract

Because `lignax.export_ops` owns `dequantize_linear_p` and `quantize_dequantize_linear_p` directly, upstream `jax2onnx`
registers two standard `PrimitiveLeafPlugin` lowerings with `binding_specs() -> []` (zero monkey-patching and zero
behavioral change to default `jax2onnx.to_onnx` calls outside `lowering_context("qdq")`):

- **`QuantizeLinear` / `DequantizeLinear` emission rules:**
  - `compute_float_dtype = "float32" if scale.dtype == float8_e8m0fnu else scale.dtype`; emit
    `Cast(x -> compute_float_dtype)` before `QuantizeLinear` only when `x.dtype != compute_float_dtype`.
  - When `zero_point is None`: materialize a typed zero initializer matching `scale.shape` at `opset < 21` (preventing
    default `uint8` output), or set `output_dtype = code_dtype` on `QuantizeLinear` at `opset >= 21`.
  - On `DequantizeLinear`: set `output_dtype = out_dtype` whenever `scale.dtype == float8_e8m0fnu` (required by ONNX
    `DequantizeLinear-23` so output type inference does not yield invalid `float8e8m0`) and at `opset >= 23` whenever
    `out_dtype in {"float16", "bfloat16"}` (emitting target float precision directly without a trailing `Cast`). At
    `opset < 23`, emit `Cast(dequantized -> out_dtype)` only if `compute_float_dtype != out_dtype`.
  - Forward `axis` (when not `None`) and `block_size` (when not `None`, `opset >= 21`) as ONNX attributes.
- **Dynamic ONNX IR version:** Replace hardcoded `_ORT_SAFE_IR_VERSION = 10` in `jax2onnx` with
  `max(10, min_ir_for_opset(opset))` (IR >= 11 for opset 23, IR >= 13 for opset 25).
- **Decoupled plugin detection in `meristax.onnx`:** After calling
  `jax2onnx.plugins.plugin_system.import_all_plugins()`, `meristax.onnx` checks
  `{"lignax.dequantize_linear", "lignax.quantize_dequantize_linear"}.issubset(PLUGIN_REGISTRY)`, remaining independent
  of upstream `jax2onnx` file and module layout.

### 2. In-Place `meristax.core` Activation Containers and QLoRA-Safe Wrapper Lattice

#### 2.1 Structural Containers (`meristax.core.layers._quantize`)

Two `lignax`-free `eqx.Module` containers live in `meristax.core.layers._quantize`:

```python
class ActQuantized(eqx.Module):
    _is_act_quant_wrapper: ClassVar[bool] = True
    layer: Any
    quantizer: Any = tagged("quant.activation", "quant.activation.input")

class AttentionActQuant(eqx.Module):
    _is_attention_act_quant: ClassVar[bool] = True
    q: Any = tagged("quant.activation", "quant.activation.q", default=None)
    k: Any = tagged("quant.activation", "quant.activation.k", default=None)
    v: Any = tagged("quant.activation", "quant.activation.v", default=None)
    probs: Any = tagged("quant.activation", "quant.activation.probs", default=None)
```

Invariants:

- `tagged(...)` (`meristax.core.parameters`) attaches semantic tags to all array leaves beneath each quantizer field.
- `ActQuantized.__init__` rejects `quantizer=None`, nested `ActQuantized`, and `spec.rounding == "stochastic"`
  (`ValueError`); `AttentionActQuant.__init__` rejects all-`None` `(q, k, v, probs)` and `rounding == "stochastic"`.
- `ActQuantized._needs_key` delegates to `_needs_key(self.layer)`, and `ActQuantized.__getattr__` /
  `_ResolvedLayer.__getattr__` delegate static projection attributes (`in_features`, `out_features`, `in_channels`,
  `out_channels`, `kernel_size`, `groups`, `use_bias`, etc.) through `core.layers._apply._unwrap_layer(self)`.
- Consolidated attention classes (`core.Attention`, `core.CrossAttention`, `EmbeddingGemma2` `VisionAttention` and
  `TextAttention`) declare `act_quant: AttentionActQuant | None` (initialized to `None` in `__init__`), producing zero
  PyTree leaves on float models.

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

1. `_apply_linear` and `_apply_module_last_dim` check `batched = getattr(module, "_call_batched", None)` (gated on
   `getattr(module, "_is_batched_dispatch", True)`) ahead of `_needs_key` and 1D `jax.vmap`, calling
   `batched(x, key=key, inference=inference, site=site, flatten_leading=...)` (`False` from `_apply_linear`, `True` from
   `_apply_module_last_dim`) when active and leaving the unquantized float path untouched otherwise.
1. `ActQuantized._call_batched` quantizes the full `(..., in_features)` tensor once (`x_q = _apply_act_quant(...)`) and
   dispatches `self.layer` through `_apply_module_last_dim` when `flatten_leading=True` else `_apply_linear`. Direct
   `ActQuantized.__call__` handles unmapped callers (`eqx.nn.Conv` on `(C, *spatial)` or 1D vectors).
1. `_ResolvedLayer`, `ClippableLinear` (`EmbeddingGemma2` audio, which also declares `_act_quant_target_attr = "linear"`
   so `activation_plan` wraps `ClippableLinear.linear` after input clipping), and a shared field-free
   `_BatchedQuantHeadMixin` on the seven non-identity vector readout heads and `DenseFeatureAdapter` in
   `meristax.finetune.heads` (`_is_batched_dispatch` returning `has_quantized_activations(self)`, folding
   `site_key(key, site, inference=inference)`, and forwarding `flatten_leading`) implement `_call_batched` without
   altering pure-float head traces or dropout PRNG splits.

#### 2.3 Bidirectional Order-Invariance Across Subsystems

`QuantPlan` and `ActivationPlan` compile against the model's current wrapper state (when `prepare_activations` runs
first, `weight_plan` is built afterward on the activation-prepared model, and `apply_loftq` raises an actionable
`ValueError` on stale pre-`ActQuantized` plans). Consistent with
[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), `weight_plan` always runs before PEFT, while
`activation_plan` / `prepare_activations` / `calibrate_activations` is bidirectionally order-invariant with both weight
quantization (`W <-> A`) and all 15 first-stage PEFT `apply_*` methods (`PEFT <-> A`):

| Subsystem / Call Site                          | Behavior Under `ActQuantized` & `AttentionActQuant`                                                                                                                                                                |
| :--------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core._quantize` predicates                    | `has_quantized_weights` (`QArray`, `FakeQuantized`, `_FixedCodes`), `has_quantized_activations` (`ActQuantized`, `AttentionActQuant`, standalone quantizers), `has_quantized_nodes` (union).                       |
| Taggers, `TargetSpec`, & PEFT target discovery | Strip `_is_act_quant_wrapper`'s `"layer"` segment in `evaluate_tagger` (including float weights), `selectors`, `apply_eva_lora`, `apply_adalora`, and `adapters._block_path`; skip quantizers in target scans.     |
| `activation_plan` after PEFT                   | Descends through block/attention/root PEFT wrappers (`PromptedModel`, `PrefixAttention`, `*AdapterBlock`), skips adapter internals via PEFT tags, and wraps only projection-level PEFT wrappers (`Linear`/`Conv`). |
| `MaskedKeyAttention` (`vision/layers`)         | Evaluates `qkv(0)` to strip additive key bias on masked tokens: strips **only** `is_act_quant_wrapper` before the zero-probe (keeping `_ResolvedLayer` around `DoRALinear` on `QDoRA + A`).                        |
| `PrefixAttention`, `prompts`, `surgery`        | Unwrap through `core.layers._apply._unwrap_layer` (traversing `.base` and `.layer`) and collapse `head.layer.*` / `head.quantizer.*` paths to the enclosing `head` slot during `replace_head`.                     |
| `feature_extraction` & `AttentionPoolingProbe` | Guard on `has_unwrapped_quantized_weights` so float-weight activation-quantized models run directly without `mxq.call_resolved`.                                                                                   |
| `mxq.strip_activations(model)`                 | Unwraps all `ActQuantized` modules to `.layer` and resets `act_quant = None` on all attention modules.                                                                                                             |

#### 2.4 Tags, Optimizer Labels, Regularizers, Accounting, and Lineage Digests

- **Canonical tags (`meristax.core.tags.CANONICAL_TAGS`):** Register `"quant.activation"` and
  `"quant.activation.{input,q,k,v,probs}"`. On any leaf inside a standalone activation quantizer
  (`ActQuantized.quantizer.*` or `AttentionActQuant.*`), strip `"weight"`, `"bias"`, and projection-slot tags
  (`"attention.*"`, `"block.attention.*"`, `"mlp.*"`, `"block.mlp.*"`) so structural projection tags stay exclusively on
  projection weights while preserving block-depth (`"block"`, `"block.<N>"`), `"head"`, `"multimodal.*"`, and
  `"quant.*"` tags.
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
  - Exclude `"quant.scale"` and `"quant.zero_point"` leaves from `l2_sp_loss`, `ewc_loss`, `adapter_norm_loss`,
    `task_vector_norm_loss`, and `mixout_tree`.
  - Count standalone `LearnedQuantizer` `raw_scale` and `raw_zero_point` when trainable and count frozen
    `StaticQuantizer` leaves and `LearnedQuantizer.base_scale` as `0`, preserving
    `trainable_params + sum(frozen_by_label.values()) == total_params`.
  - Treat standalone activation quantizers as `is_leaf` nodes in structural-only `extract_quantization_fingerprint`,
    value-bearing `hash_inexact_pytree`, Parameterized Multi-Task (`PMT`) vision encoder feature-cache digests
    (`vision/_encoder_identity.py:encoder_array_digest`), and `utils.cost_analysis` (`merging` routines inherit
    rejection automatically via `has_quantized_nodes`).
  - For hybrid PEFT + activation QAT (`TrainableSpec(mode="peft", train_quant_scales=True)`), `mxft.save_delta` rejects
    unconverted `LearnedQuantizer` leaves (matching `save_model`): float-weight adapters fold via
    `lignax.convert(mxft.merge_lora(trained))` -> `save_model`, while `QArray`-weight `QLoRA`/`QDoRA` models run
    `converted = lignax.convert(trained)` -> `q_base = mxft.strip_lora(converted)` -> `save_model(base_dir, q_base)` and
    `mxft.save_delta(converted, delta_dir, base_model=q_base, spec=peft_only_spec)` so
    `load_delta(reloaded_q_base, delta_dir)` matches `StaticQuantizer` lineage and `architecture_hash` exactly.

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
  `ValueError` on symbolic `_DimExpr`), and reject `DynamicQuantizer(Tensor())` or query-axis-varying static/learned
  scales on `probs`.
- **Fail-fast `cudnn` guard:** Both `with_attention_implementation(model, "cudnn")` and forward execution raise
  `ValueError` naming `with_attention_implementation(model, "xla")` when `act_quant` is non-`None`.

#### 3.2 `activation_plan` and Modality-Agnostic `asymmetry="auto"` Protocol

`meristax.quantize` shares `_is_excluded_by_tags`, `_escape_lignax_path`, and `TargetSpec` resolution between
`weight_plan` and `activation_plan`:

- `activation_plan(model, spec, *, target=None, allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, asymmetry: Literal["auto", "from_spec", "symmetric_only"] = "auto", min_in_features=1, tagger=None) -> ActivationPlan`:
  - Defaults `include_attention_probs=True` (bounded `[0, 1]` post-Softmax tensor internal to attention) and
    `include_qkv_inputs=False` (avoiding redundant quantization after `qkv` projection unless post-RoPE quantization is
    requested), and raises `ValueError` summarizing filter reasons on 0 matches.
  - Adapts channels-first `eqx.nn.Conv` `(C, *spatial)` (`ndim = num_spatial_dims + 1`): maps dynamic `per_token()`
    (`Channel(reduce_axes=(-1,))`) to per-spatial-position channel reduction `Channel(reduce_axes=(-ndim,))`, keeps
    `Tensor()`, accepts static/learned per-channel `Channel(reduce_axes=tuple(range(-(ndim - 1), 0)))`, and skips
    incompatible `Block`/`Block2D`/`Channel` specs with recorded filter reasons.
  - Rewrites `spec.range` deterministically whenever `asymmetry` flips `symmetric` (across dynamic, static, and learned
    presets): `AbsMax <-> MinMax`, `Learned(init="absmax") <-> Learned(init="minmax")`, `Fixed` unchanged, raising
    `ValueError` on incompatible `CustomRangeEstimator`.
- `explain_activations(model, plan) -> ActivationPlanReport`, `prepare_activations(model, plan) -> Model` (installing
  `DynamicQuantizer` directly and rejecting uncalibrated static/learned plans with `ValueError` pointing to
  `calibrate_activations`), and `strip_activations(model) -> Model`.

To keep `meristax.quantize` free of `vision` and `multimodal` imports while reclaiming the ~50% unused negative bins of
symmetric `int8` on post-Softmax and post-GELU/SiLU/ReLU distributions (halving step size $\Delta$, as in *LSQ+*
`arXiv:2004.09576`, and pairing unsigned `uint8` activations with signed `int8` weights),
`meristax.core.layers.activation` co-locates `is_one_sided_activation(fn)` alongside `_ACT_REGISTRY` /
`register_act(..., one_sided=...)`, and composite blocks implement an optional `lignax`-free hook
`_one_sided_input_children(self) -> tuple[str, ...]`:

| Site / Enclosing Module                                             | `_one_sided_input_children()` / Condition                         | `"auto"` Effective Format & Range                            | Rationale                                                                             |
| :------------------------------------------------------------------ | :---------------------------------------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------ |
| Consolidated attention `probs`                                      | `include_attention_probs=True`                                    | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Non-negative `[0, 1]` post-Softmax probabilities.                                     |
| `Mlp` (`core/layers/ffn.py`)                                        | Returns `("fc2",)` iff `isinstance(norm, Identity)` & one-sided   | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Post-GELU/SiLU/ReLU/ELU/HardSwish/Sigmoid; returns `()` on NormFormer.                |
| `ConvNeXtBlock` (`vision/layers/convolution.py`)                    | Returns `("pwconv2",)` iff `isinstance(grn, Identity)` & 1-side   | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | ConvNeXt V1 has no GRN; ConvNeXt V2 GRN adds signed bias so returns `()`.             |
| `AudioFeedForward`, `AudioLightConv1d` (`embeddinggemma2/audio.py`) | Returns `("fc2",)` / `("linear_end",)` (`ClippableLinear` unwrap) | `IntFormat(bits, signed=False)`, `symmetric=False`, `MinMax` | Post-SiLU / post-GLU-gate after `ClippableLinear` input clipping.                     |
| `SwiGlu`, `SwiGluFused`, `TextMLP`, `VisionMLP`, or custom modules  | Default `()` (no `_one_sided_input_children` match)               | Symmetric `spec` unchanged                                   | Signed `up` branch makes gated products two-sided; custom modules may implement hook. |
| `FloatFormat` (`FP8`) or `asymmetry="symmetric_only"`               | `isinstance(fmt, FloatFormat)` or `"symmetric_only"`              | Symmetric (`MinMax -> AbsMax` if integer `"symmetric_only"`) | Floating formats are symmetric; `"symmetric_only"` forces all sites symmetric.        |
| `asymmetry="from_spec"`                                             | Any site                                                          | Verbatim `spec` unchanged                                    | Direct researcher override for custom symmetry experiments.                           |

### 4. Streaming O(1)-Memory Activation Calibration (`mxq.calibrate_activations`)

```text
batches: Iterable[tuple[Array, ...]]
   │
   ▼  (caller passes jitted or unjitted fn(probed_model, *batch) with static inference=True)
mxq.call_resolved(probed_model, lambda m: fn(m, *batch))
   │
   ├─ at each ActQuantized / AttentionActQuant site:
   │    _CalibrationProbe(x, valid_mask=optional_mask)
   │      1. On-device float32 reduction along reduce_axes (ZERO activations transferred to host):
   │           r_min, r_max, sample_count (same shape as r_min), nonfinite_count
   │      2. _calibration_emit_p.bind(r_min, r_max, sample_count, nonfinite_count, callback=site_cb)
   │           - Public-API DebugEffect; vmap batcher reduces min/max/sum/sum on-device across batch axes
   │             (scaling unmapped counts by mapped batch size B)
   │           - Lowers to 1 jax.debug.callback(..., ordered=False) per site per batch (site_id closed over on host:
   │             strictly 4x32-bit = 16 bytes for per-tensor sites)
   │      3. Return x unchanged
   │
   ▼  (after batches exhaust)
Host & multi-host finalizer:
   ├── If jax.process_count() > 1: process_allgather + global min / max / sum / sum across all hosts
   ├── Require np.all(sample_count > 0) per site (fail closed listing unobserved paths unless allow_unobserved=True)
   ├── Require nonfinite_count == 0 per site (always fail closed listing offending site paths)
   ├── Build zero-inclusive StaticQuantizer.from_range (mode="static") or LearnedQuantizer.from_range (mode="learned")
   └── Return (calibrated_model, CalibrationReport)
```

Signature and guarantees:

- `calibrate_activations(model, plan, fn, batches, *, mode: Literal["static", "learned"] = "static", method: Literal["minmax"] = "minmax", allow_unobserved: bool = False) -> tuple[Model, CalibrationReport]`:
  - `method="minmax"` establishes a forward-compatible observer parameter for `05-calibration-and-ptq.md`
    (`"percentile"`, `"mse"`, `"histogram"`), raising `ValueError` on unknown methods.
  - **Zero `jax._src` imports and full transform compatibility:**
    `_DEBUG_EFFECTS = jax.make_jaxpr(lambda: jax.debug.callback(lambda: None, ordered=False))().effects` obtains
    `DebugEffect` strictly via public JAX APIs, composing through `jax.jit`, nested `jax.vmap`, `jax.checkpoint`,
    `lax.map`, `lax.cond`, and `DEQBlock`'s `banax` `@eqx.filter_custom_vjp` fixed-point solver without `vmap` callback
    amplification.
  - **Caller-managed JIT:** `calibrate_activations` does not wrap `fn` unconditionally in `jax.jit`, so static non-array
    arguments (`TabPFN(x, y, n_train)`) and variable-length inputs (`NaFlex`, text padding buckets) work without
    compile-cache thrashing while callers pass `jax.jit`-compiled `fn` for constant-shape batches.
  - **Mask-aware attention and unobserved-tower handling:** `chunked_attention` and `_block_local_sliding_attention`
    intersect `allowed` with a query-index validity mask (`q_idx < query_len`) whenever `pad_q > 0` or `pad_right > 0`.
    Under `allow_unobserved=True`, unvisited sites are left unwrapped (never initialized with dummy ranges), and
    missing-PRNG-key errors append an `inference=True` hint.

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
      "lignax_version": "0.1.2",
      "entries": { "blocks.0.attn.qkv.layer.weight": { "...": "..." } }
    },
    "activations": {
      "schema_version": 1,
      "lignax_version": "0.1.2",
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

- `config.json["quantization"]` requires `schema_version == 1`, `fingerprint`, and at least one of `"weights"` or
  `"activations"` (absent sections omitted; float checkpoints omit `"quantization"` completely; unknown keys fail
  closed, reserving `"compute"` for `06-low-precision-compute.md`).
- Each `"activations"` entry stores `{"kind": "dynamic", "spec": ...}` (omitting `"scale_shape"`) or
  `{"kind": "static", "spec": ..., "scale_shape": [...]}` (`lignax.StaticQuantizer` supports single-level scales only).
- Weight-only checkpoints keep `fingerprint == weights_manifest.fingerprint()` (byte-identical to
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)). The `"activations"` section fingerprint hashes
  `canonical_json({"schema_version": 1, "entries": entries})` (prefixed with `"sha256:"`, excluding `"lignax_version"`),
  and whenever `"activations"` is present, top-level `config.json["quantization"]["fingerprint"]` equals
  `"sha256:" + sha256(canonical_json(sorted_section_pairs)).hexdigest()` (e.g., `[["activations", act_fp]]` or
  `[["activations", act_fp], ["weights", w_fp]]`).

#### 5.2 Save, Inspect, and Load Pipeline

- **Save (`save_model`):** Triggered by `has_quantized_nodes(model)` (allowing empty `"weights"` when `"activations"` is
  non-empty). Rejects unconverted `LearnedQuantizer`, `FakeQuantized`, `_FixedCodes`, `QArray(packed=True)`, and **any**
  `_is_peft_wrapper` inside a quantized model (even when weights are float and only activations are quantized). Reuses
  `serialization.py`'s existing widened sub-byte zero-point proxy and host code validator on
  `StaticQuantizer.zero_point`.
- **Inspect and Load (`inspect_checkpoint`, `from_pretrained`, `load_weights`):**
  1. Validates `config.json["quantization"]`, shard headers against both manifests (including zero-tensor
     `DynamicQuantizer` entries), stray headers, and unpacked `CheckpointLimits` (maximum tensor/shard/total byte guards
     from [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md)) before reading tensor payloads.
  1. **Pass A (Activations):** Reconstructs `ActQuantized` (`<P>.quantizer`) and `AttentionActQuant`
     (`<A>.act_quant.<site>`) containers from `"activations"` paths (raising `ValueError` on `load_weights` if a
     pre-wrapped template mismatches the manifest). Under `ignore_mismatched_head=True`, compares `checkpoint.tensors`
     shapes against template shapes across both top-level and composite head children (`head.linear`, `head.layers.*`,
     `head.fc*`): `from_pretrained` skips wrapping mismatched head projections, while `load_weights` unwraps
     `ActQuantized -> node.layer` before marking orphaned `head...layer.*` / `head...quantizer.*` keys as pruned.
  1. **Pass B (Weights) & Host Streaming:** Applies `PlanManifest` over activation-wrapped paths, registers
     `StaticQuantizer` leaves in both `skip_dtype_cast` and `exact_dtype_names` (keeping exact wire dtypes under
     `dtype=` loads while updating `QArray.compute_dtype` and casting unquantized float leaves), and bounds-checks
     `StaticQuantizer.zero_point` on host before device placement.

### 6. Unified Lazy `meristax.onnx` (`mxonnx`) Package and Dual-Pass Verification

#### 6.1 Packaging and Lazy-Import Firewall

- `[project.dependencies]`: `"lignax>=0.1.2,<0.2.0"`.
- `[project.optional-dependencies]`: `onnx = ["jax2onnx>=0.19.0", "onnx>=1.20.0", "onnx-ir>=1.1.0"]` (omitting CPU
  `onnxruntime` so CUDA environments with `onnxruntime-gpu` do not conflict; `verify_onnx` raises an `ImportError`
  naming `onnxruntime` or `onnxruntime-gpu`).
- `[dependency-groups].dev`: add `"onnx>=1.20.0"` and `"onnx-ir>=1.1.0"`;
  `[tool.ty.analysis].allowed-unresolved-imports`: add `"jax2onnx.**"`, `"onnx.**"`, `"onnx_ir.**"`, `"onnxruntime.**"`.
- `import meristax.onnx` leaves `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and `lignax` unloaded; pure-float
  `export_onnx` checks `has_quantized_nodes(model)` and leaves `"lignax" not in sys.modules`.

#### 6.2 Built-In ONNX Profiles and `validate_onnx_profile`

`OnnxProfileName = Literal["plain_onnx", "onnx_qdq", "ort_cpu"]`:

| Profile        | Lowering Mode  | Min Opset | Guarantees & Constraints                                                                                                                                                                                                                        |
| :------------- | :------------- | :-------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"plain_onnx"` | `"plain_onnx"` | 18        | Portable float & fake-quant arithmetic (supports float models, `DynamicQuantizer`, `NF4`, `NVFP4`, and all `QArray`/`StaticQuantizer` formats on `jax2onnx 0.19.0`).                                                                            |
| `"onnx_qdq"`   | `"qdq"`        | 18        | Official ONNX `QuantizeLinear` / `DequantizeLinear` compliance up to opset 25 (`onnx_lowering_params` + opset table; rejects `bf16`/`f16` `compute_dtype` < 23).                                                                                |
| `"ort_cpu"`    | `"qdq"`        | 18        | ORT CPU executable/fusable subset: `int8`/`uint8`/`int8_narrow` `Tensor`/`Channel` weights, `int4`/`uint4` `Linear` weights (`opset >= 21`), `Tensor()` `int8`/`uint8` static activations, FP32 compute (rejects `fp4_e2m1fn`, `e8m0`, `bf16`). |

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

- Rejects `implementation == "cudnn"` on any attention module and `bfloat16` `eqx.nn.Conv` / `ConvTranspose`
  (`logical_weight_dtype(conv.weight) == jnp.bfloat16`) when `opset < 22`.
- Rejects `_FixedCodes`, `QArray(packed=True)`, unmerged `_is_peft_wrapper` on quantized models, and non-addressable
  multi-host arrays; rejects `FakeQuantized` and `LearnedQuantizer` when `allow_unconverted=False`, or projects them to
  post-`convert()` encodings using `scale.ndim` / `base_scale.ndim` when `allow_unconverted=True`.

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
    **to_onnx_kwargs: Any,
) -> onnx.ModelProto | Path: ...
```

1. **Profile resolution and strict validation:** Call `jax2onnx.plugins.plugin_system.import_all_plugins()` before
   inspecting `PLUGIN_REGISTRY`. `"auto"` selects `"onnx_qdq"` only when `has_quantized_nodes(model)` is `True`,
   `validate_onnx_profile(model, "onnx_qdq", opset=opset, allow_unconverted=False).ok` is `True`, and both `lignax.*`
   primitives are registered in `PLUGIN_REGISTRY`; otherwise `"auto"` resolves to `"plain_onnx"`. Explicit `profile`
   values enforce `validate_onnx_profile(..., allow_unconverted=False).raise_for_issues()` and raise `RuntimeError` if
   `mode == "qdq"` and `PLUGIN_REGISTRY` lacks the `Q/DQ` primitives.
1. **Tracing (`fn(model, *inputs)`):** Pure-float models trace `jax.tree_util.Partial(fn, model)` directly without
   importing `lignax`. Quantized models lift deduplicated non-empty `QArray.values` via
   `StateInput(name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)`, wrap `_traced_entry` as
   `jax.tree_util.Partial(_traced_entry, model)` (so `jax2onnx` `StateInputs` finds all `StateInput` arrays as PyTree
   leaves without raising `StateCaptureError`), and trace with `allow_unused_state=True` and `return_mode="ir"`.
   Missing-PRNG-key errors append an `inference=True` hint.
1. **Canonical provenance `metadata_props`:** Stamp `meristax.version`, `meristax.jax2onnx_version`,
   `meristax.model_class`, `meristax.onnx.profile` (resolved name), `meristax.onnx.lowering_mode`,
   `meristax.onnx.opset`, and—when quantized—`meristax.lignax_version` and `meristax.quantization.fingerprint`
   (`extract_quantization_fingerprint(model, include_compute_dtype=False)`), plus `meristax.onnx.external_data_file`
   when spilled.
1. **Recursive byte accounting & staging:** Recursively sum constant tensor bytes across `graph.initializers`,
   `Constant` node tensor attributes, subgraphs, and `ir_model.functions`. If `output_path is None`, raise `ValueError`
   above `external_data_threshold` else return `onnx_ir.to_proto(ir_model)`. When `output_path` is set: reuse
   `meristax._io.atomic_file` (unlinking any stale `<name>.onnx.data`) below threshold; when spilling external data,
   stage `<name>.onnx` + `<name>.onnx.data` in a same-directory temporary directory via
   `onnx_ir.save(..., size_threshold_bytes=1024)` and perform a crash-ordered overwrite (`os.replace` `.onnx.data`
   first, then `os.replace` `.onnx`).

#### 6.4 Dual-Pass `verify_onnx` with Profiler-Based `Q/DQ` Fusion Telemetry

```python
def verify_onnx(
    onnx_model_or_path: str | os.PathLike[str] | onnx.ModelProto,
    model: eqx.Module,
    fn: Callable[..., Any],
    sample_batches: Sequence[tuple[np.ndarray, ...]],
    *,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    rtol: float | None = None,
    atol: float | None = None,
    min_cosine_similarity: float | None = None,
    require_qdq_fusion: bool = False,
) -> OnnxVerificationReport: ...
```

- **Structural & graph hygiene checks:** Run path-based `onnx.checker.check_model` (supporting >2 GiB external data
  without RAM copies), warn (`UserWarning`) if `< 2` batches are supplied on a graph with symbolic batch `"B"`, count
  raw `QuantizeLinear` / `DequantizeLinear` nodes, and assert zero leaked PRNG or rematerialization operators
  (`RandomUniform*`, `RandomNormal*`, `Bernoulli`, or custom `jax` domain ops).
- **Dual-pass ORT numerical parity (`OutputDiffStats` per output, raising `ValueError` on threshold failure):**
  - **Pass A (`opt_off_vs_jax`):** `GraphOptimizationLevel.ORT_DISABLE_ALL` vs. `fn(resolve_unwrapped(model), *batch)`
    (keeping pure-float `verify_onnx` free of `lignax` and `meristax.quantize` imports) — defaults to tight
    `rtol=1e-4, atol=1e-4` on both float and quantized models so lowering bugs are never masked.
  - **Pass B (`opt_on_vs_opt_off`):** `GraphOptimizationLevel.ORT_ENABLE_ALL` (pinning
    `session.qdq_matmulnbits_accuracy_level="0"`) vs. Pass A — defaults to `rtol=1e-4, atol=1e-4` on pure-float models
    and `rtol=1e-2, atol=1e-2, min_cosine_similarity=0.999` when quantized nodes or metadata are present.
- **Profiler-based post-optimization fusion telemetry:** During Pass B on `Q/DQ` graphs, enable
  `sess_options.enable_profiling = True` into a temporary file (unlinked in `finally`), parse `"cat": "Node"`
  `args["op_name"]` entries from `sess.end_profiling()` (~KB JSON regardless of model size), record `fused_quant_ops`
  across
  `{"MatMulIntegerToFloat", "QLinearMatMul", "MatMulInteger", "QLinearConv", "ConvInteger", "MatMulNBits", "QAttention", "QGemm"}`
  and `remaining_qdq_ops` (`QuantizeLinear` / `DequantizeLinear`, where boundary `QuantizeLinear` ops feeding
  `MatMulIntegerToFloat` remain by design), and raise `ValueError` if `require_qdq_fusion=True` and
  `sum(fused_quant_ops.values()) == 0`.

### Consolidated Public API Surface Across Packages

| Package                      | Public Addition / Change                                                                                                                                                                                                                                                                                                                              | Responsibility                                                                                                                              |
| :--------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `lignax` (`v0.1.2`)          | `presets.{a8_dynamic_per_token, a8_static_per_tensor, a8_learned_per_tensor}`, `lowering_context(mode="qdq")`, `dequantize_linear_p`, `quantize_dequantize_linear_p`, `onnx_lowering_params(..., scale_ndim=...)`, `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, `LearnedQuantizer.__call__(..., n_group=...)`, standalone `convert()` | Shared activation `QSpec` presets, fail-closed ONNX `Q/DQ` JAX primitives with `vmap` batchers & symbolic `"B"`, and standalone QAT freeze. |
| `meristax.core`              | `ActQuantized`, `AttentionActQuant`, `_call_batched`, `is_one_sided_activation`, `_one_sided_input_children`, `"quant.activation*"` tags, `has_quantized_weights` / `has_quantized_activations` / `has_quantized_nodes`                                                                                                                               | `lignax`-free activation containers, batched dispatch, IoC one-sided topology hook, non-chunked SDPA helper, and lazy predicates.           |
| `meristax.quantize` (`mxq`)  | `ActivationSite`, `ActivationPlan`, `ActivationPlanReport`, `CalibrationReport`, `SiteCalibrationStats`, `activation_plan`, `explain_activations`, `prepare_activations`, `strip_activations`, `calibrate_activations`                                                                                                                                | Modality-agnostic activation planning, dry-run reports, O(1)-memory public-API `DebugEffect` calibration, and unwrapping.                   |
| `meristax.finetune` (`mxft`) | `quant_act_scale` / `quant_act_zero_point` optimizer labels, regularizer quant-scale exclusions, `ActQuantized`-aware PEFT/heads/surgery/accounting/digests                                                                                                                                                                                           | Disjoint LLRD + Auxinax routing for activation scales, bidirectional PEFT order-invariance, and conserved `TrainableReport` accounting.     |
| `meristax.serialization`     | Symmetric optional `"weights"` & `"activations"` in `config.json["quantization"]`, `StaticQuantizer` host codecs, `dtype=` scale protection, and `ignore_mismatched_head` pruning                                                                                                                                                                     | Cohesive activation manifest persistence, float/weight-only byte compatibility, and activation-only / joint `W+A` reload.                   |
| `meristax.onnx` (`mxonnx`)   | `OnnxProfileName`, `OnnxProfileIssue`, `OnnxProfileReport`, `OnnxVerificationReport`, `OutputDiffStats`, `validate_onnx_profile`, `export_onnx`, `verify_onnx`, `meristax[onnx]` extra                                                                                                                                                                | Offline pre-QAT/pre-export validation, `StateInput`-lifted `Q/DQ` & float export with >2 GiB external data, and dual-pass ORT verification. |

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
- **Reason for Rejection:** A batch-reducing `DebugEffect` primitive built solely on public JAX APIs transfers 16 bytes
  per per-tensor site per batch across all JAX transforms and `DEQBlock`, while `method="minmax"` reserves a clean
  signature seam for `05-calibration-and-ptq.md`.

### Alternative F: Storing Separate `"attention_sites"` and `"projection_wrappers"` Lists or Splitting `ActivationManifest` Across Repositories

- **Pros:** Lists wrapped containers explicitly in `config.json` and exposes `ActivationManifest` in `lignax.plan`.
- **Cons:** Duplicate container lists can drift from manifest entry paths (`<P>.quantizer`, `<A>.act_quant.<site>`), and
  placing `ActivationManifest` data classes in `lignax.plan` while keeping the Equinox extractor in
  `meristax.serialization` splits one concern across two repositories even though `lignax` has no activation containers.
- **Reason for Rejection:** Owning `"activations"` manifest extraction and reconstruction directly in
  `meristax.serialization` (reusing `lignax.QSpec.to_dict()` / `from_dict()`) eliminates cross-repo duplication and
  secondary drift surfaces.

### Alternative G: Hosting ONNX Export Inside `meristax.quantize` or Bundling CPU `onnxruntime` in `meristax[onnx]`

- **Pros:** Co-locates quantized export with `weight_plan` and installs an inference runtime via `meristax[onnx]`.
- **Cons:** Float models share the exact same ONNX export, >2 GiB external-data staging, and verification flow without
  needing `lignax`; bundling CPU `onnxruntime` conflicts with `onnxruntime-gpu` because both write to the `onnxruntime`
  module namespace.
- **Reason for Rejection:** A lazy leaf subpackage `meristax.onnx` (`mxonnx`) with
  `meristax[onnx] = ["jax2onnx>=0.19.0", "onnx>=1.20.0", "onnx-ir>=1.1.0"]` keeps pure-float exports `lignax`-free and
  preserves GPU runtime compatibility.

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
  kernels, rejects `bfloat16` `Conv` below opset 22, and only fuses `Conv` into `QLinearConv` when output
  `QuantizeLinear` is also present (whereas `W8A8` `MatMul` fuses to `MatMulIntegerToFloat`). *Mitigation:* `"ort_cpu"`
  rejects `fp4_e2m1fn`, `float8_e8m0fnu`, and `bfloat16` offline in `validate_onnx_profile`; `DequantizeLinear-23` sets
  `output_dtype` for `"onnx_qdq"` `e8m0`/`bfloat16` exports; and `verify_onnx` counts `MatMulIntegerToFloat` alongside
  `QLinearMatMul`, `QLinearConv`, and `MatMulNBits`.
- **Per-example vs. per-batch `LSQ` gradient scaling under `jax.vmap`:** Evaluating an unbatched Meristax module inside
  `jax.vmap(model)(batch)` computes `n_group` per example rather than across `B * n_group`, scaling `LSQ`'s
  $1/\sqrt{N \cdot q_{\max}}$ step-size gradient multiplier by $\sqrt{B}$ relative to weight `LSQ`. *Mitigation:*
  Activation quantizer parameters route to dedicated `quant_act_scale` / `quant_act_zero_point` groups preserving
  `"quant.activation"`, documented in `docs/quantization.md` so callers can set an `auxinax`
  `GroupRule(tag="quant.activation", lr_scale=1 / sqrt(B))` when needed.
- **Multi-host SPMD calibration divergence:** Host callbacks execute per JAX process on local device shards, which would
  produce divergent scales across hosts if finalized locally. *Mitigation:* `calibrate_activations` all-gathers per-site
  `(r_min, r_max, sample_count, nonfinite_count)` across processes via `process_allgather` and reduces global
  `min`/`max`/`sum` before calling `from_range`.
- **>2 GiB export and verification memory/disk bounds:** Constructing a >2 GiB `ModelProto` or writing
  `sess_options.optimized_model_filepath` into RAM-backed `/tmp` causes protobuf errors or OOM. *Mitigation:*
  `export_onnx` recursively sums tensor bytes on `onnx_ir.Model` and streams external data to `output_path.parent`, and
  `verify_onnx` uses path-based `onnx.checker` plus ORT's kilobyte-scale execution profiler JSON instead of
  `optimized_model_filepath`.
- **Min-max outlier sensitivity on Vision Transformers:** Min-max PTQ calibration captures extreme outlier/register
  tokens on `DINOv2`/`DINOv3` and unmasked padding tokens if `fn` feeds padded sequences to projections. *Mitigation:*
  Documented in `docs/quantization.md`, pointing users to `mode="learned"` `LSQ`/`LSQ+` QAT or dynamic per-token
  activations until `05-calibration-and-ptq.md` adds percentile/histogram/`RepQ-ViT` calibrators.

______________________________________________________________________

## Non-Functional Requirements

### Performance, Memory, and Graph-Lowering Budgets

- **Zero inactive attention overhead:** `jax.jit(...).lower(...).as_text("stablehlo")` is string-identical before vs.
  after attention edits across `core.Attention`, `core.CrossAttention`, `PrefixAttention`, `chunked_attention`, and
  `EmbeddingGemma2` `TextAttention`/`VisionAttention` when `act_quant is None`.
- **O(1)-memory batch-reduced calibration:** `_calibration_emit_p` reduces mapped batch axes on-device and transfers
  4×32-bit scalars (16 bytes per per-tensor site, or $O(C)$ per-channel) once per site per batch with constant peak
  device memory across dataset sizes.
- **QLoRA + activation QAT memory and FLOP conservation:** Keeping `_ResolvedLayer` strictly around the inner
  weight-owning projection preserves depth-invariant transient weight memory without recomputing `LoRALinear` adapter
  matmuls during backward.
- **>2 GiB ONNX export and verification bounds:** `export_onnx` streams exports at or above `external_data_threshold`
  (`1_932_735_283` bytes) via `onnx_ir.save` without materializing a `ModelProto`; `verify_onnx` checks external-data
  files by path and profiles fusion via ~KB Chrome-trace JSON files.
- **Lazy-import firewalls and CI worker budget:** `import meristax` and pure-float `mxonnx.export_onnx` leave
  `"lignax" not in sys.modules`; `import meristax.onnx` leaves `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and
  `lignax` unloaded; all offline tests run within `pytest-xdist`'s ~4 GB per-worker budget across existing CI shards.

### Security, Validation, and Artifact Integrity

- **Fail-closed checkpoint validation:** `inspect_checkpoint` and `load_weights` enforce `CheckpointLimits`, validate
  packed/widened shard headers against `"weights"` and `"activations"` manifests before reading tensor payloads, reject
  unknown `config.json["quantization"]` keys and any unmerged `_is_peft_wrapper` or unconverted QAT node on save, and
  bounds-check `StaticQuantizer.zero_point` on host before device placement.
- **Safe file replacement:** Single-file `export_onnx` reuses `meristax._io.atomic_file` (unlinking stale `.onnx.data`);
  external-data exports stage in `output_path.parent` and replace `.onnx.data` before `.onnx` so readers never observe a
  new `.onnx` header pointing to missing or truncated external tensor data.
- **Dual-pass ONNX verification:** `verify_onnx` separates lowering verification (`ORT_DISABLE_ALL` vs. JAX at `1e-4`)
  from ORT optimization drift (`ORT_ENABLE_ALL` with `session.qdq_matmulnbits_accuracy_level="0"` so ORT does not
  downcast activations during 4-bit-weight `MatMulNBits` fusion), asserts zero leaked PRNG/remat ops, and verifies fused
  quantized operator execution when `require_qdq_fusion=True`.

### Compatibility and Rollout

- **Float and weight-only checkpoint compatibility:** Float checkpoints omit `config.json["quantization"]` and remain
  byte-identical to [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md); weight-only checkpoints keep
  `fingerprint == weights_manifest.fingerprint()` identical to
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md).
- **Documentation and contract sync:** Implementation updates affected per-directory `EGM.md` contracts,
  `docs/export.md`, `docs/quantization.md` (including min-max calibration limits, `asymmetry="auto"`, and $\sqrt{B}$
  activation `LSQ` LR scaling), `docs/stability.md`, `docs/designs/SITEMAP.md`, and `AGENTS.md`, verified by
  `docs/finetuning/generate_api_reference.py --check` and `tests/test_docs_snippets.py`.

______________________________________________________________________

## Additional Resources

- Meristax design specifications and guides: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), [docs/export.md](../export.md),
  [docs/quantization.md](../quantization.md), [docs/performance.md](../performance.md), and
  [docs/testing.md](../testing.md).
- Companion repository specifications (external sibling repositories): `lignax` `docs/designs/01-core-spine.md`,
  `auxinax` `docs/designs/01-quantization-routing-and-steps.md`, and `auxinax`
  `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`.
- ONNX operator and runtime references:
  - ONNX `QuantizeLinear` and `DequantizeLinear` (opsets 18, 19, 21, 23, 25: `float8_e8m0fnu` scale with mandatory
    `output_dtype`, `block_size`, `float4_e2m1fn`, `int2`/`uint2`) and ONNX `Conv` / `ConvTranspose` opset 22
    (`bfloat16`).
  - ONNX Runtime `QDQ` fusions (`MatMulIntegerToFloat`, `QLinearMatMul`, `QLinearConv`, `MatMulNBits`), execution
    profiling (`SessionOptions.enable_profiling`), and `session.qdq_matmulnbits_accuracy_level`.
- Reference papers:
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Rouhani et al., *Microscaling Data Formats for Deep Learning (MXFP8/MXFP4)*, 2023
    ([arXiv:2310.10537](https://arxiv.org/abs/2310.10537)).

## Future Improvements

- **Calibration collectors and outlier-resistant PTQ (`05-calibration-and-ptq.md`, planned):** Extends
  `calibrate_activations(..., method=...)` with histogram, percentile, and MSE observers and adds `Conv-BN` folding,
  `SmoothQuant`, `AWQ`, `RepQ-ViT`, `GPTQ`, `AdaRound`, and `CLoQ` without changing `ActQuantized`, `AttentionActQuant`,
  or `config.json["quantization"]`.
- **Low-precision hardware compute wrappers (`06-low-precision-compute.md`, planned):** Reuses
  `meristax.core.layers._apply._call_batched`, introduces backward stochastic rounding on hardware `FP8`, `MXFP8`, and
  `NVFP4`/`MXFP4` `dot_general` wrappers, and populates the reserved `"compute"` key in `config.json["quantization"]`.
- **Live upstream `jax2onnx` `Q/DQ` CI coverage:** Once upstream `jax2onnx` merges the `lignax.*` `PrimitiveLeafPlugin`
  lowerings and dynamic ONNX IR version selection, upgrade `jax2onnx` in `uv.lock` and enable live end-to-end
  `profile="onnx_qdq"` and `profile="ort_cpu"` export tests alongside the offline `ClosedJaxpr` and synthetic
  `onnx.helper` tests.

______________________________________________________________________

## Detailed Implementation Plan

### Cross-Repo Rollout Prerequisites

#### Prerequisite A: `lignax` (`0.1.2` Patch Release, `<0.2.0`)

Consolidated with Auxinax Spec `02`'s `hygiene.py` and `roles.py` additions into one `lignax 0.1.2` patch release,
updated in `../lignax/docs/designs/01-core-spine.md`, verified in `../lignax`, and published to PyPI **before** bumping
`meristax/pyproject.toml` and running `.devenv/profile/bin/uv lock`:

1. **`lignax`: `pyproject.toml`, `src/lignax/hygiene.py`, `src/lignax/roles.py`, `src/lignax/__init__.py`,
   `docs/designs/01-core-spine.md`, & `src/lignax/EGM.md` (Modify):** Bump `version` from `"0.1.1"` to `"0.1.2"` and
   land Auxinax Spec `02`'s consolidated pure-JAX additions (`clip_latent(model, frozen=None, ...)` supporting
   standalone `LearnedQuantizer`, `quantizer_health`, `quantized_codes`, `grid_flip_fraction`, `partition`, `combine`,
   and `decay_mask(decay_latent=...)`), exporting `partition`, `combine`, `quantized_codes`, and `grid_flip_fraction` in
   `lignax.__all__`.
1. **`lignax`: `src/lignax/presets.py` (Modify):** Add full-range 8-bit activation presets `a8_dynamic_per_token`
   (`Channel(reduce_axes=(-1,))`, `range=absmax`), `a8_static_per_tensor` (`Tensor()`, `range=fixed`), and
   `a8_learned_per_tensor` (`Tensor()`, `range=learned()`) to `lignax.presets.__all__`.
1. **`lignax`: `src/lignax/spec.py` (Modify):** Relax `compute_blocked_view` so symbolic dimension expressions
   (`_DimExpr`) are accepted on non-block axes (skipping `shape[pos] == 0` checks on symbolic dimensions), requiring
   concrete positive `int` strictly on block-tiled axes (`Block.axis`, `Block2D.axes`).
1. **`lignax`: `src/lignax/export_ops.py` (Modify):**
   - Update `lowering_context(mode: Literal["default", "plain_onnx", "qdq"] = "default")`, removing `dequantize=` and
     `qdq=` keyword parameters.
   - Register and export in `lignax.export_ops.__all__` both `dequantize_linear_p` (`"lignax.dequantize_linear"`) and
     `quantize_dequantize_linear_p` (`"lignax.quantize_dequantize_linear"`) with static `has_zero_point: bool` (binding
     2 vs. 3 array operands so `None` is never passed to `Primitive.bind`), `def_impl`, `def_abstract_eval` (validating
     non-negative `[0, ndim)` `axis` when not `None`), and `batching.primitive_batchers` returning `(out, x_bdim)` with
     `new_axis = None if axis is None else (axis + 1 if x_bdim <= axis else axis)` for unbatched `scale`/`zero_point`
     and raising `ValueError` on mapped `scale`/`zero_point`.
   - Extend `onnx_lowering_params(encoding, ndim, *, rounding="nearest", is_activation=False, scale_ndim=None)`,
     `_onnx_shapes_match`, and `_prepare_onnx_lowering(..., is_activation=False)`: require
     `scale_dtype in {"float32", "float8_e8m0fnu"}` (`min_opset >= 23` for `e8m0`), support 0D `()` `Tensor()` and
     trailing keepdims `Channel` of rank `scale_ndim <= ndim` (`axis = ndim + neg_kept`, checking concrete `int`
     equality on the kept channel axis while accepting symbolic unreduced axes), and reject narrow-int formats and
     `Block`/`Block2D` when `is_activation=True`.
1. **`lignax`: `src/lignax/qarray.py` (Modify):** In `QArray.dequantize()`, keep the `if self.values.size == 0:` early
   return **before** the `mode == "qdq"` branch; under `mode == "qdq"`, raise `ValueError` if
   `not isinstance(self.values, jax.core.Tracer)` (naming `jax2onnx.StateInput(..., overridable=False)` /
   `meristax.onnx.export_onnx`) or if `_prepare_onnx_lowering` returns `None`, and elide `jax.lax.stop_gradient`.
1. **`lignax`: `src/lignax/quantizer.py` & `src/lignax/lifecycle.py` (Modify):**
   - Emit 0D `()` `scale`/`zero_point` for standalone `Tensor(reduce_axes=None)` `StaticQuantizer` and
     `LearnedQuantizer`; expose zero-inclusive `StaticQuantizer.from_range(r_min, r_max, spec)` and
     `LearnedQuantizer.from_range(r_min, r_max, spec)` (with degenerate `r_min == r_max == 0` fallback scale
     `spec.range.zero_init_scale / qmax` when `isinstance(spec.range, Learned)` else `1.0`, floored by `spec.eps`).
   - Make `LearnedQuantizer.__call__` symbolic-dimension safe, add `*, n_group: int | None = None` (validating positive
     concrete `int`), and raise fail-closed `ValueError` under `mode == "qdq"` on ineligible `StaticQuantizer`,
     `DynamicQuantizer`, and `LearnedQuantizer`.
   - Extend `lignax.convert(tree)` to freeze standalone `LearnedQuantizer -> StaticQuantizer` (`range=lignax.fixed`,
     preserving `"nearest"` / `"floor"`, raising `ValueError` on `rounding == "stochastic"`).

### Incremental Delivery Sequence

Work inside `meristax` lands in four buildable, independently testable increments:

1. **Core containers, tags, one-sided hooks, predicate rename sync, and scoped XLA attention sites:** `pyproject.toml`,
   `uv.lock`, `.gitlab-ci.yml` (line 95 `lignax == "0.1.2"`), `src/meristax/core/tags.py`,
   `docs/finetuning/api/selectors-tags.md` (regenerated), `src/meristax/core/layers/_quantize.py`,
   `src/meristax/core/layers/_apply.py`, `src/meristax/core/layers/activation.py`, `src/meristax/core/layers/ffn.py`,
   `src/meristax/core/layers/attention.py`, `src/meristax/core/layers/__init__.py`, `src/meristax/core/_quantize.py`,
   `has_unwrapped_quantized_weights` call-site rename across `src/meristax/finetune/feature_extraction.py`,
   `src/meristax/quantize/_resolve.py`, and `models/export_embeddinggemma2_onnx.py`, plus
   `src/meristax/vision/layers/attention.py`, `src/meristax/vision/layers/convolution.py`,
   `src/meristax/vision/_encoder_identity.py`, `src/meristax/multimodal/models/embeddinggemma2/text.py`,
   `src/meristax/multimodal/models/embeddinggemma2/vision.py`, and
   `src/meristax/multimodal/models/embeddinggemma2/audio.py`.
1. **Fine-tuning, PEFT, parameter accounting, and `call_resolved` integration:** `src/meristax/finetune/labels.py`,
   `src/meristax/finetune/regularization.py`, `src/meristax/finetune/selectors.py`,
   `src/meristax/finetune/inspection.py`, `src/meristax/finetune/surgery.py`, `src/meristax/finetune/heads.py`,
   `src/meristax/finetune/serialization.py`, `src/meristax/finetune/peft/_common.py`,
   `src/meristax/finetune/peft/_compat.py`, `src/meristax/finetune/peft/adapters.py`,
   `src/meristax/finetune/peft/prefix.py`, `src/meristax/finetune/peft/prompts.py`,
   `src/meristax/finetune/peft/lora.py`, and `src/meristax/quantize/_resolve.py` (`_ResolvedLayer._call_batched` and
   `ActQuantized.layer` recursion).
1. **Activation planning, batch-reduced streaming calibration, and symmetric `safetensors` checkpoints:**
   `src/meristax/quantize/_plan.py`, `src/meristax/quantize/_act_plan.py`, `src/meristax/quantize/_calibrate.py`,
   `src/meristax/quantize/_loftq.py`, `src/meristax/quantize/__init__.py`, and `src/meristax/serialization.py`.
1. **Lazy `meristax.onnx` (`mxonnx`) package, `EmbeddingGemma2` CLI migration, docs, CI, and `EGM.md` contracts:**
   `src/meristax/onnx/_profiles.py`, `src/meristax/onnx/_export.py`, `src/meristax/onnx/_verify.py`,
   `src/meristax/onnx/__init__.py`, `src/meristax/onnx/EGM.md`, `models/export_embeddinggemma2_onnx.py`,
   `.gitlab-ci.yml` (line 96 `test_onnx_quantized.py` ignore), affected `EGM.md` contracts, user documentation, and test
   suites.

### Target Files to Create/Modify in `meristax`

1. **`pyproject.toml` (Modify), `uv.lock` (Modify), & `.gitlab-ci.yml` (Modify)**
   - **Type / Scope:** Dependencies, optional extras, dev group, `ty` configuration, lockfile, and CI minimum-dep job.
   - **Proposed Changes:** Bump `"lignax>=0.1.2,<0.2.0"` in `[project.dependencies]`; add
     `onnx = ["jax2onnx>=0.19.0", "onnx>=1.20.0", "onnx-ir>=1.1.0"]` to `[project.optional-dependencies]` (omitting CPU
     `onnxruntime`); add `"onnx>=1.20.0"` and `"onnx-ir>=1.1.0"` to `[dependency-groups].dev`; add `"jax2onnx.**"`,
     `"onnx.**"`, `"onnx_ir.**"`, `"onnxruntime.**"` to `[tool.ty.analysis].allowed-unresolved-imports`; relock with
     `.devenv/profile/bin/uv lock`. In `.gitlab-ci.yml` (`test:minimum-dependencies`), update line 95 to
     `assert m.version("lignax") == "0.1.2"` and add `--ignore=tests/interop/test_onnx_quantized.py` alongside
     `--ignore=tests/interop/test_onnx_export.py` at line 96.
1. **`src/meristax/core/tags.py` (Modify)**
   - **Type / Scope:** Canonical tag registry.
   - **Proposed Changes:** Add `"quant.activation"`, `"quant.activation.input"`, `"quant.activation.q"`,
     `"quant.activation.k"`, `"quant.activation.v"`, and `"quant.activation.probs"` to `CANONICAL_TAGS`.
1. **`src/meristax/core/layers/_quantize.py` (Create)**
   - **Type / Scope:** `lignax`-free activation quantization containers and invocation helper.
   - **Proposed Changes:** Define 2-field `ActQuantized(eqx.Module)` (`_is_act_quant_wrapper = True`, `layer`,
     `quantizer = tagged("quant.activation", "quant.activation.input")`, rejecting `quantizer=None`, nested
     `ActQuantized`, and `getattr(getattr(quantizer, "spec", None), "rounding", None) == "stochastic"`,
     `@property def _needs_key`, `__getattr__` delegating strictly static Equinox dataclass fields from
     `meristax.core.layers._apply._unwrap_layer(self)` so dynamic array leaves such as `.weight`/`.bias` are never
     forwarded, `_call_batched(self, x, *, key=None, inference=None, site=0, flatten_leading=False)`, and `__call__`)
     and 4-field `AttentionActQuant(eqx.Module)` (`_is_attention_act_quant = True`, `q`/`k`/`v`/`probs` declared with
     `tagged("quant.activation", "quant.activation.<site>", default=None)`, rejecting all-`None` and
     `rounding == "stochastic"`). Define `_apply_act_quant(quantizer, x, *, n_group=None, valid_mask=None)` dispatching
     calibration probes (`getattr(quantizer, "_is_calibration_probe", False)` receiving `valid_mask`),
     `LearnedQuantizer`
     (`type(quantizer).__module__.startswith("lignax.") and type(quantizer).__name__ == "LearnedQuantizer"` receiving
     `n_group` when `n_group is not None`), and standard callable quantizers without importing `lignax`.
1. **`src/meristax/core/layers/_apply.py` (Modify)**
   - **Type / Scope:** Vector-module dispatch utilities (already exports shared `_unwrap_layer` traversing `.base` and
     `.layer`).
   - **Proposed Changes:** At the top of `_apply_linear` and `_apply_module_last_dim`, check
     `batched = getattr(module, "_call_batched", None)` when `getattr(module, "_is_batched_dispatch", True)` is truthy,
     returning `batched(x, key=key, inference=inference, site=site, flatten_leading=False)` (in `_apply_linear`) or
     `batched(x, key=key, inference=inference, site=site, flatten_leading=True)` (in `_apply_module_last_dim`).
1. **`src/meristax/core/layers/activation.py` (Modify) & `src/meristax/core/layers/ffn.py` (Modify)**
   - **Type / Scope:** Core activation registry one-sided metadata and `Mlp` one-sided hook.
   - **Proposed Changes:**
     - `activation.py`: Add `one_sided: bool = False` keyword argument to `register_act` (recording one-sided callables
       in `_ONE_SIDED_ACTS`) and expose `is_one_sided_activation(fn)` unwrapping `eqx.nn.Lambda` and
       `functools.partial`, matching `_ONE_SIDED_ACTS` plus built-in one-sided functions (`meristax.core.ops.softmax`
       and `jax.nn.{relu, relu6, gelu, silu, swish, elu, celu, selu, softplus, hard_swish, sigmoid, hard_sigmoid}`),
       returning `False` on `partial(jax.nn.elu, alpha=...)` or `partial(jax.nn.celu, alpha=...)` whenever
       `alpha > 1.0`.
     - `ffn.py`: Implement `Mlp._one_sided_input_children(self) -> tuple[str, ...]` returning `("fc2",)` when
       `isinstance(self.norm, eqx.nn.Identity)` and `is_one_sided_activation(self.act_layer)`, else `()`.
1. **`src/meristax/core/layers/attention.py` (Modify) & `src/meristax/core/layers/__init__.py` (Modify)**
   - **Type / Scope:** Scoped unfused XLA SDPA helper, `Attention`/`CrossAttention`/`chunked_attention` sites, and
     exports.
   - **Proposed Changes:**
     - Extract `_unfused_dot_product_attention` shared strictly by `Attention`, `CrossAttention`, and `PrefixAttention`:
       preserve caller-exact `/ jnp.sqrt(head_dim)` division, ellipsis vs. 3D einsum subscripts,
       `preferred_element_type`, `out_dtype`, and zero extra ops when `bias`, `attn_drop`, and `act_quant` are `None` so
       lowered StableHLO is string-identical. Declare `act_quant: AttentionActQuant | None` (`self.act_quant = None` in
       `__init__`) on `Attention` and `CrossAttention`.
     - Extend `chunked_attention(..., act_quant: AttentionActQuant | None = None)`: quantize `q`/`k`/`v` once outside
       `jax.lax.map`; reshape 5D GQA `weights` `(batch, kv_heads, groups, chunk_q, key_len)` to 4D
       `(batch, q_heads, chunk_q, key_len)` around `_apply_act_quant(act_quant.probs, ...)` and back to 5D; map chunk
       indices for `q_idx < query_len` tail-padding masks **only** when
       `act_quant is not None and act_quant.probs is not None and pad_q > 0` (leaving `act_quant is None` StableHLO
       unchanged); pass concrete `n_group = (batch * q_heads * query_len * key_len) // raw_scale.size` (raising
       `ValueError` on symbolic dims); and reject `DynamicQuantizer(Tensor())` or query-axis-varying static/learned
       quantizers on `probs`.
     - Raise `ValueError` naming `with_attention_implementation(model, "xla")` in `with_attention_implementation` and at
       forward time when `implementation == "cudnn"` and `act_quant is not None`.
     - Re-export `ActQuantized` and `AttentionActQuant` from `meristax.core.layers`.
1. **`src/meristax/core/_quantize.py` (Modify)**
   - **Type / Scope:** Shared lazy quantization predicates, tagger adapter, counting, and structural/value hashing.
   - **Proposed Changes:**
     - Add `is_act_quant_wrapper`, `is_attention_act_quant`, `is_activation_quantizer`, `is_static_quantizer`,
       `is_learned_quantizer`, `is_dynamic_quantizer`, `has_quantized_weights` (matching
       `is_quantized_weight(x) or is_fixed_code_weight(x)`), and `has_quantized_activations`; update
       `has_quantized_nodes` to `has_quantized_weights(tree) or has_quantized_activations(tree)` (short-circuiting
       `lignax` checks when `"lignax" not in sys.modules`), and rename `has_unwrapped_quantized_nodes` to
       `has_unwrapped_quantized_weights`.
     - Update `logical_owner_slot` and `evaluate_tagger`: strip `_is_act_quant_wrapper`'s `"layer"` path segment on both
       quantized weights and float weights (even when `logical_owner_slot` returns `None`) before invoking
       `canonical_tags_for_path` or custom taggers; for any leaf inside `is_activation_quantizer`, strip `"weight"`,
       `"bias"`, `"attention.*"`, `"block.attention.*"`, `"mlp.*"`, and `"block.mlp.*"` while preserving block-depth,
       `"head"`, `"multimodal.*"`, and `"quant.*"` tags.
     - Update `logical_param_count`, `canonical_quantized_bytes`, and structural-only `extract_quantization_fingerprint`
       to treat standalone activation quantizers as `is_leaf` nodes using header
       `{"kind": "activation_quantizer", "quantizer": type(node).__name__, "spec": node.spec.to_dict(), "leaves": [[rel_path, shape, dtype_str], ...]}`
       (appending child array byte chunks in `tree_leaves_with_path` order strictly in `canonical_quantized_bytes` when
       `include_values=True`, and keeping `extract_quantization_fingerprint` purely structural with zero tensor values).
1. **`src/meristax/vision/layers/attention.py` (Modify), `src/meristax/vision/layers/convolution.py` (Modify), &
   `src/meristax/vision/_encoder_identity.py` (Modify)**
   - **Type / Scope:** Vision `MaskedKeyAttention` zero-probe, `ConvNeXtBlock` one-sided hook, and PMT cache digest.
   - **Proposed Changes:**
     - In `MaskedKeyAttention._project_qkv`, strip **only** `is_act_quant_wrapper` before running the `jnp.zeros` bias
       probe (preserving `_ResolvedLayer` around `DoRALinear` under `QDoRA + A`), while unwrapping both
       `is_act_quant_wrapper` and `is_resolution_wrapper` for `hasattr(inner, "base")` and `_without_key_bias`.
     - Implement `ConvNeXtBlock._one_sided_input_children(self) -> tuple[str, ...]` returning `("pwconv2",)` when
       `isinstance(self.grn, eqx.nn.Identity)` and `is_one_sided_activation(self.act)` (imported from
       `meristax.core.layers.activation`), else `()`.
     - Treat standalone activation quantizers as `is_leaf` nodes in `encoder_array_digest` via
       `canonical_quantized_bytes`.
1. **`src/meristax/multimodal/models/embeddinggemma2/text.py` (Modify),
   `src/meristax/multimodal/models/embeddinggemma2/vision.py` (Modify), &
   `src/meristax/multimodal/models/embeddinggemma2/audio.py` (Modify)**
   - **Type / Scope:** `EmbeddingGemma2` text/vision attention sites and audio `ClippableLinear` / one-sided hooks.
   - **Proposed Changes:**
     - `text.py`: Declare `act_quant: AttentionActQuant | None` on `TextAttention` (`self.act_quant = None` in
       `__init__`), forward it to `chunked_attention`, and call `_apply_act_quant` directly at the 4 sites in
       `_block_local_sliding_attention` (quantizing `q`/`k`/`v` before `k_pad`/`v_pad`, intersecting `q_idx < seq_len`
       when `pad_right > 0`, passing concrete `n_group = (q_heads * seq_len * win_len) // raw_scale.size`, rejecting
       dynamic `Tensor()` or query-axis-varying scales on `probs`, and preserving string-identical StableHLO when
       `act_quant is None`).
     - `vision.py`: Declare `act_quant: AttentionActQuant | None` on `VisionAttention` (`self.act_quant = None`), reject
       `cudnn` + active `act_quant`, and forward `act_quant` to `chunked_attention`.
     - `audio.py`: Declare `_act_quant_target_attr: ClassVar[str] = "linear"` and
       `_call_batched(self, x, *, key=None, inference=None, site=0, flatten_leading=False)` on `ClippableLinear`
       (clipping inputs, dispatching `self.linear` via `_apply_module_last_dim` / `_apply_linear`, and clipping
       outputs), and implement `_one_sided_input_children` on `AudioFeedForward` (`("fc2",)`) and `AudioLightConv1d`
       (`("linear_end",)`).
1. **`src/meristax/finetune/labels.py` (Modify), `src/meristax/finetune/regularization.py` (Modify),
   `src/meristax/finetune/selectors.py` (Modify), `src/meristax/finetune/inspection.py` (Modify),
   `src/meristax/finetune/surgery.py` (Modify), `src/meristax/finetune/heads.py` (Modify),
   `src/meristax/finetune/feature_extraction.py` (Modify), & `src/meristax/finetune/serialization.py` (Modify)**
   - **Type / Scope:** Fine-tuning optimizer routing, regularizers, selectors, heads, accounting, and delta bundles.
   - **Proposed Changes:**
     - `labels.py`: Return `"quant_act_scale"` when `{"quant.scale", "quant.activation"} <= info.tags` and
       `"quant_act_zero_point"` when `{"quant.zero_point", "quant.activation"} <= info.tags`.
     - `regularization.py`: Exclude `"quant.scale"` and `"quant.zero_point"` in `_trainable_entries` (covering
       `l2_sp_loss`, `ewc_loss`, `adapter_norm_loss`, and `task_vector_norm_loss`) and in `mixout_tree` via
       `core.parameters._leaf_tags` using `resolve_tagger(tree, tagger) or canonical_tags_for_path`.
     - `selectors.py`: Strip `_is_act_quant_wrapper`'s `"layer"` segment in `_pattern_paths_for_info`.
     - `inspection.py`: Return `0` in `_frozen_param_count` for frozen standalone `StaticQuantizer` leaves and
       standalone `LearnedQuantizer.base_scale`.
     - `surgery.py`: Collapse `ActQuantized` child paths (`*.layer.*`, `*.quantizer.*`) to the enclosing head slot in
       `_resolve_single_module_path` and unwrap via `core.layers._apply._unwrap_layer` in `_head_layer`.
     - `heads.py`: Add one shared field-free `_BatchedQuantHeadMixin` (`@property def _is_batched_dispatch` returning
       `has_quantized_activations(self)`, `_call_batched` folding `site_key(key, site, inference=inference)` and
       forwarding `flatten_leading` to inner projections) on `LinearHead`, `LayerNormReadoutHead`, `MultiLabelHead`,
       `MLPHead`, `ProjectionHead`, `ContrastiveProjectionHead`, `CTCHead`, and `DenseFeatureAdapter` (omitting
       `IdentityHead` and 2D-only `AttentionPoolingClassifierHead`, leaving pure-float head traces and PRNG splits
       unchanged).
     - `feature_extraction.py`: Rename `has_unwrapped_quantized_nodes` -> `has_unwrapped_quantized_weights` in Increment
       1 so float-weight activation-quantized models execute directly.
     - `serialization.py`: Check `has_quantized_weights(base_model)` for `_is_mergeable`, reject unconverted
       `LearnedQuantizer` in `save_delta` (`ValueError` naming `lignax.convert`), and include `StaticQuantizer` array
       children alongside `QArray` in `_dtype_summary` and `_unselected_check_leaves`.
1. **`src/meristax/finetune/peft/_common.py` (Modify), `src/meristax/finetune/peft/_compat.py` (Modify),
   `src/meristax/finetune/peft/adapters.py` (Modify), `src/meristax/finetune/peft/prefix.py` (Modify),
   `src/meristax/finetune/peft/prompts.py` (Modify), & `src/meristax/finetune/peft/lora.py` (Modify)**
   - **Type / Scope:** PEFT target discovery, hashing, adapter block paths, `PrefixAttention`, visual prompts, and
     EVA/AdaLoRA `ActQuantized` path normalization.
   - **Proposed Changes:** Skip standalone quantizer leaves in `resolve_module_targets` (`_common.py`); treat standalone
     activation quantizers as `is_leaf` in `hash_inexact_pytree` via `canonical_quantized_bytes` (`_compat.py`); strip
     `_is_act_quant_wrapper`'s `"layer"` segment in `_block_path` fallback (`adapters.py`); delegate XLA SDPA in
     `PrefixAttention` to `_unfused_dot_product_attention` preserving `jnp.promote_types(..., jnp.float32)`, rejecting
     `cudnn` + active `self.base.act_quant`, and unwrapping via `core.layers._apply._unwrap_layer` /
     `_layer_compute_dtype` (`prefix.py`); use `_unwrap_layer(proj)` in `_patch_fan_in` (`prompts.py`); strip trailing
     `_is_act_quant_wrapper` `"layer"` segments when matching `activation_artifacts` / `logical_parameter_ids` in
     `apply_eva_lora` and when recording `AdaLoRAMetadata.logical_id` in `apply_adalora` (`lora.py`). (`strip_lora`,
     `merge_lora`, and `merge_peft` already traverse `ActQuantized.layer` via `peft/base.py` without modifying
     `merge.py`.)
1. **`src/meristax/quantize/_plan.py` (Modify), `src/meristax/quantize/_act_plan.py` (Create),
   `src/meristax/quantize/_calibrate.py` (Create), `src/meristax/quantize/_resolve.py` (Modify),
   `src/meristax/quantize/_loftq.py` (Modify), & `src/meristax/quantize/__init__.py` (Modify)**
   - **Type / Scope:** Activation planning, batch-reduced calibration, `call_resolved`, LoftQ guards, and exports.
   - **Proposed Changes:**
     - `_plan.py`, `_act_plan.py`, `_loftq.py`: Share `_is_excluded_by_tags`, `_escape_lignax_path`, and `TargetSpec`
       helpers; guard `weight_plan` and `apply_loftq` (raising `ValueError` on stale pre-`ActQuantized` `QuantPlan`
       paths) on `has_quantized_weights(model)`. Define frozen dataclasses
       `ActivationSite(path: str, kind: Literal["input", "q", "k", "v", "probs"], spec: lignax.QSpec, asymmetry_reason: str)`,
       `ActivationPlan(sites: tuple[ActivationSite, ...], asymmetry: Literal["auto", "from_spec", "symmetric_only"])`,
       and `ActivationPlanReport(matched: tuple[ActivationSite, ...], skipped: tuple[tuple[str, str], ...])`, plus
       `activation_plan` (descending through block/attention/root PEFT wrappers and wrapping only projection-level PEFT
       wrappers where `is_peft_wrapper(node) and isinstance(_unwrap_layer(node), (eqx.nn.Linear, eqx.nn.Conv))`,
       `include_embeddings=False`, `Conv` granularity adaptation, deterministic `spec.range` rewriting on symmetry
       flips, `_act_quant_target_attr` unwrapping, and `_one_sided_input_children` inspection), `explain_activations`,
       `prepare_activations`, and `strip_activations`.
     - `_calibrate.py`: Define `_calibration_emit_p` (public-API `_DEBUG_EFFECTS`, on-device `vmap` min/max/sum/sum
       batcher scaling unmapped counts by mapped batch size `B`, `mlir.lower_fun` lowering closing over `site_id` on
       host), `_CalibrationProbe` (per-channel `sample_count` shape matching), frozen
       `SiteCalibrationStats(path: str, observed: bool, sample_count: int, min_val: float | list[float] | None, max_val: float | list[float] | None, scale: float | list[float] | None, zero_point: int | list[int] | None, eps_clamped: bool)`,
       frozen
       `CalibrationReport(mode: Literal["static", "learned"], method: Literal["minmax"], batches_processed: int, sites: tuple[SiteCalibrationStats, ...])`
       with `.to_dict() -> dict[str, Any]`, and
       `calibrate_activations(..., mode="static", method="minmax", allow_unobserved=False)` with active multi-host
       `process_allgather` reduction, caller-managed JIT, `inference=True` hints, and `from_range` construction.
     - `_resolve.py`: In Increment 1, update `has_unwrapped_quantized_nodes` -> `has_unwrapped_quantized_weights` at
       lines 17, 88, 156 and switch line 163's `stashed` check to `has_unwrapped_quantized_weights(stashed)`; in
       Increment 2, add `_ResolvedLayer._call_batched` (forwarding `flatten_leading` inside
       `jax.checkpoint(..., policy=save_only_these_names(REMAT_SAVE_NAME))`), delegate static Equinox dataclass fields
       in `_ResolvedLayer.__getattr__` via `core.layers._apply._unwrap_layer(self)`, and recurse through
       `ActQuantized.layer` in `_stash_selected_projections`.
     - `__init__.py`: Export
       `__all__ = ["ActivationPlan", "ActivationPlanReport", "ActivationSite", "CalibrationReport", "SiteCalibrationStats", "activation_plan", "apply_loftq", "calibrate_activations", "call_resolved", "explain_activations", "freeze_codes", "prepare_activations", "prepare_fixed_codes", "strip_activations", "weight_plan"]`.
1. **`src/meristax/serialization.py` (Modify)**
   - **Type / Scope:** Symmetric `"weights"` & `"activations"` `safetensors` checkpoint I/O.
   - **Proposed Changes:** Own `"activations"` manifest extraction and validation (`{"kind": "dynamic", "spec": ...}`
     omitting `"scale_shape"`, or `{"kind": "static", "spec": ..., "scale_shape": [...]}`), section SHA-256 fingerprint
     over `canonical_json({"schema_version": 1, "entries": entries})`, and top-level `fingerprint` preserving
     `weights_manifest.fingerprint()` on weight-only checkpoints and hashing `canonical_json(sorted_section_pairs)`
     otherwise. Relax `_prepare_quantized_save` to accept non-empty `"weights"` *or* `"activations"`, reject unconverted
     `LearnedQuantizer` and any `_is_peft_wrapper` inside `has_quantized_nodes(model)`, reuse existing
     `_WidenedZeroPointProxy` / `_QuantChildCodec` / `_decode_quant_host` on `StaticQuantizer.zero_point`, enforce
     unpacked `CheckpointLimits` before reading tensor payloads, add `StaticQuantizer` leaf names to both
     `skip_dtype_cast` and `exact_dtype_names`, and in Pass A reconstruct `ActQuantized` / `AttentionActQuant` (failing
     closed on `load_weights` pre-wrapped template mismatches; under `ignore_mismatched_head=True`, skip wrapping
     mismatched top-level/composite head projections in `from_pretrained` and unwrap `ActQuantized -> node.layer` in
     `load_weights` before pruning orphaned keys).
1. **`src/meristax/onnx/_profiles.py` (Create), `src/meristax/onnx/_export.py` (Create), `src/meristax/onnx/_verify.py`
   (Create), `src/meristax/onnx/__init__.py` (Create), & `models/export_embeddinggemma2_onnx.py` (Modify)**
   - **Type / Scope:** Lazy `meristax.onnx` (`mxonnx`) package and `EmbeddingGemma2` export CLI migration.
   - **Proposed Changes:**
     - `_profiles.py`: Define `OnnxProfileName = Literal["plain_onnx", "onnx_qdq", "ort_cpu"]`, frozen
       `OnnxProfileIssue(path: str, code: str, message: str, required_opset: int | None = None)`, frozen
       `OnnxProfileReport(ok: bool, profile: OnnxProfileName, opset: int, required_opset: int | None, issues: tuple[OnnxProfileIssue, ...])`
       with `.raise_for_issues() -> None` raising `ValueError`, and
       `validate_onnx_profile(model, profile="onnx_qdq", *, opset=21, allow_unconverted=False)` using
       `logical_weight_dtype` for `Conv-22` `bfloat16` and `scale_ndim` for offline `Channel` checks.
     - `_export.py`: Implement `export_onnx`: call `jax2onnx.plugins.plugin_system.import_all_plugins()` before checking
       `PLUGIN_REGISTRY`, resolve `profile="auto"` to `"onnx_qdq"` only when quantized nodes exist, pass `"onnx_qdq"`
       validation, and both `lignax.*` primitives are in `PLUGIN_REGISTRY` (else `"plain_onnx"`; explicit
       `"onnx_qdq"`/`"ort_cpu"` fails closed), wrap `fn(model, *inputs)` via `jax.tree_util.Partial` (lifting
       deduplicated non-empty `QArray.values` as `mx_q_<idx>` `StateInput(..., overridable=False)` with
       `allow_unused_state=True`), stamp canonical `meristax.*` `metadata_props`
       (`extract_quantization_fingerprint(model, include_compute_dtype=False)`), recursively sum constant tensor bytes
       across initializers/`Constant` attributes/subgraphs/functions, write single-file exports via
       `meristax._io.atomic_file` (unlinking stale `.onnx.data`), and stage crash-ordered `.onnx.data` -> `.onnx`
       external-data writes. Gate all `lignax` imports on `has_quantized_nodes(model)`.
     - `_verify.py`: Define frozen
       `OutputDiffStats(output_name: str, max_abs_diff: float, max_rel_diff: float, mean_abs_diff: float, rmse: float, cosine_similarity: float)`,
       frozen
       `OnnxVerificationReport(profile: str, opset: int, batches_tested: int, raw_qdq_ops: dict[str, int], fused_quant_ops: dict[str, int], remaining_qdq_ops: dict[str, int], opt_off_vs_jax: tuple[OutputDiffStats, ...], opt_on_vs_opt_off: tuple[OutputDiffStats, ...])`,
       and `verify_onnx(onnx_model_or_path, model: eqx.Module, fn, sample_batches, ...)` running path-based
       `onnx.checker.check_model`, `UserWarning` on `< 2` batches with symbolic `"B"`, leaked-PRNG/remat checks,
       `fn(core._quantize.resolve_unwrapped(model), *batch)` (no `meristax.quantize` or eager `lignax` import), Pass A
       (`1e-4`) vs. Pass B (`1e-2` quantized / `1e-4` float, pinning `session.qdq_matmulnbits_accuracy_level="0"`), ORT
       `enable_profiling=True` JSON telemetry (`fused_quant_ops` and `remaining_qdq_ops`, unlinking the trace in
       `finally`), raising `ValueError` on failed tolerances, leaked ops, or `require_qdq_fusion=True` with zero fused
       ops.
     - `__init__.py`: Lazy PEP 562 `__getattr__` facade exporting
       `__all__ = ("OnnxProfileIssue", "OnnxProfileName", "OnnxProfileReport", "OnnxVerificationReport", "OutputDiffStats", "export_onnx", "validate_onnx_profile", "verify_onnx")`
       leaving `jax2onnx`, `onnx`, `onnx_ir`, `onnxruntime`, and `lignax` unloaded on `import meristax.onnx`.
     - `models/export_embeddinggemma2_onnx.py`: Update `has_unwrapped_quantized_weights` in Increment 1; in Increment 4
       migrate onto `mxonnx.{validate_onnx_profile, export_onnx, verify_onnx}`, preserve
       `validate_exportable_model(model, *, profile="plain_onnx", opset=18)` (delegating to `validate_onnx_profile` plus
       opset-18 float32 checks for existing `test_cli.py` / `test_onnx_export.py` callers), default CLI
       `--profile "auto"` and `--opset 18`, and pass `dtype=None` in `_load_model_for_export` when
       `inspect_checkpoint(...).quantization is not None` (`dtype=jnp.float32` on float checkpoints).
1. **Per-Directory `EGM.md` Contracts & User Documentation:** `src/meristax/onnx/EGM.md` (Create), `src/meristax/EGM.md`
   (Modify), `src/meristax/core/EGM.md` (Modify), `src/meristax/core/layers/EGM.md` (Modify),
   `src/meristax/quantize/EGM.md` (Modify), `src/meristax/finetune/EGM.md` (Modify), `src/meristax/finetune/peft/EGM.md`
   (Modify), `src/meristax/vision/EGM.md` (Modify), `src/meristax/vision/layers/EGM.md` (Modify),
   `src/meristax/multimodal/models/embeddinggemma2/EGM.md` (Modify), `docs/finetuning/api/selectors-tags.md` (Modify —
   regenerated via `docs/finetuning/generate_api_reference.py`), `docs/export.md` (Modify), `docs/quantization.md`
   (Modify), `docs/stability.md` (Modify), `docs/designs/SITEMAP.md` (Modify), & `AGENTS.md` (Modify)
   - **Type / Scope:** Architecture contracts, API reference, and executable user guides.
   - **Proposed Changes:** Document `meristax.onnx`, `ActQuantized`/`AttentionActQuant`, `_call_batched`,
     `is_one_sided_activation` / `_one_sided_input_children`, `calibrate_activations`, symmetric `"activations"`
     checkpoint schema, min-max ViT calibration limits, and $\sqrt{B}$ activation `LSQ` LR scaling; tag every `mxonnx`
     Markdown code fence with `docs-test:requires=jax2onnx,onnx,onnx_ir` (plus `onnxruntime` for `verify_onnx`).
1. **Test Suites:** `tests/quantize/test_activation_quantization.py` (Create), `tests/quantize/test_calibration.py`
   (Create), `tests/quantize/test_peft.py` (Modify), `tests/quantize/test_tags_and_groups.py` (Modify),
   `tests/quantize/test_quantized_checkpoints.py` (Modify), `tests/quantize/test_call_resolved.py` (Modify),
   `tests/interop/test_onnx_quantized.py` (Create), `tests/interop/test_onnx_export.py` (Modify),
   `tests/conversion/test_cli.py` (Modify), & `tests/test_distribution.py` (Modify)
   - **Type / Scope:** Offline unit, numerical-parity, checkpoint, CLI, distribution, and ONNX interop test suites.
   - **Proposed Changes:**
     - `tests/quantize/test_activation_quantization.py`: Container validation, `rounding="stochastic"` rejection,
       `_call_batched` `flatten_leading` parity, StableHLO string equality when `act_quant is None`, 5D GQA
       `chunked_attention` `probs` reshape, `cudnn` fail-fast, `EmbeddingGemma2` `L > 1280` sliding parity, chunked vs.
       unchunked `LSQ` `n_group` analytical gradient parity, `Conv` granularity adaptation, `QSpec` range rewriting and
       `is_one_sided_activation` (including `softmax` and `elu(alpha > 1.0)`) / `_one_sided_input_children` truth table,
       `strip_activations`.
     - `tests/quantize/test_calibration.py`: `_calibration_emit_p` batch-reduction callback count = 1 per site per batch
       under `jit` + nested `vmap` + `checkpoint` + `DEQBlock`, per-channel empty-slice rejection, padded tail-row
       `probs` masking, multi-host reduction helper, `allow_unobserved`, `NaN`/`Inf` fail-closed errors,
       `CalibrationReport.to_dict()`.
     - `tests/quantize/test_peft.py`, `test_tags_and_groups.py`, `test_quantized_checkpoints.py`,
       `test_call_resolved.py`: Bidirectional `W <-> A` and `PEFT <-> A` order-invariance across all 15 first-stage PEFT
       `apply_*` methods (including block/root PEFT wrappers, `apply_eva_lora`, `apply_adalora`, `adapters._block_path`,
       `strip_lora`/`merge_lora`/`merge_peft`, and `QLoRA + A`
       `convert -> strip_lora -> save_model + save_delta -> load_delta`), `QDoRA + A` `MaskedKeyAttention` zero-probe,
       the 7 non-identity vector readout heads + `DenseFeatureAdapter` (including pure-float non-interference and
       `PromptedModel` `site_key` disambiguation), `PrefixAttention` `float64` & `cudnn` guard, `prepare_fixed_codes`
       and `utils.cost_analysis` on `ActQuantized` models, `evaluate_tagger` float-weight `.layer` stripping and
       projection-tag removal on `ActQuantized.quantizer`, `quant_act_scale`/`quant_act_zero_point` tag preservation,
       regularizer exclusions (`l2_sp_loss`, `ewc_loss`, `adapter_norm_loss`, `task_vector_norm_loss`, `mixout_tree`),
       `TrainableReport` conservation, symmetric activation-only/zero-leaf/joint `W+A` checkpoints with
       `dtype=jnp.bfloat16`, `exact_dtype_names`, and `from_pretrained` / `load_weights` `ignore_mismatched_head=True`,
       and float-weight PEFT rejection on activation-quantized `save_model`.
     - `tests/interop/test_onnx_quantized.py` (gating optional imports via `pytest.importorskip`),
       `tests/interop/test_onnx_export.py`, `tests/conversion/test_cli.py`, `tests/test_distribution.py`: Subprocess
       lazy-import firewalls (including `"meristax.onnx"` in `test_distribution.py` clean-wheel smoke checks and
       pure-float `verify_onnx` `"lignax" not in sys.modules`); `validate_onnx_profile` with `allow_unconverted=False`
       and `True`; `profile="auto"` fallback after `import_all_plugins()` and explicit fail-closed errors; recursive
       byte counting and external-data staging; `ClosedJaxpr` `Q/DQ` primitive equation verification under `StateInput`,
       symbolic `"B"`, and `jax.vmap` with zero constant-folding; synthetic `onnx.helper` `Q/DQ` `MatMulIntegerToFloat`
       and `MatMulNBits` `verify_onnx` profiler telemetry and dual-pass tolerances; and `export_embeddinggemma2_onnx.py`
       `--profile`/`--opset`/`validate_exportable_model`/quantized-checkpoint CLI tests.

### Verification Plan

- **Prerequisite `lignax v0.1.2` verification (in `../lignax`, prior to PyPI publish and `meristax` relock):**
  - `devenv shell -- uv run pytest -q`
  - `devenv shell -- uv run ruff check src tests && devenv shell -- uv run ruff format --check src tests`
  - `devenv shell -- uv run ty check src`
- **Meristax focused and full offline test suites:**
  - `devenv shell -- uv run pytest tests/quantize/ tests/interop/ tests/conversion/test_cli.py tests/test_docs_snippets.py -n 0 -q`
  - `devenv shell -- uv run pytest -q`
- **Lint, formatting, type checking, CI shard validation, and API docs sync:**
  - `devenv shell -- uv run ruff check src tests examples models`
  - `devenv shell -- uv run ruff format --check src tests examples models`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run python tests/ci_shards.py validate`
  - `devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check`
- **Behavioral and numerical acceptance checks:**
  1. **Zero inactive attention overhead:** `jax.jit(...).lower(...).as_text("stablehlo")` string equality before vs.
     after attention edits when `act_quant is None` across `Attention`, `CrossAttention`, `PrefixAttention`,
     `chunked_attention`, and `EmbeddingGemma2` `TextAttention`/`VisionAttention`.
  1. **Analytical `LSQ`/`LSQ+` gradient parity:** Chunked (`chunked_attention`, `_block_local_sliding_attention`) vs.
     unchunked `LearnedQuantizer` gradients agree within float32 tolerance (`rtol=1e-5, atol=1e-5`) and match
     closed-form $1 / \sqrt{N \cdot q_{\max}}$ scaling (`arXiv:1902.08153`, `arXiv:2004.09576`).
  1. **Batch-reduced calibration & `DEQBlock` compatibility:** `_calibration_emit_p` invokes strictly 1 host callback
     per site per Picard iteration across `jax.jit(jax.vmap(jax.checkpoint(...)))` on `DEQBlock` with zero `jax._src`
     imports.
  1. **QLoRA memory and FLOP conservation:** Compiled `memory_analysis()` and `cost_analysis()` verify
     `ActQuantized -> LoRALinear -> _ResolvedLayer -> Linear` adds zero `LoRALinear` matmul recomputation under
     `checkpoint=True`.
  1. **Upstream `jax2onnx` contract & ORT profiler telemetry:** `ClosedJaxpr` tests verify `lignax.dequantize_linear`
     and `lignax.quantize_dequantize_linear` equations under `StateInput`, symbolic `"B"`, and `jax.vmap` with zero
     constant-folded weight dequantization; synthetic `onnx.helper` tests verify `verify_onnx` profiler detection of
     `MatMulIntegerToFloat` and `MatMulNBits` and dual-pass `ORT_DISABLE_ALL` / `ORT_ENABLE_ALL` parity.

______________________________________________________________________

*Drafted with EGM*
