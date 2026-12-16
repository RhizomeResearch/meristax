# Activation Quantization and ONNX Export

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-14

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
`ClosedJaxpr` graphs so an upstream pull request adding `Q/DQ` primitive plugins can be submitted to `jax2onnx`.

The architecture spans five connected surfaces:

- **Unified `lignax v0.1.2` prerequisite:** Consolidates Auxinax's partitioned `clip_latent(model, frozen=None, ...)`
  additions (in `auxinax` `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`) with full-range 8-bit
  activation presets in `lignax.presets`, fail-closed `lowering_context(mode="qdq")` JAX primitives
  (`lignax.dequantize_linear` and `lignax.quantize_dequantize_linear`) carrying `jax.vmap` batchers and symbolic batch
  (`"B"`) support, standalone 0D `()` `Tensor()` activation scales, `StaticQuantizer.from_range` /
  `LearnedQuantizer.from_range`, standalone `LearnedQuantizer` freezing in `lignax.convert()`, and explicit
  `LearnedQuantizer.__call__(..., n_group=...)`.
- **In-place `meristax.core` activation containers and scoped unfused XLA attention consolidation:** Adds `lignax`-free
  `ActQuantized(layer, quantizer, output_quantizer=None)` and `AttentionActQuant(q, k, v, probs)` containers, a
  batched-tensor dispatch hook (`_call_batched`) in `meristax.core.layers`, one shared unfused XLA scaled dot-product
  attention (`SDPA`) helper for non-chunked attention plus direct site wiring in `chunked_attention`, `EmbeddingGemma2`
  sliding attention, and the vision, tabular and audio attention layers that keep their own bodies, an
  inversion-of-control one-sided activation protocol (`asymmetry="auto"`), and full fine-tuning, PEFT, accounting, and
  digest integration.
- **Streaming O(1)-memory activation calibration (`mxq.calibrate_activations`):** Unifies static PTQ calibration and
  `LSQ`/`LSQ+` QAT range warm-start over an `Iterable` of batches via a batch-reducing `DebugEffect` primitive built
  solely on public JAX APIs (a few scalars transferred per per-tensor site per batch), composing through `jax.jit`,
  nested `jax.vmap`, `jax.checkpoint`, `lax.map`, `lax.cond`, `DEQBlock`, and multi-host meshes.
- **Symmetric `config.json["quantization"]["activations"]` checkpoints:** Extends `format_version = 1` `config.json`
  with an optional `"activations"` manifest alongside optional `"weights"` (omitted on float checkpoints; weight-only
  checkpoints stay byte-identical), reconstructing containers directly from manifest paths with `dtype=` scale
  protection and `ignore_mismatched_head=True` pruning.
- **Lazy `meristax.onnx` (`mxonnx`) subpackage:** Provides `validate_onnx_profile` (supporting both pre-QAT recipe
  checks and strict pre-export checks), `export_onnx` (lifting `QArray.values` via `jax2onnx.StateInput` to prevent
  constant-folding and streaming >2 GiB external data via `onnx_ir.save`), and dual-pass ONNX Runtime `verify_onnx` with
  profiler-based `Q/DQ` fusion telemetry behind `meristax[onnx]` (omitting CPU `onnxruntime` to avoid `onnxruntime-gpu`
  package conflicts).

Two companion specifications build on this foundation without changing its containers or checkpoint schema: calibration
collectors and cross-layer PTQ (`05-calibration-and-ptq.md`) and hardware-native low-precision compute wrappers
(`06-low-precision-compute.md`, planned).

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
     scales that ONNX `QuantizeLinear` cannot represent, under-caps `float8_e8m0fnu` scales at opset 21 instead of 24,
     and falls back silently to float ops instead of failing closed under `Q/DQ` export.
  1. Omitting `output_dtype` on `DequantizeLinear-24` with `float8_e8m0fnu` scales produces an invalid ONNX graph,
     omitting `y_zero_point` defaults `QuantizeLinear` output to `uint8` at opsets 18–20 and keeps ONNX Runtime from
     fusing the node into integer kernels at every opset, and mismatched `QArray.compute_dtype` inserts fusion-breaking
     `Cast`/`CastLike` nodes before `Gemm`/`Conv`/`MatMul`.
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
    and `EmbeddingGemma2` `_block_local_sliding_attention` (the vision, tabular and audio attention layers with their
    own bodies use `_quantize_attention_operands` / `_quantize_attention_probs`), preserve string-identical lowered
    StableHLO when `act_quant is None`, and fail fast with `ValueError` when `implementation="cudnn"` meets active
    `act_quant`.
  - Add 3-field `ActQuantized(layer, quantizer, output_quantizer=None)` and 4-field `AttentionActQuant(q, k, v, probs)`
    in `meristax.core.layers` (rejecting forward `rounding == "stochastic"` until `06-low-precision-compute.md`), add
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
    `ORT_ENABLE_ALL` tolerances, and kilobyte-scale ORT profiler `Q/DQ` fusion telemetry).
  - Migrate `models/export_embeddinggemma2_onnx.py` and `docs/export.md` onto `meristax.onnx`, and land offline
    `ClosedJaxpr` `Q/DQ` contract tests and synthetic `onnx.helper` fusion/parity tests in CI.

## Non-Goals

- **Residual-add, `Linear` projection-output, pre-Softmax `logits`, and forward stochastic activation rounding:**
  Residual sums stay in floating point, projection-input sites cover targeted `Linear`/`Conv` (`Gemm`/`Conv`) inputs
  without double quantization (a `Linear` result is never a site; a `Conv` result is one only under
  `include_conv_outputs=True`, because ONNX Runtime needs it to select `QLinearConv`), pre-Softmax `logits` quantization
  amplifies `exp()` error and breaks `Q/DQ` fusion, and stochastic activation rounding is deferred to backward
  low-precision compute (`06-low-precision-compute.md`).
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
  `verify_onnx(...).float_kernel_ops`. `docs/quantization.md` documents the limitation for users.
- **Outlier-resistant PTQ calibrators and cross-layer folding:** Histogram, percentile, and MSE range calibrators,
  `SmoothQuant`, `AWQ`, `RepQ-ViT`, `GPTQ`, `QEP`/`GPTAQ`, `MagR`, `AdaRound`/`FIMA-Q`, `CLoQ`, and mixed-precision
  allocation belong to `lignax` `02-calibration-and-ptq.md` and Meristax `05-calibration-and-ptq.md`.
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
  - `explain_activations` lists every targeted `Linear` and `Conv` projection and attention site, its adapted `QSpec`
    (channel-axis reduction `Channel(reduce_axes=(-ndim,))` on channels-first `Conv`, unsigned asymmetric `uint8` with
    `MinMax` range on `probs` and one-sided post-activation projections), and any attention module without an
    `act_quant` slot (`unsupported_attention`).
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
  - `_emit_p` reduces the extrema and the counts of samples, nonfinite values, rows and all-zero rows on-device across
    `jax.vmap` and transfers these few scalars once per per-tensor site per batch, excludes padded tail query rows and
    masked attention positions in both `chunked_attention` and `_block_local_sliding_attention`, synchronizes across
    hosts when `jax.process_count() > 1`, and keeps device memory O(1).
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
  `auxinax.finetune.compile_optimizer(ft_plan, ..., project_params_fn=lambda p: lignax.clip_latent(p, frozen=ft_plan.frozen))`
  (or `project_params_fn=lignax.clip_latent, project_params_takes_frozen=True` once Auxinax Spec `02` lands; optionally
  adding an `auxinax` `GroupRule(tag="quant.activation", lr_multiplier=...)` learning-rate multiplier), trains inside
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
  │     └── mxq.explain_activations(model, plan)         ─► ActivationPlanReport (matched / skipped / asymmetry)
  │
  ├── Dynamic (zero data):
  │     mxq.prepare_activations(model, plan)             ─► ActQuantized / AttentionActQuant (DynamicQuantizer)
  │
  ├── Static PTQ or Calibrated LSQ/LSQ+ QAT (O(1) streaming over Iterable batches):
  │     mxq.calibrate_activations(model, plan, fn, batches, mode="static" | "learned", method="minmax")
  │       ├─ mode="static"  ─► StaticQuantizer (0D/keepdims FP32 scales) + CalibrationReport
  │       └─ mode="learned" ─► LearnedQuantizer (LSQ/LSQ+) + CalibrationReport
  │              └─ mxft.prepare_finetune ─► auxinax.finetune.compile_optimizer(..., project_params_fn=lambda p: lignax.clip_latent(p, frozen=plan.frozen))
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
  ├── 1. Under lowering_mode == "qdq", walk model (is_leaf=is_qarray): collect non-empty QArray.values only (dedup by id(q.values))
  │        -> StateInput(array=q.values, name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)
  │      jax2onnx matches each StateInput.array by object identity inside Partial(_traced_entry, model), replaces it
  │      with a JAX Tracer during make_jaxpr (blocking EvalTrace constant-folding), and re-attaches the array as a
  │      non-overridable ONNX initializer (overridable=False). allow_unused_state=True permits multi-tower models
  │      when fn traces a single tower. Closed-over scale/zero_point fold eagerly into 0D/1D constants. Under
  │      lowering_mode == "plain_onnx", QArray weights trace directly without StateInput lifting.
  │
  ├── 2. Wrap jax.tree_util.Partial(_traced_entry, model):
  │        _traced_entry(m, *xs):
  │          resolved = lignax.resolve(m)       # outside jax.vmap: QArray.values is a Tracer -> binds dequantize_linear_p
  │          return fn(resolved, *xs)           # fn runs jax.vmap over batch ("B"): primitives shift axis via batcher
  │
  ├── 3. with lignax.export_ops.lowering_context(mode=lowering_mode):  # around the call: jax2onnx traces
  │        jax2onnx.to_onnx(partial_entry, inputs=inputs, state=state_inputs,  # @onnx_function bodies later
  │                         allow_unused_state=True, opset=opset, return_mode="ir")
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
  - Require `scale_dtype in {"float32", "float8_e8m0fnu"}` (`min_opset >= 24` for `float8_e8m0fnu`), and when
    `is_activation=True` reject narrow integer formats and `Block` / `Block2D` granularities.
  - Add zero-inclusive `StaticQuantizer.from_range(r_min, r_max, spec)` and
    `LearnedQuantizer.from_range(r_min, r_max, spec)` (clamping `r_min <= 0 <= r_max` when `not symmetric`), and extend
    `lignax.convert(tree)` to freeze standalone `LearnedQuantizer -> StaticQuantizer` (preserving `"nearest"` or
    `"floor"` rounding with `range=lignax.fixed`, and raising `ValueError` if `rounding == "stochastic"`).

ONNX `Q/DQ` format, granularity, and opset eligibility matrix:

| Format / Scale Feature                      | `is_activation=False` (`DQ` weight)   | `is_activation=True` (`Q/DQ` act)     | Min ONNX Opset | Notes                                                                                             |
| :------------------------------------------ | :------------------------------------ | :------------------------------------ | :------------- | :------------------------------------------------------------------------------------------------ |
| `int8` / `uint8` (full-range), FP32 scale   | Eligible (`Tensor`, `Channel`)        | Eligible (`Tensor`, static `Channel`) | 18             | Symmetric encodings carry an explicit zero `zero_point` initializer at every opset.               |
| `int8_narrow` / `int4_narrow`               | Eligible (codes already clamped)      | Ineligible (`ValueError` in `qdq`)    | 18 / 21        | ONNX `QuantizeLinear` lacks `qmin`/`qmax`; inserting `Clip` breaks `Q/DQ` fusion.                 |
| `float8_e4m3fn` / `float8_e5m2`, FP32 scale | Eligible                              | Eligible (`Tensor`, static `Channel`) | 19             | Single-level `float8_e4m3fn` scale rejected; FP32 or `e8m0` scale required.                       |
| `int4` / `uint4` (full-range), FP32 scale   | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 21             | Static `Block` activations remain ineligible; weight `Block` fuses to ORT `MatMulNBits`.          |
| `bfloat16` `Conv` / `ConvTranspose`         | N/A (dequantized input)               | N/A                                   | 22             | `Conv-22` added `bfloat16`; opsets 18–21 reject `bfloat16` `Conv` in ORT.                         |
| `float4_e2m1fn`                             | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 23             | Valid ONNX without an ORT CPU kernel; checked structurally with `onnx.checker`.                   |
| `float8_e8m0fnu` scale                      | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 24             | Mandatory float32 `output_dtype` on `DequantizeLinear-24` and `precision` on `QuantizeLinear-24`. |
| `int2` / `uint2` (full-range), FP32 scale   | Eligible (`Tensor`/`Channel`/`Block`) | Eligible (`Tensor`, static `Channel`) | 25             | Exports at ONNX IR version 10 like every other row.                                               |

#### 1.2 Upstream `jax2onnx` Pull Request Contract

Because `lignax.export_ops` owns `dequantize_linear_p` and `quantize_dequantize_linear_p` directly, upstream `jax2onnx`
registers two lowerings by primitive name, without binding specs (zero monkey-patching and zero behavioral change to
default `jax2onnx.to_onnx` calls outside `lowering_context("qdq")`):

- **`QuantizeLinear` / `DequantizeLinear` emission rules:**
  - `compute_float_dtype = "float32" if scale.dtype == float8_e8m0fnu else scale.dtype`; emit
    `Cast(x -> compute_float_dtype)` before `QuantizeLinear` only when `x.dtype != compute_float_dtype`.
  - When `zero_point is None`: materialize a typed zero initializer matching `scale.shape` and pass it to both
    `QuantizeLinear` and `DequantizeLinear` at every opset; never set `output_dtype` on `QuantizeLinear`. ONNX Runtime
    fuses `QuantizeLinear` into integer kernels only with an explicit `y_zero_point`, and before ORT 1.28 a
    `DequantizeLinear` without `x_zero_point` returns wrong results or fails to load when a `Transpose` or `Reshape`
    follows it.
  - On `DequantizeLinear`: set `output_dtype = float32` (and `precision = float32` on `QuantizeLinear`) only when
    `scale.dtype == float8_e8m0fnu` (required by ONNX `DequantizeLinear-24` so output type inference does not yield
    invalid `float8e8m0`). At every opset, dequantize in `compute_float_dtype` and emit `Cast(dequantized -> out_dtype)`
    only if `compute_float_dtype != out_dtype`: `output_dtype` also sets the precision of the multiplication, whereas
    `lignax` multiplies in the scale's precision before casting, and ORT CPU has no `bfloat16` `DequantizeLinear`
    kernel.
  - Forward `axis` (when not `None`) and `block_size` (when not `None`, `opset >= 21`) as ONNX attributes.
- **Graph placement for integer kernels (no Meristax-side rewrites):** ORT runs a product on integers only when both
  operands come straight from `DequantizeLinear`, so `jax2onnx` restores that adjacency during export:
  - A two-operand `jnp.einsum` with one contracted axis (the attention equations, alone or under `jax.vmap`) and a
    batched `lax.dot_general` lower to `MatMul` instead of `Einsum`, which ORT does not fuse.
  - `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`, `Slice`, and `Gather` move above a per-tensor
    `QuantizeLinear -> DequantizeLinear` pair, or onto the codes of a weight; a per-channel scale follows its axis
    through `Transpose` only.
  - No engine fuses across a `Loop` boundary, so a value that is dequantized before `jax.lax.map` / `jax.lax.scan` is
    dequantized inside the `Loop` body when the body passes it on unchanged. An activation is quantized again there,
    which is exact for one constant `float32` scale per tensor and keeps the chunk bodies of `chunked_attention` and
    `_block_local_sliding_attention` on integer kernels. A weight enters the body as its integer codes with their static
    shape, and a float `Gemm` bias is added after the product, so `Linear` layers called in a body fuse into `QGemm`. A
    weight that is rearranged between its dequantization and the loop stays float in the body. A body receives the
    constant scale and zero point of its quantizers as constants, so the same holds for a loop inside a loop body, such
    as the chunked attention of each frame that `EmbeddingGemma2` maps over.
- **ONNX IR version:** `jax2onnx` keeps ONNX IR version 10. `onnx.checker.check_model(full_check=True)` and ONNX Runtime
  accept IR 10 with `int4`, `int2`, and `float4_e2m1fn` tensors at opsets 21–25, so no opset-dependent IR version is
  required.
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
  `None` (adding no PyTree leaves), and `__init__` rejects both being `None`, nested `ActQuantized`, and
  `spec.rounding == "stochastic"` (`ValueError`); `AttentionActQuant.__init__` rejects all-`None` `(q, k, v, probs)` and
  `rounding == "stochastic"`.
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

1. `_apply_linear` and `_apply_module_last_dim` check `batched = getattr(module, "_call_batched", None)` (gated on
   `getattr(module, "_is_batched_dispatch", True)`) ahead of `_needs_key` and 1D `jax.vmap`, calling
   `batched(x, key=key, inference=inference, site=site, flatten_leading=...)` (`False` from `_apply_linear`, `True` from
   `_apply_module_last_dim`) when active and leaving the unquantized float path untouched otherwise.
1. `ActQuantized._call_batched` quantizes the full `(..., in_features)` tensor once (`x_q = _apply_act_quant(...)`) and
   dispatches `self.layer` through `_apply_module_last_dim` when `flatten_leading=True` else `_apply_linear`, then
   applies `output_quantizer` to the full result. Direct `ActQuantized.__call__` handles unmapped callers (`eqx.nn.Conv`
   on `(C, *spatial)` or 1D vectors) with the same result quantization.
1. `_ResolvedLayer`, `ClippableLinear` (`EmbeddingGemma2` audio, which also declares `_act_quant_target_attr = "linear"`
   so `activation_plan` wraps `ClippableLinear.linear` after input clipping), and a shared field-free
   `_BatchedQuantHeadMixin` on the seven non-identity vector readout heads and `DenseFeatureAdapter` in
   `meristax.finetune.heads` (`_is_batched_dispatch` returning `has_quantized_activations(self)`, folding
   `site_key(key, site, inference=inference)`, and delegating to `self(x, key=call_key, inference=inference)` through
   `peft/_common.py:apply_last_axis`) implement `_call_batched` without altering pure-float head traces or dropout PRNG
   splits.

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
  scales on `probs`. Quantizing once outside `jax.lax.map` costs no ONNX fusion: `jax2onnx` repeats per-tensor `float32`
  pairs inside the `Loop` body (§1.2), so neither site moves quantizers into its chunk body.
- **Fail-fast `cudnn` guard:** Both `with_attention_implementation(model, "cudnn")` and forward execution raise
  `ValueError` naming `with_attention_implementation(model, "xla")` when `act_quant` is non-`None`.

#### 3.2 `activation_plan` and Modality-Agnostic `asymmetry="auto"` Protocol

`meristax.quantize` shares `is_excluded_by_tags` and `TargetSpec` resolution between `weight_plan` and
`activation_plan`:

- `activation_plan(model, spec, *, target=None, allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, include_conv_outputs=False, asymmetry: Literal["auto", "from_spec", "symmetric_only"] = "auto", min_in_features=1, tagger=None) -> ActivationPlan`:
  - Defaults `include_attention_probs=True` (bounded `[0, 1]` post-Softmax tensor internal to attention) and
    `include_qkv_inputs=False` (avoiding redundant quantization after `qkv` projection unless post-RoPE quantization is
    requested), and raises `ValueError` summarizing filter reasons on 0 matches.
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
   │           min_val, max_val, sample_count (same shape as min_val), nonfinite_count, row_count, zero_row_count
   │      2. emit(x, reducer=_RangeReducer, tag=site_path, sink=site_cb)  (binds _emit_p)
   │           - Public-API DebugEffect; vmap batcher reduces min/max/sum/sum on-device across batch axes
   │             (scaling unmapped counts by mapped batch size B)
   │           - Lowers to 1 jax.debug.callback(..., ordered=False) per site per batch (site_id closed over on host:
   │             two float32 extrema, four 64-bit counts and one mask flag for per-tensor sites)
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

- `calibrate_activations(model, plan, fn, batches, *, mode: Literal["static", "learned"] = "static", method: Literal["minmax", "percentile", "mse"] = "minmax", allow_unobserved: bool = False, align_biases: bool = True, ...) -> tuple[Model, CalibrationReport]`:
  - **Biases on the accumulator grid (`align_biases(model) -> Model`):** an integer kernel (`QLinearConv`, `QGemm`)
    stores its bias as `int32` codes on the grid `s_x * s_w` of its accumulator, so ONNX Runtime rounds a float bias to
    that grid when it fuses the layer. The JAX model and the unoptimized ONNX graph add the bias as it is. The two
    accumulators then differ by up to half a step, enough to move a value across a rounding boundary of the next
    quantizer, and the error grows through the layers that follow (measured on tiny random models: FasterViT
    `opt_on_vs_opt_off` 3.4e-2 before, 1.1e-7 after; PartialFormer 1.4e-2 before, 3.3e-7 after). `align_biases` rounds
    the `float32` bias of every `ActQuantized(Linear | Conv | ConvTranspose)` that has a static per-tensor input
    quantizer and a single-level `QArray` weight to `rint(b / (s_x * s_w)) * (s_x * s_w)` in `float32`, per output
    channel for per-channel weight scales, and leaves every other layer alone (float or two-level weights, dynamic or
    learned input quantizers, codes beyond `int32`). The change is at most half an accumulator step. Static calibration
    applies it to its result unless `align_biases=False`; `mode="learned"` does not, because training still moves the
    scales. The model changes, not the export: `export_onnx` stays a faithful lowering of the model it is given, so Pass
    A keeps comparing identical computations.
  - `method="minmax"` keeps the observed extrema. `"percentile"` and `"mse"`, and the arguments left out here, are
    specified in [05-calibration-and-ptq.md](05-calibration-and-ptq.md#32-activation-ranges). Unknown methods raise a
    `ValueError`.
  - **Zero `jax._src` imports and full transform compatibility:**
    `DEBUG_EFFECTS = jax.make_jaxpr(lambda: jax.debug.callback(lambda: None, ordered=False))().effects` obtains
    `DebugEffect` strictly via public JAX APIs, composing through `jax.jit`, nested `jax.vmap`, `jax.checkpoint`,
    `lax.map`, `lax.cond`, and `DEQBlock`'s `banax` `@eqx.filter_custom_vjp` fixed-point solver without `vmap` callback
    amplification. On-device reductions use `initial=jnp.inf`/`-jnp.inf` (handling empty batches cleanly) and saturating
    `uint32` counts; after batches finish, `jax.effects_barrier()` flushes all unordered host callbacks, multi-host
    synchronization splits 64-bit host counts into `uint32` `(lo, hi)` pairs across `process_allgather`, and
    `mode="static"` normalizes `spec.range = lignax.fixed` before calling `StaticQuantizer.from_range`.
  - **Caller-managed JIT:** `calibrate_activations` does not wrap `fn` unconditionally in `jax.jit`, so static non-array
    arguments (`TabPFN(x, y, n_train)`) and variable-length inputs (`NaFlex`, text padding buckets) work without
    compile-cache thrashing while callers pass `jax.jit`-compiled `fn` for constant-shape batches.
  - **Mask-aware attention and unobserved-tower handling:** `chunked_attention` and `_block_local_sliding_attention`
    intersect `allowed` with a query-index validity mask (`q_idx < query_len`) whenever `pad_q > 0` or `pad_right > 0`.
    Under `allow_unobserved=True`, unvisited sites are left unwrapped (never initialized with dummy ranges), and
    missing-PRNG-key `(TypeError, ValueError, RuntimeError)` errors append an `inference=True` hint.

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

| Profile        | Lowering Mode  | Min Opset | Guarantees & Constraints                                                                                                                                                                                                                                                                    |
| :------------- | :------------- | :-------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `"plain_onnx"` | `"plain_onnx"` | 18        | Portable float & fake-quant arithmetic (supports float models, `DynamicQuantizer`, `NF4`, `NVFP4`, and all `QArray`/`StaticQuantizer` formats on `jax2onnx 0.19.0`).                                                                                                                        |
| `"onnx_qdq"`   | `"qdq"`        | 18        | Official ONNX `QuantizeLinear` / `DequantizeLinear` compliance up to opset 25 (`onnx_lowering_params` + opset table; `bf16`/`f16` `compute_dtype` exports as `DequantizeLinear` in the scale dtype plus `Cast`).                                                                            |
| `"ort_cpu"`    | `"qdq"`        | 18        | ORT CPU executable/fusable subset: `int8`/`uint8`/`int8_narrow` `Tensor`/`Channel` weights (exported as `uint8`), `int4`/`uint4` `Linear` weights (`opset >= 21`), `Tensor()` `int8`/`uint8` static activations (exported as `uint8`), FP32 compute (rejects `fp4_e2m1fn`, `e8m0`, `bf16`). |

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

- Derives `required_opset` from lignax's `MIN_ONNX_OPSET` for the code format, the scale dtype and `block_size`, raised
  to 24 for `float8_e8m0fnu` scales (the first opset whose `Q/DQ` schemas accept that scale type);
  `QArray.compute_dtype` adds no floor, because a half-precision result is a `Cast` after a `DequantizeLinear` in the
  scale dtype.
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
   importing `lignax`. Quantized models call `jax2onnx.to_onnx` on `jax.tree_util.Partial(_traced_entry, model)` inside
   `with lignax.export_ops.lowering_context(mode=lowering_mode)` (entered around the export call rather than inside
   `_traced_entry`, because `jax2onnx` traces `@onnx_function` bodies after the outer trace returns), lifting
   deduplicated non-empty `QArray.values` via
   `StateInput(name=f"mx_q_{idx}", metadata={"meristax.path": path}, overridable=False)` with `allow_unused_state=True`
   strictly under `lowering_mode == "qdq"` (so `jax2onnx` `StateInputs` finds all `StateInput` arrays as PyTree leaves
   without raising `StateCaptureError`), and trace with `return_mode="ir"`. Missing-PRNG-key errors append an
   `inference=True` hint. Under `"ort_cpu"`, the traced model is a copy in which every signed full-range 8-bit
   `StaticQuantizer` (scale `s`, zero point `z`) is replaced by the unsigned asymmetric one with scale `s` and zero
   point `z + 128`: the same grid, so results do not change, and a pair that ONNX Runtime fuses whatever reads it (a
   default session fuses a signed pair only while one operator reads it). Every signed 8-bit integer `QArray` (codes
   `q`, zero point `z`, zero when absent) is replaced the same way by the unsigned one with codes `q + 128` and zero
   point `z + 128`, a shared `values` array once: on x86 CPUs without VNNI, ORT's integer kernels saturate the 16-bit
   pair sums of `uint8` × `int8` products, `session.x64quantprecision` repairs only weights stored as graph constants
   (not one that a `Loop` body receives), and `uint8` weights are multiplied exactly on every CPU. `"onnx_qdq"` keeps
   signed codes for engines that expect symmetric `int8`. Under `"ort_cpu"` too, an `ActQuantized(eqx.nn.ConvTranspose)`
   whose input, kernel and result are quantized is replaced by the convolution that equals it: zeros are inserted
   between neighbouring input positions (none with a stride of one), the input quantizer runs after the insertion (it
   maps zero to zero, so the values are the same), and a stride-1 `eqx.nn.Conv` with the same kernel and padding
   `d (k - 1) - p` reads the result. ONNX Runtime has no integer `ConvTranspose`; this form fuses into `QLinearConv`.
   Layers with `"SAME"` or circular padding, or with a padding that would crop the zero-filled input, keep
   `ConvTranspose`. The fingerprint below still describes the caller's model.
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
    rounding_margin: float = 1e-4,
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
  they are and a batch that fails them on a graph with `QuantizeLinear` nodes passes only if, for every output,
  `‖candidate − reference‖₂ <= 2 * sqrt(‖g₊ − g‖₂² + ‖g₋ − g‖₂²)`, where `g` is the Pass A output and `g₊`, `g₋` are the
  outputs of the unoptimized graph with `x + rounding_margin * scale` and `x − rounding_margin * scale` fed to every
  `QuantizeLinear` (two extra `ORT_DISABLE_ALL` sessions, created only when a batch fails; main graph, nested
  `Loop`/`If`/`Scan` bodies and function bodies; a scale along an axis is reshaped to that axis; a node whose input and
  scale types the graph does not state, or that quantizes in blocks, is not shifted, which only narrows the envelope).
  The default `1e-4` steps is the float32 disagreement of two evaluations at 8-bit code magnitudes (`255 * 4e-7`).
  `OnnxVerificationReport` gains `rounding_margin`, `opt_off_vs_jax_rounding_batches` and
  `opt_on_vs_opt_off_rounding_batches` (batches of each pass accepted only by the envelope); `rounding_margin=0`
  disables it, and the failure message names the margin, the measured distances and `mxq.align_biases`. A model given as
  a path keeps its external data on disk: the shifted graphs are serialized without tensor payloads and loaded with
  `session.model_external_initializers_file_folder_path`. The envelope bounds what it accepts but cannot tell a defect
  of the same size from rounding on the same batch, which is why the report counts the batches and why systematic
  sources are removed at the source (`align_biases`, §4).
- **Profiler-based post-optimization fusion telemetry:** During Pass B on `Q/DQ` graphs, enable
  `sess_options.enable_profiling = True` into a temporary file (unlinked in `finally`), parse `"cat": "Node"`
  `args["op_name"]` entries from `sess.end_profiling()` (~KB JSON regardless of model size), record `fused_quant_ops`
  across
  `{"MatMulIntegerToFloat", "QLinearMatMul", "MatMulInteger", "QLinearConv", "ConvInteger", "MatMulNBits", "QAttention", "QGemm"}`,
  `float_kernel_ops` across
  `{"Conv", "FusedConv", "ConvTranspose", "MatMul", "FusedMatMul", "Gemm", "FusedGemm", "Einsum"}` (the products and
  convolutions that still run in floating point, so a test can pin integer coverage), and `remaining_qdq_ops`
  (`QuantizeLinear` / `DequantizeLinear`, where boundary `QuantizeLinear` ops feeding `MatMulIntegerToFloat` remain by
  design), and raise `ValueError` if `require_qdq_fusion=True` and `sum(fused_quant_ops.values()) == 0`.

### Consolidated Public API Surface Across Packages

| Package                      | Public Addition / Change                                                                                                                                                                                                                                                                                                                                                     | Responsibility                                                                                                                              |
| :--------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `lignax` (`v0.1.2`)          | `presets.{a8_dynamic_per_token, a8_static_per_tensor, a8_learned_per_tensor}`, `export_ops.{lowering_context(mode="qdq"), dequantize_linear_p, quantize_dequantize_linear_p, onnx_lowering_params(..., scale_ndim=...), MIN_ONNX_OPSET}`, `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, `LearnedQuantizer.__call__(..., n_group=...)`, standalone `convert()` | Shared activation `QSpec` presets, fail-closed ONNX `Q/DQ` JAX primitives with `vmap` batchers & symbolic `"B"`, and standalone QAT freeze. |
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
- **Reason for Rejection:** A batch-reducing `DebugEffect` primitive built solely on public JAX APIs transfers a few
  scalars per per-tensor site per batch across all JAX transforms and `DEQBlock`, while `method="minmax"` reserves a
  clean signature seam for `05-calibration-and-ptq.md`.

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
  leave ORT nothing to move for the first five operators, so `verify_onnx` Pass B runs with default session options (no
  `session.qdqisint8allowed`); no Meristax model feeds a quantized activation into `MaxPool`, the one remaining trigger,
  for which `opset=20` is the fallback.
- **Per-example vs. per-batch `LSQ` gradient scaling under `jax.vmap`:** Evaluating an unbatched Meristax module inside
  `jax.vmap(model)(batch)` computes `n_group` per example rather than across `B * n_group`, scaling `LSQ`'s
  $1/\sqrt{N \cdot q_{\max}}$ step-size gradient multiplier by $\sqrt{B}$ relative to weight `LSQ`. *Mitigation:*
  Activation quantizer parameters route to dedicated `quant_act_scale` / `quant_act_zero_point` groups preserving
  `"quant.activation"`, documented in `docs/quantization.md` so callers can set an `auxinax`
  `GroupRule(tag="quant.activation", lr_multiplier=1 / sqrt(B))` when needed.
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
- **O(1)-memory batch-reduced calibration:** `_emit_p` reduces mapped batch axes on-device and transfers a few scalars
  per per-tensor site, or $O(C)$ per-channel, once per site per batch with constant peak device memory across dataset
  sizes.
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

- Implementation contracts listed under [Implementation Contracts](#implementation-contracts).
- Meristax design specifications and guides: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), [docs/export.md](../export.md),
  [docs/quantization.md](../quantization.md), [docs/performance.md](../performance.md), and
  [docs/testing.md](../testing.md).
- Companion repository specifications (external sibling repositories): `lignax` `docs/designs/01-core-spine.md`,
  `auxinax` `docs/designs/01-quantization-routing-and-steps.md`, and `auxinax`
  `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`.
- ONNX operator and runtime references:
  - ONNX `QuantizeLinear` and `DequantizeLinear` (opsets 18, 19, 21, 23, 24, 25: `float8_e8m0fnu` scale with mandatory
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

- **Calibration collectors and outlier-resistant PTQ ([05-calibration-and-ptq.md](05-calibration-and-ptq.md),
  implemented):** Extends `calibrate_activations(..., method=...)` with histogram, percentile, and MSE observers and
  adds `SmoothQuant`, `AWQ`, `RepQ-ViT`, `GPTQ`, `QEP`/`GPTAQ`, `MagR`, `AdaRound`/`FIMA-Q`, mixed-precision allocation,
  and `CLoQ` without changing `ActQuantized`, `AttentionActQuant`, or `config.json["quantization"]`.
- **Low-precision hardware compute wrappers (`06-low-precision-compute.md`, planned):** Reuses
  `meristax.core.layers._apply._call_batched`, introduces backward stochastic rounding on hardware `FP8`, `MXFP8`, and
  `NVFP4`/`MXFP4` `dot_general` wrappers, and populates the reserved `"compute"` key in `config.json["quantization"]`.
- **Live upstream `jax2onnx` `Q/DQ` CI coverage:** Once upstream `jax2onnx` merges the `lignax.*` lowerings, upgrade
  `jax2onnx` in `uv.lock` and enable live end-to-end `profile="onnx_qdq"` and `profile="ort_cpu"` export tests alongside
  the offline `ClosedJaxpr` and synthetic `onnx.helper` tests.
