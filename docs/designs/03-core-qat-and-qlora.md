# Core Quantization: QAT, QLoRA/QDoRA/LoftQ, and Packed Safetensors Checkpoints

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-11

______________________________________________________________________

## Overview

This specification integrates `lignax` (`v0.1.1`) into `meristax` (`v3.0.0`, JAX and Equinox multimodal models across
vision, language, audio, tabular, and time-series) and aligns Meristax's parameter metadata and fine-tuning plans with
`auxinax` (`v3.0.0`, Meristax's companion optimizer and training-step library). In `lignax`, `QSpec` describes a
quantization format and range rule, `QuantPlan` defines path and module targeting rules, `PlanManifest` records the
concrete per-path encodings extracted from a converted model, `QArray` stores frozen quantized tensors (`values`,
`scale`, optional `zero_point`, and optional second-level `global_scale`), and `FakeQuantized` pairs a trainable
floating-point master weight with a `LearnedQuantizer` or `StaticQuantizer` for quantization-aware training (QAT).
Throughout this document, `mxq` denotes `meristax.quantize` and `mxft` denotes `meristax.finetune`.

The design spans five connected surfaces:

- **Core dependency and stateless parameter metadata:** Depends on `lignax>=0.1.1,<0.2.0` (locked in `uv.lock`) while
  keeping top-level `import meristax` and pure-float `meristax.core` imports free of eager `lignax` loading. Delegates
  Lignax PyTree tag lookup lazily to `lignax.leaf_roles`, separates optimizer routing into five disjoint non-PEFT
  parameter families alongside parameter-efficient fine-tuning (PEFT) adapter groups, and adds scale-only QAT selection
  for EfficientQAT end-to-end quantizer-parameter tuning (E2E-QP).
- **Quantization-aware PEFT, QDoRA, LoftQ, accounting conservation, and lineage:** Separates physical leaves from
  logical module slots so compatible PEFT methods operate over `QArray` and `FakeQuantized` weights. Adds host-to-device
  layer-streamed `mxq.apply_loftq` alternating quantization and singular-value decomposition (SVD) initialization, fails
  fast with `ValueError` on mathematically invalid operations (PiSSA initialization, quantized adapter folding, and
  model soups), enforces `TrainableReport` conservation
  (`trainable_params + sum(frozen_by_label.values()) == total_params`), and validates canonical sub-byte PyTree hashes
  and `ModelLineage.quantization_fingerprint` on adapter reload.
- **Per-layer weight-rematerialized forward resolution (`mxq.call_resolved`):** Keeps one canonical Equinox PyTree
  structure (`eqx.nn.Linear(weight=QArray)` and `FakeQuantized`) without refactoring modality forward loops, requiring
  two local introspection hooks in `meristax.vision`. Under `checkpoint=True`, ephemeral per-layer wrappers pair
  dynamic-array scheduling barriers with a single named-intermediate save contract so XLA materializes one projection
  weight at a time without hoisting forward dequantizations, persisting `(out, in)` adapter products
  (`OrthogonalLinear`), or recomputing base matmuls on QDoRA, while preserving nested wrappers and staying orthogonal to
  block-level activation checkpointing (`BlockChunk.__call__(..., checkpoint=True)`).
- **Pure-NumPy host-streamed packed `safetensors` checkpoints:** Extends the `format_version = 1` `config.json` and
  sharded `safetensors` format in [02-pretrained-weights.md](02-pretrained-weights.md) with an optional
  `config.json["quantization"]` metadata object (omitted on float checkpoints so float outputs stay byte-identical),
  64-byte aligned pure-NumPy host sub-byte `U8` packing, unpacking, and code-range validation (`lignax.packing`),
  path-aware `dtype=` compute casting, `strict=False` and atomic quantized head preservation under
  `ignore_mismatched_head=True`, and a class-marker guard in `save_model` rejecting quantized models with unmerged PEFT
  wrappers without importing `meristax.finetune`.
- **Three-function `meristax.quantize` (`mxq`) API:** Exports `weight_plan`, `call_resolved`, and `apply_loftq`
  uniformly across all five Meristax modalities, delegating pure-JAX 4-bit NormalFloat (NF4) presets, compute-dtype
  switching, dry-run plan audits, and physical byte accounting to `lignax v0.1.1`.

The per-directory `EGM.md` contracts describe the code that implements this design (see
[Implementation Contracts](#implementation-contracts)); this document records the architectural decisions, formats, and
guarantees. Three planned companion specifications build on this foundation without changing its PyTree or checkpoint
contracts: activation quantization sites and ONNX export (`04-activation-quantization-and-onnx.md`), calibration
collectors and cross-layer post-training quantization (PTQ, `05-calibration-and-ptq.md`), and low-precision hardware
compute wrappers (`06-low-precision-compute.md`).

## The Problem

Prior to this design, Meristax assumed every model weight was a dense floating-point `jax.Array` stored directly on an
Equinox module field. Quantizing, running QAT on, or QLoRA-fine-tuning a Meristax model with `lignax` triggered five
concrete failures:

- **Single-GPU memory wall on large multimodal backbones:** Meristax's largest shipped backbone, `dinov3_vit7b16` (6.71B
  linear parameters across 40 transformer blocks), requires 26.84 GB for FP32 weights (13.42 GB in BF16) plus 53.68 GB
  for FP32 AdamW optimizer moments—over 80.5 GB before activations. Engineers could not fine-tune or initialize 7B
  models on a single 16–24 GB GPU without 4-bit QLoRA/QDoRA, host-to-GPU streamed LoftQ, or scale-only E2E-QP QAT, and
  could not save or load compact 4-bit/8-bit checkpoints in Meristax's `safetensors` format.
- **Silent optimizer, weight-decay, and exponential moving average (EMA) corruption on wrapped weights:** Replacing
  `linear.weight` with `lignax.FakeQuantized` or `lignax.QArray` shifts array leaves down one or two path levels:
  - `QArray.scale` ends in `.scale`, which `meristax.core.tags` classified as `"weight"`, making frozen quantization
    scales appear trainable and subject to weight decay.
  - Floating-point quantized payloads (`ml_dtypes.float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu` microscaling scales)
    and `LearnedQuantizer.base_scale` satisfy `eqx.is_inexact_array`, causing `trainable_mask`, `weight_decay_mask`,
    `update_ema_model`, and `mixout_tree` to silently update, mix, or upcast frozen tensors.
  - Learned quantizer parameters (`LearnedQuantizer.raw_scale` for learned step-size quantization, LSQ, plus
    `raw_zero_point` for asymmetric LSQ+) received weight decay unless tagged as no-decay. Sharing one optimizer group
    label between `raw_scale` and `raw_zero_point` caused group-tag intersection in `meristax.finetune.labels` to drop
    both `"quant.scale"` and `"quant.zero_point"` before `auxinax` compiled its routing rules, while grouping
    `FakeQuantized.weight` with unquantized float heads and embeddings prevented ParetoQ zero-decay rules from targeting
    only quantized latents.
- **Broken PEFT targeting, merge guards, parameter accounting, and adapter lineage:**
  - Module target discovery inferred owning modules by popping one path segment (`path[:-1]`) from inexact leaves ending
    in `("weight", "bias")`, selecting zero bias-free quantized linears and targeting `FakeQuantized` containers instead
    of owning `eqx.nn.Linear` modules.
  - Direct `.weight.{shape,dtype,ndim}` reads across PEFT modules and delta serialization failed on `QArray` and
    `FakeQuantized`, while DoRA's factored norm path upcast the full base weight matrix to FP32 during BF16 forward
    passes.
  - `PiSSAConfig` silently fell back to Kaiming initialization on quantized weights; PEFT fold/unmerge routines and all
    12 `meristax.finetune.merging` soup functions lacked quantized `ValueError` guards.
  - Physical array counting over-counted unpacked `QArray` models (counting scale/zero-point tensors), broke
    `TrainableReport` conservation on integer `QArray.values` and FP8 tensors, and omitted quantization encodings from
    plan fingerprints and adapter lineage.
- **Unbounded dequantization memory, XLA hoisting, or activation-recomputation coupling during training:** Calling
  `lignax.resolve(model)` once before a `jax.grad` forward pass retains dequantized weights across all 40 blocks of
  `dinov3_vit7b16` until backward finishes (+13.42 GB in BF16 or +26.84 GB in FP32). Conversely, checkpointing entire
  transformer blocks couples weight dequantization to full intra-block activation recomputation (~33% extra FLOPs),
  double-checkpoints models already using `BlockChunk.__call__(..., checkpoint=True)` or `checkpoint_trunk=True`, and
  misses weights outside standard block tuples. Even with per-layer `jax.checkpoint`, JAX inlines the primal forward
  pass into the top-level JAXpr, allowing XLA to hoist parameter-only `dequantize(Q)` calls across all layers unless
  guarded by a scheduling barrier.
- **Device-staging hazards and missing packed quantized `safetensors` support:** `meristax.serialization` rejected
  non-array containers, cast every floating tensor on `dtype=` loads (corrupting FP8 payloads and FP32 scales), and
  could not store sub-byte (`int2`/`int4`/`fp4`) arrays in `safetensors` without `U8` bit-packing. Device-side packing
  allocated 8× `int32` temporaries on GPU 0, broke `device=cpu` and replicated `NamedSharding`, and defeated 64-byte
  aligned zero-copy CPU buffer adoption.

## Goals

- **Core packaging without import-time regression:**
  - Depend on `lignax>=0.1.1,<0.2.0` in `pyproject.toml` `[project.dependencies]`. Keep top-level `import meristax` and
    pure-float `meristax.core` imports free of eager `lignax` loading.
  - Preserve a strict one-way package import DAG: `meristax.serialization` never imports `meristax.finetune`,
    `meristax.finetune` never imports `meristax.quantize`, and `meristax.quantize` imports `meristax.finetune` helpers
    lazily inside functions.
- **Stateless lazy tagging, disjoint LLRD optimizer routing, and scale-only QAT:**
  - Delegate tag lookup for Lignax PyTree nodes lazily and race-free to `lignax.leaf_roles(node)` without mutable global
    registries.
  - Emit `"quant.latent"` on `FakeQuantized.weight` (`CANONICAL_TAGS` only, never `DEFAULT_NO_DECAY_TAGS`),
    `"quant.scale"` and `"quant.zero_point"` on learned quantizer parameters (`CANONICAL_TAGS` and
    `DEFAULT_NO_DECAY_TAGS`), and `{"buffer", "quant.frozen"}` on all frozen quantization payloads (adding
    `"quant.frozen"` to `NEVER_TRAINABLE_TAGS` and gating `mixout_tree` on `trainable_mask`).
  - Route parameters into five disjoint, layer-wise learning-rate decay (LLRD)-safe non-PEFT families (`quant_scale`,
    `quant_zero_point`, `quant_latent`, unquantized float `weight`, and `bias`/`norm` `no_decay`) alongside PEFT adapter
    groups, prioritizing `"quant.scale"` and `"quant.zero_point"` ahead of PEFT tags so learned quantizer scales never
    lose their tags during group merging.
  - Ship `mxft.quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False)` for EfficientQAT
    E2E-QP alongside orthogonal `TrainableSpec.train_quant_scales: bool = False` for hybrid PEFT + learned scales.
- **PEFT compatibility over quantized weights, QDoRA, single-GPU 7B LoftQ, accounting conservation, and lineage:**
  - Support all 13 PEFT methods (LoRA, RsLoRA, LoRA-FA, RandLoRA, FourierFT, AdaLoRA, DoRA/QDoRA, IA3, VeRA, ScaleShift,
    Orthogonal, Prefix, Prompt) plus surgical, head, norm, and BitFit tuning on bias-free and biased quantized backbones
    across all five modalities.
  - Support QDoRA with `compute_dtype`-aligned step-0 row-norm initialization, BF16 `preferred_element_type=jnp.float32`
    factored norm accumulation, and `DoRAConfig.norm_impl = "auto"` defaulting to `"factored"` on quantized bases and
    `"dense"` on float bases.
  - Ship host-to-device layer-streamed float32 `mxq.apply_loftq(..., num_iters=1, svd="lowrank" | "full", device=...)`
    (analytically ~5.1 GB peak GPU memory on 7B from CPU-loaded weights), verified against
    `tests/data/loftq_peft_reference.json` generated from `huggingface/peft` `loftq_init`.
  - Fail fast with `ValueError` (never `TypeError`) on PiSSA initialization, quantized adapter merging/unmerging (while
    keeping the unmerge check inside `strip_lora` a no-op on unmerged wrappers and preserving dense 4D `Conv` / 1D norm
    ScaleShift merges), `merge_peft`, and all 12 `meristax.finetune.merging` routines so `prepare_finetune` sets
    `TrainableReport.mergeable = False`.
  - Maintain `trainable_params + sum(frozen_by_label.values()) == total_params` and quantization-aware `model_signature`
    / `plan_fingerprint` in `TrainableReport`, canonicalize sub-byte `QArray` values in PyTree hashing (keeping float
    digests byte-identical), and enforce `ModelLineage.quantization_fingerprint` unconditionally before adapter codec
    application in `load_delta` across all 8 `DeltaCodec`s covering 13 PEFT methods.
- **Per-layer weight rematerialization with two local `meristax.vision` introspection hooks:**
  - Ship `mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` using ephemeral per-layer
    wrapping with dynamic-array scheduling barriers and a generic named-intermediate save policy when `checkpoint=True`.
    Preserve bit-identical stochastic QAT RNG draws against `checkpoint=False`, preserve existing resolution wrappers
    across nested `call_resolved` and `cost_analysis` calls, skip inside deep equilibrium (DEQ) `DEQBlock`/`DEQCell`
    fixed-point loops, and bound transient weight memory to one projection matrix (analytically ~0.05–0.13 GB on 7B
    BF16) while staying orthogonal to block activation checkpointing.
  - Guard direct unwrapped calls to `extract_features` and `AttentionPoolingProbe` with an actionable `TypeError` naming
    `mxq.call_resolved` while allowing probe wrappers inside `mxq.call_resolved(..., checkpoint=True)`. Trace quantized
    models directly in `meristax.utils.cost_analysis` without constant-folding weights, and render `mxq.call_resolved`
    usage snippets in quantized Hub model cards.
- **Pure-NumPy host-streamed packed `safetensors` checkpoints with byte-identical float output:**
  - Persist `QArray` models in `format_version = 1` `config.json` and sharded `safetensors` with optional
    `config.json["quantization"] = {"schema_version": 1, "weights": manifest.to_dict(), "fingerprint": manifest.fingerprint()}`
    (bound to every shard by existing `__metadata__["config_sha256"]`). Omit `"quantization"` on float checkpoints so
    float artifacts stay byte-identical to [02-pretrained-weights.md](02-pretrained-weights.md).
  - Pack and unpack sub-byte tensors one leaf at a time in 64-byte aligned pure-NumPy host buffers without staging onto
    GPU 0, validate narrow-integer, codebook, and widened sub-byte zero-point ranges across all bit widths (`2..16`) on
    host, and apply uniform replicated `NamedSharding` strictly to logical unpacked shapes.
  - Cast only unquantized float leaves while updating `QArray.compute_dtype` on `dtype=` loads (including kept leaves),
    support float and pre-quantized targets under `strict=False` and atomic quantized head preservation under
    `ignore_mismatched_head=True`, expose `CheckpointInfo.quantization` (validating headers even when `model=None`), and
    reject unconverted `FakeQuantized`, 0D sub-byte `QArray`, already-packed `QArray(packed=True)`, and quantized models
    holding unmerged PEFT wrappers in `save_model` without importing `meristax.finetune`.
- **Three-function `meristax.quantize` surface and offline CI verification:**
  - Export `apply_loftq`, `call_resolved`, and `weight_plan` from `meristax.quantize`, delegating Equinox-independent
    presets, plan audits, byte accounting, compute-dtype switching, host codecs, and prefix-aware resolution to
    `lignax v0.1.1`.
  - Run all quantization tests offline across the existing `finetune` and `other` CI shards (`tests/ci_shards.py`, \<4
    GB per `pytest-xdist` worker) and keep `docs/finetuning/` API reference synced.

## Non-Goals

- **Activation quantization sites and ONNX export:** Unfused XLA attention consolidation, named
  `StaticQuantizer`/`DynamicQuantizer` activation sites, `config.json["quantization"]["activations"]`, and `jax2onnx`
  ONNX Q/DQ export belong to planned spec `04-activation-quantization-and-onnx.md`.
- **Calibration collectors, mixed-precision allocation, and cross-layer PTQ:** Streaming calibration collectors
  (min-max, histogram, $H = X^\top X$, Fisher diagonal), Conv-BN folding, SmoothQuant, AWQ, RepQ-ViT, calibrated CLoQ
  QLoRA initialization, mixed-precision `TargetSpec` rule helpers, and model-side drivers for GPTQ / AdaRound / Fisher
  allocation belong to planned spec `05-calibration-and-ptq.md`.
- **Low-precision hardware compute wrappers:** Batched 2D token hooks, `QuantizedLinear` compute wrappers over Lignax
  `dot_general` (FP8, MXFP8, microscaling FP4 (MXFP4), and 4-bit floating-point two-level microscaling (NVFP4) with
  local inner-dimension Random Hadamard Transforms and unbiased stochastic backward rounding),
  `config.json["quantization"]["compute"]`, and delayed-scaling `amax` observers belong to planned spec
  `06-low-precision-compute.md`.
- **Excluded or parked quantization algorithms:** Cross-Layer Weight Equalization (CLE, requires piecewise-linear ReLU
  homogeneity and fails on GELU/SiLU backbones), full-graph residual-stream rotations (QuaRot, SpinQuant, OstQuant,
  FlatQuant, which do not commute with `LayerScale` and 2D rotary position embeddings (RoPE) in DINOv2/v3, SAM 3.1, and
  ConvNeXt), $\log_2$ ONNX softmax grids (no native ONNX Q/DQ operator), block-wise gradient ApiQ initialization (high
  calibration cost superseded by closed-form CLoQ and EfficientQAT), and autoregressive KV-cache quantization (Meristax
  ships no causal KV-cache decoder).
- **Legacy `.tar.lz4` / `.eqx` / `.npy` archive support:** Quantized checkpoint I/O targets strictly the `safetensors`
  format in [02-pretrained-weights.md](02-pretrained-weights.md).

## Open Questions

All five design questions were resolved prior to implementation:

- **Question 1 (Resolved — Forward execution and rematerialization granularity):** Keep one canonical
  `eqx.nn.Linear(weight=QArray)` / `FakeQuantized` PyTree with per-layer rematerialized wrapping (dynamic-array
  scheduling barriers plus a single named-intermediate save policy) inside `mxq.call_resolved`. See
  [Technical Plan §4](#4-per-layer-weight-rematerialized-forward-resolution-mxqcall_resolved),
  [Alternative A](#alternative-a-zero-field-quantizedlinear--quantizedconv-subclasses-for-direct-modelx-calls), and
  [Alternative B](#alternative-b-per-block-blocks--layers--stages-rematerialization-or-contextvar-modality-hooks).
- **Question 2 (Resolved — Cross-library `lignax v0.1.1` boundary):** Upstream pure-NumPy host packing and code
  validation, NF4 presets, tree byte accounting, compute-dtype switching, prefix-aware resolution, and internal $O(1)$
  exact-path `Or` indexing into `lignax v0.1.1`, keeping `meristax.quantize` focused on Equinox integration
  (`weight_plan`, `call_resolved`, `apply_loftq`). See
  [Technical Plan §1](#1-cross-library-packaging-and-one-way-import-dag) and
  [Alternative E](#alternative-e-hosting-nf4_spec-model_nbytes-rule_from_target-and-preset-plan-wrappers-in-meristaxquantize).
- **Question 3 (Resolved — Scale-only E2E-QP selection):** Expose
  `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` (mirroring `bitfit_trainable_spec`) plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False`. See
  [Technical Plan §2](#2-stateless-lazy-tag-delegation-disjoint-llrd-groups-and-scale-only-qat) and
  [Alternative F](#alternative-f-adding-modequant_scales-to-trainablemode).
- **Question 4 (Resolved — Quantized PEFT save contract):** Reject unmerged PEFT wrappers in `save_model` via
  `_is_peft_wrapper` class markers (without importing `meristax.finetune`) strictly when quantized nodes are present,
  saving quantized PEFT / LoftQ models as `(q_base via save_model after stripping adapters, adapter via save_delta)`.
  See [Technical Plan §5](#5-pure-numpy-host-streamed-packed-safetensors-checkpoints).
- **Question 5 (Resolved — `config.json` versioning):** Keep `format_version = 1` (Meristax `3.0.0` is unreleased); omit
  `"quantization"` on float checkpoints and validate it as an optional `dict` field when present. See
  [Technical Plan §5](#5-pure-numpy-host-streamed-packed-safetensors-checkpoints) and
  [Alternative J](#alternative-j-bumping-configjson-to-format_version--2).

## Critical User Journeys (CUJs)

### CUJ 1: 4-Bit Quantization-Aware Training (LSQ / LSQ+ / ParetoQ) with Disjoint Optimizer Routing

- **Given:** An engineer has a pretrained Meristax model (such as `dinov2_vits14_reg` or `convnext_tiny`) and wants to
  run 4-bit symmetric LSQ, asymmetric LSQ+, or zero-latent-decay ParetoQ QAT with `auxinax` (`v3.0.0`) and LLRD.
- **When:** The engineer builds `plan = mxq.weight_plan(model, spec)`, wraps weights via
  `qat_model = lignax.prepare(model, plan, compute_dtype=jnp.bfloat16)`, prepares a `FineTunePlan` with
  `mxft.prepare_finetune(qat_model, ...)` and LLRD enabled, evaluates forward and loss passes inside
  `mxq.call_resolved(qat_model, lambda m: m(x, key=fwd_key), key=quant_key, checkpoint=True)`, and compiles the plan
  with `auxinax`.
- **Then:**
  - `LearnedQuantizer.base_scale` lands in `plan.frozen` (`{"buffer", "quant.frozen"}`) and is skipped by optimizers,
    `update_ema_model`, and `mixout_tree`.
  - `raw_scale` and `raw_zero_point` land in separate LLRD-aware `quant_scale` and `quant_zero_point` `GroupSpec`
    buckets with `weight_decay=False`, retaining both tags across group merging so Auxinax automatically routes them to
    zero-decay FP32 AdamW across all 18 optimizer families.
  - `FakeQuantized.weight` lands in LLRD-aware `quant_latent` groups with default `weight_decay=True`, allowing Auxinax
    ParetoQ rules (`GroupRule(tag="quant.latent", weight_decay_value=0.0)`) to zero decay strictly on quantized latents
    without touching float heads, embeddings, or norms.
  - After training, `lignax.convert(qat_model)` produces a checkpoint-ready `QArray` model.

### CUJ 2: Scale-Only End-to-End QAT (EfficientQAT E2E-QP) Without Sweeping Large Heads

- **Given:** A researcher has a `FakeQuantized` multi-component model such as `Sam3` (whose `detector.head` holds 20M+
  parameters tagged `"head"`) or `dinov3_vit7b16` (`g = 64` learned scales) and wants to tune only learned quantization
  scales and zero-points while keeping all latent weights frozen.
- **When:** The researcher calls `mxft.prepare_finetune(qat_model, trainable=mxft.quant_scales_trainable_spec())`.
- **Then:**
  - Only `"quant.scale"` and `"quant.zero_point"` leaves enter `plan.trainable` (`weight_decay=False`; analytically
    ~0.84 GB of FP32 AdamW moments for symmetric LSQ or ~1.68 GB for asymmetric LSQ+ on 7B instead of 53.68 GB).
  - `FakeQuantized.weight`, `LearnedQuantizer.base_scale`, and `Sam3.detector.head` remain in `plan.frozen`.
  - Opting in to head tuning is explicit via `quant_scales_trainable_spec(train_head=True)`.

### CUJ 3: Single-GPU 7B NF4 QLoRA / QDoRA Fine-Tuning with Per-Layer Weight Rematerialization

- **Given:** An engineer has a single 24 GB GPU and loads or quantizes `dinov3_vit7b16` (40 blocks, bias-free linears)
  into 4-bit NormalFloat (`lignax.presets.nf4`, block size 64, single-level FP32 scales, `compute_dtype=jnp.bfloat16`).
- **When:** The engineer applies `mxft.apply_lora` or `mxft.apply_dora` (where `DoRAConfig.norm_impl="auto"` selects
  `"factored"` automatically on quantized bases), prepares a fine-tuning plan with `mxft.prepare_finetune`, and
  evaluates training losses inside `mxq.call_resolved(peft_model, loss_fn, checkpoint=True)` (including when composed
  inside `mxft.LinearProbe` or `mxft.AttentionPoolingProbe`).
- **Then:**
  - Module target discovery matches all bias-free quantized linears across all 40 blocks.
  - QDoRA initializes `magnitude` from dequantized `compute_dtype` row norms (matching step-0 base outputs identically)
    and accumulates BF16 factored row norms in float32 without a full FP32 matrix copy.
  - `QArray` weights and scales stay frozen (`plan.frozen`, analytically ~3.77 GB in GPU memory); `TrainableReport`
    satisfies `trainable_params + sum(frozen_by_label.values()) == total_params` (~6.75B base + adapter) with
    `mergeable = False`.
  - Probe wrappers execute inside `call_resolved` without triggering `extract_features`'s unwrapped-quantized
    `TypeError`.
  - `checkpoint=True` materializes one projection weight at a time (analytically ~0.05–0.13 GB transient device memory)
    without XLA forward hoisting or base-matmul recomputation on QLoRA/QDoRA.

### CUJ 4: Single-GPU 7B Data-Free LoftQ Initialization and Reproducible Adapter Save/Reload

- **Given:** A researcher has a single 16–24 GB GPU, loads a 7B floating-point checkpoint into host CPU RAM via
  `meristax.from_pretrained(source, device=cpu_device)`, and wants quantization-error-minimizing LoftQ initialization
  (`num_iters=1` for a shared PTQ base, or `num_iters=5` for alternating low-bit recovery).
- **When:** The researcher calls
  `loftq_model = mxq.apply_loftq(float_model, plan, lora_config, num_iters=T, device=gpu_device, key=key)`, fine-tunes
  the adapter, extracts `q_base = mxft.strip_lora(loftq_model)`, saves `q_base` with `save_model` (required when
  `T >= 2`), and saves the adapter delta with `mxft.save_delta(..., base_model=q_base)` (or `base_model=None`).
- **Then:**
  - `apply_loftq` streams one matrix at a time onto `gpu_device` for float32 SVD and `lignax.quantize` (analytically
    ~5.1 GB peak GPU memory), moves remaining unquantized leaves onto `gpu_device`, and wraps `target \ plan` linears as
    standard float `LoRALinear` layers.
  - Under `svd="full"`, quantized weights and effective deltas `s * B @ A` match `tests/data/loftq_peft_reference.json`
    (`huggingface/peft` `loftq_init`), with raw `(A, B)` parity at `alpha == rank`.
  - `strip_lora` leaves unmerged quantized bases intact and returns `q_base`; `save_delta` records
    `ModelLineage.quantization_fingerprint` from the stripped base; `mxft.load_delta` restores onto `q_base` (invariant
    to `lignax.with_compute_dtype(...)`) and rejects mismatched bases prior to codec application.

### CUJ 5: Host-Streamed Packed `safetensors` Save, Multi-GPU Sharded Reload, and `dtype=` Compute Casting

- **Given:** A maintainer or user holds a converted `QArray` model (NF4, INT4, FP8, MXFP4, or NVFP4, with or without
  `eqx.nn.State`).
- **When:** The user saves with `meristax.serialization.save_model`, inspects with `inspect_checkpoint` (with or without
  `model=`), and reloads with `meristax.from_pretrained(..., dtype=jnp.bfloat16, device=replicated_sharding)` or
  `meristax.from_pretrained(..., num_classes=10, ignore_mismatched_head=True)`.
- **Then:**
  - `save_model` writes `format_version = 1` `config.json` with `"quantization"` (while float checkpoints omit it and
    stay byte-identical) and packs sub-byte tensors in pure NumPy on host with zero extra device allocations.
  - `inspect_checkpoint` populates `CheckpointInfo.quantization`, cross-validates `PlanManifest` against packed shard
    headers and unpacked `CheckpointLimits` even when `model=None`, and matches float or pre-quantized templates.
  - `from_pretrained` traces shapes via `eqx.filter_eval_shape`, unpacks one leaf at a time into 64-byte aligned host
    buffers while validating trailing pad bits and code ranges across bit widths `2..16`, places logical unpacked shapes
    directly onto `replicated_sharding`, casts only unquantized float leaves while setting
    `QArray.compute_dtype = "bfloat16"`, and atomically keeps all children of any resized or differently encoded
    quantized head under `ignore_mismatched_head=True`.

### CUJ 6: Fail-Fast Diagnostics on Incompatible Operations

- **Given:** A user holds a `QArray` model, a `QArray` + PEFT model, an already-packed `QArray(packed=True)` model, or
  an unconverted `FakeQuantized` model.
- **When:** The user invokes `mxft.extract_features` / `AttentionPoolingProbe` directly outside `mxq.call_resolved`;
  passes `PiSSAConfig` / `init="pissa"` to `apply_lora`; calls `merge_peft`, per-method merges, or any
  `meristax.finetune.merging` soup function; or passes `QArray(packed=True)`, unconverted `FakeQuantized`, a 0D sub-byte
  `QArray`, or a quantized model with unmerged PEFT wrappers to `save_model`.
- **Then:** Unwrapped `extract_features` / `AttentionPoolingProbe` calls raise `TypeError` naming `mxq.call_resolved`,
  and every invalid initialization, merge, soup, packed-input, or checkpoint call raises `ValueError` naming the
  supported workflow (`lignax.convert`, `lignax.unpack_tree`, `mxq.apply_loftq`, or `strip_lora` + `save_model` +
  `save_delta`).

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts document the concrete functions, signatures, error types, private helpers, and
module invariants implementing this design. This specification does not repeat them:

- [src/meristax/EGM.md](../../src/meristax/EGM.md): packed quantized `safetensors` checkpoints
  (`meristax.serialization`, `_safetensors`, `_io`, `_hub`), `CheckpointInfo.quantization`, quantized Hub model cards,
  and `count_params` / `cost_analysis`.
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md): canonical quantization tags (`meristax.core.tags`),
  stateless lazy `lignax.leaf_roles` delegation (`meristax.core.parameters`), and the shared lazy quantization bridge
  (`meristax.core._quantize`).
- [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md): `meristax.quantize` (`weight_plan`,
  `call_resolved`, `apply_loftq`) and the `_ResolvedLayer` per-layer rematerialization contract.
- [src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md): disjoint LLRD optimizer labels,
  `quant_scales_trainable_spec` / `TrainableSpec.train_quant_scales`, `TrainableReport` accounting conservation,
  `mixout_tree` gating, `extract_features` / `AttentionPoolingProbe` guards, `merging` guards, and delta bundle
  `quantization_fingerprint` lineage.
- [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md): logical target discovery,
  `_is_peft_wrapper` / `_reads_base_weight` class markers, QDoRA auto-factored numerics and remat tags, dense-weight
  merge/PiSSA guards, and canonical quantized PyTree hashing.
- [src/meristax/vision/EGM.md](../../src/meristax/vision/EGM.md),
  [src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md), and
  [src/meristax/vision/models/sam3/EGM.md](../../src/meristax/vision/models/sam3/EGM.md): `encoder_array_digest`,
  `MaskedKeyAttention` resolution-wrapper preservation, and SAM 3.1 `BoxRelativeBias` logical dtype introspection.

End-to-end quantized training and deployment lifecycle:

```text
float model ─► mxq.weight_plan(model, spec) ─► lignax.QuantPlan
                    │
                    ├── QAT: lignax.prepare ─► FakeQuantized model ─► mxft.prepare_finetune ─► auxinax (5+1 groups)
                    │         └─ mxq.call_resolved(..., checkpoint=True) ─► lignax.convert ─► QArray (packed=False)
                    │
                    └── QLoRA / QDoRA / LoftQ:
                              lignax.convert / mxq.apply_loftq ─► PEFT over QArray ─► mxq.call_resolved(..., checkpoint=True)
                                        └─ mxft.strip_lora + meristax.serialization.save_model (host U8 pack) + mxft.save_delta
                                                    └─ meristax.from_pretrained (host U8 unpack) + mxft.load_delta
```

### 1. Cross-Library Packaging and One-Way Import DAG

`meristax` depends on `"lignax>=0.1.1,<0.2.0"` in `pyproject.toml` (locked in `uv.lock`). `lignax v0.1.1` provides five
Equinox-independent primitives (plus internal $O(1)$ exact-path `Or` indexing):

1. Pure-NumPy + `ml_dtypes` host codecs (`lignax.packing.pack_values_host`, `unpack_values_host`,
   `validate_codes_host`): 8-bit lane packing/unpacking with 64-byte output alignment, bit-identical to
   `lignax.pack_tree` / `unpack_tree` with zero JAX device calls, failing closed on trailing pad bits and out-of-range
   narrow-int or codebook codes across bit widths `2..16`.
1. 4-bit NormalFloat presets (`lignax.presets.nf4`, `make_nf4(block_size=64, *, two_level_scale=False)`).
1. Physical byte accounting (`lignax.tree_nbytes(tree, *, packed=False)`).
1. Prefix-aware resolution (`lignax.resolve(..., prefix="")`) and internal `frozenset[str]` exact-path `lignax.Or`
   indexing so grouped `weight_plan` rules match in $O(1)$ per leaf.
1. Compute-dtype switching (`lignax.with_compute_dtype(tree, compute_dtype)`) without casting unquantized float leaves.

Top-level `import meristax` and pure-float `meristax.core` paths never import `lignax`. Shared inspection lives in
`meristax.core._quantize` (short-circuiting in $O(1)$ when `"lignax" not in sys.modules`), preserving a strict one-way
import DAG:

```text
meristax.quantize (mxq: apply_loftq, call_resolved, weight_plan; imported directly like meristax.finetune)
  ├──(lazy)──► meristax.finetune.peft.{_common, lora}
  └──► meristax.core._quantize ──(lazy)──► lignax

meristax.finetune.*
  └──► meristax.core.{parameters, tags, _quantize}          (NEVER imports quantize)

meristax.serialization / _safetensors / _hub / utils
  └──► meristax.core.{paths, tags, _quantize}               (NEVER imports finetune)

meristax.vision.{_encoder_identity, layers.attention, models.sam3.detector}
  └──► meristax.core._quantize                              (2 introspection hooks + digest)
```

### 2. Stateless Lazy Tag Delegation, Disjoint LLRD Groups, and Scale-Only QAT

When resolving declared tags for a module field, `meristax.core.parameters` checks dataclass metadata first and
otherwise tests `type(node).__module__.startswith("lignax.")`—an $O(1)$, race-free check that never imports `lignax` on
pure-float models—delegating matching nodes to `lignax.leaf_roles(node)`:

| Lignax Node Class  | Child Field                                     | `lignax.leaf_roles`  | Emitted Meristax Tags        | `DEFAULT_NO_DECAY_TAGS`  | `NEVER_TRAINABLE_TAGS` | Optimizer / EMA Behavior                                                               |
| :----------------- | :---------------------------------------------- | :------------------- | :--------------------------- | :----------------------- | :--------------------- | :------------------------------------------------------------------------------------- |
| `FakeQuantized`    | `weight`                                        | `"latent_weight"`    | `{"quant.latent"}`           | No                       | No                     | Trainable master weight; decays by default, targetable by ParetoQ zero-decay rules.    |
| `LearnedQuantizer` | `raw_scale`                                     | `"quant.scale"`      | `{"quant.scale"}`            | Yes                      | No                     | Trainable step size; zero decay; routed to FP32 AdamW in `auxinax`.                    |
| `LearnedQuantizer` | `raw_zero_point`                                | `"quant.zero_point"` | `{"quant.zero_point"}`       | Yes                      | No                     | Trainable offset (LSQ+); zero decay; separate group from `raw_scale`.                  |
| `LearnedQuantizer` | `base_scale`                                    | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen calibration anchor; skipped by optimizers, EMA, and `mixout_tree`.              |
| `StaticQuantizer`  | `scale`, `zero_point`, `global_scale`           | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen PTQ scales; skipped by optimizers, EMA, and `mixout_tree`.                      |
| `QArray`           | `values`, `scale`, `zero_point`, `global_scale` | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen quantized payload and scales (INT/NF4/FP4/FP8); never updated or upcast by EMA. |
| `DynamicQuantizer` | *(none)*                                        | `{}`                 | `{}`                         | N/A                      | N/A                    | Stateless; no dynamic leaves.                                                          |

- **Tagger evaluation and EMA/Mixout safety:** Taggers evaluate on logical owner slots `(owner_path, field_name)`
  alongside physical child paths so exact-path custom `"head"` and `"buffer"` taggers propagate consistently.
  `update_ema_model` skips `"buffer"`-tagged leaves automatically, and `mixout_tree` gates updates on `trainable_mask`.
- **Disjoint LLRD-safe optimizer groups:** `infer_role` prioritizes `"quant.scale"` and `"quant.zero_point"` ahead of
  PEFT tags, followed by PEFT tags, structural roles, and `"quant.latent"` last (preserving granular structural
  `frozen_by_label` buckets in E2E-QP). Group labeling partitions non-PEFT leaves into **five disjoint families**—
  `quant_scale`, `quant_zero_point`, `quant_latent` (with structural location suffix for LLRD), unquantized float
  `weight`, and `bias`/`norm` `no_decay`—so group-tag intersection keeps `"quant.scale"`, `"quant.zero_point"`, and
  `"quant.latent"` intact for `auxinax.finetune.compile_groups`.
- **Scale-only E2E-QP selection:**
  `mxft.quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False)` isolates learned quantizer
  scales and zero-points without sweeping large heads, while orthogonal `TrainableSpec.train_quant_scales: bool = False`
  unions them onto non-full/non-frozen modes (such as hybrid PEFT + scales).

### 3. Two-Level Physical vs. Logical PEFT, QDoRA, LoftQ, Accounting, and Lineage

Replacing a dense weight with `QArray` or `FakeQuantized` introduces one or two child levels beneath `.weight`. Meristax
separates **physical** leaf operations from **logical** module-slot operations:

```text
eqx.nn.Linear at path P = ("blocks", 0, "blocks", 0, "attn", "qkv")
  └── .weight  ──► QArray(values=u4(3D, D), scale=f32(3D, D//64))
                   ├── Physical leaves (eqx.partition, masks, labels, ParameterReport, safetensors):
                   │     (*P, "weight", "values")  tags={"buffer", "quant.frozen", ...}
                   │     (*P, "weight", "scale")   tags={"buffer", "quant.frozen", ...}
                   └── Logical slot (target discovery, surgery, count_params, hashing):
                         (*P, "weight") -> owning module P, shape=(3D, D), dtype=compute_dtype
```

- **Logical discovery, PEFT markers, and fail-fast guards:** Every `QArray` (via its floating `scale`) and
  `FakeQuantized` (via its floating `weight`) appears in parameter-info traversal and maps back to its logical owning
  module slot. For `"quant.frozen"` children, `TargetSpec` globs match strictly against the logical slot path so
  `exclude=("*.scale",)` targets `LayerScale` without excluding quantized linears. All 17 PEFT wrapper base classes
  declare `_is_peft_wrapper: ClassVar[bool] = True` (and wrappers reading `self.base.weight` directly—`DoRALinear` and
  `OrthogonalLinear`—declare `_reads_base_weight: ClassVar[bool] = True`). PiSSA initialization, all PEFT fold/unmerge
  paths (keeping unmerge a no-op on unmerged wrappers so `strip_lora` works), and all 12 `meristax.finetune.merging`
  routines reject quantized inputs with `ValueError`.
- **QDoRA numerics and auto-factored defaults:** `DoRAConfig.norm_impl` defaults to `"auto"`, resolving to `"factored"`
  on quantized weights and `"dense"` on float weights. Initial magnitude materializes the weight deterministically at
  `compute_dtype` (forcing `"nearest"` rounding on stochastic `FakeQuantized`), promotes to at least `float32` for row
  L2 norms, and casts back to `compute_dtype` so BF16 step-0 outputs match the base identically. Factored row norms keep
  `(out, in)` weights in their working dtype with `preferred_element_type=acc_dtype` (`float32`, or `float64` under
  `x64`) and tag `base` (in `DoRALinear.__call__`), `base_sq`, and `base_cross` with the shared rematerialization save
  tag (`REMAT_SAVE_NAME`).
- **Host-to-device layer-streamed LoftQ (`mxq.apply_loftq`):** Validates arguments upfront (accepting exact `LoRAConfig`
  and `RsLoRAConfig` with `init="kaiming_A_zero_B"`, `alpha > 0`, dynamic ranges, `rounding="nearest"`, non-empty
  $\text{target} \cap \text{plan}$, and explicit `key` when `svd="lowrank"` or $\text{target} \setminus \text{plan}$ is
  non-empty) and streams a host-loaded model onto `device` across four partitions:
  1. **$\text{target} \cap \text{plan}$:** Transfers one matrix $W_{\text{phys}}$ at a time onto `device` and runs
     $T = \text{num\_iters}$ float32 alternating steps preserving physical layout:
     $\Delta_{\text{phys}} = (s B_{t-1} A_{t-1})^\top$ when `fan_in_fan_out=True` else $s B_{t-1} A_{t-1}$,
     $Q_t = \text{lignax.quantize}(W_{\text{phys}} - \Delta_{\text{phys}}, \text{spec}, \text{compute\_dtype}=\text{eff\_cd})$,
     logical residual $R_t = (W_{\text{phys}} - \text{dequantize}(Q_t))^\top$ (or untransposed) with unselected
     `projection_segments` rows zeroed, rank-$r$ SVD $U_r \Sigma_r V_r^\top \approx R_t$ (QR-stabilized randomized
     subspace iteration for `"lowrank"` or exact `jnp.linalg.svd` for `"full"`), and symmetric split
     $B_t = (U_r \sqrt{\Sigma_r}) / \sqrt{s}$, $A_t = (\sqrt{\Sigma_r} V_r^\top) / \sqrt{s}$ with unselected rows of
     $B_t$ zeroed. Matches `huggingface/peft` `loftq_init` (`tests/data/loftq_peft_reference.json`) for arbitrary
     $\alpha > 0$ (and raw `(A, B)` at $\alpha = r$).
  1. **$\text{plan} \setminus \text{target}$:** Quantizes one matrix at a time onto `device`.
  1. **$\text{target} \setminus \text{plan}$:** Wraps in standard float `LoRALinear` on `device`.
  1. **Remaining unquantized leaves:** Moves all remaining arrays onto `device` for coherent placement.
- **Accounting conservation, canonical hashing, and bundle lineage:**
  - Logical counting counts each `QArray` as `math.prod(q.logical_shape)` once and each `FakeQuantized` as `weight.size`
    plus learned `raw_scale`/`raw_zero_point` sizes (`0` for static/anchor buffers). `TrainableReport` keeps
    `parameters` 1-to-1 with physical inexact leaves (for `validate_plan`) while crediting logical counts in
    `total_params` and `frozen_by_label`, guaranteeing
    `trainable_params + sum(frozen_by_label.values()) == total_params`.
  - Four-state `extract_quantization_fingerprint` returns `None` on float models (keeping float signatures and bundles
    byte-identical) and a SHA-256 over sorted per-path `qarray` / `fake_quantized` records otherwise. `TrainableReport`
    includes `compute_dtype` in its fingerprint; delta bundle `ModelLineage.quantization_fingerprint` omits
    `compute_dtype` (keeping reloads invariant to `lignax.with_compute_dtype`), is recorded from the stripped base even
    when `base_model=None`, marks quantized bundles `mergeable=False`, and is validated unconditionally before codec
    application in `load_delta` across all 8 `DeltaCodec`s.
  - Canonical PyTree hashing (`hash_inexact_pytree`, `encoder_array_digest`) masks unused upper bits of sub-byte
    `ml_dtypes` payloads on host views (via Meristax's non-caching host reader) and omits runtime `compute_dtype`.

### 4. Per-Layer Weight-Rematerialized Forward Resolution (`mxq.call_resolved`)

`mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` passes pure-float and already-wrapped
models straight through, rejects `QArray(packed=True)`, and supports two resolution modes while preserving any existing
resolution wrappers installed by an outer `call_resolved` via `meristax.core._quantize.resolve_unwrapped`:

```text
call_resolved(model, fn, key=quant_key, partition_axes=..., checkpoint=...)
   │
   ├── no unwrapped quantized leaves ──► fn(model)
   ├── checkpoint=False              ──► fn(resolve_unwrapped(model, key=key, partition_axes=partition_axes))
   │
   └── checkpoint=True
         │
         ├── 1. Collect unwrapped quantized projection nodes (stop recursion inside DEQBlock / DEQCell;
         │      stash existing resolution wrappers untouched):
         │      - Enclosing _reads_base_weight=True wrapper (DoRALinear, OrthogonalLinear, ...);
         │      - Otherwise eqx.nn.Linear / eqx.nn.Conv holding a QArray or FakeQuantized child.
         │
         ├── 2. Resolve any remaining unwrapped quantized leaves outside selected prefixes once at
         │      root paths via lignax.resolve (DEQ internals, direct-indexed Embeddings, bare arrays).
         │
         ├── 3. Ephemerally wrap each selected projection at its canonical root path prefix in
         │      _ResolvedLayer: partition dynamic arrays from static args, run jax.checkpoint with
         │      save_only_these_names(REMAT_SAVE_NAME), apply jax.lax.optimization_barrier to dynamic
         │      arrays, and call resolve_unwrapped(layer, key=quant_key, partition_axes=..., prefix=prefix).
         │
         └── 4. Execute fn(wrapped); reverse-mode autodiff flows back to unmodified model.
```

Key architectural properties:

- **Preventing XLA forward hoisting and base-matmul recomputation:** Tying dynamic inputs through
  `jax.lax.optimization_barrier` inside per-layer `jax.checkpoint` pins dequantization to layer execution, while the
  single save contract (`REMAT_SAVE_NAME`) retains only small explicitly tagged intermediates (`DoRALinear`'s `base`,
  `base_sq`, and `base_cross`) and discards every `(out, in)` dequantized, fake-quantized, or adapter-transformed matrix
  (`Linear`, `Conv`, `DoRALinear`, `OrthogonalLinear`). Users needing activation checkpointing compose
  `BlockChunk.__call__(..., checkpoint=True)` or `encode_image(..., checkpoint_trunk=True)` orthogonally without double
  checkpointing.
- **RNG parity, `vmap` purity, nested-call safety, and DEQ safety:** Prefix-aware resolution yields bit-identical
  stochastic QAT draws between `checkpoint=False` and `checkpoint=True`; partitioning `quant_key` with dynamic arrays
  prevents `vmap` tracer leaks; stashing existing resolution wrappers keeps nested `call_resolved` and `cost_analysis`
  calls wrapper-preserving; and stopping recursion at `DEQBlock`/`DEQCell` keeps implicit fixed-point differentiation
  valid.
- **Local introspection hooks and utilities:** `meristax.vision.layers.attention` preserves `_ResolvedLayer` while
  masking key biases and checks the unwrapped inner module for `.base`, and `meristax.vision.models.sam3.detector`
  infers `logical_weight_dtype` across quantized and wrapped submodules. Direct unwrapped calls to `extract_features`
  and `AttentionPoolingProbe` raise `TypeError` naming `mxq.call_resolved`. `cost_analysis` partitions quantized models
  as dynamic JIT inputs and resolves via `resolve_unwrapped` so XLA measures live dequantization rather than
  constant-folding closed-over weights.

### 5. Pure-NumPy Host-Streamed Packed `safetensors` Checkpoints

Quantized checkpoints extend [02-pretrained-weights.md](02-pretrained-weights.md) under `format_version = 1` without
modifying float checkpoints. **Kept leaves** are target-model leaves not populated from the checkpoint (retained from a
live template in `load_weights`, or freshly initialized in `from_pretrained`) when `strict=False` or
`ignore_mismatched_head=True`:

```text
SAVE: live QArray model (packed=False)
  1. Reject FakeQuantized, 0D sub-byte QArray, QArray(packed=True), and quantized models holding
     _is_peft_wrapper nodes (ValueError). Validate concreteness and aliasing before proxy wrapping,
     and verify exact Meristax-to-Lignax key-path bijection.
  2. Extract PlanManifest -> write config.json["quantization"] = {schema_version: 1, weights, fingerprint}
     (float models omit "quantization" -> byte-identical config.json & safetensors shards).
  3. Wrap sub-byte QArray.values (pure-NumPy U8 packing proxy) & sub-byte QArray.zero_point
     (I8/U8 host widening proxy), validate wire dtypes, and transfer via non-caching host reader.
  4. Shard & stream to disk: pack/widen one leaf at a time on host (~1x unpacked model size in host RAM,
     0 extra device memory).

LOAD / INSPECT: from_pretrained / from_pretrained_with_state / load_weights / inspect_checkpoint
  1. Validate config.json, shard headers (bound via __metadata__["config_sha256"]), packed wire headers
     vs. PlanManifest, stray headers under quantized paths, and unpacked CheckpointLimits (even when model=None).
  2. Prepare target template in one pass:
     - Under ignore_mismatched_head=True, prune mismatched quantized head entries and ALL of their child
       tensors atomically so a resized or differently encoded pre-quantized target head keeps all of its
       own leaves even when individual children share shapes/dtypes with the checkpoint.
     - Under strict=False, skip missing/unexpected non-head names (shape-mismatched non-head weights still raise).
     - Convert float leaves at active manifest paths and validate pre-existing QArray(packed=False) leaves
       against (entry.encoding, entry.logical_shape); enforce unpacked CheckpointLimits before reading bytes.
  3. Stream shard reads one leaf at a time on host:
     - sub-byte values (bits <= 4): unpack into 64-byte aligned host buffers, validating pad bits & codes;
     - sub-byte zero_point (bits <= 4, widened I8/U8): bounds-check [qmin, qmax] before aligned sub-byte cast;
     - bits >= 5 values & zero_point: validate codes on host via lignax.packing.validate_codes_host;
     - any QArray leaf (loaded or kept): preserve exact stored dtypes and update QArray.compute_dtype = dtype;
     - unquantized float leaf: cast with dtype= per 02-pretrained-weights.md.
  4. Place logical unpacked shapes directly onto device / replicated NamedSharding(PartitionSpec()) and
     initialize abstract kept leaves under jit.
```

- **Schema and fail-closed validation:** `config.json["quantization"]` enforces exact keys
  `{"schema_version", "weights", "fingerprint"}` (reserving `"activations"` and `"compute"` for planned specs `04` and
  `06`), `schema_version == 1`, non-empty manifest, and matching `PlanManifest.fingerprint()`. `CheckpointInfo` exposes
  `quantization: dict[str, Any] | None = None`.
- **Zero-GPU-staging placement and PEFT guard:** Host codecs operate in 8-bit host buffers and place logical shapes
  straight onto target devices or replicated sharding without staging on GPU 0. Detecting `_is_peft_wrapper` strictly
  when quantized nodes exist rejects unreloadable quantized PEFT checkpoints without importing `meristax.finetune` or
  altering float `save_model` behavior.

### 6. Modality-Agnostic `meristax.quantize` (`mxq`) API

`meristax.quantize` exports `weight_plan`, `call_resolved`, and `apply_loftq`:

- **`weight_plan`:** Rejects already-quantized models (`ValueError`, directing multi-rule callers to compose
  `lignax.QuantPlan(rules=...)`). Targets `eqx.nn.Linear.weight` (plus `eqx.nn.Conv.weight` and
  `eqx.nn.ConvTranspose.weight`, grouped and depthwise convolutions included, when `allow_conv=True`), excluding
  `WeightNormLinear`, modules under `_is_peft_wrapper` ancestors, leaves tagged `"norm"`, `"bias"`, `"ssm"`,
  `"block.layer_scale"`, `"buffer"`, `"quant.frozen"`, PEFT tags, `"head"` (unless `include_head=True`), and
  `"embedding"` / `"embedding.*"` (unless `include_embeddings=True`). On `ndim > 2` `Conv`, automatically adapts linear
  `Channel((-1,))` to `Channel(tuple(range(-(ndim - 1), 0)))` and skips spatial `Block`/`Block2D` scales. Escapes
  literal glob metacharacters, enforces `min_in_features` and layout validity, intersects optional `TargetSpec`, groups
  paths by adapted `QSpec` into compact rules (~1–4 rules per model), and raises `ValueError` summarizing filter reasons
  on empty matches.

#### Consolidated Public API Surface Across Packages

| Package                            | Public Addition / Change                                                                                                                                                                     | Responsibility                                                                                                                                                             |
| :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lignax` (`v0.1.1`)                | `pack_values_host`, `unpack_values_host`, `validate_codes_host`, `presets.nf4`, `presets.make_nf4`, `tree_nbytes`, `with_compute_dtype`, `resolve(..., prefix="")` (+ `Or` exact-path index) | Pure-NumPy 64-byte aligned host packing and code validation, NF4 preset, byte accounting, compute-dtype switching, prefix-aware resolution, and $O(1)$ `Or` path matching. |
| `meristax.quantize` (`mxq`)        | `weight_plan`, `call_resolved`, `apply_loftq`                                                                                                                                                | Modality-agnostic `QuantPlan` construction, per-layer rematerialized forward execution, and host-to-device LoftQ initialization.                                           |
| `meristax.finetune` (`mxft`)       | `quant_scales_trainable_spec`, `TrainableSpec.train_quant_scales`, `DoRAConfig.norm_impl="auto"`                                                                                             | E2E-QP scale-only selection, hybrid PEFT+scale training, and auto-factored QDoRA defaults.                                                                                 |
| `meristax.serialization`           | Optional `config.json["quantization"]`, `CheckpointInfo.quantization`                                                                                                                        | Host-streamed packed `safetensors` checkpoint I/O with path-aware `dtype=` compute casting.                                                                                |
| `meristax.core.{tags, parameters}` | `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`; lazy `lignax.leaf_roles` delegation                                                                               | Canonical quantization tags and stateless parameter metadata synchronized with `auxinax` `01-quantization-routing-and-steps.md`.                                           |

## Alternatives Considered

### Alternative A: Zero-Field `QuantizedLinear` / `QuantizedConv` Subclasses for Direct `model(x)` Calls

- **Pros:** A `from_pretrained(...)` quantized model could be invoked directly as `model(x)` without
  `mxq.call_resolved`.
- **Cons:** `lignax.prepare` and `lignax.convert` produce plain `eqx.nn.Linear(weight=QArray)`, so substituting
  subclasses during `from_pretrained` splits `PyTreeDef` identity (`Linear != QuantizedLinear`) across `tree_map`,
  `load_weights`, and `lignax.Rule(type_qualname=...)`. Direct per-layer calls without rematerialization also retain all
  dequantized weights across backward (+13.42–26.84 GB on 7B), and the class name collides with the low-precision
  `dot_general` `QuantizedLinear` wrapper planned in `06-low-precision-compute.md`.
- **Reason for Rejection:** Keeping one canonical Equinox PyTree across `lignax.convert`, `from_pretrained`, and PEFT
  avoids `PyTreeDef` divergence and class-name collisions with future hardware compute wrappers.

### Alternative B: Per-Block `.blocks` / `.layers` / `.stages` Rematerialization or `ContextVar` Modality Hooks

- **Pros:** Block-level checkpointing creates fewer `jax.checkpoint` scopes (~40 vs. ~200 on a 7B backbone).
- **Cons:** Checkpointing entire transformer/conv blocks discards all intra-block activations (~33% extra matmul and
  attention recomputation FLOPs even when activations fit in GPU memory), stacks `jax.checkpoint` inside
  `jax.checkpoint` when combined with `BlockChunk.__call__(..., checkpoint=True)` or
  `encode_image(..., checkpoint_trunk=True)`, relies on hardcoded container attribute names (`.blocks`, `.layers`,
  `.stages`) that miss stems, necks, SAM 3.1 decoders, and custom user modules, and breaks named block methods. Manual
  `ContextVar` hooks across Meristax's 22+ block loops corrupt `layer_index` on backward re-trace and leak tracers under
  `jax.vmap`.
- **Reason for Rejection:** Per-layer `_ResolvedLayer` wrapping with dynamic-array scheduling barriers and the shared
  `REMAT_SAVE_NAME` policy recomputes only elementwise dequantization (analytically ~0.05–0.13 GB transient device
  memory on 7B BF16), covers all `Linear` and `Conv` projections outside DEQ fixed-point loops without container-name
  predicates, and stays orthogonal to block activation checkpointing.

### Alternative C: Public Mutable `register_foreign_node_tags` Registry in `meristax.core.parameters`

- **Pros:** Could register arbitrary non-Lignax third-party PyTree containers at runtime.
- **Cons:** Pre-registering Lignax classes when `meristax.core.parameters` loads eagerly imports `lignax` on every
  pure-float model, duplicates `lignax.leaf_roles(node)` across 4 classes and 11 fields, introduces global
  cache-invalidation hazards in parallel tests, and has no second consumer.
- **Reason for Rejection:** Checking `type(node).__module__.startswith("lignax.")` and delegating lazily to
  `lignax.leaf_roles(node)` is stateless, race-free, and adds zero `lignax` import overhead on float models.

### Alternative D: Optional `meristax[quantize]` Extra

- **Pros:** Keeps `lignax` out of `[project.dependencies]`.
- **Cons:** `lignax` is ~60 KB of pure Python with zero dependencies beyond `jax` and `ml_dtypes` (matching sibling
  `banax>=0.1.5`). Making it optional creates guard boilerplate, type-checker ignores, extra CI matrix permutations, and
  missing-extra `from_pretrained` failures when loading quantized Hub checkpoints.
- **Reason for Rejection:** Making `lignax>=0.1.1,<0.2.0` a core dependency (kept lazy at import time) removes
  optional-extra failure modes at negligible install cost.

### Alternative E: Hosting `nf4_spec`, `model_nbytes`, `rule_from_target`, and Preset Plan Wrappers in `meristax.quantize`

- **Pros:** Bundles general quantization helpers alongside `weight_plan` without a `lignax` point release.
- **Cons:** `nf4` and `tree_nbytes` have zero Equinox dependency and belong in `lignax` so `lignax`, `auxinax`, and
  `meristax` share one implementation; `return_skipped` duplicates `lignax.explain`; `rule_from_target` has no caller
  prior to mixed-precision search in `05-calibration-and-ptq.md`; and preset plan wrappers duplicate `lignax.presets`.
- **Reason for Rejection:** Upstreaming those primitives into `lignax v0.1.1` keeps `meristax.quantize` to three
  Equinox-specific functions with zero cross-library duplication.

### Alternative F: Adding `mode="quant_scales"` to `TrainableMode`

- **Pros:** Expresses scale-only QAT as a `TrainableMode` literal.
- **Cons:** `TrainableSpec.train_head` defaults to `True`, which would silently sweep 20M+ head parameters (such as
  `Sam3.detector.head`) into `plan.trainable` during E2E-QP, and allows contradictory combinations such as
  `mode="quant_scales", train_quant_scales=False`.
- **Reason for Rejection:** `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False` matches `bitfit_trainable_spec` and protects large heads by default.

### Alternative G: Device-Side `lignax.packing.pack_values` / `unpack_values` or Whole-Tree `pack_tree` Barriers

- **Pros:** Calls existing `lignax v0.1.0` packing functions without host NumPy helpers.
- **Cons:** Device-side packing allocates 8× `jnp.int32` buffers on GPU 0, breaking `device=cpu`, exhausting GPU 0 under
  multi-GPU replicated `NamedSharding`, compiling XLA per shape, and defeating 64-byte aligned zero-copy CPU adoption;
  whole-tree `pack_tree` / `unpack_tree` holds packed and unpacked trees simultaneously and leaves sub-byte `zero_point`
  arrays unwidened.
- **Reason for Rejection:** Per-leaf pure-NumPy host streaming via `pack_values_host` /
  `unpack_values_host(..., align_bytes=64)` operates in 8-bit host buffers at ~1× unpacked model size with direct
  host-to-sharding placement.

### Alternative H: Shared `*_quant_params` Optimizer Label or Adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS`

- **Pros:** Fewer label branches in `meristax.finetune.labels`.
- **Cons:** Group merging intersects tags across leaves sharing a label, so combining `raw_scale` and `raw_zero_point`
  drops both tags on asymmetric LSQ+ models; adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS` disables weight decay on
  all standard QAT master weights instead of keeping ParetoQ zero-decay opt-in.
- **Reason for Rejection:** Five disjoint LLRD-safe non-PEFT label families preserve every quantizer tag and keep
  standard QAT decay defaults intact.

### Alternative I: Hosting LoftQ in `meristax.finetune.peft.lora` Without Host-to-Device Streaming

- **Pros:** Co-locates LoftQ with `apply_lora`.
- **Cons:** Reverses the `quantize -> finetune` package DAG, and running `apply_loftq` on an already GPU-resident dense
  7B model exceeds 16–24 GB single-GPU memory while pure-CPU execution runs ~1,000 SVDs on unaccelerated host CPUs.
- **Reason for Rejection:** Hosting `apply_loftq(..., device=...)` in `meristax.quantize` preserves the one-way DAG and
  streams a CPU-loaded float model one matrix at a time through GPU float32 SVD and `lignax.quantize` within an analytic
  ~5.1 GB peak GPU memory budget.

### Alternative J: Bumping `config.json` to `format_version = 2`

- **Pros:** Distinguishes quantized checkpoints via a top-level integer schema bump.
- **Cons:** Meristax `3.0.0` is unreleased, so introducing `format_version = 2` creates permanent dual-version parsing
  branches before the first `3.0.0` release.
- **Reason for Rejection:** Keeping `format_version = 1` with an optional `"quantization"` object (omitted on float
  checkpoints so float artifacts stay byte-identical) avoids pre-release format fragmentation.

### Alternative K: Implementing Excluded or Parked Quantization Algorithms in Core Quantization

- **Pros:** Covers additional quantization literature inside the initial release.
- **Cons:** Each excluded algorithm listed in [Non-Goals](#non-goals) (CLE, global residual rotations, $\log_2$ ONNX
  softmax grids, gradient-based ApiQ, and KV-cache quantization) either conflicts mathematically with Meristax's
  GELU/SiLU/`LayerScale`/2D RoPE backbones, lacks a native ONNX Q/DQ operator or causal decoder target, or is superseded
  by closed-form CLoQ (planned in `05-calibration-and-ptq.md`) and EfficientQAT.
- **Reason for Rejection:** Scope core quantization strictly to architecture-compatible methods with clear numerical
  contracts and upstream parity fixtures where applicable (`LoftQ`).

## Risks & Mitigations

- **XLA compile-time scaling across ~200 per-layer checkpoint boundaries on 7B models:** Wrapping every quantized
  `Linear` and `Conv` in `_ResolvedLayer` creates ~200 `jax.checkpoint` scopes on a 40-block model. *Mitigation:*
  Verified serially on a synthetic 12-block ViT (`1.33x` `checkpoint=False` compile time, well within the `<= 2.5x`
  target), unit tests enforce deterministic `temp_size_in_bytes` and FLOP budgets, and `checkpoint=False` remains the
  default for inference and smaller backbones.
- **Eager root-level resolution fallback for DEQ and non-`Linear`/`Conv` leaves:** Stopping `_ResolvedLayer` recursion
  inside `DEQBlock`/`DEQCell` and resolving quantized `eqx.nn.Embedding` or bare parameter arrays once at root paths
  means those specific weights remain materialized across backward. *Mitigation:* `weight_plan` excludes embeddings and
  non-`Linear`/`Conv` parameters by default, and DEQ cells reuse a single shared block rather than 40 distinct layers.
- **Custom third-party wrappers omitting class markers:** A user-authored PEFT wrapper that reads `self.base.weight`
  without setting `_reads_base_weight = True` would hit an unresolved `QArray` under `checkpoint=True`; one omitting
  `_is_peft_wrapper = True` could bypass `save_model`'s quantized PEFT guard. *Mitigation:* Both class-marker contracts
  are documented in [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md) and
  [docs/quantization.md](../quantization.md), and `QArray`'s `_NoDirectOpsMixin` fails fast with an explicit error
  rather than silently corrupting math.
- **Host-RAM footprint and `T >= 2` base divergence for 7B LoftQ:** Streaming CPU-loaded 7B weights into GPU SVD fits
  within an analytic ~5.1 GB GPU memory target but still requires analytically ~14 GB (BF16) to ~27 GB (FP32) of host
  RAM, and `num_iters >= 2` alters the quantized base weights so they no longer match standard PTQ checkpoints.
  *Mitigation:* Documented in [docs/quantization.md](../quantization.md) and enforced at reload time by
  `ModelLineage.quantization_fingerprint` and `base_value_hash`.
- **Untrusted quantized checkpoint wire payloads and schema inputs:** Crafted `safetensors` shards or `config.json`
  manifests could declare oversized unpacked shapes, inject non-zero trailing pad bits, supply out-of-range narrow-int
  or codebook indices, or mismatch packed headers against `PlanManifest`. *Mitigation:* Unpacked `CheckpointLimits`,
  shared `PlanManifest`-vs-header validation (including `inspect_checkpoint(path)` without `model=`), and fail-closed
  host code/pad validation run before device placement (see
  [Security, Validation, and Supply-Chain Integrity](#security-validation-and-supply-chain-integrity)).
- **Forward compatibility under `format_version = 1`:** A Meristax `3.0.0` reader fails closed if asked to open a future
  checkpoint whose `config.json["quantization"]` includes `"activations"` (`04`) or `"compute"` (`06`) keys.
  *Mitigation:* Fail-closed unknown-key rejection prevents silent omission of activation quantizers or hardware compute
  wrappers until the reader is upgraded.

______________________________________________________________________

## Non-Functional Requirements

### Performance and Memory Budgets

Analytic decimal-GB projections (`1 GB = 10^9 bytes`) for `dinov3_vit7b16` (6.71B linear parameters across 40 blocks,
`104.86M` groups at `g = 64`, `r = 16` LoRA = `39.32M` params; to be verified on hardware):

| Workload / Configuration                                                    | On-Disk Size                | Peak Load / Init GPU Memory                                      | Persistent GPU Memory                                                   | FP32 AdamW Moment Memory           | Transient Forward/Backward Weight Dequant Memory               |
| :-------------------------------------------------------------------------- | :-------------------------- | :--------------------------------------------------------------- | :---------------------------------------------------------------------- | :--------------------------------- | :------------------------------------------------------------- |
| **FP32 Full Fine-Tune (baseline)**                                          | 26.84 GB                    | ≤ 31.1 GB                                                        | 26.84 GB                                                                | 53.68 GB                           | 0 GB                                                           |
| **BF16 Full Fine-Tune (baseline)**                                          | 13.42 GB                    | ≤ 17.7 GB                                                        | 13.42 GB                                                                | 53.68 GB                           | 0 GB                                                           |
| **NF4 QLoRA (`g=64` FP32 scales, `r=16`, BF16 compute, `checkpoint=True`)** | **3.77 GB** (`U8` packed)   | **~4.0 GB** (per-leaf host->GPU; 7.13 GB host unpacked RAM)      | **3.93 GB** (`3.77 GB` GPU `PjRtBuffer` `u4` + scales + `0.16 GB` LoRA) | **0.31 GB**                        | **+0.05–0.13 GB** (1 linear at a time; dequantize-only remat)  |
| **NF4 QDoRA (`norm_impl="auto"`, BF16, `checkpoint=True`)**                 | 3.77 GB                     | ~4.0 GB                                                          | 3.93 GB                                                                 | 0.31 GB                            | **+0.05–0.13 GB** (`REMAT_SAVE_NAME` + float32 `einsum` norms) |
| **7B LoftQ (`T=5`, `svd="lowrank"`, CPU float -> `device=gpu`)**            | 3.77 GB                     | **~5.1 GB GPU** (incl. 0.7–1.2 GB SVD workspace; ~14–27 GB host) | 3.93 GB                                                                 | 0.31 GB                            | **+0.05–0.13 GB** (same runtime graph as NF4 QLoRA)            |
| **7B `FakeQuantized` E2E-QP (`g=64`, `checkpoint=True`)**                   | N/A (`convert` before save) | N/A                                                              | 26.84 GB (FP32) / 13.42 GB (BF16) + **0.84 GB** LSQ / **1.26 GB** LSQ+  | **0.84 GB** LSQ / **1.68 GB** LSQ+ | +0.05–0.26 GB (1 linear at a time)                             |

Float peak load follows [02-pretrained-weights.md](02-pretrained-weights.md): 1× the target-dtype model plus at most one
4 GiB shard of pending stored-dtype transfers while a shard is placed (`save_model` shards at 4 GiB; the published
`dinov3_vit7b16` checkpoint is 26.86 GB of float32 in 7 shards).

- **Startup latency:** `import meristax` and pure-float model workflows (`prepare_finetune`, `apply_lora`, `save_model`,
  `load_weights`, `count_params`, `extract_features`) never import `lignax` (verified by subprocess import tests).
- **Compiler memory, FLOP, and compile-time verification:** Unit tests verify deterministically via
  `compiled.memory_analysis()` and `compiled.cost_analysis()` that `call_resolved(..., checkpoint=True)` keeps transient
  weight memory depth-invariant across multi-block `QLoRA`, `QDoRA`, and `OrthogonalLinear` models without extra
  base-matmul recomputation on `QLoRA`/`QDoRA`, and retains that budget across nested `call_resolved` calls. Serial
  qualification on a synthetic 12-block ViT measured `1.33x` `checkpoint=False` compile time (`<= 2.5x` target).
- **CI worker memory:** Every offline test runs inside `pytest-xdist`'s ~4 GB per-worker budget on synthetic backbones
  within the existing `finetune` and `other` CI shards (`tests/ci_shards.py`).
- **CPU vs. GPU numerical tolerances:** Tests never assert bit-identity between eager and `jit`/`vmap` outputs on CPU,
  and LoftQ reference parity checks run in `float32` (`JAX_DEFAULT_MATMUL_PRECISION=highest` on GPU).

### Security, Validation, and Supply-Chain Integrity

- **Bounded fail-closed checkpoint header validation:** Every quantized checkpoint validates `CheckpointLimits` on
  `config.json`, packed `safetensors` headers, and unpacked template leaves before reading tensor bytes; cross-validates
  `PlanManifest` against packed shard headers via shared header validation (including in `inspect_checkpoint(path)` with
  `model=None`); rejects unknown keys in `config.json["quantization"]` fail-closed; binds every shard to `config.json`
  via `__metadata__["config_sha256"]`; and verifies exact `tensor_name(key_path) == lignax_path` bijection on save.
- **Strict wire dtype and code-range verification:** Every `QArray` leaf requires exact dtype equality on load;
  `lignax.packing.unpack_values_host` rejects non-zero trailing pad bits on sub-byte `values`; widened sub-byte
  (`bits <= 4`) `QArray.zero_point` leaves are bounds-checked against `[int(fmt.qmin), int(fmt.qmax)]` directly in
  `int8`/`uint8` before aligned casting; and `lignax.packing.validate_codes_host` validates narrow-integer and codebook
  bounds on `bits >= 5` `values` and `zero_point` leaves on host before device placement.
- **Unconditional adapter lineage verification:** `load_delta` validates
  `bundle.lineage.quantization_fingerprint == extract_quantization_fingerprint(base_model, include_compute_dtype=False)`
  unconditionally *prior to* applying the adapter codec, alongside canonical `base_value_hash` verification, across all
  8 `DeltaCodec`s covering 13 PEFT methods.

### Compatibility and Rollout

- **Zero regression on float checkpoints and models:** Float checkpoints omit `config.json["quantization"]` and remain
  byte-identical to [02-pretrained-weights.md](02-pretrained-weights.md). Float `count_params`, `TrainableReport`
  fingerprints, `hash_inexact_pytree`, and `encoder_array_digest` outputs remain byte-identical.
- **Documentation and API reference sync:** Public `meristax.finetune` additions (`quant_scales_trainable_spec`,
  `TrainableSpec.train_quant_scales`, `DoRAConfig.norm_impl="auto"`) regenerate `docs/finetuning/api/` via
  `docs/finetuning/generate_api_reference.py`, and all `README.md` / `docs/` snippets use `mxq` / `mxft` aliases and run
  under `tests/test_docs_snippets.py`.

______________________________________________________________________

## Additional Resources

- Implementation contracts listed under [Implementation Contracts](#implementation-contracts).
- Meristax design and policy docs: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/quantization.md](../quantization.md), [docs/stability.md](../stability.md), [docs/testing.md](../testing.md),
  and [docs/performance.md](../performance.md).
- Companion repository specifications (external repositories): `lignax` `docs/designs/01-core-spine.md` and `auxinax`
  `docs/designs/01-quantization-routing-and-steps.md`.
- Reference papers:
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Liu et al., *ParetoQ: Scaling Laws in Extremely Low-Bit LLM Quantization*, 2025
    ([arXiv:2502.02631](https://arxiv.org/abs/2502.02631)).
  - Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models* (E2E-QP), ACL 2025
    ([arXiv:2407.11062](https://arxiv.org/abs/2407.11062)).
  - Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023
    ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314)).
  - Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, ICML 2024
    ([arXiv:2402.09353](https://arxiv.org/abs/2402.09353)).
  - Li et al., *LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models*, ICLR 2024
    ([arXiv:2310.08659](https://arxiv.org/abs/2310.08659), reference `huggingface/peft` `loftq_init`).

## Future Improvements

- **Activation sites and ONNX export (`04-activation-quantization-and-onnx.md`, planned):** Extends
  `config.json["quantization"]` with an `"activations"` key while reusing this spec's `QArray` PyTree and checkpoint
  loading pipeline.
- **Calibration collectors and cross-layer PTQ (`05-calibration-and-ptq.md`, planned):** Reuses `apply_loftq`'s stripped
  base + delta lineage contract for closed-form calibrated CLoQ initialization and builds mixed-precision `QuantPlan`
  rule helpers atop `mxq.weight_plan`.
- **Low-precision hardware compute wrappers (`06-low-precision-compute.md`, planned):** Extends
  `config.json["quantization"]` with a `"compute"` key and introduces hardware-native `QuantizedLinear` compute wrappers
  without colliding with this spec's canonical `eqx.nn.Linear(weight=QArray)` PyTree.
