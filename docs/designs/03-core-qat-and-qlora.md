# Core Quantization: QAT, QLoRA/QDoRA/LoftQ, and Packed Safetensors Checkpoints

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-11

______________________________________________________________________

## Overview

This specification integrates `lignax` (`v0.3.0`) into `meristax` (`v3.0.0`, JAX and Equinox multimodal models across
vision, language, audio, tabular, and time-series) and aligns Meristax's parameter metadata and fine-tuning plans with
`auxinax` (`v3.0.0`, Meristax's companion optimizer and training-step library). In `lignax`, `QSpec` describes a
quantization format and range rule, `QuantPlan` defines path and module targeting rules, `PlanManifest` records the
concrete per-path encodings extracted from a converted model, `QArray` stores frozen quantized tensors (`values`,
`scale`, optional `zero_point`, and optional second-level `global_scale`), and `FakeQuantized` pairs a trainable
floating-point master weight with a `LearnedQuantizer` or `StaticQuantizer` for quantization-aware training (QAT).
Throughout this document, `mxq` denotes `meristax.quantize` and `mxft` denotes `meristax.finetune`.

The design connects five parts of the training and deployment workflow.

- **Core dependency and stateless parameter metadata:** Depends on `lignax>=0.3.0,<0.4.0` (locked in `uv.lock`) while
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
- **Per-layer weight rematerialization.** `mxq.call_resolved` keeps the stored Equinox tree intact. With
  `checkpoint=True`, temporary wrappers, scheduling barriers and a named save policy target the transient memory used by
  dense weight materialization. Activation checkpointing is independent. A packed lookup uses indexed access in either
  mode.
- **Packed `safetensors` checkpoints.** The optional `config.json["quantization"]` object extends
  [pretrained weights](02-pretrained-weights.md) under `format_version = 1`. Host codecs pack sub-byte codes and check
  their ranges. A template can preserve an entire resized quantized head. Save a quantized base separately from its PEFT
  adapters.
- **Core model APIs.** `mxq.weight_plan` selects compatible projections. `mxq.apply_loftq` initializes adapters over a
  newly quantized base. `mxq.prepare_fixed_codes` and `mxq.freeze_codes` bracket quantizer tuning on a converted base.
  Lignax owns presets, hardware-independent quantization, compute-dtype switching, dry-run audits and byte accounting.

The [implementation contracts](#implementation-contracts) describe the directory-level invariants. Related designs cover
[activation quantization and ONNX](04-activation-quantization-and-onnx.md),
[calibration and post-training quantization](05-calibration-and-ptq.md),
[low-precision compute](06-low-precision-compute.md) and [recipe comparison](08-recipe-comparison.md).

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
  - Depend on `lignax>=0.3.0,<0.4.0` in `pyproject.toml` `[project.dependencies]`. Keep top-level `import meristax` and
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
  - Stream `mxq.apply_loftq(..., num_iters=1, svd="lowrank" | "full", device=...)` from a host-resident base one matrix
    at a time. Compare FP32 full-SVD reconstructions with the `huggingface/peft` `loftq_init` fixture.
  - Fail fast with `ValueError` (never `TypeError`) on PiSSA initialization, quantized adapter merging/unmerging (while
    keeping the unmerge check inside `strip_lora` a no-op on unmerged wrappers and preserving dense 4D `Conv` / 1D norm
    ScaleShift merges), `merge_peft`, and all 12 `meristax.finetune.merging` routines so `prepare_finetune` sets
    `TrainableReport.mergeable = False`.
  - Maintain `trainable_params + sum(frozen_by_label.values()) == total_params` and quantization-aware `model_signature`
    / `plan_fingerprint` in `TrainableReport`, canonicalize sub-byte `QArray` values in PyTree hashing (keeping float
    digests stable where the logical inputs are unchanged), and verify `ModelLineage.quantization_fingerprint` before
    applying an adapter codec in `load_delta`.
- **Per-layer weight rematerialization with two local `meristax.vision` introspection hooks:**
  - Ship `mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` using ephemeral per-layer
    wrapping with dynamic-array scheduling barriers and a generic named-intermediate save policy when `checkpoint=True`.
    Preserve bit-identical stochastic QAT RNG draws against `checkpoint=False`, preserve existing resolution wrappers
    across nested `call_resolved` and `cost_analysis` calls and skip per-layer rematerialization inside deep equilibrium
    (DEQ) `DEQBlock`/`DEQCell` fixed-point loops. Target a single projection's transient dense weight storage
    (analytically ~0.05–0.13 GB on 7B BF16). Verify peak memory on each compiler and device.
  - Guard direct unwrapped calls to `extract_features` and `AttentionPoolingProbe` with an actionable `TypeError` naming
    `mxq.call_resolved` while allowing probe wrappers inside `mxq.call_resolved(..., checkpoint=True)`. Trace unpacked
    quantized models in `meristax.utils.cost_analysis` with dynamic weights and render `mxq.call_resolved` usage
    snippets in quantized Hub model cards.
- **Pure-NumPy host-streamed packed `safetensors` checkpoints with byte-identical float output:**
  - Persist quantized weights, activation sites, compute policies and any resident packed lookup paths in the optional
    `config.json["quantization"]` object. Bind it to every shard with `__metadata__["config_sha256"]`. Float checkpoints
    omit it and retain the format in [pretrained weights](02-pretrained-weights.md).
  - Stream sub-byte weights in complete host rows and validate narrow-integer, codebook and widened sub-byte zero-point
    ranges. Load directly to the target device or replicated `NamedSharding`, respecting each table's residency.
  - Cast only unquantized float leaves while updating `QArray.compute_dtype` on `dtype=` loads (including kept leaves),
    support float and pre-quantized targets under `strict=False` and atomic quantized head preservation under
    `ignore_mismatched_head=True`, expose `CheckpointInfo.quantization` (validating headers even when `model=None`), and
    reject active training weights or learned quantizers, 0D sub-byte `QArray`, packed arrays outside eligible lookups
    and quantized models holding any PEFT wrapper in `save_model` without importing `meristax.finetune`.
- **Core `meristax.quantize` entry points and offline CI verification.**
  - Export `apply_loftq`, `call_resolved`, and `weight_plan` from `meristax.quantize`, delegating Equinox-independent
    presets, plan audits, byte accounting, compute-dtype switching, host codecs, and prefix-aware resolution to
    `lignax v0.3.0`.
  - Run all quantization tests offline across the existing `finetune` and `other` CI shards (`tests/ci_shards.py`, \<4
    GB per `pytest-xdist` worker) and keep `docs/reference/api/finetuning/` API reference synced.

## Non-Goals

- **Activation quantization sites and ONNX export:** Unfused XLA attention consolidation, named
  `StaticQuantizer`/`DynamicQuantizer` activation sites, `config.json["quantization"]["activations"]`, and `jax2onnx`
  ONNX Q/DQ export belong to `04-activation-quantization-and-onnx.md`.
- **Calibration collectors, mixed-precision allocation, and cross-layer PTQ:** Streaming calibration collectors
  (min-max, histogram, $H = X^\top X$, Fisher diagonal), SmoothQuant, AWQ, RepQ-ViT, calibrated CLoQ QLoRA
  initialization, mixed-precision `TargetSpec` rule helpers, and model-side drivers for GPTQ / AdaRound / Fisher
  allocation belong to `05-calibration-and-ptq.md`.
- **Hardware compute policies.** `ComputeLinear`, `lignax.compute.linear`, batched token dispatch, stochastic backward
  products, random Hadamard transforms and `config.json["quantization"]["compute"]` belong to
  [low-precision compute](06-low-precision-compute.md). Its delayed FP8 observation experiment is separate from the
  supported compute policies.
- **Excluded or parked quantization algorithms:** Cross-Layer Weight Equalization (CLE, requires piecewise-linear ReLU
  homogeneity and fails on GELU/SiLU backbones), full-graph residual-stream rotations (QuaRot, SpinQuant, OstQuant,
  FlatQuant, which do not commute with `LayerScale` and 2D rotary position embeddings (RoPE) in DINOv2/v3, SAM 3.1, and
  ConvNeXt), $\log_2$ ONNX softmax grids (no native ONNX Q/DQ operator), block-wise gradient ApiQ initialization
  (requires an additional calibration optimizer) and autoregressive KV-cache quantization (requires a causal decoder
  with a KV cache).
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
- **Question 2 (Resolved — Cross-library `lignax v0.3.0` boundary):** Upstream pure-NumPy host packing and code
  validation, NF4 presets, tree byte accounting, compute-dtype switching, prefix-aware resolution, and internal $O(1)$
  exact-path `Or` indexing into `lignax v0.3.0`, keeping `meristax.quantize` focused on Equinox integration
  (`weight_plan`, `call_resolved`, `apply_loftq`). See
  [Technical Plan §1](#1-cross-library-packaging-and-one-way-import-dag) and
  [Alternative E](#alternative-e-hosting-nf4_spec-model_nbytes-rule_from_target-and-preset-plan-wrappers-in-meristaxquantize).
- **Question 3 (Resolved — Scale-only E2E-QP selection):** Expose
  `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` (mirroring `bitfit_trainable_spec`) plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False`. See
  [Technical Plan §2](#2-stateless-lazy-tag-delegation-disjoint-llrd-groups-and-scale-only-qat) and
  [Alternative F](#alternative-f-adding-modequant_scales-to-trainablemode).
- **Question 4 (Resolved — Quantized PEFT save contract):** Reject PEFT wrappers in `save_model` via `_is_peft_wrapper`
  class markers (without importing `meristax.finetune`) strictly when quantized nodes are present, saving quantized PEFT
  / LoftQ models as `(q_base via save_model after stripping adapters, adapter via save_delta)`. See
  [Technical Plan §5](#5-pure-numpy-host-streamed-packed-safetensors-checkpoints).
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

- **Given** a model with unpacked integer `QArray` weights, single-level FP32 scales and a floating task head, a
  researcher wants to tune the dequantizer while keeping the integer codes and head fixed.
- **When** the researcher calls `tuning = mxq.prepare_fixed_codes(converted)` and
  `plan = mxft.prepare_finetune(tuning, trainable=mxft.quant_scales_trainable_spec())`, training uses
  `mxq.call_resolved(plan.combine(params), loss_fn)`. Pass `train_zero_points=True` to `prepare_fixed_codes` to tune
  existing asymmetric offsets as well.
- **Then** only `"quant.scale"` and any opted-in `"quant.zero_point"` leaves enter `plan.trainable` with no weight
  decay. For the [7B model with groups of 64](#performance-and-memory-budgets), FP32 AdamW moments cost about 0.84 GB
  for scales or 1.68 GB for scales and offsets. `mxq.freeze_codes(plan.combine(params))` restores the deployment weights
  with identical codes. To also train a floating head, use `quant_scales_trainable_spec(train_head=True)`.

The same selector on `FakeQuantized` leaves freezes the latent weights but recomputes integer codes as quantizer
parameters change. Use `lignax.convert` before `prepare_fixed_codes` for fixed-code tuning.

### CUJ 3: Single-GPU 7B NF4 QLoRA / QDoRA Fine-Tuning with Per-Layer Weight Rematerialization

- **Given:** An engineer has a single 24 GB GPU and loads or quantizes `dinov3_vit7b16_pretrain_lvd1689m` (40 blocks)
  into 4-bit NormalFloat (`lignax.presets.nf4`, block size 64, single-level FP32 scales, `compute_dtype=jnp.bfloat16`).
- **When:** The engineer applies `mxft.apply_lora` or `mxft.apply_dora` (where `DoRAConfig.norm_impl="auto"` selects
  `"factored"` automatically on quantized bases), prepares a fine-tuning plan with `mxft.prepare_finetune`, and
  evaluates training losses inside `mxq.call_resolved(peft_model, loss_fn, checkpoint=True)` (including when composed
  inside `mxft.LinearProbe` or `mxft.AttentionPoolingProbe`).
- **Then:**
  - The default LoRA and DoRA selectors match `attention.qkv` and `attention.proj` across all 40 blocks, including
    bias-free quantized QKV layers. Add MLP projections explicitly to adapt them as well.
  - QDoRA initializes `magnitude` from the decoded row norms, accumulates in at least FP32 and preserves unit scaling on
    finite, representable initial rows above the normalization floor.
  - `QArray` weights and scales stay frozen in `plan.frozen`. `TrainableReport` satisfies
    `trainable_params + sum(frozen_by_label.values()) == total_params` and reports `mergeable=False`.
  - Probe wrappers execute inside `call_resolved` without triggering `extract_features`'s unwrapped-quantized
    `TypeError`.
  - Check `checkpoint=True` against the no-checkpoint output and gradients. Measure transient memory and matmul
    recomputation on the target backend. A single BF16 projection here costs ~0.05–0.13 GB.

### CUJ 4: Single-GPU 7B Data-Free LoftQ Initialization and Reproducible Adapter Save/Reload

- **Given:** A researcher has a single 16–24 GB GPU, loads a 7B floating-point checkpoint into host CPU RAM via
  `meristax.from_pretrained(source, device=cpu_device)`, and wants quantization-error-minimizing LoftQ initialization
  (`num_iters=1` for a shared PTQ base, or `num_iters=5` for alternating low-bit recovery).
- **When:** The researcher calls
  `loftq_model = mxq.apply_loftq(float_model, plan, lora_config, num_iters=T, device=gpu_device, key=key)`, fine-tunes
  the adapter, extracts `q_base = mxft.strip_lora(trained)`, saves `q_base` with `save_model` (required when `T >= 2`),
  and saves the adapter delta with `mxft.save_delta(trained, delta_dir, base_model=q_base)`. Omitting `base_model`
  requires a training plan or `TrainableSpec` selecting only adapters.
- **Then:**
  - `apply_loftq` streams one matrix at a time onto `gpu_device` for quantization and FP32 SVD. It moves the other
    leaves to the selected device and wraps target linears outside the quantization plan as float `LoRALinear` layers.
  - Under `svd="full"`, check decoded weights and effective deltas `s * B @ A` against the PEFT fixture. With
    `alpha == rank` and ordinary LoRA scaling, the factors also agree after aligning singular-vector signs.
  - `strip_lora` returns the unmerged quantized base. `save_delta` records its quantization structure and
    `mxft.load_delta` accepts changes to `QArray.compute_dtype`. An incompatible quantization structure fails before
    codec application. Supply `base_model=q_base` at save time to bind the adapter to the exact base values as well.

### CUJ 5: Host-Streamed Packed `safetensors` Save, Multi-GPU Sharded Reload, and `dtype=` Compute Casting

- **Given:** A maintainer or user holds a converted `QArray` model (NF4, INT4, FP8, MXFP4, or NVFP4, with or without
  `eqx.nn.State`).
- **When:** The user saves with `meristax.serialization.save_model`, inspects with `inspect_checkpoint` (with or without
  `model=`), and reloads with `meristax.from_pretrained(..., dtype=jnp.bfloat16, device=replicated_sharding)` or
  `meristax.from_pretrained(..., num_classes=10, ignore_mismatched_head=True)`. For stateful models, pass `state=` to
  `save_model` and restore both the model and its state with `meristax.from_pretrained_with_state`.
- **Then:**
  - `save_model` streams packed weights through host codecs and omits the quantization object for float models.
  - `inspect_checkpoint` populates `CheckpointInfo.quantization` and compares manifest entries with shard headers and
    unpacked `CheckpointLimits`, even without a model. Checking a lookup's owner requires the template.
  - `from_pretrained` validates pad bits and code ranges, restores the requested residency and places arrays on
    `replicated_sharding`. `dtype=` casts ordinary floating leaves and sets `QArray.compute_dtype`. Codes and scales
    keep their original dtypes. With `ignore_mismatched_head=True`, retain the freshly initialized values for all
    children of a mismatched quantized head weight.

### CUJ 6: Fail-Fast Diagnostics on Incompatible Operations

- **Given:** A user holds a `QArray` model, a `QArray` + PEFT model, a packed dense `QArray(packed=True)` model or an
  unconverted `FakeQuantized` model.
- **When:** The user invokes `mxft.extract_features` / `AttentionPoolingProbe` directly outside `mxq.call_resolved`;
  passes `PiSSAConfig` / `init="pissa"` to `apply_lora`; calls `merge_peft`, per-method merges, or any
  `meristax.finetune.merging` soup function; or passes packed dense `QArray(packed=True)`, unconverted `FakeQuantized`,
  a 0D sub-byte `QArray`, or a quantized model with PEFT wrappers to `save_model`.
- **Then:** Unwrapped `extract_features` / `AttentionPoolingProbe` calls raise `TypeError` naming `mxq.call_resolved`,
  and every invalid initialization, merge, soup, packed-input, or checkpoint call raises `ValueError` naming the
  supported workflow (`lignax.convert`, `lignax.unpack_tree`, `mxq.apply_loftq`, or `strip_lora` + `save_model` +
  `save_delta`).

## Technical Plan (Architecture)

### Indexed embedding storage and identity

Give `mxq.WeightPTQConfig` an explicit plan for an untied `eqx.nn.Embedding.weight` and set `packed_embeddings="rtn"` or
`"mse"`. The owner must be exactly `eqx.nn.Embedding`, with positive `(num_embeddings, embedding_size)` matching the
logical shape, `row_ndim=1` and at most four bits per code. The compute dtype must represent NaN for invalid IDs,
including after a `dtype=` override. Reject a shared table or an `eqx.nn.Shared` ancestor. Check for aliases before
quantization and again in the loading template before shape tracing or weight replacement can erase them. A template
already reduced to independent shape descriptors cannot reveal an original tie.

Both modes of `mxq.call_resolved` replace each eligible lookup with a temporary `_ResolvedEmbedding`. Its scalar call
uses `lignax.gather`. Batch IDs with `jax.vmap`. Static attributes such as `embedding_size` remain visible. Direct
`.weight` reads, tied projections and other table-wide operations require unpacking first.

The optional sorted `resident_packed` manifest binds residency to checkpoint integrity. Absent metadata means unpacked
restore. Validate the code range, tail bits, layout, allocation limits and template owner before device placement. An
OIHW row layout uses three trailing dimensions per output row and still restores into an unpacked kernel. Both legacy
readers and native layout checks are exercised in
[checkpoint tests](../../tests/quantize/test_quantized_checkpoints.py).

Quantized content hashes stream the same logical codes and calibration arrays regardless of residency. Changing a scale
changes the value digest. The separate structural fingerprint records the encoding. A packed table stays frozen and
outside linear adapter targeting. The [offline recovery example](../research/quantized-recovery.md) compares scale-only
fitting, QAT and adapters on independent copies with separate optimizer states. See
[QLoRA](https://arxiv.org/abs/2305.14314) and its [reference implementation](https://github.com/artidoro/qlora) for the
frozen-base approach.

### Implementation Contracts

The per-directory `EGM.md` contracts document the concrete functions, signatures, error types, private helpers, and
module invariants implementing this design. This specification does not repeat them:

- [src/meristax/EGM.md](../../src/meristax/EGM.md): packed quantized `safetensors` checkpoints
  (`meristax.serialization`, `_safetensors`, `_io`, `_hub`), `CheckpointInfo.quantization`, quantized Hub model cards,
  and `count_params` / `cost_analysis`.
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md): canonical quantization tags (`meristax.core.tags`),
  stateless lazy `lignax.leaf_roles` delegation (`meristax.core.parameters`), and the shared lazy quantization bridge
  (`meristax.core._quantize`).
- [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md) covers batched dispatch, mask and key routing
  and attribute access on temporary resolution wrappers.
- [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md) covers `weight_plan`, `call_resolved`,
  `prepare_fixed_codes`, `freeze_codes`, `apply_loftq` and the resolution wrappers.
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
                    ├── QAT: lignax.prepare ─► FakeQuantized ─► mxft.prepare_finetune ─► Auxinax
                    │         └─ mxq.call_resolved(..., checkpoint=True) ─► lignax.convert ─► QArray
                    │
                    ├── Fixed-code tuning: integer QArray ─► mxq.prepare_fixed_codes ─► scale-only plan
                    │         └─ mxq.call_resolved ─► mxq.freeze_codes ─► QArray with unchanged codes
                    │
                    └── Adapters: quantize, then wrap (or initialize jointly with mxq.apply_loftq)
                              └─ mxq.call_resolved(..., checkpoint=True) ─► save bare base and adapter separately
                                       └─ meristax.from_pretrained + mxft.load_delta
```

### 1. Cross-Library Packaging and One-Way Import DAG

`meristax` depends on `"lignax>=0.3.0,<0.4.0"` in `pyproject.toml` (locked in `uv.lock`). `lignax v0.3.0` provides five
Equinox-independent primitives (plus internal $O(1)$ exact-path `Or` indexing):

1. Pure-NumPy and `ml_dtypes` host codecs in `lignax.packing`. For non-scalar codes up to four bits, `pack_values_host`
   packs into uint8 lanes and `unpack_values_host` restores native codes in an array aligned to 64 bytes by default.
   Supply the packed layout for multi-axis rows. Match `lignax.pack_tree` and `unpack_tree` bit-for-bit without JAX
   device calls. Check trailing pad bits and use `validate_codes_host` for code bounds.
1. 4-bit NormalFloat presets (`lignax.presets.nf4`, `make_nf4(block_size=64, *, two_level_scale=False)`).
1. Physical byte accounting (`lignax.tree_nbytes(tree, *, packed=False)`).
1. Prefix-aware resolution (`lignax.resolve(..., prefix="")`) and internal `frozenset[str]` exact-path `lignax.Or`
   indexing so grouped `weight_plan` rules match in $O(1)$ per leaf.
1. Compute-dtype switching (`lignax.with_compute_dtype(tree, compute_dtype)`) without casting unquantized float leaves.

Top-level `import meristax` and pure-float `meristax.core` paths never import `lignax`. Shared inspection lives in
`meristax.core._quantize`. Weight checks such as `has_quantized_weights` short-circuit in $O(1)$ when
`"lignax" not in sys.modules`. Activation and compute wrapper checks use Meristax markers and can still traverse the
tree.

```text
meristax.quantize (mxq, explicitly imported)
  ├──► lignax
  ├──(lazy)──► meristax.finetune.peft.{_common, _compat, lora}
  ├──(lazy)──► meristax.serialization (compare_ptq)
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
- **Quantizer-parameter selection.**
  `mxft.quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False)` isolates learned scales
  and zero points. `TrainableSpec.train_quant_scales=True` adds them to a non-full, non-frozen selection, such as a PEFT
  plan. With `FakeQuantized` this still recomputes codes each forward pass.
- **Fixed-code tuning.** For the end-to-end update in [EfficientQAT §3](https://arxiv.org/abs/2407.11062), start with
  unpacked converted integer weights, single-level FP32 scales and no compute wrappers. `mxq.prepare_fixed_codes`
  retains the original `QArray` and copies scales into trainable FP32 leaves. `train_zero_points=True` also copies
  existing asymmetric offsets. During `call_resolved`, clamp scales at `min_scale` (default `1e-8`), bound zero points
  to the code range and round them with a straight-through derivative. Gradients at the constraints can move parameters
  back in range. `mxq.freeze_codes` returns deployment arrays with the original integer codes and constrained
  parameters. The copied parameters and the frozen payload retain the original weight's logical tags, so an exact-path
  buffer exclusion survives this transition. `freeze_codes` only finalizes weights. Convert learned activation
  quantizers separately and realign eligible integer biases to the final grid before saving.

#### Teacher targets for recovery

Keep teacher evaluation and replay in examples. The
[classification example](../../examples/finetuning/quantized_recovery.py) caches stopped FP32 logits. For
[temperature distillation](https://arxiv.org/abs/1503.02531v1), divide both logit arrays by the same positive
temperature `T` and multiply `softmax_cross_entropy_with_logit_targets` by `T²`. The example uses `T=1`. Recalibrate
after the float warm-up, rebuild the trainable plan at an accepted-update boundary and restore optimizer state only for
compatible leaves. The prepared training model includes `LearnedQuantizer.base_scale` in `plan.frozen`. Persist those
calibration values together with the trainable leaves and bind the complete model digest to the step checkpoint. Verify
the resumed converted model against an uninterrupted copy.

The [retrieval example](../../examples/finetuning/quantized_retrieval.py) compares a supervised student with live and
cached teacher supervision, starting from the same packed NF4 lookup, BF16 adapter parameters and fresh AdamW state. It
also tests the cached objective with the same projection quantized to NF4 and the lookup changed to INT8 or packed INT4,
plus a BF16 control for both layers. The example uses companded moments and fixes the adapter initialization, mask and
rows across all arms. Its supervised loss uses query-to-document cross entropy on cosine logits divided by 0.2. Each
valid query has one positive and all other valid documents are negatives. Stop gradients through both teacher towers.
Zero padded rows before normalization and use
[`truncate_embeddings`](../../src/meristax/multimodal/models/embeddinggemma2/text.py) to L2-normalize the requested
prefix in FP32. Treat the prefix as a deployment choice. Support for trained nested representations depends on the
encoder, as in [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147v4).

For valid normalized student queries `S`, teacher queries `T` and fixed teacher documents `D`, the proposed surrogate
adds these three equally weighted penalties to the supervised loss. Each denominator counts only valid entries. Return
zero for an empty comparison set.

| Term         | Computation                                                                             | Independent control                                                                                                                                                                                                               |
| ------------ | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Coordinates  | Mean squared difference between `S` and `T` across valid rows and features              | Compare normalized coordinates with [VLE-Quant](https://arxiv.org/abs/2612.21345v1) and its [feature loss](https://github.com/snudatalab/VLE-Quant/blob/87c9dcb26f6941fb591a41d0b8ecf0fed49d47a4/src/quant/vle_quant.py#L35-L49). |
| Relations    | Mean squared difference between `S @ S.T` and `T @ T.T` over ordered off-diagonal pairs | With five valid rows there are 20 terms. A common rotation preserves the Gram matrix.                                                                                                                                             |
| Frozen index | Mean square of `(S - T) @ D.T` over all valid query-document pairs                      | With five queries and eight documents compare 40 scores, including 35 negatives. A rotated query can disagree with the fixed corpus.                                                                                              |

[Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068v1) uses
[distances and angles](https://github.com/lenscloth/RKD/blob/0a6c3c0c190722d428322bf71703c0ae86c25242/metric/loss.py#L109-L138).
[Similarity-Preserving Knowledge Distillation](https://arxiv.org/abs/1907.09682v1) includes
[Gram-row normalization](https://github.com/HobbitLong/RepDistiller/blob/b84f547c5db6a35318d4671d7d5c4de74c822403/distiller_zoo/SP.py#L7-L30).
Here the Gram matrix uses normalized features and excludes the diagonal. The frozen-index term directly checks
compatibility with earlier representations, a concern in
[backward-compatible representation learning](https://arxiv.org/abs/2003.11942v2). These references motivate the
controls. The combined loss is specific to this example.

[Recovery tests](../../tests/quantize/test_recovery.py) compare compact NumPy calculations with padded JIT losses,
differentiate through both teacher inputs and the student, and verify a frozen-versus-rebuilt index counterexample. With
one relevant item at one-based rank `r`, nDCG@10 is `1 / log2(r + 1)` for `r <= 10` and zero otherwise. Break ties in
index order. See [the retrieval guide](../research/quantized-recovery.md#check-a-frozen-retrieval-index) for cache
identity, memory costs and deployment evaluation.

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

- **Logical discovery and edits.** A `QArray` has a floating scale, and `FakeQuantized` has a floating master weight.
  Parameter discovery maps both back to the logical owning slot. On `quant.frozen` children, match `TargetSpec` globs
  against that slot, so `exclude=("*.scale",)` can exclude `LayerScale` without dropping quantized linears. Apply
  disjoint replacements in one tree traversal. PEFT wrappers carry `_is_peft_wrapper`. Those that read the base weight
  directly, including `DoRALinear` and `OrthogonalLinear`, also carry `_reads_base_weight`. PiSSA and dense adapter
  folds require dense weights. Stripping unmerged LoRA leaves its quantized base intact.
- **LoRA precision and targeting.** Evaluate two contractions instead of forming a full delta for each training step.
  When both inputs and the first factor are FP16, LoRA, LoRA-FA, AdaLoRA, RandLoRA and VeRA keep the rank projection and
  its cotangent in FP32. An intermediate may exceed FP16 range even when the second factor or its scale is zero.
  `delta_weight()` returns the adapter dtype. Merging uses a separate wide result so that only the final weight needs to
  fit the base dtype. For dense [LoRA](https://arxiv.org/abs/2106.09685) and [VeRA](https://arxiv.org/abs/2310.11454)
  folds, follow the [LoRA reference](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py#L121-L132) and
  [PEFT's VeRA projection](https://github.com/huggingface/peft/blob/main/src/peft/tuners/vera/layer.py#L197-L227). Use
  the highest matmul precision for the dense products. Add a wider delta before casting the result to the base dtype.
  Low-precision storage can lose information even when the subtraction on unmerge is exact. LoRA, PiSSA, EVA and
  RandLoRA support named segments in equal-width fused Q/K/V rows. LoRA-FA, AdaLoRA and FourierFT reject explicit
  segment requests on a matched fused layer. Use a whole fused projection or separate projections. LoRA, LoRA-FA and
  DoRA apply dropout to adapter inputs only. Forward the key and training mode through the host. The serialized adapter
  retains its dropout configuration.
- **LoRA-FA.** Keep `A` frozen and precompute `K = pinv(A @ A.T + gram_ridge * I)` in FP32. With `custom_vjp=True` and
  `gradient_mode="corrected_v3"` the backward rule transforms only the `B` cotangent to `G_B @ K / s²`. The input
  gradient remains the ordinary derivative. The default ridge is `1e-6` and the default rows are orthonormal. Both
  `custom_vjp=False` and `gradient_mode="frozen_A"` return raw gradients. Auxinax's `adapter_method_from_plan` detects
  the mode and ridge to apply the transform exactly once. See [Algorithm 1](https://arxiv.org/html/2308.03303v3) and
  [PEFT's optimizer](https://github.com/huggingface/peft/blob/main/src/peft/optimizers/lorafa.py).
- **[PiSSA](https://arxiv.org/abs/2404.02948).** Take an economy SVD over selected dense output rows. Clip rank to the
  smaller matrix dimension before computing the scale and split the principal singular values between the factors as in
  [PEFT](https://github.com/huggingface/peft/blob/main/src/peft/utils/loftq_utils.py). The default frozen residual
  subtracts the active update after casting, including rank and segment masks. Keep this offset in `base_weight_delta`
  for stripping and reload. Only unsupported SVD or linear algebra exceptions can trigger a warning and random fallback.
  Nonfinite inputs, stored factors or residuals fail.
- **[EVA](https://arxiv.org/abs/2410.07170).** Use an economy SVD of raw rows, a saved spectrum and directions, or a
  covariance eigendecomposition. Check finite inputs and directions. Reserve per-layer minima and merge descending
  squared singular values normalized by total layer variance, bounded by the global budget and per-layer caps. A
  truncated spectrum needs `total_variance` for the full denominator. Otherwise the retained energy defines it. Resolve
  ties by logical ID then component order. Centering reduces the sample rank bound by one. Rank-zero modules stay
  unchanged. Compare [PEFT's allocation](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/eva.py) and
  [variance ratios](https://github.com/huggingface/peft/blob/main/src/peft/utils/incremental_pca.py). Meristax defaults
  to uncentered inputs, fixed `lora_alpha=16` and no per-layer cap. Both EVA and PiSSA solve in at least FP32 and can
  temporarily replicate a sharded matrix. Place factors along the input and output feature partitions, with the rank
  axis replicated.
- **QDoRA norms.** `DoRAConfig.norm_impl="auto"` selects `"factored"` on quantized weights and `"dense"` on float
  weights. Compute the initial magnitude from deterministic decoded weights, using at least FP32 for norms and the base
  dtype for storage. Unit scaling at zero `B` requires finite matching magnitudes at storage precision and
  `norm >= eps`. `norm_gradient="full"` differentiates through the norm. `"detached"` holds it constant as in
  [DoRA §4.3](https://arxiv.org/html/2402.09353v3). On a resolved direction up to 2 MiB, use direct norms. For larger
  factored norms, save `base_sq` and `base_cross` under `REMAT_SAVE_NAME`. If any expanded squared norm is nonfinite,
  tiny or below `1e-2 * (base_sq + delta_sq)`, recompute this layer's norms directly in row tiles, targeting 2 MiB per
  tile with a minimum of one row and a maximum of 128. Preserve the FP16 or BF16 rounding of the decoded matrix before
  widening it for the norm. Keep FP32 adapter rows at their original precision in both the base cross product and the
  Gram matrix. Request the highest matmul precision for the direction and the norm so their cancellation agrees. On JAX
  0.11.2, bound the mixed cross product's scratch with 32 MiB row tiles and recompute each tile in the backward pass.
  JAX 0.12.1 fuses the widening with the direct product. Check the norm, both factor gradients and the normalized output
  against a collinear FP32 update over a BF16 basis, including near cancellation. The cast back to the activation dtype
  must also survive fusion. Verify by passing coordinate vectors through a zero-B projection, with and without
  rematerialization. The outputs select exact decoded columns and the magnitude gradient is determined by their squared
  lengths and the full row norms.
- **Host-to-device layer-streamed LoftQ (`mxq.apply_loftq`):** Validates arguments upfront (accepting exact `LoRAConfig`
  and `RsLoRAConfig` with `init="kaiming_A_zero_B"`, `alpha > 0`, dynamic ranges, `rounding="nearest"`, non-empty
  $\text{target} \cap \text{plan}$, and explicit `key` when `svd="lowrank"` or $\text{target} \setminus \text{plan}$ is
  non-empty) and streams a host-loaded model onto `device` across four partitions:
  1. **$\text{target} \cap \text{plan}$:** Transfers one matrix $W_{\text{phys}}$ at a time onto `device` and runs
     $T = \text{num\_iters}$ float32 alternating steps preserving physical layout:
     $\Delta_{\text{phys}} = (s B_{t-1} A_{t-1})^\top$ when `fan_in_fan_out=True` else $s B_{t-1} A_{t-1}$,
     $Q_t = \text{round\_to\_nearest}(W_{\text{phys}} - \Delta_{\text{phys}}, \text{spec}, \text{compute\_dtype}=\text{eff\_cd})$,
     logical residual $R_t = (W_{\text{phys}} - \text{dequantize}(Q_t))^\top$ (or untransposed) with unselected
     `projection_segments` rows zeroed, rank-$r$ SVD $U_r \Sigma_r V_r^\top \approx R_t$ (QR-stabilized randomized
     subspace iteration for `"lowrank"` or exact `jnp.linalg.svd` for `"full"`), and symmetric split
     $B_t = (U_r \sqrt{\Sigma_r}) / \sqrt{s}$, $A_t = (\sqrt{\Sigma_r} V_r^\top) / \sqrt{s}$ with unselected rows of
     $B_t$ zeroed. Fit the error after decoding at the deployment dtype. Keep code writes, decoding and the SVD separate
     so CUDA handles 2-bit codes correctly. Check factor range before narrowing and form a dense residual only when
     another iteration follows. For `svd="full"`, compare the effective update against the
     [PEFT fixture](../../tests/data/loftq_peft_reference.json).
  1. **$\text{plan} \setminus \text{target}$:** Quantizes one matrix at a time onto `device`. Verify finite FP32 inputs
     and finite decoded outputs.
  1. **$\text{target} \setminus \text{plan}$:** Wraps in standard float `LoRALinear` on `device`.
  1. **Remaining unquantized leaves:** Moves all remaining arrays onto `device` for coherent placement.
- **Accounting conservation, canonical hashing, and bundle lineage:**
  - Logical counting counts each `QArray` as `math.prod(q.logical_shape)` once and each `FakeQuantized` as `weight.size`
    plus learned `raw_scale`/`raw_zero_point` sizes (`0` for static/anchor buffers). `TrainableReport` keeps
    `parameters` 1-to-1 with physical inexact leaves (for `validate_plan`) while crediting logical counts in
    `total_params` and `frozen_by_label`, guaranteeing
    `trainable_params + sum(frozen_by_label.values()) == total_params`.
  - `extract_quantization_fingerprint` returns `None` without quantized leaves. Otherwise it hashes sorted path records
    for `QArray`, `FakeQuantized` and standalone activation quantizers. `TrainableReport` includes the compute dtype for
    weights. `ModelLineage.quantization_fingerprint` omits it and records the stripped base's structure. The structural
    fingerprint excludes values, physical packing, device placement and compute policy.
  - `iter_quantized_bytes` emits a length-prefixed canonical JSON header and, when requested, length-prefixed logical
    arrays. Decode resident rows on the host and mask unused sub-byte bits for ordinary arrays. This preserves
    `hash_inexact_pytree` value digests across storage layouts. `encoder_array_digest` also accounts for compute
    descriptors and nonzero suffix-token counts. Neither runtime keys nor mesh placement identify an encoder. Checkpoint
    metadata separately binds the physical lookup residency.

### 4. Per-Layer Weight-Rematerialized Forward Resolution (`mxq.call_resolved`)

`mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` calls `fn(model)` immediately for
plain float models. Otherwise it checks packing, installs indexed embedding wrappers and, when given a key, binds
compute keys by live path. Use `with_compute_backend(..., shard_axes=...)` for stochastic compute on partitioned
products. Folding weight `partition_axes` into compute keys can break transform orthogonality across contracting shards.

```text
After lookup and compute setup
  ├─ no unwrapped quantized weights ─► fn(model)
  ├─ checkpoint=False ─► fn(resolve_unwrapped(model, key=key, partition_axes=partition_axes))
  └─ checkpoint=True
       1. Stash existing resolution wrappers and compute layers unchanged.
          Select unwrapped quantized projections outside DEQBlock and DEQCell.
          Prefer the enclosing _reads_base_weight wrapper, otherwise Linear, Conv or ConvTranspose.
       2. Resolve remaining weights at their root paths, including DEQ internals and bare arrays.
       3. Restore stashed layers and wrap selected projections with _ResolvedLayer at their canonical prefix.
          Partition dynamic inputs, apply the optimization barrier and resolve the layer inside jax.checkpoint.
          Save only intermediates tagged REMAT_SAVE_NAME.
       4. Execute fn(wrapped). Gradients flow to the original model.
```

`resolve_unwrapped` preserves prior resolution wrappers and compute layers. It dequantizes active fixed-code weights and
delegates ordinary weights to `lignax.resolve`. On a batched call, `_ResolvedLayer` resolves once before
`_apply_vectors` dispatches the batch. A layer's `_call_batched` takes precedence. Otherwise map the vector call over
leading axes, flattening first when requested by the caller. Only opted-in layers receive validity masks. See
[core layer dispatch](../../src/meristax/core/layers/EGM.md).

Key architectural properties:

- **Weight rematerialization.** `jax.lax.optimization_barrier` ties resolution to dynamic layer inputs. The named save
  policy keeps selected small intermediates, including DoRA's base projection, while allowing resolved matrices to be
  discarded. Confirm compiler scheduling and memory on the target backend. Compose activation checkpointing separately
  via `BlockChunk.__call__(..., checkpoint=True)` or `encode_image(..., checkpoint_trunk=True)`.
- **RNG parity, `vmap` purity, nested-call safety, and DEQ safety:** Prefix-aware resolution yields bit-identical
  stochastic QAT draws between `checkpoint=False` and `checkpoint=True`; partitioning `quant_key` with dynamic arrays
  prevents `vmap` tracer leaks; stashing existing resolution wrappers keeps nested `call_resolved` and `cost_analysis`
  calls wrapper-preserving; and stopping recursion at `DEQBlock`/`DEQCell` keeps implicit fixed-point differentiation
  valid.
- **Local introspection hooks and utilities:** `meristax.vision.layers.attention` preserves `_ResolvedLayer` while
  masking key biases and checks the unwrapped inner module for `.base`, and `meristax.vision.models.sam3.detector`
  infers `logical_weight_dtype` across quantized and wrapped submodules. Direct unwrapped calls to `extract_features`
  and `AttentionPoolingProbe` raise `TypeError` naming `mxq.call_resolved`. `cost_analysis` takes dynamic JIT inputs and
  resolves weights through `resolve_unwrapped`. Unpack resident tables with `lignax.unpack_tree` before using this
  utility.

### 5. Pure-NumPy Host-Streamed Packed `safetensors` Checkpoints

Quantized checkpoints extend [pretrained weights](02-pretrained-weights.md) under `format_version = 1`. Float
checkpoints omit the quantization object. A kept leaf comes from the live `load_weights` template or from fresh
initialization by `from_pretrained`.

- **Schema.** `config.json["quantization"]` requires `schema_version=1`, `fingerprint` and at least one of `weights`,
  `activations` or `compute`. Reject unknown keys, empty weight manifests and invalid components. The optional
  `resident_packed` entry is a nonempty sorted list of unique eligible paths in `weights`. Without it, restore unpacked
  weights. For weights alone without resident lookups, use `PlanManifest.fingerprint()`. Otherwise hash the canonical
  JSON list of available `[component, fingerprint]` pairs and optional `["resident_packed", *paths]` entry, sorted by
  the first element. Expose the object through `CheckpointInfo.quantization`.
- **Save.** Call `lignax.convert` before saving `FakeQuantized` weights or learned quantizers, and `mxq.freeze_codes`
  after fixed-code tuning. Reject 0D sub-byte tensors, unsupported packed owners and PEFT wrappers on quantized models.
  Check that Meristax and Lignax paths agree. `_PackedValuesProxy` packs complete rows into U8 on the host or validates
  and streams existing resident bytes. `_WidenedZeroPointProxy` widens sub-byte offsets to I8 or U8.
- **Host transfers.** `_safetensors._host_chunks` targets 2 MiB per transfer and keeps at least one complete row. Small
  tensors and indivisible rows transfer whole. Temporary device slices or copies can be allocated. For a partitioned
  array, the host stitches the overlapping parts of addressable shards in order, reading replica zero once. Streaming
  requires the shards to be locally addressable. This avoids an on-device all-gather and a persistent host copy of a
  large table. The PEFT delta check reuses these bounded transfers for frozen siblings and compares logical codes, so an
  unpacked base can verify a packed student. Quantizer scales have independent trainability.
- **Inspect and match.** Before reading values, check the config digest on every shard, headers against manifests and
  `CheckpointLimits` against unpacked shapes, including for `inspect_checkpoint(..., model=None)`. Check ownership of
  resident tables against the template. Convert float slots or verify the logical shape, encoding and residency of
  existing `QArray` slots. Supply a float template when residency differs. With `ignore_mismatched_head=True` keep a
  resized or differently encoded head and all its children together. `strict=False` tolerates missing or unexpected
  ordinary names but still rejects mismatched non-head shapes.
- **Load.** Validate code ranges, pad bits and widened offsets on the host. Unpack ordinary sub-byte values into 64-byte
  aligned buffers and keep validated packed bytes on resident lookups. Preserve quantized child dtypes, update
  `QArray.compute_dtype` for loaded and kept leaves on a `dtype=` override, and cast ordinary floating leaves as in the
  base checkpoint format. Place each physical array on the selected device or replicated `NamedSharding`. Runtime
  compute keys and placement are separate from the serialized policy.

### 6. Modality-Agnostic `meristax.quantize` (`mxq`) API

`weight_plan` selects linear weights on models without quantized weights. Combine multiple rules in one
`lignax.QuantPlan`. With `allow_conv=True`, include ordinary and transposed convolution weights, including grouped and
depthwise kernels. Exclude `WeightNormLinear`, PEFT wrappers, buffers, norms, biases, SSM dynamics, layer scales and
frozen quantized slots. Heads and embedding-tagged projections are opt-in. `include_embeddings=True` relaxes the tag
filter only. Select [packed lookups](#indexed-embedding-storage-and-identity) explicitly.

Intersect the optional `TargetSpec` with layout validity and `min_in_features` (default 64). Read linear width from the
final weight dimension. This gives one for Equinox scalar inputs. The input statistics collector skips linear layers
with scalar inputs or outputs, even if a weight plan selects them. On convolutions, `min_filter_fan_in` can replace the
width threshold with `in_channels // groups * prod(kernel_size)`. For `d` spatial axes, adapt first-level
`Channel((-1,))` to `Channel(tuple(range(-d - 1, 0)))`, preserving leading stack axes. Skip `Block` or `Block2D` layouts
that use spatial axes. Escape literal glob characters and group paths by adapted `QSpec`. Report filter reasons when no
eligible paths remain.

#### Consolidated Public API Surface Across Packages

| Package                            | Public Addition / Change                                                                                                                                                                     | Responsibility                                                                                                                                                             |
| :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lignax` (`v0.3.0`)                | `pack_values_host`, `unpack_values_host`, `validate_codes_host`, `presets.nf4`, `presets.make_nf4`, `tree_nbytes`, `with_compute_dtype`, `resolve(..., prefix="")` (+ `Or` exact-path index) | Pure-NumPy 64-byte aligned host packing and code validation, NF4 preset, byte accounting, compute-dtype switching, prefix-aware resolution, and $O(1)$ `Or` path matching. |
| `meristax.quantize` (`mxq`)        | `weight_plan`, `call_resolved`, `prepare_fixed_codes`, `freeze_codes`, `apply_loftq`                                                                                                         | Model targeting, rematerialized execution, fixed-code tuning and streamed LoftQ initialization.                                                                            |
| `meristax.finetune` (`mxft`)       | `quant_scales_trainable_spec`, `TrainableSpec.train_quant_scales`, `DoRAConfig.norm_impl="auto"`                                                                                             | E2E-QP scale-only selection, hybrid PEFT+scale training, and auto-factored QDoRA defaults.                                                                                 |
| `meristax.serialization`           | Optional `config.json["quantization"]`, `CheckpointInfo.quantization`                                                                                                                        | Host-streamed packed `safetensors` checkpoint I/O with path-aware `dtype=` compute casting.                                                                                |
| `meristax.core.{tags, parameters}` | `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`; lazy `lignax.leaf_roles` delegation                                                                               | Canonical quantization tags and stateless parameter metadata synchronized with `auxinax` `01-quantization-routing-and-steps.md`.                                           |

## Alternatives Considered

### Alternative A: Zero-Field `QuantizedLinear` / `QuantizedConv` Subclasses for Direct `model(x)` Calls

- **Pros:** A `from_pretrained(...)` quantized model could be invoked directly as `model(x)` without
  `mxq.call_resolved`.
- **Cons:** `lignax.prepare` and `lignax.convert` produce plain `eqx.nn.Linear(weight=QArray)`, so substituting
  subclasses during `from_pretrained` splits `PyTreeDef` identity (`Linear != QuantizedLinear`) across `tree_map`,
  `load_weights`, and `lignax.Rule(type_qualname=...)`. Direct per-layer calls without rematerialization can also retain
  all dequantized weights across backward (+13.42–26.84 GB on 7B).
- **Reason for Rejection.** Keep one canonical Equinox tree across `lignax.convert`, `from_pretrained` and PEFT. Opt
  into [`ComputeLinear`](06-low-precision-compute.md) separately for hardware compute.

### Alternative B: Per-Block `.blocks` / `.layers` / `.stages` Rematerialization or `ContextVar` Modality Hooks

- **Pros:** Block-level checkpointing creates fewer `jax.checkpoint` scopes (~40 vs. ~200 on a 7B backbone).
- **Cons:** Checkpointing entire transformer/conv blocks discards all intra-block activations (~33% extra matmul and
  attention recomputation FLOPs even when activations fit in GPU memory), stacks `jax.checkpoint` inside
  `jax.checkpoint` when combined with `BlockChunk.__call__(..., checkpoint=True)` or
  `encode_image(..., checkpoint_trunk=True)`, relies on hardcoded container attribute names (`.blocks`, `.layers`,
  `.stages`) that miss stems, necks, SAM 3.1 decoders, and custom user modules, and breaks named block methods. Manual
  `ContextVar` hooks across Meristax's 22+ block loops corrupt `layer_index` on backward re-trace and leak tracers under
  `jax.vmap`.
- **Reason for Rejection.** Per-layer `_ResolvedLayer` wrapping covers linear, convolution and transposed convolution
  projections outside DEQ fixed-point loops without container-name predicates. The scheduling barrier and
  `REMAT_SAVE_NAME` policy allow independent control of weight and activation checkpointing.

### Alternative C: Public Mutable `register_foreign_node_tags` Registry in `meristax.core.parameters`

- **Pros:** Could register arbitrary non-Lignax third-party PyTree containers at runtime.
- **Cons:** Pre-registering Lignax classes when `meristax.core.parameters` loads eagerly imports `lignax` on every
  pure-float model, duplicates `lignax.leaf_roles(node)` across 4 classes and 11 fields, introduces global
  cache-invalidation hazards in parallel tests, and has no second consumer.
- **Reason for Rejection:** Checking `type(node).__module__.startswith("lignax.")` and delegating lazily to
  `lignax.leaf_roles(node)` is stateless, race-free, and adds zero `lignax` import overhead on float models.

### Alternative D: Optional `meristax[quantize]` Extra

- **Pros:** Keeps `lignax` out of `[project.dependencies]`.
- **Cons.** Optional packaging adds availability checks throughout the loading and quantization paths. It allows a Hub
  model to fail midway through loading when the extra is absent.
- **Reason for Rejection.** Depend directly on `lignax>=0.3.0,<0.4.0` and keep the import lazy for float workflows.

### Alternative E: Hosting `nf4_spec`, `model_nbytes`, `rule_from_target`, and Preset Plan Wrappers in `meristax.quantize`

- **Pros:** Bundles general quantization helpers alongside `weight_plan` without a `lignax` point release.
- **Cons.** `nf4`, `tree_nbytes` and `explain` work without Equinox. Parallel wrappers create a second API to maintain.
- **Reason for Rejection.** Share these primitives in Lignax. Keep model-specific targeting and
  [mixed-precision allocation](05-calibration-and-ptq.md) in Meristax.

### Alternative F: Adding `mode="quant_scales"` to `TrainableMode`

- **Pros:** Expresses scale-only QAT as a `TrainableMode` literal.
- **Cons:** `TrainableSpec.train_head` defaults to `True`, which would silently sweep 20M+ head parameters (such as
  `Sam3.detector.head`) into `plan.trainable` during E2E-QP, and allows contradictory combinations such as
  `mode="quant_scales", train_quant_scales=False`.
- **Reason for Rejection:** `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False` matches `bitfit_trainable_spec` and protects large heads by default.

### Alternative G: Device-Side `lignax.packing.pack_values` / `unpack_values` or Whole-Tree `pack_tree` Barriers

- **Pros.** Can use existing device packing functions without host NumPy helpers.
- **Cons.** Device-side packing requires a compatible backend, compilation per shape and temporary buffers. Whole-tree
  `pack_tree` / `unpack_tree` can retain packed and unpacked trees simultaneously and leave sub-byte `zero_point` arrays
  unwidened.
- **Reason for Rejection.** Stream rows on save, validate packed payloads on the host and use aligned host unpacking for
  leaves that need it. Place the resulting arrays on the requested device or replicated mesh.

### Alternative H: Shared `*_quant_params` Optimizer Label or Adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS`

- **Pros:** Fewer label branches in `meristax.finetune.labels`.
- **Cons:** Group merging intersects tags across leaves sharing a label, so combining `raw_scale` and `raw_zero_point`
  drops both tags on asymmetric LSQ+ models; adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS` disables weight decay on
  all standard QAT master weights instead of keeping ParetoQ zero-decay opt-in.
- **Reason for Rejection:** Five disjoint LLRD-safe non-PEFT label families preserve every quantizer tag and keep
  standard QAT decay defaults intact.

### Alternative I: Hosting LoftQ in `meristax.finetune.peft.lora` Without Host-to-Device Streaming

- **Pros:** Co-locates LoftQ with `apply_lora`.
- **Cons.** Reverses the `quantize -> finetune` import direction and can keep the entire floating-point model resident
  on the accelerator through initialization.
- **Reason for Rejection.** `mxq.apply_loftq(..., device=...)` streams a CPU-loaded model through quantization and FP32
  SVD one matrix at a time.

### Alternative J: Bumping `config.json` to `format_version = 2`

- **Pros:** Distinguishes quantized checkpoints via a top-level integer schema bump.
- **Cons:** Meristax `3.0.0` is unreleased, so introducing `format_version = 2` creates permanent dual-version parsing
  branches before the first `3.0.0` release.
- **Reason for Rejection:** Keeping `format_version = 1` with an optional `"quantization"` object (omitted on float
  checkpoints so float artifacts stay byte-identical) avoids pre-release format fragmentation.

### Alternative K: Implementing Excluded or Parked Quantization Algorithms in Core Quantization

- **Pros:** Covers additional quantization literature inside the initial release.
- **Cons.** The excluded algorithms in [Non-Goals](#non-goals) require architecture assumptions, additional calibration
  optimization or deployment support outside the current contracts. Compare [calibrated CLoQ](05-calibration-and-ptq.md)
  with LoftQ on the intended data before adding another initializer.
- **Reason for Rejection:** Scope core quantization strictly to architecture-compatible methods with clear numerical
  contracts and upstream parity fixtures where applicable (`LoftQ`).

## Risks & Mitigations

- **Compilation overhead.** Each selected projection outside a DEQ loop creates a checkpoint boundary. Compare
  compilation and memory with `checkpoint=False`, the default for smaller models and inference.
- **Resolution outside checkpoints.** DEQ internals, bare arrays and ordinary unpacked embedding tables resolve once at
  root paths. Budget storage for those weights through backward. Eligible resident tables use indexed gathering in both
  modes.
- **Custom third-party wrappers omitting class markers:** A user-authored PEFT wrapper that reads `self.base.weight`
  without setting `_reads_base_weight = True` would hit an unresolved `QArray` under `checkpoint=True`; one omitting
  `_is_peft_wrapper = True` could bypass `save_model`'s quantized PEFT guard. *Mitigation:* Both class-marker contracts
  are documented in [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md) and
  [docs/how-to/quantization.md](../how-to/quantization.md), and `QArray`'s `_NoDirectOpsMixin` fails fast with an
  explicit error rather than silently corrupting math.
- **7B LoftQ memory and base identity.** Budget roughly 14 GB (BF16) to 27 GB (FP32) of host memory for source weights,
  plus transfer and solver buffers. `num_iters >= 2` can change base codes. Save the actual stripped base and pass it to
  `save_delta`. The structural fingerprint alone cannot detect different values on the same grid.
- **Untrusted quantized checkpoint wire payloads and schema inputs:** Crafted `safetensors` shards or `config.json`
  manifests could declare oversized unpacked shapes, inject non-zero trailing pad bits, supply out-of-range narrow-int
  or codebook indices, or mismatch packed headers against `PlanManifest`. *Mitigation:* Unpacked `CheckpointLimits`,
  shared `PlanManifest`-vs-header validation (including `inspect_checkpoint(path)` without `model=`), and fail-closed
  host code/pad validation run before device placement (see
  [Security, Validation, and Supply-Chain Integrity](#security-validation-and-supply-chain-integrity)).
- **Forward compatibility.** Reject unknown quantization fields and unsupported schema versions. A reader must
  understand the declared components, including resident lookups, activation sites and compute policies.

______________________________________________________________________

## Non-Functional Requirements

### Performance and Memory Budgets

These are analytic decimal-GB projections (`1 GB = 10^9 bytes`) for 6.71B linear parameters in `dinov3_vit7b16`. Assume
104.86M groups of 64, 39.32M rank-16 adapter parameters across QKV, attention output and all three SwiGLU projections,
and FP32 AdamW moments. The default attention-only target uses 15.73M parameters at rank 16. Exclude other layers,
padding, activation storage, allocator overhead and compiler or solver workspaces.

| Workload                                     | Weight or adapter payload                          | FP32 AdamW moments |
| -------------------------------------------- | -------------------------------------------------- | ------------------ |
| Full FP32 / BF16 fine-tuning                 | 26.84 / 13.42 GB                                   | 53.68 GB           |
| NF4 frozen base, FP32 scales                 | 3.77 GB packed, 7.13 GB with byte-per-code storage | 0 GB for base      |
| LoRA adapters                                | 0.16 GB FP32 or 0.08 GB BF16                       | 0.31 GB            |
| Fixed-code scales                            | 0.42 GB trainable in addition to the base          | 0.84 GB            |
| Additional trainable zero points, if present | 0.42 GB                                            | 0.84 GB            |

A two-dimensional BF16 projection here can require ~0.05–0.13 GB for its decoded weight. QDoRA adds per-row magnitudes
and norm computations. LoftQ needs space for a matrix and its solver workspace alongside the output model.
`lignax.tree_nbytes` estimates the payload with `packed=True`, `False` or `None` for packed, unpacked or current
storage. Actual device allocation depends on backend storage and compiler scheduling. Measure it on each target.

- **Startup latency:** `import meristax` and pure-float model workflows (`prepare_finetune`, `apply_lora`, `save_model`,
  `load_weights`, `count_params`, `extract_features`) never import `lignax` (verified by subprocess import tests).
- **Rematerialization.** [Compiler tests](../../tests/quantize/test_call_resolved.py) compare temporary memory on 8- and
  16-layer synthetic stacks and check estimated FLOPs with and without rematerialization on QLoRA and QDoRA. Repeat with
  the target workload, timing cold compilation separately from synchronized steady-state throughput and capturing peak
  memory. Include nested resolution, odd dimensions and the DoRA cancellation fallback.
- **Offline validation.** Run the relevant `finetune` and `other` [CI shards](../../tests/ci_shards.py) on synthetic
  models. Use tolerance-based comparisons for low-precision numerics and FP32 for the LoftQ reference fixture.
  Cross-check gradients, deltas and serialized outputs with [LoRA tests](../../tests/finetune/test_lora.py),
  [PiSSA tests](../../tests/finetune/test_pissa.py) and [PEFT method tests](../../tests/finetune/test_peft_methods.py).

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
- **Adapter lineage.** `load_delta` checks `ModelLineage.quantization_fingerprint` before applying the method codec. The
  codec checks the architecture. When a matching architecture has a recorded `sha256:` base identifier or value hash,
  verify the base values before applying trainable replacements. A structural match alone does not establish checkpoint
  identity.

### Compatibility and Rollout

- **Float compatibility.** Float checkpoints omit `config.json["quantization"]` and preserve the
  [pretrained checkpoint format](02-pretrained-weights.md). Keep legacy digest framing when the logical content and
  encoder metadata are unchanged.
- **Documentation.** Regenerate the [fine-tuning API](../reference/api/finetuning/index.md) with
  `uv run python docs/reference/generate_api_reference.py`. Run the
  [offline guide and example checks](../dev/testing.md#testing-the-guides) with their required dependencies. The
  generator verifies the published API signatures separately.

______________________________________________________________________

## Additional Resources

- Implementation contracts listed under [Implementation Contracts](#implementation-contracts).
- Meristax design and policy docs: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/how-to/quantization.md](../how-to/quantization.md), [docs/reference/stability.md](../reference/stability.md),
  [docs/dev/testing.md](../dev/testing.md), and [docs/research/performance.md](../research/performance.md).
- Companion repository specifications (external repositories): `lignax` `docs/designs/01-core-spine.md` and `auxinax`
  `docs/designs/01-quantization-routing-and-steps.md`.
- Reference papers:
  - [TorchAO QAT](https://docs.pytorch.org/ao/stable/workflows/qat.html) provides a comparison for targeting linear and
    embedding weights at preparation and conversion.
  - The [Safetensors format](https://github.com/huggingface/safetensors) defines tensor payloads and offsets. The
    mapping from packed arrays to model fields and shared weights is part of the Meristax checkpoint contract.
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Liu et al., *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization*, 2025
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

- Qualify 7B training and initialization on the intended accelerator and mesh with synchronized measurements of compiler
  latency, throughput, transient device allocations and host memory.
- Consider a distributed checkpoint writer for models whose shards cannot be addressed by one process. It must preserve
  canonical row order, code validation and content hashes across layouts.

### When a different weight representation would help

The following options change the stored model or how it trains. None is a Meristax recipe.

- **Exceptional columns.** [OWQ](https://arxiv.org/abs/2306.02272) keeps sensitive columns at higher precision
  ([implementation](https://github.com/ECoLab-POSTECH/OWQ)). If a few columns explain the W4 error, compare the split
  product with W8 layer exceptions and an equal-byte [LoftQ](https://arxiv.org/abs/2310.08659)
  [low-rank residual](https://github.com/yxli2123/LoftQ). Verify the sum against an explicitly rebuilt matrix. Charge
  for column indices, gathering activations and the second product at the intended batch size.
- **Several widths in one file.** [MatQuant](https://arxiv.org/abs/2502.06786) optimizes nested weight precisions
  together. [MatGPTQ](https://arxiv.org/abs/2602.03537) offers a separate
  [post-training implementation](https://github.com/IST-DASLab/MatGPTQ). The MatQuant training comparison still needs a
  verified reference implementation. Revisit this when deployments need multiple widths from one checkpoint. Check bit
  extraction independently and compare quality, combined storage and bytes read at each width with separate W4 and W8
  builds.
- **Training below four bits.** [QuEST](https://arxiv.org/abs/2502.05003) combines Hadamard normalization, grid fitting
  and a trust gradient estimator. The [training code](https://github.com/IST-DASLab/QuEST) targets language models. For
  an encoder with a two-bit budget, test each component against [ParetoQ](https://arxiv.org/abs/2502.02631)
  [training](https://github.com/facebookresearch/ParetoQ) and ordinary W4 QAT. Require stable convergence at matched
  training cost and savings after packing and runtime transforms.
