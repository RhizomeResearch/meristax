# Low-Precision Hardware Compute

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-17

______________________________________________________________________

## Overview

This specification defines low-precision hardware matrix multiplication in `meristax`: how floating-point models, frozen
`QArray` post-training checkpoints, and parameter-efficient fine-tuning (PEFT) models execute on native FP8, MXFP8, and
NVFP4 hardware kernels (plus experimental MXFP4, Four-Over-Six, Quartet II, and custom researcher quantizers) across
Meristax's six modalities (`vision`, `language`, `audio`, `tabular`, `timeseries`, `multimodal`). It builds on the
weight quantization of [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md), the batched-tensor dispatch and activation
containers of [04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md), and the post-training
quantization (PTQ) and QLoRA initializers of [05-calibration-and-ptq.md](05-calibration-and-ptq.md), consuming
`lignax>=0.3.0,<0.4.0` (`lignax.compute`, `lignax` `docs/designs/03-low-precision-compute.md`) alongside `auxinax 3.0.0`
optimizers and training loops. Throughout, `mxq` is `meristax.quantize`, `mxft` is `meristax.finetune`, and `mxonnx` is
`meristax.onnx`.

The design serves two audiences through one shared compute module while maintaining Meristax's import boundaries:

- **Engineers** enable deterministic native FP8 or MXFP8 training in one line (`mxq.prepare_compute(model, policy)`),
  enable stochastic recipes such as NVFP4 by adding step-level key binding (`mxq.bind_compute_keys`), serve
  frozen-`QArray` checkpoints directly via `meristax.from_pretrained(...)`, train native FP8/NVFP4 QLoRA and QDoRA
  models with `auxinax` (BF16+INT8 split master weights, `CompandedCodec` optimizer state compression, and
  `RNGStreams.quantization`), and validate hardware eligibility before compilation (`mxq.explain_compute`,
  `require_hardware=True`).
- **Researchers** compose mixed-precision compute plans across layer families (for example, `mxfp8` attention
  projections, `nvfp4` MLP blocks, and `bfloat16` sensitive layers), swap `OperandQuantizer` implementations
  (`FourOverSixQuantizer` adaptive 4/6 block scaling, `MsEdenQuantizer` Quartet II unbiased gradient estimation, or
  custom quantizers), switch between `"native"` and `"emulated"` execution without rewriting weights
  (`mxq.with_compute_backend`), and verify parity against published papers and integer-ALU reference outputs.

Signatures, private helpers, report schemas, skip-reason precedence, and module-level internals are documented next to
the code in the per-directory `EGM.md` contracts linked under [Implementation Contracts](#implementation-contracts).
This document explains the problem, architectural decisions, cross-library contracts, and empirical outcomes.

### Conventions and Terminology

- **Three quantization paradigms in `meristax`:**
  1. *Weight storage quantization (Designs 03 and 05):* `eqx.nn.Linear(weight=QArray | FakeQuantized)` stores compressed
     or fake-quantized weights and dequantizes them to `bfloat16`/`float32` via `mxq.call_resolved` before standard
     floating-point matrix multiplications.
  1. *Fake and ONNX activation quantization (Design 04):* `ActQuantized(layer, quantizer)` and `AttentionActQuant`
     insert `QuantizeLinear`/`DequantizeLinear` boundaries for QAT, static PTQ calibration, and ONNX export.
  1. *Low-precision hardware compute (this specification):* `ComputeLinear` executes the forward pass (`fprop`), input
     gradient (`dgrad` / `grad_lhs`), and weight gradient (`wgrad` / `grad_rhs`) directly on hardware FP8 (`xla_fp8` ->
     cuBLASLt) or Blackwell block-scaled (`jax.nn.scaled_matmul` -> cuDNN) kernels, operating on either plain
     floating-point weights (`bfloat16`/`float16`/`float32`) or unpacked frozen `QArray` weights.
- **Unbatched module invariant and batched dispatch (`_apply_linear` / `_call_batched`):** Meristax models process one
  example (`(T, K)` tokens or `(C, H, W)` feature maps), and callers batch externally with `jax.vmap(model)`. Inside a
  model, `_apply_linear` normally `jax.vmap`s a 1D `eqx.nn.Linear` across each token row unless the module opts into
  batched dispatch (`wants_batched_dispatch`) so it receives the full `(T, K)` tensor in one call.
- **Mathematical recipe vs. runtime execution mode:** A `lignax.compute.Policy` specifies the hardware-agnostic 3-GEMM
  quantization recipe (`fprop`, `grad_lhs`, `grad_rhs`, optional `RHTConfig`, `pad_contracting`, and `qarray_bwd`).
  Execution settings belong to the host or cluster and are never persisted into checkpoints:
  - `backend="native", require_hardware=False` (default): lowers directly to native JAX/XLA ops (`xla_fp8` or
    `jax.nn.scaled_matmul`) with zero compile-time hardware probes, keeping `jax.eval_shape`, `cost_analysis`, and
    cross-platform CPU `jax.export` functional; on CPU or unsupported GPUs, XLA executes its portable software lowering.
  - `backend="native", require_hardware=True`: runs a lazy, memoized HLO capability probe via
    `jax.ensure_compile_time_eval()` on first trace of each active lowering family (never at module construction or
    checkpoint load) and raises `ComputeCompatibilityError` if the target device lacks native Tensor Core support.
  - `backend="emulated", require_hardware=False`: dequantizes each quantized operand via integer-ALU math and executes
    `lax.dot_general` in FP32 `Precision.HIGHEST` as a deterministic cross-platform reference oracle.
  - `vmap_axes: Literal["coalesce", "independent"] = "coalesce"`, `shard_axes` (`lignax.compute.ShardAxes` for manual
    `shard_map`), and `out_feature_axis` (explicit `AxisType.Explicit` trailing feature sharding) are runtime-only.
- **Weight containers and Equinox buffers:** Unpacked frozen `QArray` weights hold low-precision codes and scales ready
  for direct hardware consumption; `QArray(packed=True)` bit-packs sub-byte codes for disk/HBM storage
  (`lignax.unpack_tree` unpacks them); `FakeQuantized` holds STE training wrappers; `_FixedCodes` freezes learned PTQ
  rounding codes prior to `freeze_codes`. `meristax.core.parameters.buffer(default=None)` marks a non-trainable PyTree
  array leaf excluded from parameter updates and gradients, read through `jax.lax.stop_gradient`.
- **Sibling terms:** `auxinax` provides BF16+INT8 split master weights, `CompandedCodec` optimizer state compression,
  `RNGStreams.quantization` (separated from `RNGStreams.forward` dropout), `MatrixDimensionNumbers` / `ConvLayout`, and
  `AccumulationConfig`. `banax` provides implicit-layer adjoints (`NeumannPhantom` for `DEQBlock`). Acronyms: RTN
  (round-to-nearest), SR (stochastic rounding), RHT (Random Hadamard Transform, $H = \tilde{H} D / \sqrt{d}$), E8M0
  (unsigned 8-bit power-of-two exponent scale format), and PMT (pretrained multi-task feature caching in
  `meristax.vision`).

### Ownership Across Libraries

| Library    | Responsibility (`lignax 0.3.0` / `meristax 3.0.0` / `auxinax 3.0.0`)                                                                                                                                                                                                     |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `lignax`   | Framework-free 3-GEMM compute engine, hardware-agnostic `Policy` and `OperandQuantizer` presets, lazy capability probing, `jax.vmap` batch coalescing, VMA propagation for `shard_map`, and `jax>=0.11.2`.                                                               |
| `meristax` | Flat standalone `ComputeLinear` in `core.layers`, compute planning/inspection/preparation/stripping/key-binding APIs, batched PEFT and native QDoRA, compute checkpoint persistence, ONNX and composition guards, and empirical hardware benchmarks for FP8 & `Conv1x1`. |
| `auxinax`  | Zero-import structural layer-kind recognition (`_auxinax_layer_kind`) in `optim/convolution.py` and `optim/dimension_numbers.py` (including generic `eqx.nn.Conv`), plus synchronized `jax>=0.11.2` and `lignax>=0.3.0,<0.4.0` constraints (aligned post-PyPI publish).  |

## The Problem

After Designs 03–05, Meristax supports QAT, PTQ, activation calibration, packed checkpoints, QLoRA/QDoRA, and ONNX
export, but every matrix multiplication still dequantizes weights and activations back to `bfloat16` or `float32` before
calling standard `lax.dot_general`. Wiring `lignax.compute` (`0.3.0`) directly into Equinox models exposes six concrete
hardware, numerical, and cross-library failures:

1. **Unbatched `jax.vmap(model)` triggers per-layer temporary HBM blowup and kernel slowdown:**
   - Per-token `jax.vmap(layer)` turns `wgrad` into $B \cdot T$ padded outer products (`14.0 GiB` temporary HBM on
     H100/B200 for a single `768 -> 3072` layer at `B = 8, T = 197`; OOM on RTX 4080).
   - Even per-image `(T, K)` `_call_batched` allocates uncoalesced `(B - 1) * N * K * 4` FP32 `wgrad` buffers
     (`2.0 GiB/layer` on ViT-L `B = 128`, `16.0 GiB/layer` on `dinov3_vit7b16` `B = 64`), runs `1.67x` slower on RTX
     4080 than coalesced `fp8_rowwise`, and pads non-divisible ViT token counts (`T = 197, 261, 1214`) `B` times instead
     of once.
   - Conversely, naively flattening `(B, T, K) -> (B * T, K)` before outer scaling (`Tensor()` or NVFP4 `global_scale`)
     couples unrelated examples under one scale, breaking `jax.vmap` lane independence and per-example gradients
     (`vmap(grad(f))`).
1. **Existing Meristax PRNG and resolution paths corrupt stochastic compute and multi-GPU RHT:**
   - Routing quantization keys through `_needs_key` / `_apply_linear` reuses the dropout stream (`RNGStreams.forward`),
     which `split_for_mode(..., inference=True)` and `site_key(..., inference=True)` leave unsplit — correlating
     backward stochastic rounding and RHT signs across every layer whenever dropout is disabled, and passing mapped
     per-example keys into coalesced `vmap`.
   - `mxq.call_resolved` short-circuits on float-weight models and dequantizes `QArray` weights back to BF16, while
     `has_unwrapped_quantized_weights` blocks bare `model(x)` and `extract_features` on compute-owned `QArray`s.
   - Forwarding `partition_axes` into `derive_leaf_key` folds tensor-parallel `axis_index` before splitting `k_rht`,
     breaking RHT orthogonality ($H_{\text{lhs}} H_{\text{rhs}}^\top \neq I$) across contracting shards under 2D
     `shard_map`.
1. **PEFT wrappers trigger per-token `wgrad` blowup and exhibit batching/norm defects:**
   - None of Meristax's 8 call-forwarding PEFT wrappers implemented `_call_batched`, degrading wrapped compute layers to
     per-token `M = 1` `vmap`.
   - `ScaleShiftWrapper(axis="channel")` broadcast along sequence axis `0` on 2D `(T, D)` tokens, `LoRAFALinear`'s
     custom VJP was 1D-only, ungated `_call_batched` altered pure-float LoRA dropout PRNG bitstreams,
     `MaskedKeyAttention._project_qkv` ran a synthetic `M = 1` zero probe through PEFT-wrapped `qkv`, and `DoRALinear`
     bypassed `self.base(x)` (while computing `W @ lora_A.T` in 4-bit FP4 violates FP32 norm non-negativity,
     double-consumes `quant_key`, and trips `qarray_bwd="error"` on 1D-block `QArray`s).
1. **Module representation affects `auxinax` matrix optimizers and compatible `meristax` modules:**
   - `auxinax`'s `equinox_convolution_spec` assigns Equinox `(out, in)` `MatrixDimensionNumbers(1, 0)` only to
     `eqx.nn.Linear` (leaving unrecognized 2D weights with transposed `(0, 1)` axes across
     Muon/Kron/Dion/GaLore/APOLLO), and `_make_equinox_matrix_spec` missed custom layers and generic `eqx.nn.Conv`.
   - Subclassing `eqx.nn.Linear` would break fail-closed isolation for unguarded `.weight` readers (`OrthogonalLinear`,
     `GhostModule`, `weight_init`, Designs 03–05 planners/PTQ, `meristax.onnx`).
1. **Checkpoints, model-identity digests, and ONNX export lack compute awareness:**
   - Without hardware-agnostic `config.json["quantization"]["compute"]` persistence, published `NVFP4`/`MXFP8` `QArray`
     checkpoints cannot serve directly via `from_pretrained(...)`.
   - `encoder_array_digest` could not distinguish float from FP8/NVFP4 compute encoders, and `meristax.onnx` lacked a
     `lignax`-free check rejecting active compute layers.
1. **JAX version constraints, pre-`0.12.1` XLA behavior, and unmeasured kernel crossovers:**
   - `jax==0.11.1` raises `AssertionError` on `jax.nn.scaled_matmul` inside `jax.vmap(model)`, and before `jax 0.12.1`
     1-row FP8 GEMMs drop rounding on the peer operand unless guarded by a shape-gated barrier.
   - Delayed FP8 scaling speedup over current scaling on cuDNN-attention ViTs and `ComputeConv1x1` (`ConvNeXt`)
     performance against BF16 cuDNN `Conv2d` required direct GPU measurement before committing APIs or schemas.

## Goals

- **Hardware-native low-precision execution with zero eager `lignax` import:** Ship flat standalone `ComputeLinear` in
  `meristax.core.layers` preserving exact `.weight`/`.bias` PyTree paths, shapes, uniform block `PyTreeDef`, and
  `model_signature` with `eqx.nn.Linear`, while keeping `import meristax` and pure-float paths free of `lignax`.
- **Single-GEMM `jax.vmap` efficiency with lane-independent `fprop`/`dgrad`:** Consume `lignax 0.3.0`'s runtime
  `vmap_axes="coalesce" | "independent"`, single-GEMM `fprop`/`dgrad`/`wgrad` coalescing with per-example outer scale
  factoring, `Block2D` `T`-padding, VMA propagation for `shard_map(..., check_vma=True)`, and symbolic-safe shape-gated
  1-row FP8 barriers.
- **One-line engineer defaults and composable researcher control:** Provide `compute_plan` (owning filter kwargs,
  defaulting to `min_in_features=256, min_out_features=256`), `ComputePlan.merge`, `explain_compute`, one-line
  `prepare_compute`, `strip_compute`, and `with_compute_backend`, validating geometry and `QArray` compatibility
  upfront.
- **Decoupled PRNG, self-resolving `QArray` isolation, and multi-GPU sharding:** Keep `_needs_key = False` and
  `quant_key = buffer(default=None)`, derive per-layer keys from live PyTree paths via `bind_compute_keys` (without
  folding `partition_axes`), treat compute layers as self-resolving, and support `ShardAxes` plus
  leading-axis-preserving `out_feature_axis` (`AxisType.Explicit`).
- **Batched PEFT and native QDoRA/QLoRA composition:** Share `_BatchedPEFTMixin` across all 8 call-forwarding PEFT
  wrappers and `DoRALinear` (bias-free native `ComputeLinear` projection + locally rematerialized FP32
  `_direction_norm`), keep pure-float PEFT HLO and dropout PRNG unchanged, preserve bidirectional order-invariance
  (failing closed on `OrthogonalLinear`), and bypass `ComputeLinear` GEMMs in `MaskedKeyAttention`'s zero-input probe.
- **Portable compute checkpoints and zero-import `auxinax` alignment:** Persist deduplicated hardware-agnostic
  `config.json["quantization"]["compute"]` with `compute: bool = True` on `load_weights`/`from_pretrained`
  (zero-`lignax` `compute=False` verification on float payloads), add zero-import `_auxinax_layer_kind` recognition in
  `auxinax.optim`, and unify `jax>=0.11.2`.
- **Empirical GPU gates:** Measure delayed-scaling FP8 and `ComputeConv1x1` directly on Ada, Hopper, and Blackwell GPUs
  and record definitive ship/close verdicts.

## Non-Goals

- **Attention `Q @ K^T` and `P @ V` low-precision matmuls:** Unfused XLA attention is 3–10x slower than cuDNN
  FlashAttention and is excluded (`with_attention_implementation(model, "cudnn")` composes with compute-wrapped `qkv`
  and `proj`).
- **Spatial (`k > 1`), strided, grouped, dilated, non-zero-padded, transposed, or channels-first `1x1` convolutions:**
  Neither JAX nor cuDNN exposes block-scaled spatial convolution kernels, and channels-first `ComputeConv1x1`
  (`ConvNeXt`) failed its GPU benchmark gate across Ada, Hopper, and Blackwell (§8) and is permanently closed.
- **Silent `backend="auto"` fallback:** Contradicts `lignax`'s fail-closed contract; callers choose explicit `backend`
  and `require_hardware`.
- **Direct ONNX export or stacking incompatible quantization wrappers on active compute layers:** `meristax.onnx`,
  Designs 03–05 quantization planners and PTQ/QLoRA initializers, `ActQuantized`, `FakeQuantized`, `_FixedCodes`,
  `QArray(packed=True)`, `OrthogonalLinear`, and `meristax.finetune.merging` fail closed on active compute layers (call
  `mxq.strip_compute(model)` first; stripping frozen-`QArray` models preserves `QArray`s for Design 04 ONNX export).
- **Shipping delayed-scaling FP8 (`ExternalScales`/`emit_amax_p`/`harvest_amax`) inside initial `3.0.0`:** The GPU
  benchmark gate passed on Blackwell and high-resolution Hopper (§8) and is promoted to follow-up work under
  [Future Improvements](#future-improvements) rather than expanding the initial `0.3.0`/`3.0.0` checkpoint schema.
- **Deferred cross-library backlog items:** `lignax.grids()`, `absmean` BitNet, `"noise"` rounding, `Log2Format`,
  autoregressive KV-cache quantization, `OsciReset`, and distributed data-parallel gradient compression codecs.

## Open Questions

There are no open questions. All three questions were resolved during implementation and multi-tier GPU qualification:

- **Question 1 — CUDA `AxisType.Explicit` `auto_axes` + `jax.nn.scaled_matmul` on Blackwell (`sm_100`):** **Supported on
  CUDA.** Verified passing on `NVIDIA B200` (`nvidia-cublas==13.11.0.59`) across both `jax==0.11.2` and `0.12.1` for
  forward and backward (`eqx.filter_jit(eqx.filter_value_and_grad(...))` — note that wrapping `jax.jit` inside
  `eqx.filter_value_and_grad` mismatches `Explicit` vs. `Auto` meshes even on CPU). CPU-host `scaled_matmul` inside
  `auto_axes` remains an upstream XLA CPU limitation.
- **Question 2 — `ComputeConv1x1` vs. BF16 cuDNN `Conv2d` benchmark gate on ConvNeXt-Base / Large:** **Closed
  permanently.** Measured across Ada (`RTX 4080`), Hopper (`H100`), and Blackwell (`B200`) on `convnext_base` and
  `convnext_large` (`fp8_rowwise`, `mxfp8`, `nvfp4`; forward and forward+backward): `ComputeConv1x1` ran at
  `0.336x–0.874x` of BF16 cuDNN `Conv2d` on every tested configuration (§8).
- **Question 3 — Delayed-scaling FP8 upper-bound profile and 3-GEMM A/B gate:** **Gate passed; promoted to follow-up.**
  `--gate fp8_amax` measured `16.5%–27.8%` step-time overhead from current `amax` reductions on `H100` and `B200` (well
  above the `5%` threshold), and the full 3-GEMM coalesced `--gate fp8_delayed` harness beat both current FP8 (`>= 5%`
  faster) and BF16 on `B200` (`224px` and `518px`) and high-resolution `H100` (`518px`, `B = 32`) (§8). Tracked under
  [Future Improvements](#future-improvements).

## Critical User Journeys (CUJs)

### CUJ 1: Engineer Trains a Vision Transformer in Native FP8, MXFP8, or NVFP4 With `auxinax`

- **Given:** A `bfloat16` Meristax model (for example `dinov2_vitl14_reg` with non-divisible token count `T = 261`,
  `with_attention_implementation(model, "cudnn")`) running under `jax.vmap(model)` on Ada/Hopper (`fp8_rowwise`) or
  Blackwell (`mxfp8` / `nvfp4`), paired with `auxinax` (BF16+INT8 split master weights, `CompandedCodec`, `Muon` or
  `AdamW`, and `RNGStreams.quantization` via `make_finetune_update_step(..., pass_quantization_key=True)`), on 1 GPU or
  a multi-GPU GSPMD / `shard_map` mesh.
- **When:** The engineer calls
  `model = mxq.prepare_compute(model, lignax.compute.presets.nvfp4, backend="native", require_hardware=True)`
  (optionally setting `shard_axes` or `out_feature_axis`), configures `prepare_finetune`, binds step keys once outside
  `jax.vmap` via `bound = mxq.bind_compute_keys(model, quantization_key)` inside `loss_fn`, and runs
  `eqx.filter_value_and_grad` + `auxinax` step updates (including under `inference=True` dropout-free training and
  `BlockChunk(..., checkpoint=True)` gradient checkpointing).
- **Then:**
  - `fprop`, `dgrad`, and `wgrad` coalesce `(B, T, K)` into single hardware GEMMs with zero `B`-way `scaled_matmul`
    weight broadcast, exact per-example outer scaling on `fprop` and `dgrad`, and single-pass padding of `B * T` on
    `wgrad`'s coalesced contracting axis.
  - `auxinax` matrix optimizers assign Equinox `(out, in)` layouts to `ComputeLinear` weights (no transposed RMS scaling
    or silent AdamW fallback), and BF16+INT8 split masters + `CompandedCodec` operate directly on the float weights.
  - `mxq.strip_compute(trained)` restores a plain `eqx.nn.Linear` model ready for pure-float `save_model` or
    `meristax.onnx.export_onnx`.

### CUJ 2: Engineer Serves a Published Frozen-`QArray` `NVFP4` / `MXFP8` / `FP8` Checkpoint in One Line

- **Given:** A model quantized post-training with Design 05 (`mxq.quantize_ptq` using `lignax.presets.nvfp4_2d`,
  `mxfp8`, or tensorwise/channelwise `fp8`), wrapped via `mxq.prepare_compute(q_model, policy)`, and saved with
  `save_model` (writing `config.json["quantization"]["weights"]` and deduplicated
  `config.json["quantization"]["compute"]`).
- **When:** A serving engineer loads `model = meristax.from_pretrained(source)` (default `compute=True`, optionally
  chaining `mxq.with_compute_backend(model, require_hardware=True)` to enforce hardware Tensor Cores in production) on a
  Blackwell GPU and executes `jax.vmap(lambda x: model(x, inference=True))(images)` directly; or a CPU/reference user
  switches to `mxq.with_compute_backend(model, "emulated")` or loads `meristax.from_pretrained(source, compute=False)`
  (or calls `mxq.strip_compute(model)` before `mxonnx.export_onnx`).
- **Then:**
  - Bare `model(x)` and `mxft.extract_features` run directly on native hardware Tensor Cores without `call_resolved` or
    PRNG keys and without dequantizing frozen `QArray` weights into BF16 HBM, while
    `mxq.with_compute_backend(model, require_hardware=True)` fails closed on first trace if hardware Tensor Cores are
    absent (with zero probes at load time).
  - `from_pretrained(source, compute=False)` skips compute wrapping (loading float payloads with zero `lignax` import,
    or Design 03 `eqx.nn.Linear(weight=QArray)` when `"weights"` is present), `with_compute_backend(model, "emulated")`
    switches to the FP32 reference oracle without rewriting weights, and
    `load_weights(mxq.prepare_compute(template, policy), "dinov2_vitb14")` loads plain float Hub weights directly into
    the prepared template.

### CUJ 3: Engineer Trains Native FP8 / NVFP4 QLoRA and QDoRA (Order-Invariant)

- **Given:** A frozen-`QArray` backbone (`nvfp4_2d` or `fp8`, optionally initialized via `mxq.apply_loftq` or
  `mxq.apply_cloq`) combined with any of Meristax's 8 call-forwarding PEFT wrappers (`LoRALinear` \[with subclass
  `LoRAMergedLinear`\], `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`, `IA3Linear`, `VeRALinear`,
  `ScaleShiftWrapper`), `DoRALinear` (including `DoRAMergedLinear`), or block/model PEFT wrappers (`PromptedModel`,
  `PrefixTunedModel`, `PrefixAttention`, adapter blocks).
- **When:** The engineer applies PEFT before `mxq.prepare_compute` or applies `mxq.prepare_compute` before PEFT, and
  runs `eqx.filter_value_and_grad` with `mxq.bind_compute_keys` (or `mxq.call_resolved(..., key=quantization_key)` on
  hybrid models).
- **Then:**
  - Both orders produce the same wrapped tree (`PEFT(base=ComputeLinear(weight=QArray))`), `_BatchedPEFTMixin`
    dispatches full `(T, K)` tensors with `site_key` dropout folding (avoiding per-token `M = 1` `wgrad` memory blowup
    while keeping pure-float PEFT HLO and dropout PRNG unchanged), `ScaleShiftWrapper(axis="channel")` scales axis `-1`,
    and `MaskedKeyAttention` evaluates zero-input offsets without invoking `ComputeLinear`.
  - `DoRALinear` runs the `(B * T, K) @ (N, K)` token projection natively through bias-free `ComputeLinear` while
    evaluating `_direction_norm` in exact FP32 inside a local per-layer `jax.checkpoint` (`REMAT_SAVE_NAME`) with zero
    extra PyTree leaves.
  - Saved LoRA/DoRA deltas (`save_delta` / `load_delta`) remain pinned to `QArray` weights via
    `ModelLineage.quantization_fingerprint`, while float-weight FP8/NVFP4 LoRA deltas load onto both compute-wrapped and
    `strip_compute`-restored plain BF16 bases.

### CUJ 4: Researcher Composes Mixed-Precision Compute Plans and Custom `OperandQuantizer`s

- **Given:** A researcher testing `FourOverSixQuantizer`, `MsEdenQuantizer` (`nvfp4_quartet_ii`), hybrid
  `Policy.with_high_precision(grad_rhs=True)`, or a custom `OperandQuantizer` dataclass across different layer families
  of a Meristax model (e.g., `mxfp8` attention, `nvfp4_four_over_six` MLP, `bfloat16` first/last blocks and head).
- **When:** The researcher builds per-target `ComputePlan`s via `mxq.compute_plan(model, policy, target=...)`, combines
  them via `plan = ComputePlan.merge(attn_plan, mlp_plan)` (or `conflict="override"`), inspects
  `mxq.explain_compute(model, plan).summary()`, prepares the model with
  `mxq.prepare_compute(model, plan, backend="emulated")`, and compares outputs and gradients against
  `mxq.with_compute_backend(model, "native", require_hardware=True)` on Blackwell.
- **Then:**
  - `explain_compute` reports every matched and skipped layer, exact per-GEMM lowerings, and contracting-axis padding
    before tracing.
  - `backend="emulated"` acts as the deterministic integer-ALU FP32 oracle matching `backend="native"` on RHT-free RTN
    operands/scales and within FP32 accumulation tolerance on GEMMs, and `save_model` fails closed on non-serializable
    custom `OperandQuantizer`s with `TypeError` directing callers to `mxq.strip_compute(model)`.

### CUJ 5: Portable CPU CI to Multi-Tier GPU Deployment With Explicit Hardware Enforcement

- **Given:** A codebase running offline CPU CI (`jax==0.11.2`, `jax2onnx==0.19.0`, 4-CPU-device meshes) while deploying
  the same code and serialized checkpoints onto Ada (`RTX 4080`), Hopper (`H100`), and Blackwell (`B200`) GPUs.
- **When:** CI validates pure-float import isolation (`"lignax" not in sys.modules`),
  `explain_compute(..., capabilities=target_caps)`, `backend="emulated"` and `backend="native", require_hardware=False`
  tests, and `jax.export` symbolic `"B"` checks, while production GPU jobs run with
  `backend="native", require_hardware=True`.
- **Then:**
  - `import meristax`, pure-float `load_weights(..., compute=False)`, and pure-float `export_onnx` load zero `lignax`
    modules.
  - 1-row FP8 products and symbolic `jax.export` shapes retain exact FP8 rounding via symbolic-safe shape-gated barriers
    with zero overhead on normal `M > 1, N > 1` GEMMs.
  - Launching `nvfp4` or `mxfp8` with `require_hardware=True` on CPU/Ada/Hopper fails closed with
    `ComputeCompatibilityError` naming `(M, K, N)`, policy, backend, and device kind.

## Technical Plan (Architecture)

### Implementation Contracts

Exact signatures, private helpers, validation rules, skip-reason enumerations, and module-level invariants live in the
per-directory `EGM.md` files alongside the code rather than being duplicated here:

- [src/meristax/EGM.md](../../src/meristax/EGM.md): compute checkpoint manifest (`_compute_serialization.py`),
  `compute: bool` load plumbing, `CheckpointInfo` compute counts, `cost_analysis`, and `render_model_card`.
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md): zero-`lignax`-import predicates/guards,
  `bind_compute_keys`, `clear_compute_keys`, self-resolving `QArray` isolation, `logical_param_count`,
  `canonical_compute_descriptor`, and `site_key(..., site=None)`.
- [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md): `ComputeLinear` fields, construction,
  `AxisType.Explicit` `out_sharding`, `wants_batched_dispatch`, and `ActQuantized` collision rejection.
- [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md): `ComputeSite`, `ComputePlan`, `ComputePlanReport`,
  `compute_plan`, `explain_compute`, `prepare_compute`, `strip_compute`, `with_compute_backend`, skip-reason precedence,
  `call_resolved` key forwarding, and Designs 03–05 fail-closed guards.
- [src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md) and
  [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md): `_BatchedPEFTMixin`, native bias-free
  `DoRALinear` QDoRA, `OrthogonalLinear` rejection, `_BatchedQuantHeadMixin`, linear discovery, delta portability, and
  merging guards.
- [src/meristax/vision/EGM.md](../../src/meristax/vision/EGM.md) and
  [src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md): `encoder_array_digest` compute
  descriptors and `MaskedKeyAttention`'s `_ZeroProbeLinear` zero-input bypass.
- [src/meristax/onnx/EGM.md](../../src/meristax/onnx/EGM.md): zero-`lignax`-import
  `OnnxProfileIssue(code="compute_layer")` and pre-import `verify_onnx` rejection.
- Sibling repository contracts: `lignax` `src/lignax/compute/EGM.md` (3-GEMM engine, `vmap` coalescing, VMA propagation,
  and capability probes) and `auxinax` `src/auxinax/optim/EGM.md` (`_auxinax_layer_kind` structural protocol).

### 1. Component Topology and Import-DAG Boundary

This architecture preserves every existing cross-library and intra-package import boundary across `lignax`, `meristax`,
and `auxinax`. All edges below point `importer --> imported` (solid = eager import; dashed = lazy runtime import):

```mermaid
flowchart TD
    subgraph Lignax["lignax 0.3.0 (jax>=0.11.2, ml-dtypes only)"]
        LC3["lignax.compute (linear, dot_general, einsum, presets — vmap coalescing & backends)"]
        LC1["lignax.compute (capabilities, explain_policy)"]
        LC0["lignax.compute (Policy, OperandQuantizers, ShardAxes)"]
        LC3 --> LC1 --> LC0
    end

    subgraph Meristax["meristax 3.0.0"]
        CoreQ["core/_quantize.py (zero-lignax-import predicates, guards, bind_compute_keys)"]
        CoreC["core/layers/_compute.py (ComputeLinear — lazy lignax.compute)"]
        Apply["core/layers/_apply.py (wants_batched_dispatch, _call_batched)"]
        CSer["_compute_serialization.py (compute manifest, section_fp, header & QArray checks)"]
        Ser["serialization.py (save_model, load_weights, from_pretrained, inspect_checkpoint)"]
        FT["finetune/ (_BatchedPEFTMixin, DoRALinear, selectors, surgery, heads, merging)"]
        Onnx["onnx/ (zero-lignax-import OnnxProfileIssue guard)"]
        QComp["quantize/_compute.py (compute_plan, explain/prepare/strip, with_compute_backend)"]
        QRes["quantize/_resolve.py (call_resolved key forwarding)"]

        CoreC --> CoreQ
        CoreC --> Apply
        CoreC -. "lazy inside calls" .-> LC3
        Ser --> CSer
        CSer --> CoreQ
        CSer --> CoreC
        CSer -. "lazy when compute=True" .-> LC0
        FT --> CoreQ
        FT --> Apply
        Onnx --> CoreQ
        QComp --> CoreC
        QComp --> CoreQ
        QComp -. "lazy inside plan/explain" .-> LC1
        QRes --> CoreQ
    end

    subgraph Auxinax["auxinax 3.0.0 (jax>=0.11.2, optax only)"]
        AxOpt["optim/convolution.py & dimension_numbers.py (zero-meristax/lignax-import _auxinax_layer_kind)"]
    end
```

- **Zero eager `lignax` imports:** `import meristax`, pure-float `meristax.core`, pure-float `meristax.serialization`
  (including `compute=False` on float compute checkpoints), and pure-float `meristax.onnx` load zero `lignax` modules.
  `ComputeLinear` imports `lignax.compute` lazily inside calls, never loading Design 02 PTQ modules or `scipy`.
- **Acyclic Meristax package DAG:** `serialization`, `_compute_serialization`, `finetune`, `onnx`, and `utils` depend
  only on `meristax.core` (never upward on `meristax.quantize`). Inside `meristax.quantize`, `_compute.py` sits below
  `_report.py` and reuses `_plan.py` selection helpers without altering Designs 03–05 walkers.
- **Zero `meristax`/`lignax` imports in `auxinax`:** `auxinax.optim` inspects `_auxinax_layer_kind` via `getattr` only,
  keeping `import auxinax` strictly on `jax` and `optax`.

### 2. Upstream Contract in `lignax 0.3.0`

Meristax Design 06 relies on two consumer-visible contracts in `lignax` `docs/designs/03-low-precision-compute.md`
(implemented in `lignax 0.3.0`, detailed in `lignax` `src/lignax/compute/EGM.md`):

- **`jax.vmap` batch coalescing, VMA propagation, and fail-closed AD:**
  - `lignax.compute.{linear, dot_general, einsum}` accept runtime
    `vmap_axes: Literal["coalesce", "independent"] = "coalesce"` strictly outside `Policy`, honored identically across
    `"native"` and `"emulated"`.
  - When `rhs` and `key` are unmapped, `fprop`, `dgrad`, and `wgrad` coalesce `(B, T, K)` into single hardware GEMMs
    without `(B, N, K)` FP32 `wgrad` buffers (including inside `jax.checkpoint` and nested `vmap`), compute per-example
    `(B, 1, 1)` outer scales for `vmap` lane independence and exact `vmap(grad(f))`, disable `cache_lhs_xq` statically
    on coalesced outer-scaled formats, omit `wgrad` activation residuals on frozen `SymbolicZero` weights, and zero-pad
    non-divisible `Block2D` `T` per example before coalescing.
  - Quarantined compute primitives propagate JAX varying-manual-axis (`manual_axis_type` / `pcast(..., to="varying")`)
    metadata across abstract evaluation and backward transpose rules so `jax.shard_map(..., check_vma=True)` composes
    cleanly with `jax.value_and_grad`.
  - Mapped `key` under `vmap_axes="coalesce"` raises `ValueError`; forward-mode `jax.jvp`/`jacfwd` raises `TypeError`;
    second-order `grad(grad(...))` raises `NotImplementedError`.
- **Symbolic-safe 1-row FP8 barrier and `jax>=0.11.2` floor:**
  - `xla_fp8` applies an `optimization_barrier` only when a canonical GEMM has `M_flat == 1`, `N_flat == 1`, or a
    symbolic dimension (zero overhead on concrete `M_flat > 1, N_flat > 1` GEMMs).
  - Minimum `jax` (and `jaxlib` in `meristax`) rises to `>=0.11.2`, resolving `0.11.1`'s `vmap(scaled_matmul)`
    `AssertionError` while keeping `jax2onnx==0.19.0` interop passing.

### 3. `ComputeLinear` and Core Predicates

`ComputeLinear` (`meristax.core.layers._compute`, re-exported from `meristax.core.layers` and `meristax.quantize`) is a
**flat standalone `eqx.Module`** — neither wrapping `.layer` nor subclassing `eqx.nn.Linear`. Storing no static path
field keeps homogeneous transformer blocks on a single `PyTreeDef` for `lax.scan` / `filter_vmap` stacking and shared
compiled programs. See [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md) and
[src/meristax/core/EGM.md](../../src/meristax/core/EGM.md) for field tables, exact validation rules, and predicate
inventories.

Key architectural invariants:

- **Exact leaf parity and zero-copy conversion:** `ComputeLinear` stores only `weight`
  (`Array | QArray | ShapeDtypeStruct`), `bias` (`Array | ShapeDtypeStruct | None`), and ephemeral
  `quant_key: PRNGKeyArray | None = buffer(default=None)` (0 dynamic leaves at rest). `from_linear`, `to_linear` (via
  `eqx.filter_eval_shape`), and `without_bias` share existing weight/bias buffers zero-copy. Only
  `{bfloat16, float16, float32}` weights/biases/`QArray.compute_dtype` are accepted.
- **Native ND dispatch and `AxisType.Explicit` sharding:** `_is_batched_dispatch = True` opts into full `(T, K)` token
  dispatch, passing arbitrary ND inputs (`ndim >= 1`) directly to `lignax.compute.linear` so 1D heads keep 1D outputs
  and heterogeneous `AxisType.Explicit` leading axes stay unflattened. When `out_feature_axis` is set under an explicit
  mesh (`()` for replicated trailing axis on row-parallel layers, or explicit axis name(s)), `ComputeLinear` right-pads
  `jax.typeof(x).sharding.spec` with `None` to `x.ndim` before constructing the output `PartitionSpec`; `shard_axes` and
  `out_feature_axis` are mutually exclusive.
- **Decoupled live-path PRNG (`_needs_key = False`):** `bind_compute_keys(model, key)` lives in `core._quantize` (zero
  `lignax` import on float models) and derives per-layer keys from the live PyTree path (`partition_axes=None`, wrapped
  in `stop_gradient`) strictly for layers where `policy.requires_key` is `True`. Keeping quantization keys off the
  dropout stream (`RNGStreams.forward`) prevents key correlation under `inference=True` training and keeps RHT signs
  identical across contracting shards under 2D `shard_map`.
- **Self-resolving `QArray` isolation:** `core._quantize` treats `ComputeLinear` as a self-resolving stop-leaf alongside
  resolution wrappers (`_is_wrapper_or_quantized` and `resolve_unwrapped`), so bare `model(x)` and `extract_features`
  execute compute-owned `QArray`s natively while hybrid models still resolve non-compute `QArray`s.
  `logical_param_count` counts weight and bias parameters while ignoring `quant_key`.

### 4. Compute Planning, Lifecycle, and `call_resolved`

Public planning and lifecycle APIs live in `meristax.quantize._compute` (re-exported in `meristax.quantize.__all__`;
full signatures, `ComputePlan.merge` rules, and ordered skip-reason precedence are specified in
[src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md)):

- **Clean separation between planning and application:**
  - `compute_plan(model, policy, ...)` owns all filtering options (`target`, `min_in_features=256`,
    `min_out_features=256`, `include_head=False`, `include_embeddings=False`, `backend`, `tagger`), descends into
    `.base` across all PEFT wrappers except `OrthogonalLinear`, validates geometry and `QArray` compatibility statically
    via `lignax.compute.explain_policy` (zero JIT/GPU probes), and returns a canonical sorted `ComputePlan` (composable
    via `ComputePlan.merge(..., conflict="error" | "override")`).
  - `explain_compute(model, policy_or_plan, ...)` returns a JSON-serializable `ComputePlanReport` detailing matched
    sites, skip reasons, per-GEMM lowerings, and contracting-axis padding without tracing.
  - `prepare_compute(model, policy_or_plan, ...)` accepts a bare `Policy` (one-line default path) or a `ComputePlan`,
    installing `ComputeLinear` zero-copy with optional scalar or `(path, layer) -> value` `shard_axes` /
    `out_feature_axis`.
  - `strip_compute(model)` restores plain `eqx.nn.Linear` zero-copy (preserving frozen `QArray`s for ONNX export or
    `call_resolved`), and `with_compute_backend(model, ...)` updates runtime execution fields without mutating weights
    or `Policy`.
- **Designs 03–05 fail-closed boundary:** Every Designs 03–05 weight/activation planner, calibrator, PTQ, and QLoRA
  initializer guards entry with `require_no_compute_layers`, directing callers to `strip_compute(model)` first.
- **`call_resolved` forwarding and looped-execution semantics:**
  - `call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` binds compute keys automatically when
    `has_compute_layers(model)` and `key is not None` (never forwarding `partition_axes`, and raising `ValueError` if
    `partition_axes` is supplied while stochastic compute layers lack `ShardAxes`), then resolves only non-compute
    `QArray`/`FakeQuantized` weights. Callers always place `bind_compute_keys` and `call_resolved` **outside**
    `jax.vmap(model)` so `quant_key` stays unmapped.
  - `DEQBlock` (`banax.adjoint.NeumannPhantom`) differentiates strictly in reverse mode (`eqx.filter_vjp`), matching
    `lignax`'s contract; reusing one step-level `quant_key` keeps forward fixed-point iterations deterministic per
    example while sharing that key across $K$ backward Neumann steps (and across `lax.scan`-stacked blocks unless
    rebound per iteration).

### 5. PEFT Composition, Native Bias-Free `DoRALinear`, and Composition Matrix

Full per-wrapper mechanics and linear-discovery details live in
[src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md),
[src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md), and
[src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md). Architectural contracts:

- **Shared `_BatchedPEFTMixin` across all 8 call-forwarding PEFT wrappers and `DoRALinear`:**
  - `wants_batched_dispatch(module)` activates `_call_batched` on a PEFT wrapper strictly when its `base` opts into
    batched dispatch (`ComputeLinear` or a stacked batched wrapper). Pure-float `PEFT(eqx.nn.Linear)` models keep
    `_is_batched_dispatch == False` and identical StableHLO and dropout PRNG bitstreams.
  - `_call_batched` folds `site_key(key, site, inference=inference)` once at entry (with `site=None` pass-through in
    nested `call_base` so stacked wrappers never double-fold `site`), passes arbitrary ND `(..., K)` tensors through
    adapter branches, and fixes `ScaleShiftWrapper(axis="channel")` to scale feature axis `-1` on 2D tokens.
  - Task heads (`_BatchedQuantHeadMixin`) likewise activate batched dispatch when `has_compute_layers(self)` is true,
    and `MaskedKeyAttention._project_qkv` substitutes a lightweight `_ZeroProbeLinear` at compute leaves (and
    `_reads_base_weight` wrappers over compute layers) when evaluating its all-zero bias-offset probe — running zero
    `ComputeLinear` GEMMs or `DoRALinear` dequantizations.
- **Native bias-free `DoRALinear` QDoRA:**
  - Runs the dominant $O(B \cdot T \cdot N \cdot K)$ token projection natively through `self.base.without_bias()(x)`
    with zero new PyTree leaves.
  - Evaluates `_direction_norm` in exact FP32 (preserving `base_sq + cross + delta_sq >= 0` and avoiding `quant_key`
    reuse or `qarray_bwd="error"`). For frozen-`QArray` `ComputeLinear` bases, `norm_impl="dense"` is rejected, and
    `_factored_norm` runs inside a local per-layer `jax.checkpoint` (`REMAT_SAVE_NAME`) with `stop_gradient` and
    `optimization_barrier` so XLA discards the transiently materialized weight immediately after saving `(N,)` `base_sq`
    and `(N, r)` `base_cross` (verified flat HBM across depth via `compiled.memory_analysis()`).
- **Centralized linear discovery:** All 10 compatible `meristax` linear discovery modules recognize both `eqx.nn.Linear`
  and `ComputeLinear` through `core._quantize.is_linear_module`, while `weight_init` and PTQ scale bridges remain
  strictly for plain Equinox modules.

| Combination                                                                                            | Status                                              | Behavior / Guidance                                                                                                                                                |
| ------------------------------------------------------------------------------------------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Float model -> `prepare_compute`                                                                       | **Supported**                                       | Native FP8/MXFP8/NVFP4 training & inference (composes with `with_attention_implementation(..., "cudnn")`).                                                         |
| `quantize_ptq` / `lignax.convert` (`QArray`) -> `prepare_compute`                                      | **Supported**                                       | Native frozen-`QArray` inference & QLoRA/QDoRA (validates encoding compatibility upfront via `explain_policy`).                                                    |
| `prepare_compute` \<-> 8 call-forwarding PEFT wrappers, `DoRALinear`, & 7 block/model PEFT wrappers    | **Supported (both orders)**                         | Bidirectional order-invariance; PEFT adapter folding (`merge_lora`/`merge_dora`/`merge_scale_shift`) on float compute preserves `ComputeLinear`.                   |
| `apply_loftq` / `apply_cloq` -> `prepare_compute`                                                      | **Supported**                                       | Descends into `LoRALinear.base` for native low-precision QLoRA.                                                                                                    |
| `prepare_compute` -> `weight_plan` / `activation_plan` / `quantize_ptq` / `apply_loftq` / `apply_cloq` | **Fail closed (`ValueError`)**                      | Directs caller to `mxq.strip_compute(model)` first (or run PTQ/QAT before `prepare_compute`).                                                                      |
| `meristax.finetune.merging` (multi-model weight merging)                                               | **Fail closed (`ValueError`)**                      | Directs caller to `mxq.strip_compute(model)` first.                                                                                                                |
| `ActQuantized` + `ComputeLinear` on same projection                                                    | **Fail closed (`ValueError`)**                      | `ActQuantized.__init__` rejects `has_compute_layers(layer)` to prevent double activation quantization.                                                             |
| `FakeQuantized` / `_FixedCodes` / `QArray(packed=True)` inside compute layer                           | **Fail closed (`ValueError`)**                      | Convert or unpack first (`lignax.convert` / `freeze_codes` / `lignax.unpack_tree`).                                                                                |
| `OrthogonalLinear` over `ComputeLinear`                                                                | **Fail closed (`ValueError`)**                      | Weight-matrix rotation bypasses compute projection.                                                                                                                |
| `meristax.onnx` (`validate_onnx_profile`, `export_onnx`, `verify_onnx`)                                | **Fail closed (`OnnxProfileIssue` / `ValueError`)** | Zero-`lignax`-import `OnnxProfileIssue(code="compute_layer")` and pre-import `verify_onnx` rejection; call `mxq.strip_compute(model)` first (preserves `QArray`s). |

### 6. Compute Checkpoints and Identity Digests

All compute manifest extraction, validation, header enforcement, and post-Pass B `QArray` checks are isolated in
`src/meristax/_compute_serialization.py` and documented alongside `serialization.py` in
[src/meristax/EGM.md](../../src/meristax/EGM.md) and [src/meristax/vision/EGM.md](../../src/meristax/vision/EGM.md).

#### 6.1 Deduplicated `config.json["quantization"]["compute"]` Schema (`schema_version = 1`)

```json
{
  "quantization": {
    "schema_version": 1,
    "weights": { "...": "optional PlanManifest (unchanged)" },
    "activations": { "...": "optional activation manifest (unchanged)" },
    "compute": {
      "schema_version": 1,
      "lignax_version": "0.3.0",
      "policies": {
        "p0": { "schema_version": 1, "fprop": "...", "grad_lhs": "...", "grad_rhs": "...", "pad_contracting": true, "qarray_bwd": "error" }
      },
      "entries": {
        "blocks.0.attn.qkv": { "kind": "linear", "policy": "p0" },
        "blocks.0.mlp.fc1": { "kind": "linear", "policy": "p0" }
      }
    },
    "fingerprint": "sha256:..."
  }
}
```

- **Portable & zero-`lignax` verifiable:** Runtime execution fields (`backend`, `require_hardware`, `shard_axes`,
  `out_feature_axis`, `vmap_axes`, `quant_key`) are never persisted (`clear_compute_keys` strips bound keys before
  serialization/matching). Pure-stdlib `section_fp` and untrusted-header checks (`CheckpointLimits`, dtype/shape, no
  `"activations"`/`"compute"` collisions) run before any `import lignax` or `Policy.from_dict()` static allowlist
  deserialization, preserving zero `lignax` imports when `compute=False` on float payloads and byte-identical Designs
  03–05 fingerprints whenever `"compute"` is absent.
- **Fail-closed custom quantizers; serializable `Provisional` presets:** Non-serializable custom `OperandQuantizer`s
  raise `TypeError` on `save_model` (directing callers to `strip_compute`); built-in `Provisional` presets (`mxfp4`,
  `nvfp4_four_over_six`, `nvfp4_quartet_ii`) serialize so experimental checkpoints persist.

#### 6.2 Load Matrix (`load_weights` and `from_pretrained` With `compute: bool = True`)

Reconstructed `ComputeLinear` layers default to `backend="native", require_hardware=False` (zero load-time probes;
callers chain `mxq.with_compute_backend(model, ...)` for `require_hardware=True`, `"emulated"`, or sharding):

| Template supplied                                    | Checkpoint `"compute"`                    | `compute=` | Resulting model & validation                                                                                                                                                                                                                                                                     |
| ---------------------------------------------------- | ----------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Unwrapped float (`from_pretrained` / `load_weights`) | Present                                   | `True`     | Reconstructs `ComputeLinear(backend="native", require_hardware=False)` (zero probes at load time), loads float or `QArray` weights, and validates `QArray`-vs-`Policy` compatibility post-Pass B.                                                                                                |
| Unwrapped float                                      | Present                                   | `False`    | Skips `"compute"` manifest: zero `lignax` import if `"weights"`/`"activations"` absent; loads Design 03 `eqx.nn.Linear(weight=QArray)` if `"weights"` present.                                                                                                                                   |
| Pre-prepared compute template                        | Present                                   | `False`    | Ignores checkpoint `"compute"` metadata and preserves template's existing `ComputeLinear` layers and runtime settings (validating `QArray` compatibility post-Pass B if `"weights"` present).                                                                                                    |
| Pre-prepared compute template                        | Absent (float or Design 03 `QArray` ckpt) | Any        | Preserves template's `ComputeLinear` modules and runtime settings (validating `QArray` encoding compatibility post-Pass B when `"weights"` present).                                                                                                                                             |
| Pre-prepared compute template                        | Present                                   | `True`     | Enforces per-path `Policy` equality on matched paths (under `strict=True`, compute path sets must match after `ignore_mismatched_head`; under `strict=False`, extra/missing paths are skipped) while preserving the template's runtime fields and validating `QArray` compatibility post-Pass B. |

`CheckpointInfo` exposes `compute_layer_count` and `compute_policy_count` without importing `lignax`, `dtype=` loads
enforce the `{bfloat16, float16, float32}` allowlist before reading shards, and `render_model_card` generates direct
`model(x)` vs. `call_resolved` / `bind_compute_keys` Hub snippets without importing `lignax`
([src/meristax/EGM.md](../../src/meristax/EGM.md)).

#### 6.3 Model-Identity Digests and Delta Lineage

- **`encoder_array_digest`:** Strips ephemeral `quant_key`s and appends per-layer `canonical_compute_descriptor` entries
  (`kind`, `backend`, `require_hardware`, `vmap_axes`, `policy` fingerprint — omitting mesh fields) so PMT feature
  caches distinguish float, FP8, NVFP4, `"native"`, and `"emulated"` encoders.
- **`ModelLineage.quantization_fingerprint`:** Fingerprints weight and activation quantization (`QArray`,
  `FakeQuantized`, `ActQuantized`) only, ignoring `ComputeLinear` wrappers so float-weight FP8/NVFP4 LoRA/DoRA deltas
  stay portable across compute and `strip_compute`-restored plain BF16 bases while `QArray` QLoRA/QDoRA deltas remain
  pinned to their quantized base.
- **`auxinax.finetune.plan_fingerprint`:** Hashes Equinox static PyTree metadata generically; callers configure final
  backend/sharding via `with_compute_backend` before calling `prepare_finetune`.

### 7. `auxinax` Zero-Import Structural Recognition

In `auxinax` (`src/auxinax/optim/{convolution.py,dimension_numbers.py}`, documented in `auxinax`
`src/auxinax/optim/EGM.md`):

- A domain-neutral structural attribute `_auxinax_layer_kind: Literal["linear", "conv", "conv_transpose"]` is inspected
  via `getattr` on instances only (`not isinstance(node, type)`), keeping `import auxinax` strictly on `jax` and
  `optax`.
- Recognized instances must expose a `.weight` attribute (`hasattr(node, "weight")`, allowing `weight is None` for
  `eqx.partition`-frozen layers such as frozen `eqx.nn.Linear` in `auxinax.finetune.builders`) plus required non-`None`
  static metadata (`kernel_size` and `groups` in `convolution.py`; `groups` and `in_channels` in
  `dimension_numbers.py`), raising `ValueError` eagerly before any `skip_depthwise_conv` branch when malformed.
- `"linear"` maps to Equinox `(out, in)` `MatrixDimensionNumbers(1, 0)` across Muon, NorMuon, Kron, Dion, GaLore,
  APOLLO, PRISM, and Aurora; `"conv"` / `"conv_transpose"` map alongside generic `(eqx.nn.Conv, eqx.nn.ConvTranspose)`.
  Because `ComputeLinear` does not mimic `FakeQuantized`'s 2-child structure, `auxinax`'s BF16+INT8 split-master QAT
  guard and `CompandedCodec` compose directly with float-weight compute layers.

### 8. Empirical Hardware Benchmark Gates and Measured Outcomes

`benchmarks/low_precision_compute.py` (`--gate {fp8_amax,fp8_delayed,conv1x1}`, `--model`, `--steps`, 10 warmup + 50
interleaved steps with `jax.block_until_ready`, emitting stdout summary tables and structured JSON) was executed on Ada
(`RTX 4080`, `sm_89`), Hopper (`H100 80GB HBM3`, `sm_90`), and Blackwell (`B200 183GB`, `sm_100`) on `jax==0.12.1`
(`nvidia-cublas==13.11.0.59`, `with_attention_implementation(model, "cudnn")`).

#### Gate 1 — `--gate conv1x1` (`ComputeConv1x1` vs. BF16 cuDNN `Conv2d`): **FAIL (Closed Permanently)**

| GPU (`sm`)      | Model (`224px`)           | Mode    | BF16 (ms) | `fp8_rowwise` (ms, vs BF16) | `mxfp8` (ms, vs BF16) | `nvfp4` (ms, vs BF16) | Verdict |
| --------------- | ------------------------- | ------- | --------: | --------------------------: | --------------------: | --------------------: | ------- |
| RTX 4080 (`89`) | `convnext_base` (`B=32`)  | fwd     |    16.243 |           18.584 (`0.874x`) |                     — |                     — | FAIL    |
| RTX 4080 (`89`) | `convnext_base` (`B=32`)  | fwd+bwd |    64.841 |           99.469 (`0.652x`) |                     — |                     — | FAIL    |
| H100 (`90`)     | `convnext_base` (`B=64`)  | fwd     |     7.421 |           13.140 (`0.565x`) |                     — |                     — | FAIL    |
| H100 (`90`)     | `convnext_base` (`B=64`)  | fwd+bwd |    35.618 |           70.918 (`0.502x`) |                     — |                     — | FAIL    |
| H100 (`90`)     | `convnext_large` (`B=64`) | fwd     |    12.718 |           18.314 (`0.695x`) |                     — |                     — | FAIL    |
| H100 (`90`)     | `convnext_large` (`B=64`) | fwd+bwd |    53.860 |          104.365 (`0.516x`) |                     — |                     — | FAIL    |
| B200 (`100`)    | `convnext_base` (`B=64`)  | fwd     |     5.276 |            7.878 (`0.670x`) |      8.548 (`0.617x`) |     11.052 (`0.477x`) | FAIL    |
| B200 (`100`)    | `convnext_base` (`B=64`)  | fwd+bwd |    23.214 |           37.952 (`0.612x`) |     46.067 (`0.504x`) |     69.067 (`0.336x`) | FAIL    |
| B200 (`100`)    | `convnext_large` (`B=64`) | fwd     |     8.041 |           11.232 (`0.716x`) |     12.496 (`0.644x`) |     15.725 (`0.511x`) | FAIL    |
| B200 (`100`)    | `convnext_large` (`B=64`) | fwd+bwd |    32.884 |           47.028 (`0.699x`) |     67.951 (`0.484x`) |     95.528 (`0.344x`) | FAIL    |

Channels-first layout transposes and `1x1` quantization overhead outweigh Tensor Core savings on every GPU tier;
`ComputeConv1x1` is closed permanently.

#### Gate 2 — `--gate fp8_amax` & `--gate fp8_delayed` (Delayed-Scaling FP8 on cuDNN-Attention ViTs): **PASS (Promoted to Follow-Up)**

Upper-bound `--gate fp8_amax` (current-scaling vs. fixed-scale `fp8_tensorwise`, pass threshold `>= 5%`):

| GPU (`sm`)   | Model & Shape                    | BF16 (ms) | Current FP8 (ms, vs BF16) | Fixed-Scale FP8 (ms, vs BF16) | `amax` Delta | Verdict |
| ------------ | -------------------------------- | --------: | ------------------------: | ----------------------------: | -----------: | ------- |
| H100 (`90`)  | `vit_l14` `224px` (`B=64`)       |    99.195 |        114.221 (`0.868x`) |             92.107 (`1.077x`) |       19.36% | PASS    |
| H100 (`90`)  | `vit_7b` `224px` (`B=16`, remat) |   488.224 |        444.390 (`1.099x`) |            370.972 (`1.316x`) |       16.52% | PASS    |
| B200 (`100`) | `vit_l14` `224px` (`B=64`)       |    59.649 |         68.790 (`0.867x`) |             49.659 (`1.201x`) |       27.81% | PASS    |
| B200 (`100`) | `vit_l14` `518px` (`B=64`)       |   305.905 |        327.567 (`0.934x`) |            254.487 (`1.202x`) |       22.31% | PASS    |
| B200 (`100`) | `vit_7b` `224px` (`B=16`, remat) |   254.645 |        241.336 (`1.055x`) |            175.328 (`1.452x`) |       27.35% | PASS    |

Full 3-GEMM coalesced `--gate fp8_delayed` (forward+backward `amax` harvesting + 16-step history ring buffer; pass
requires `>= 5%` faster than current FP8 **and** faster than BF16):

| GPU (`sm`)   | Model & Shape              | BF16 (ms) | Current FP8 (ms, vs BF16) | Delayed FP8 (ms, vs BF16) | Delta vs Current | Verdict |
| ------------ | -------------------------- | --------: | ------------------------: | ------------------------: | ---------------: | ------- |
| B200 (`100`) | `vit_l14` `224px` (`B=64`) |    60.117 |         69.594 (`0.864x`) |         56.208 (`1.070x`) |          -19.24% | PASS    |
| B200 (`100`) | `vit_l14` `518px` (`B=64`) |   306.891 |        329.544 (`0.931x`) |        287.144 (`1.069x`) |          -12.87% | PASS    |
| H100 (`90`)  | `vit_l14` `518px` (`B=32`) |   273.893 |        295.612 (`0.927x`) |        262.232 (`1.045x`) |          -11.29% | PASS    |
| H100 (`90`)  | `vit_l14` `224px` (`B=64`) |    99.696 |        115.244 (`0.865x`) |        100.182 (`0.995x`) |          -13.07% | FAIL    |

Delayed scaling clearly recovers the `amax` reduction overhead and beats BF16 on Blackwell (`224px` and `518px`) and
high-resolution Hopper (`518px`); it is promoted to a follow-up design mutation across `lignax` and `meristax`.

## Alternatives Considered

### Alternative A: Subclassing `eqx.nn.Linear` Instead of a Flat Standalone Module

- **Pros:** Satisfies `isinstance(m, eqx.nn.Linear)` automatically across `auxinax` and compatible `meristax` modules.
- **Cons:** Violates Liskov substitution whenever any unguarded `isinstance(..., eqx.nn.Linear)` caller reads `.weight`
  directly or double-quantizes (`OrthogonalLinear`, `GhostModule`, `weight_init`, Designs 03–05 PTQ/planners,
  `meristax.onnx`), and couples construction to Equinox dataclass internals.
- **Reason for Rejection:** Safety and maintainability: flat standalone `ComputeLinear` fails closed by default while
  preserving exact `.weight`/`.bias` paths and `model_signature`, needing only zero-import `_auxinax_layer_kind` in
  `auxinax` and `is_linear_module` in `meristax.core._quantize`.

### Alternative B: Runtime-Only Checkpoints Without `config.json["quantization"]["compute"]`

- **Pros:** Leaves `serialization.py` at Designs 03–05 schema and forces `strip_compute` before `save_model`.
- **Cons:** Breaks one-line `from_pretrained(...)` serving of published frozen-`QArray` `NVFP4`/`MXFP8`/`FP8`
  checkpoints unless callers know the `Policy` out-of-band.
- **Reason for Rejection:** One-line frozen-`QArray` serving is a core goal; isolating compute serialization in
  `_compute_serialization.py` with deduplicated policies and pure-stdlib `section_fp` preserves zero-`lignax`
  `compute=False` loading and byte-identical Designs 03–05 fingerprints.

### Alternative C: Keeping Per-Image `(T, K)` Execution Inside `jax.vmap(model)` Without Coalescing

- **Pros:** Needs no custom JAX primitives in `lignax.compute`.
- **Cons:** Emits uncoalesced `(B, N, K)` FP32 `wgrad` buffers (`2.0–16.0 GiB/layer` on ViT-L/7B), slows RTX 4080
  `fp8_rowwise` below `bfloat16`, and pads non-divisible ViT token counts `B` times.
- **Reason for Rejection:** HBM and throughput limits at training scale. Retained only as runtime
  `vmap_axes="independent"`.

### Alternative D: Raw Nonlinear `ad.primitive_jvps` / `ad.primitive_transposes` With Naive `(B * T, K)` Scaling

- **Pros:** Fewer primitive definitions.
- **Cons:** Couples all `B` examples under one outer scale (breaking `vmap` lane independence and `vmap(grad(f))`) and
  couples `lignax` to volatile JAX AD internals.
- **Reason for Rejection:** Replaced by `lignax 0.3.0`'s coalescing contract (§2) with per-example `(B, 1, 1)` outer
  scales and fail-closed `jvp`/`grad(grad)` rejection.

### Alternative E: Wrapping `eqx.nn.Linear` Under `.layer` (`ActQuantized`-Style Wrapper)

- **Pros:** Reuses Design 04 wrapper layout.
- **Cons:** Mutates weight paths (`*.weight` -> `*.layer.weight`), breaks `model_signature` parity with float
  checkpoints, and forces path-stripping shims across `core`, `finetune`, `quantize`, and `serialization`.
- **Reason for Rejection:** Flat standalone `ComputeLinear` keeps exact `.weight`/`.bias` paths and `model_signature`.

### Alternative F: Wiring `ComputeLinear._needs_key = policy.requires_key` Through `_apply_linear`

- **Pros:** No `bind_compute_keys` helper when models already pass a dropout key.
- **Cons:** Conflates quantization PRNG with `RNGStreams.forward` (dropout), leaving keys unsplit under `inference=True`
  training and passing mapped per-example keys into coalesced `vmap`.
- **Reason for Rejection:** Replaced by `_needs_key = False` and live-path `bind_compute_keys` consuming
  `RNGStreams.quantization`.

### Alternative G: Restricting `_BatchedPEFTMixin` to `LoRALinear` Only or Rejecting `DoRALinear`

- **Pros:** Smaller initial surface.
- **Cons:** Blocks native QDoRA and leaves 7 call-forwarding PEFT wrappers hitting per-token `M = 1` `wgrad` OOMs.
- **Reason for Rejection:** One shared `_BatchedPEFTMixin` covers all 8 call-forwarding wrappers and `DoRALinear`
  cleanly.

### Alternative H: Computing `DoRALinear` `base_cross = W @ lora_A.T` in 4-Bit NVFP4 With a Stored `base_sq` Buffer

- **Pros:** Avoids transiently dequantizing frozen `QArray` weights during `_direction_norm`.
- **Cons:** Breaks `base_sq + cross + delta_sq >= 0` in FP32 `_factored_norm`, double-consumes `quant_key`, triggers
  `qarray_bwd="error"` on 1D-block `QArray`s, and adds a PyTree buffer leaf.
- **Reason for Rejection:** Native `without_bias()(x)` projection plus locally checkpointed FP32 `_factored_norm`
  preserves exact norm arithmetic, zero extra leaves, and flat HBM across depth.

### Alternative I: Unconditional `xla_fp8` Barriers or Fixed-Rank Static `NamedSharding`

- **Pros:** Simpler lowering or sharding plumbing.
- **Cons:** Unconditional barriers regress RTX 4080 `fp8_rowwise` latency by 6–10%; fixed-rank sharding breaks 1D/2D/3D
  call sites and cluster portability.
- **Reason for Rejection:** Shape-gated barriers and dynamic right-padded `out_feature_axis` avoid both regressions.

## Risks & Mitigations

| Risk                                                                  | Impact                                                                                                             | Mitigation                                                                                                                                                                  |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Blackwell cuBLAS `< 13.2` silent concurrent-kernel corruption**     | Silent numerical corruption on concurrent FP8/block-scaled GEMMs (`lignax` Design 03).                             | Require cuBLAS `>= 13.2` on Blackwell in GPU qualification and `docs/gpu-workloads.md`.                                                                                     |
| **JAX semi-public primitive API drift in `lignax` `vmap` coalescing** | Internal JAX batcher/transpose/VMA hooks used by `lignax` can shift across JAX upgrades.                           | Quarantine primitive registrations in `lignax/compute/_prim.py`, verify on `jax==0.11.2` and `0.12.1`, and retain runtime `vmap_axes="independent"` fallback.               |
| **XLA compile-time & autotuning growth on dynamic / NaFlex shapes**   | Distinct `(M, K, N)` buckets compile separate cuBLAS/cuDNN/Triton scaled-GEMM kernels.                             | Document fixed shape-bucketing guidance in `docs/gpu-workloads.md`; keep `explain_compute` and `from_pretrained` zero-compile.                                              |
| **`Block2D` non-divisible `T` padding overhead**                      | Non-divisible token counts (`197`, `261`) padded per example before coalescing add minor compute overhead.         | Zero-pad per-example `T` to `ceil(T / 16) * 16` before coalescing (preventing `2.0–16.0 GiB/layer` OOM) and surface padding overhead in `explain_compute`.                  |
| **Untrusted checkpoint DoS or arbitrary deserialization**             | Malicious `config.json["quantization"]["compute"]` could exhaust CPU/RAM via huge policy tables or inject classes. | Enforce `CheckpointLimits` and pure-stdlib `section_fp` before `Policy.from_dict()` static allowlist deserialization and before opening safetensors.                        |
| **Cross-repo release skew & `lignax 0.3.0` Threefry-2x32-12 shift**   | Out-of-order publishing breaks CI dependency resolution; 12-round Threefry shifts fixed-seed stochastic draws.     | Follow strict publish order (`lignax 0.3.0` -> `meristax 3.0.0` -> `auxinax 3.0.0`); stochastic-PRNG tests audited across `meristax` and `auxinax` in editable integration. |

______________________________________________________________________

## Non-Functional Requirements

- **Import Isolation and Security:** `import meristax`, `import meristax.core.layers`, pure-float `load_weights` /
  `from_pretrained` (including `compute=False` on float compute checkpoints), pure-float `meristax.onnx`, and
  `import auxinax` load zero `lignax` modules; `ComputeLinear` loads only `lignax.compute` lazily; untrusted compute
  manifests pass pure-stdlib schema, `CheckpointLimits`, and `section_fp` checks before static-allowlist `Policy`
  deserialization or shard reads.
- **Performance and HBM:** Coalesced `grad(vmap(model))` emits one GEMM for `fprop`, `dgrad`, and `wgrad` with zero
  `(B, N, K)` FP32 `wgrad` buffer allocation; pure-float PEFT retains identical StableHLO and dropout PRNG bitstreams;
  native frozen-`QArray` `ComputeLinear` and `DoRALinear` QDoRA keep flat HBM across depth (verified via
  `compiled.memory_analysis()` on Ada, Hopper, and Blackwell); `explain_compute(..., capabilities=None)` and
  `from_pretrained` execute zero JIT compilations or GPU probes.
- **Numerical Fidelity:** Coalesced `fprop`/`dgrad` outer scales match single-example execution bit-for-bit,
  `vmap(grad(f))` matches unbatched `grad(f)` per lane within FP32 accumulation tolerance (`rtol=1e-3, atol=1e-3`),
  RHT-free deterministic `"native"` matches `"emulated"` within FP32 tolerance across Ada, Hopper, and Blackwell
  (`jax==0.11.2` and `0.12.1`), 1-row FP8 on `jax==0.11.2` avoids XLA cast elision, and multi-device GSPMD / 2D
  `shard_map(..., check_vma=True)` preserves cross-rank RHT sign identity and parity.
- **Compatibility and Release Order (`lignax 0.3.0` -> `meristax 3.0.0` -> `auxinax 3.0.0`):** Designs 03–05 checkpoints
  (`tests/data/quantized_checkpoint_v0_1_reference.json`) remain byte-identical; `strip_compute(prepare_compute(...))`
  restores original leaves zero-copy; PyPI publishing proceeds strictly `lignax 0.3.0` -> `meristax 3.0.0` (dropping
  `[tool.uv.sources]` and aligning `.gitlab-ci.yml`) -> `auxinax 3.0.0` (aligning `pyproject.toml`, `.gitlab-ci.yml`,
  and `src/auxinax/integrations/lignax.py`).

______________________________________________________________________

## Additional Resources

- **Meristax Specifications & Contracts:**
  - [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)
  - [04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)
  - [05-calibration-and-ptq.md](05-calibration-and-ptq.md)
  - [Design Sitemap](SITEMAP.md)
  - [Core Blueprint (`src/meristax/EGM.md`)](../../src/meristax/EGM.md)
  - [Core Contract (`src/meristax/core/EGM.md`)](../../src/meristax/core/EGM.md)
  - [Core Layers Contract (`src/meristax/core/layers/EGM.md`)](../../src/meristax/core/layers/EGM.md)
  - [Quantize Contract (`src/meristax/quantize/EGM.md`)](../../src/meristax/quantize/EGM.md)
  - [Finetune Contract (`src/meristax/finetune/EGM.md`)](../../src/meristax/finetune/EGM.md)
  - [PEFT Contract (`src/meristax/finetune/peft/EGM.md`)](../../src/meristax/finetune/peft/EGM.md)
  - [Vision Contract (`src/meristax/vision/EGM.md`)](../../src/meristax/vision/EGM.md) and
    [Vision Layers Contract (`src/meristax/vision/layers/EGM.md`)](../../src/meristax/vision/layers/EGM.md)
  - [ONNX Contract (`src/meristax/onnx/EGM.md`)](../../src/meristax/onnx/EGM.md)
- **Sibling Specifications:**
  - `lignax`: `docs/designs/03-low-precision-compute.md` (`0.3.0`) and `src/lignax/compute/EGM.md`
  - `auxinax`: `docs/designs/01-quantization-routing-and-steps.md`,
    `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`,
    `docs/designs/03-low-precision-storage-and-codecs.md`, and `src/auxinax/optim/EGM.md`
- **Literature & Reference Implementations:**
  - Micikevicius et al., *FP8 Formats for Deep Learning* (`arXiv:2209.05433`).
  - Rouhani et al., *OCP Microscaling Formats (MX) Specification v1.0* (`arXiv:2310.10537`).
  - NVIDIA et al., *Pretraining Large Language Models with NVFP4* (`arXiv:2509.25149`).
  - Cook et al., *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling* (`arXiv:2512.02010`,
    `mit-han-lab/fouroversix`).
  - Panferov et al., *Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation*
    (`arXiv:2601.22813`, `IST-DASLab/Quartet-II`).
  - Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (`arXiv:2402.09353`).
  - Lian et al., *Scaling & Shifting Your Features: A New Baseline for Efficient Model Tuning* (`arXiv:2210.08823`).

## Future Improvements

- **Delayed-scaling FP8 (`ExternalScales` / `emit_amax_p` / `harvest_amax` — promoted from §8 benchmark gate):** Because
  `--gate fp8_delayed` beat both current FP8 (`-19.24%` / `-12.87%` on Blackwell `B200`, `-11.29%` on high-resolution
  Hopper `H100`) and BF16 (`1.070x` / `1.069x` / `1.045x`), promote `ExternalScales`, Jaxpr backward `amax(dY)`
  harvesting, and `auxinax` `make_leaf_state_aggregator` integration to a follow-up spec mutation across `lignax` Design
  03 and `meristax`.
- **Spatial convolutions (`k > 1`) and fused low-precision attention:** Revisit only if JAX/cuDNN exposes native
  channels-first block-scaled convolution or native FP8/FP4 FlashAttention primitives that outperform BF16 cuDNN kernels
  (`ComputeConv1x1` via `moveaxis` + GEMM is permanently closed per §8).
- **Direct ONNX lowering of `ComputeLinear`:** Future ONNX opsets with standardized MXFP8/NVFP4 matmul kernels could add
  an explicit opt-in lowering profile instead of requiring `strip_compute(model)`.
- **Deferred cross-library backlog:** Latent-free `lignax.grids()`, `absmean` BitNet, `"noise"` rounding, `Log2Format`,
  autoregressive KV-cache quantization, `OsciReset`, and distributed data-parallel gradient compression codecs.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
