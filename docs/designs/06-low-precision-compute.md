# Low-Precision Hardware Compute

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-16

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
  batched dispatch by implementing `_call_batched` (used by `ActQuantized`, `ComputeLinear`, and batched PEFT wrappers)
  so the module receives the full `(T, K)` tensor in one call.
- **Mathematical recipe vs. runtime execution mode:** A `lignax.compute.Policy` specifies the mathematical 3-GEMM
  quantization recipe (`fprop`, `grad_lhs`, `grad_rhs`, optional `RHTConfig` Random Hadamard Transform,
  `pad_contracting` automatic contracting-axis padding for alignment, and `qarray_bwd`: `"error"` rejects backward
  transposition of non-transposable 1D-block frozen `QArray`s while `"dequantize_hp"` dequantizes them in high
  precision; 2D-block `Block2D` `QArray`s such as `nvfp4_2d` transpose natively without dequantization). Execution
  settings belong to the host or cluster and are never persisted into checkpoints:
  - `backend="native", require_hardware=False` (default, matching `lignax.compute.linear`): lowers directly to native
    JAX/XLA ops (`xla_fp8` or `jax.nn.scaled_matmul`) with zero compile-time hardware probes, keeping `jax.eval_shape`,
    `cost_analysis`, and cross-platform CPU `jax.export` functional; on CPU or unsupported GPUs, XLA executes its
    portable software lowering.
  - `backend="native", require_hardware=True`: runs a lazy, memoized HLO capability probe via
    `jax.ensure_compile_time_eval()` on first trace of each active lowering family (never at module construction or
    checkpoint load) and raises `ComputeCompatibilityError` if the target device lacks native Tensor Core support.
  - `backend="emulated", require_hardware=False`: dequantizes each quantized operand via integer-ALU math and executes
    `lax.dot_general` in FP32 `Precision.HIGHEST` as a deterministic cross-platform reference oracle.
  - `vmap_axes: Literal["coalesce", "independent"] = "coalesce"`, `shard_axes` (`lignax.compute.ShardAxes` mapping
    batch/free/contracting operand dimensions to manual `shard_map` mesh axes), and `out_feature_axis` (explicit mesh
    sharding on the output feature axis) are runtime-only execution settings.
- **Weight containers and Equinox buffers:** Unpacked frozen `QArray` weights hold low-precision codes and scales ready
  for direct hardware consumption; `QArray(packed=True)` bit-packs sub-byte codes for disk/HBM storage
  (`lignax.unpack_tree` unpacks them); `FakeQuantized` holds STE training wrappers; `_FixedCodes` freezes learned PTQ
  rounding codes prior to `freeze_codes`. `meristax.core.parameters.buffer(default=None)` marks a non-trainable PyTree
  array leaf excluded from parameter updates and gradients, read through `jax.lax.stop_gradient`.
- **Sibling terms:** `auxinax` provides BF16+INT8 split master weights (BF16 live weight + INT8 residual compensation),
  `CompandedCodec` (compressed optimizer moments), `RNGStreams.quantization` (dedicated step PRNG stream separated from
  `RNGStreams.forward` dropout), `MatrixDimensionNumbers` / `ConvLayout` (matrix-optimizer axis specs), and
  `AccumulationConfig` (micro-batch gradient accumulation). `banax` provides implicit-layer adjoints (`NeumannPhantom`
  for `DEQBlock`/`DEQCell` deep equilibrium blocks). Acronyms: RTN (round-to-nearest), SR (stochastic rounding), RHT
  (Random Hadamard Transform, $H = \tilde{H} D / \sqrt{d}$ where $D$ is a random $\pm 1$ diagonal sign matrix and
  $\tilde{H}$ is the Sylvester Hadamard matrix), E8M0 (unsigned 8-bit power-of-two exponent scale format), DAZ/FTZ
  (denormals-are-zero / flush-to-zero hardware floating-point modes), and PMT (pretrained multi-task feature caching in
  `meristax.vision`).

### Ownership Across Libraries

| Library    | Responsibility (`lignax 0.3.0` / `meristax 3.0.0` / `auxinax 3.0.0`)                                                                                                                                                                                                                         |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lignax`   | Framework-free 3-GEMM compute engine, hardware-agnostic `Policy` and `OperandQuantizer` presets, lazy capability probing, `jax.vmap` batch coalescing, and `jax>=0.11.2`.                                                                                                                    |
| `meristax` | Flat standalone `ComputeLinear` in `core.layers`, compute planning/inspection/preparation/stripping/key-binding APIs, batched PEFT and native QDoRA, compute checkpoint persistence, ONNX and composition guards, and hardware benchmark gates for delayed-scaling FP8 and `ComputeConv1x1`. |
| `auxinax`  | Zero-import structural layer-kind recognition (`_auxinax_layer_kind`) in `optim/convolution.py` and `optim/dimension_numbers.py` (including generic `eqx.nn.Conv`), plus synchronized `jax>=0.11.2` and `lignax>=0.3.0,<0.4.0` version constraints.                                          |

## The Problem

After Designs 03–05, Meristax supports QAT, PTQ, activation calibration, packed checkpoints, QLoRA/QDoRA, and ONNX
export, but every matrix multiplication still dequantizes weights and activations back to `bfloat16` or `float32` before
calling standard `lax.dot_general`. Wiring `lignax.compute` (`0.3.0`) directly into Equinox models exposes six concrete
hardware, numerical, and cross-library failures:

1. **Unbatched `jax.vmap(model)` triggers per-layer temporary HBM blowup and kernel slowdown:**
   - The compiled GPU lowering benchmark in `lignax` `docs/designs/03-low-precision-compute.md`
     (`B = 8, T = 197, 768 -> 3072`, `bfloat16`, forward and both gradients on `jax==0.12.1`) measured per-token
     `jax.vmap(layer)`: `fp8_rowwise` ran in `11.2 ms` on H100 and `7.5 ms` on B200 with `14.0 GiB` temporary HBM (OOM
     on RTX 4080), while `mxfp8` ran in `9.2 ms` on B200 with `14.1 GiB` temporary HBM because per-token `wgrad` turns
     into 1,576 padded outer products.
   - Even with per-image `(T, K)` `_call_batched`, the same compiled B200 benchmark measured `115 MiB` (`fp8_rowwise`)
     and `111 MiB` (`mxfp8`) vs. `51–52 MiB` for one coalesced `(B * T, K)` GEMM (`+63 MiB`, matching the uncoalesced
     `(B - 1) * N * K * 4` FP32 `wgrad` buffer), and on RTX 4080 per-image `fp8_rowwise` took `0.40 ms` (slower than
     `bfloat16`'s `0.29 ms`) vs. `0.24 ms` coalesced (`1.67x` faster). Calculated from that uncoalesced
     `(B - 1) * N * K * 4` FP32 buffer formula, per-image `wgrad` allocates `2.0 GiB/layer` on ViT-L
     (`D = 1024 -> 4096, B = 128`) and `16.0 GiB/layer` on `dinov3_vit7b16` (`D = 4096 -> 16384, B = 64`), while padding
     non-divisible ViT token counts (`T = 197, 261, 1214`) `B` times instead of once.
   - Conversely, naively flattening `(B, T, K) -> (B * T, K)` before computing `Tensor()` or NVFP4 2nd-level
     `global_scale` couples all `B` examples under one scale, breaking `jax.vmap` lane independence (leaking outlier
     degradation across unrelated images and making evaluation depend on batch size) and breaking per-example gradients
     (`vmap(grad(f))`).
1. **Existing Meristax PRNG and resolution paths corrupt stochastic compute and multi-GPU RHT:**
   - Routing quantization PRNG keys through `_needs_key` / `_apply_linear` reuses the dropout stream
     (`RNGStreams.forward`). In `src/meristax/core/_prng.py`, `split_for_mode(..., inference=True)` and
     `site_key(..., inference=True)` return `key` unsplit — producing identically correlated backward stochastic
     rounding and identical RHT sign vectors across every layer whenever training disables dropout (`inference=True` or
     `PromptedModel(base_mode="inference")`), and passing mapped per-example keys into coalesced `vmap`.
   - Two distinct resolution failures block native frozen-`QArray` execution: (a) `mxq.call_resolved` short-circuits on
     float-weight models (never binding compute keys) and calls `resolve_unwrapped` -> `lignax.resolve` on `QArray`
     weights (dequantizing compute-owned `QArray`s back into BF16); and (b) `has_unwrapped_quantized_weights` flags
     compute-owned `QArray`s as unwrapped, blocking bare `model(x)`, `extract_features`, and `AttentionPoolingProbe`.
   - Forwarding `partition_axes` into `lignax.paths.derive_leaf_key` folds tensor-parallel `axis_index` before
     `lignax.compute` splits `k_rht`, giving contracting shards unequal random sign matrices ($D_{\text{lhs}} \neq
     D_{\text{rhs}} \implies H_{\text{lhs}} H_{\text{rhs}}^\top \neq I$) and destroying RHT orthogonality under 2D
     `shard_map`.
1. **PEFT wrappers trigger per-token `wgrad` memory blowup and exhibit six batching/norm defects:**
   - None of Meristax's 8 call-forwarding PEFT wrappers (`LoRALinear` \[with subclass `LoRAMergedLinear`\],
     `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`, `IA3Linear`, `VeRALinear`,
     `ScaleShiftWrapper`) implement `_call_batched`, degrading any wrapped compute linear to per-token `M = 1` `vmap`.
   - `ScaleShiftWrapper` with `axis="channel"` (`ScaleShiftConfig.paper_lian2022_vit`) broadcasts along sequence axis
     `0` instead of feature axis `-1` on 2D `(T, D)` inputs.
   - `LoRAFALinear`'s custom VJP uses 1D `A @ x` and `jnp.outer`.
   - Ungated `_call_batched` alters pure-float LoRA dropout PRNG bitstreams, and omitting `site_key` folding correlates
     dropout across `qkv`/`proj` and `fc1`/`fc2`.
   - `MaskedKeyAttention._project_qkv` invokes a synthetic `M = 1` `jnp.zeros((1, D))` probe through PEFT-wrapped `qkv`,
     while `heads.py:_BatchedQuantHeadMixin` checks only `has_quantized_activations`.
   - `DoRALinear` bypasses `self.base(x)` (and computing `W @ lora_A.T` in 4-bit NVFP4 violates FP32 norm non-negativity
     inside `_factored_norm`, reuses `quant_key` under default `norm_gradient="full"`, and hits `qarray_bwd="error"` on
     1D-block `QArray`s).
1. **Module representation affects `auxinax` matrix optimizers and 10 compatible `meristax` modules:**
   - `auxinax`'s `equinox_convolution_spec` assigns Equinox `(out, in)` `MatrixDimensionNumbers(1, 0)` only to
     `eqx.nn.Linear`; unrecognized 2D weights silently receive transposed `(0, 1)` axes across Muon, NorMuon, Kron,
     Dion, GaLore, and APOLLO (inverting fan-in/fan-out RMS scaling), while `_make_equinox_matrix_spec` (PRISM/Aurora)
     checks only `(eqx.nn.Linear, eqx.nn.Conv1d, eqx.nn.Conv2d, eqx.nn.Conv3d)` (missing custom modules and generic
     `eqx.nn.Conv`).
   - Conversely, subclassing `eqx.nn.Linear` lets any unguarded `isinstance(..., eqx.nn.Linear)` caller
     (`OrthogonalLinear`, `GhostModule`, `weight_init`, `weight_plan`, `activation_plan`, `quantize_ptq`,
     `meristax.onnx`) read `.weight` directly or double-quantize, while 10 compatible `meristax` modules (`ia3.py`,
     `vera.py`, `dora.py`, `finetune/serialization.py`, `scale_shift.py`, `selectors.py`, `surgery.py`, `heads.py`,
     `adapters.py`, `prefix.py`) need uniform linear recognition.
1. **Checkpoints, model-identity digests, and ONNX export lack compute awareness:**
   - `src/meristax/serialization.py` rejects unknown keys in `config.json["quantization"]`. Without hardware-agnostic
     `"compute"` persistence, published `NVFP4`/`MXFP8` `QArray` checkpoints cannot serve directly via
     `from_pretrained(...)`, while naive persistence enlarges `config.json`, couples checkpoints to one cluster's
     runtime backend, or breaks pure-float loading.
   - `encoder_array_digest` (`vision/_encoder_identity.py`) cannot distinguish float from FP8/NVFP4 compute encoders,
     and `meristax.onnx` lacks a `lignax`-free check reporting active compute layers.
1. **JAX version constraints, pre-`0.12.1` XLA behavior, and unmeasured kernel crossovers:**
   - `jax==0.11.1` raises `AssertionError` on `jax.nn.scaled_matmul` inside `jax.vmap(model)`, while `auxinax` and
     `meristax` CI pin `0.11.1` and `auxinax` has stale `lignax>=0.1.2,<0.3.0` constraints.
   - Before `jax 0.12.1`, 1-row FP8 GEMMs (`M = 1` or `N = 1`) drop rounding on the peer operand (~3% error), while an
     unconditional `optimization_barrier` slows RTX 4080 `fp8_rowwise` step latency by 6–10%.
   - Delayed FP8 scaling cannot carry backward `amax(dY)` through `eqx.nn.State` (forward returns state before `dY`
     exists) and its speedup ceiling over current scaling on cuDNN-attention ViTs is unmeasured; likewise, whether
     channels-first `ComputeConv1x1` (`4` layout transposes per `ConvNeXtBlock`) beats BF16 cuDNN `Conv2d` is
     unmeasured.

## Goals

- **Hardware-native low-precision execution with zero eager `lignax` import:** Ship flat standalone `ComputeLinear` in
  `meristax.core.layers` preserving exact `.weight`/`.bias` PyTree paths, shapes, `PyTreeDef` block uniformity, and
  `model_signature` with `eqx.nn.Linear`, while keeping `import meristax` and pure-float paths free of `lignax`.
- **Single-GEMM `jax.vmap` efficiency with lane-independent `fprop`/`dgrad`:** Define the consumer-visible
  `lignax 0.3.0` prerequisite contract (updated in `lignax` `docs/designs/03-low-precision-compute.md`): runtime
  `vmap_axes="coalesce" | "independent"` (outside `Policy` JSON), single-GEMM `fprop`/`dgrad`/`wgrad` coalescing with
  per-example outer scale factoring, static `cache_lhs_xq` disabling under coalesced outer-scaled `vmap`, `Block2D`
  `T`-padding, and symbolic-safe shape-gated 1-row FP8 barriers.
- **One-line engineer defaults and composable researcher control:** Provide `compute_plan` (owning all filter kwargs,
  defaulting to `min_in_features=256, min_out_features=256`), `ComputePlan.merge(..., conflict="error" | "override")`,
  `explain_compute`, one-line `prepare_compute(model, policy_or_plan, ...)`, `strip_compute`, and
  `with_compute_backend`, validating `in_features`, `out_features` (`dgrad`), and `QArray` compatibility upfront.
- **Decoupled PRNG, self-resolving `QArray` isolation, and multi-GPU sharding:** Keep `_needs_key = False` and
  `quant_key = buffer(default=None)`; derive per-layer keys from live PyTree paths via
  `core._quantize.bind_compute_keys` (internally passing `partition_axes=None`, wired into `call_resolved` and
  `cost_analysis`); treat compute layers as self-resolving in `core._quantize`; and support `ShardAxes` (manual
  `shard_map`) plus leading-axis-preserving `out_feature_axis` (`AxisType.Explicit`).
- **Batched PEFT and native QDoRA/QLoRA composition:** Ship one shared `_BatchedPEFTMixin` (with `site_key` folding)
  across all 8 call-forwarding PEFT wrappers and `DoRALinear` (bias-free `ComputeLinear` projection + locally
  rematerialized FP32 `_direction_norm`), keep pure-float PEFT HLO and dropout PRNG unchanged, preserve bidirectional
  order-invariance across all PEFT wrappers except `OrthogonalLinear` (fail closed), and bypass `ComputeLinear` GEMMs in
  `MaskedKeyAttention`'s zero-input probe.
- **Portable compute checkpoints and zero-import `auxinax` alignment:** Isolate compute checkpoint manifest/validation
  helpers in `src/meristax/_compute_serialization.py`, persist deduplicated hardware-agnostic
  `config.json["quantization"]["compute"]` with `compute: bool = True` on `load_weights`/`from_pretrained` (pure-stdlib
  `compute=False` verification and zero `lignax` import on float payloads), add domain-neutral `_auxinax_layer_kind`
  recognition in `auxinax.optim`, and unify `jax>=0.11.2` across all three repositories.
- **Empirical GPU gates and tracked spec synchronization:** Gate delayed-scaling FP8 and `ComputeConv1x1` (ConvNeXt-Base
  and ConvNeXt-Large vs. BF16 cuDNN `Conv2d`) behind standalone hardware benchmarks, verify experimental recipes against
  reference papers/implementations on CPU, Ada, Hopper (4-GPU NVLink), and Blackwell, and keep `lignax`
  `docs/designs/03-low-precision-compute.md` and per-directory `EGM.md` contracts synchronized.

## Non-Goals

- **Attention `Q @ K^T` and `P @ V` low-precision matmuls:** Unfused XLA attention is 3–10x slower than cuDNN
  FlashAttention and is excluded (`with_attention_implementation(model, "cudnn")` composes with compute-wrapped `qkv`
  and `proj`).
- **Spatial (`k > 1`), strided, grouped, dilated, non-zero-padded, or transposed (`ConvTranspose`) convolutions:**
  Neither JAX nor cuDNN exposes block-scaled spatial convolution kernels.
- **Silent `backend="auto"` fallback:** Contradicts `lignax`'s fail-closed contract (no silent fallback between
  `"native"` and `"emulated"`); callers choose explicit `backend` and `require_hardware`.
- **Direct ONNX export or stacking incompatible quantization wrappers on active compute layers:** `meristax.onnx`,
  Designs 03–05 quantization planners and PTQ/QLoRA initializers (`weight_plan`, `activation_plan`, `quantize_ptq`,
  `apply_loftq`, `apply_cloq`), `ActQuantized`, `FakeQuantized`, `_FixedCodes`, `QArray(packed=True)`,
  `OrthogonalLinear`, and `meristax.finetune.merging` (model merging) fail closed on active compute layers (call
  `mxq.strip_compute(model)` first; stripping frozen-`QArray` models preserves `QArray`s for Design 04 ONNX export).
- **Shipping delayed-scaling FP8 (`ExternalScales`/`emit_amax_p`) or `ComputeConv1x1` before their benchmark gates
  pass:** Neither feature ships into library APIs or permanent checkpoint schemas unless its GPU benchmark demonstrates
  an end-to-end speedup over existing baselines.
- **Deferred cross-library backlog items:** `lignax.grids()`, `absmean` BitNet, `"noise"` rounding, `Log2Format`,
  autoregressive KV-cache quantization, `OsciReset`, and distributed data-parallel gradient compression codecs.

## Open Questions

- **Question 1 — CUDA `AxisType.Explicit` `auto_axes` + `jax.nn.scaled_matmul` on Blackwell (`sm_100`):** Carried from
  `lignax` Design 03 Open Question 1: on CPU host `jax 0.12.1`, `jax.nn.scaled_matmul` inside `auto_axes` lacked a
  Shardy custom-call rule. Resolve during initial `lignax 0.3.0` bring-up on Blackwell (`sm_100`) across `jax==0.11.2`
  and `0.12.1`; if CUDA Shardy also lacks the rule, fail closed with `ComputeCompatibilityError` on `AxisType.Explicit`
  `scaled_matmul` pointing to `AxisType.Auto` or manual `shard_map`.
- **Question 2 — `ComputeConv1x1` vs. BF16 cuDNN `Conv2d` benchmark gate on ConvNeXt-Base / Large:** Measure
  `moveaxis + lignax.compute.linear + moveaxis` (4 layout transposes per `ConvNeXtBlock` in forward, 8 with backward)
  against native cuDNN `Conv2d` on Ada, Hopper, and Blackwell. Ship `ComputeConv1x1` (and `"kind": "conv1x1"` in
  `config.json`) only if it beats BF16 cuDNN `Conv2d` end-to-end on at least one standard ConvNeXt stage.
- **Question 3 — Delayed-scaling FP8 upper-bound profile on compute-bound cuDNN-attention ViTs:** Measure
  `amax_reduction_time / total_step_time` for current-scaling `fp8_tensorwise` on ViT-L / `518px` ViT / ViT-7B with
  `with_attention_implementation(model, "cudnn")` and `auxinax`. Close delayed scaling permanently if `< 5%`; otherwise
  run the full 3-GEMM delayed-scaling A/B benchmark.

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
  `mxq.apply_cloq` low-bit LoRA initializers) combined with any of Meristax's 8 call-forwarding PEFT wrappers
  (`LoRALinear` \[including subclass `LoRAMergedLinear`\], `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`,
  `AdaLoRAModule`, `IA3Linear`, `VeRALinear`, `ScaleShiftWrapper`), `DoRALinear` (including `DoRAMergedLinear`), or
  block/model PEFT wrappers (`PromptedModel`, `PrefixTunedModel`, `PrefixAttention`, adapter blocks).
- **When:** The engineer applies PEFT before `mxq.prepare_compute` or applies `mxq.prepare_compute` before PEFT
  (`mxft.apply_lora`, `mxft.lora_transformer_all_linear`, `mxft.apply_dora`, `mxft.apply_scale_shift`, etc.), and runs
  `eqx.filter_value_and_grad` with `mxq.bind_compute_keys` (or `mxq.call_resolved(..., key=quantization_key)` on hybrid
  models).
- **Then:**
  - Both orders produce the same wrapped tree (`PEFT(base=ComputeLinear(weight=QArray))`), `_BatchedPEFTMixin`
    dispatches full `(T, K)` tensors with `site_key` dropout folding (avoiding per-token `M = 1` `wgrad` memory blowup
    while keeping pure-float PEFT HLO and dropout PRNG unchanged), `ScaleShiftWrapper(axis="channel")` scales axis `-1`,
    and `MaskedKeyAttention` evaluates zero-input offsets without invoking `ComputeLinear`.
  - `DoRALinear` runs the `(B * T, K) @ (N, K)` token projection natively through bias-free `ComputeLinear` while
    evaluating `_direction_norm` in exact FP32 (preserving `base_sq + cross + delta_sq >= 0`) inside a local per-layer
    `jax.checkpoint` (`REMAT_SAVE_NAME`) with zero extra PyTree leaves.
  - Saved LoRA/DoRA deltas (`save_delta` / `load_delta`) remain pinned to `QArray` weights via
    `ModelLineage.quantization_fingerprint`, while float-weight FP8/NVFP4 LoRA deltas load onto both compute-wrapped and
    `strip_compute`-restored plain BF16 bases.

### CUJ 4: Researcher Composes Mixed-Precision Compute Plans and Custom `OperandQuantizer`s

- **Given:** A researcher testing `FourOverSixQuantizer`, `MsEdenQuantizer` (`nvfp4_quartet_ii`), hybrid
  `Policy.with_high_precision(grad_rhs=True)`, or a custom `OperandQuantizer` dataclass across different layer families
  of a Meristax model (e.g., `mxfp8` attention, `nvfp4_four_over_six` MLP, `bfloat16` first/last blocks and head).
- **When:** The researcher builds per-target `ComputePlan`s via `mxq.compute_plan(model, policy, target=...)`, combines
  them via `plan = ComputePlan.merge(attn_plan, mlp_plan)` (or `conflict="override"` for base-plus-override), inspects
  `mxq.explain_compute(model, plan).summary()`, prepares the model with
  `mxq.prepare_compute(model, plan, backend="emulated")`, and compares outputs and gradients against
  `mxq.with_compute_backend(model, "native", require_hardware=True)` on Blackwell.
- **Then:**
  - `explain_compute` reports every matched and skipped layer (including `below_min_in_features`,
    `below_min_out_features`, `out_features_not_divisible_for_dgrad`, `incompatible_qarray_encoding`), exact per-GEMM
    lowerings, and contracting-axis padding before tracing.
  - `backend="emulated"` acts as the deterministic integer-ALU FP32 oracle matching `backend="native"` on RHT-free RTN
    operands/scales and within FP32 accumulation tolerance on GEMMs, and `save_model` fails closed on non-serializable
    custom `OperandQuantizer`s with `TypeError` directing callers to `mxq.strip_compute(model)`.

### CUJ 5: Portable CPU CI to Multi-Tier GPU Deployment With Explicit Hardware Enforcement

- **Given:** A codebase running offline CPU CI (`jax==0.11.2`, `jax2onnx==0.19.0`, 4-CPU-device meshes) while deploying
  the same code and serialized checkpoints onto Ada (`RTX 4080`), Hopper (`4xH100` NVLink), and Blackwell (`B200`) GPUs.
- **When:** CI validates pure-float import isolation (`"lignax" not in sys.modules`),
  `explain_compute(..., capabilities=target_caps)`, `backend="emulated"` and `backend="native", require_hardware=False`
  tests, and `jax.export` symbolic `"B"` checks, while production GPU jobs run with
  `backend="native", require_hardware=True` (via `prepare_compute` or `with_compute_backend`).
- **Then:**
  - `import meristax`, pure-float `load_weights(..., compute=False)`, and pure-float `export_onnx` load zero `lignax`
    modules.
  - 1-row FP8 products and symbolic `jax.export` shapes retain exact FP8 rounding via symbolic-safe shape-gated barriers
    with zero overhead on normal `M > 1, N > 1` GEMMs.
  - Launching `nvfp4` or `mxfp8` with `require_hardware=True` on CPU/Ada/Hopper fails closed with
    `ComputeCompatibilityError` naming `(M, K, N)`, policy, backend, and device kind.

## Technical Plan (Architecture)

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
  (including `compute=False` on float compute checkpoints), and pure-float `meristax.onnx` load zero `lignax` modules
  (enforced by clean-subprocess tests in `tests/quantize/test_quantized_checkpoints.py`,
  `tests/interop/test_onnx_quantized.py`, and `tests/test_distribution.py`). `meristax.core.layers._compute` imports
  `lignax.compute` only inside execution/validation paths, so loading or executing a compute model never imports
  `lignax.calibrate`, `lignax.ptq`, or `lignax.allocate`.
- **Acyclic Meristax package DAG:** `meristax.serialization`, `meristax._compute_serialization`, `meristax.finetune`,
  `meristax.onnx`, and `meristax.utils` depend only on `meristax.core` (and `meristax._io` / `_checkpoint_limits`),
  never on `meristax.quantize`. Inside `meristax.quantize`, `_compute.py` sits in Row 4+ (below Row-3 `_report.py`,
  which exports `Report` and `to_finite_json`), and `require_no_compute_layers` plus `clear_compute_keys` live in
  `meristax.core._quantize` alongside `require_unpacked_qarray`.
- **Zero `meristax`/`lignax` imports in `auxinax`:** `auxinax.optim` inspects `_auxinax_layer_kind` via `getattr` only,
  keeping `import auxinax` strictly on `jax` and `optax`.

### 2. Upstream Prerequisites Contract in `lignax` Design 03 (`0.3.0`)

Because `lignax` `docs/designs/03-low-precision-compute.md` is drafted and not yet implemented, Meristax Design 06
depends on two consumer-visible upstream contracts owned and detailed inside `lignax` Design 03 (whose internal
primitive/sub-tier implementation and pre-release compiler gates live strictly in `lignax`):

#### 2.1 `jax.vmap` Batch Coalescing With Per-Example Outer Scale Factoring

| Upstream Requirement                                      | Consumer-Visible `lignax 0.3.0` Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Runtime `vmap_axes` parameter                             | `lignax.compute.{linear, dot_general, einsum}` accept `vmap_axes: Literal["coalesce", "independent"] = "coalesce"` strictly **outside** `Policy` (keeping `Policy.to_dict()` / `.fingerprint()` pure mathematical recipes), honored by both `"native"` and `"emulated"`.                                                                                                                                                                                                                 |
| Single-GEMM `fprop`/`dgrad`/`wgrad` under `grad(vmap(f))` | When `rhs` and `key` are unmapped under `vmap_axes="coalesce"`, `fprop`, `dgrad`, and `wgrad` coalesce `(B, T, K)` into single hardware GEMMs without allocating `(B, N, K)` FP32 `wgrad` buffers, including inside `jax.checkpoint` and nested `vmap` (`WindowedSequence`, `TabPFN`, `Sam3Tracker`), preserving `spmd_axis_name` and symbolic `"B"`.                                                                                                                                    |
| Lane-independent outer scaling & `vmap(grad(f))`          | `fprop` and `dgrad` compute per-example `(B, 1, 1)` `Tensor()` / NVFP4 `global_scale` factors applied in the FP32 epilogue (preserving bit-identical per-example quantization independent of batch size), while `vmap(grad(f))` produces exact per-example `(B, N, K)` gradients.                                                                                                                                                                                                        |
| Static `cache_lhs_xq` & `SymbolicZero` residuals          | Inside `defjvp`, `SymbolicZero` `rhs` tangents omit `wgrad` activation residuals (zero `wgrad` residuals for frozen-weight QLoRA/QDoRA). Whenever `vmap_axes == "coalesce"` on formats whose `fprop` `lhs` carries a per-example outer scale (`Tensor()` or NVFP4 `global_scale`), `cache_lhs_xq` is disabled **statically** in `defjvp` (keeping `fprop` single-output and quantizing `lhs` once across `(B * T, K)` in coalesced `wgrad`, avoiding batch-time tracing contradictions). |
| `Block2D` non-divisible `T` padding                       | Per-example `T` is zero-padded to multiples of `16` before coalescing into `(B * T_pad, K)` (discarding padding after `fprop`/`dgrad`, with padded rows contributing zero to `wgrad`), preventing uncoalesced fallbacks on ViT token counts (`T = 197, 261, 1214`).                                                                                                                                                                                                                      |
| Fail-closed edge cases                                    | Mapped `key` under `vmap_axes="coalesce"` raises `ValueError` (directing callers to pass an unmapped step key outside `jax.vmap` or set `vmap_axes="independent"`). Both operands mapped (`lhs` and `rhs`) dispatch as independent batched GEMMs. Forward-mode `jax.jvp`/`jacfwd` raises `TypeError`; second-order `grad(grad(...))` raises `NotImplementedError`.                                                                                                                       |
| Pre-release verification gate (owned by `lignax`)         | Verified in `lignax` across `jax==0.11.2` and `0.12.1` (CPU + Blackwell `sm_100`) on `grad(vmap(checkpoint(f)))`, `vmap(grad(f))`, nested `vmap`, `spmd_axis_name`, `AxisType.Explicit`, symbolic `"B"` `jax.export`, frozen `int4`/`float8_e8m0fnu` `SymbolicZero` cotangents, and multi-layer compiled ViT HBM parity.                                                                                                                                                                 |

#### 2.2 Symbolic-Safe Shape-Gated `xla_fp8` 1-Row Barrier and `jax>=0.11.2` Floor

- **Symbolic-safe 1-row FP8 barrier (`lignax` `src/lignax/compute/_backends.py`):** Extend `lignax` Design 03's existing
  pure shape-gated `xla_fp8` barrier (`M_flat == 1 or N_flat == 1`, incurring zero overhead on `M_flat > 1, N_flat > 1`
  GEMMs and needing no `jax` version-string parser) to treat symbolic `jax.export` dimensions conservatively (apply the
  barrier whenever `M_flat` or `N_flat` is non-integer or equals `1`, evaluated independently per canonical GEMM).
- **Unified minimum `jax>=0.11.2`:** Raise minimum `jax` (and `jaxlib` in `meristax`) from `0.11.1` to `0.11.2` across
  `lignax`, `meristax`, and `auxinax` (including CI minimum-dependency jobs), resolving `jax 0.11.1`'s
  `vmap(scaled_matmul)` `AssertionError` while keeping `jax2onnx==0.19.0` interop tests passing.

### 3. Meristax Compute Module (`meristax.core.layers._compute`) and Core Predicates

`ComputeLinear` lives in `src/meristax/core/layers/_compute.py` (re-exported in `meristax.core.layers.__all__` and
`meristax.quantize.__all__`) as a **flat standalone `eqx.Module`** — neither wrapping `.layer` nor subclassing
`eqx.nn.Linear`. Storing no static path field keeps all homogeneous transformer blocks on a single `PyTreeDef` (enabling
`jax.lax.scan` / `eqx.filter_vmap` block stacking and single-program per-block JIT sharing).

| Attribute / Marker                                      | `ComputeLinear` Contract                                                                                                                       |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Dynamic array leaves (`named_arrays`)                   | `weight: Array \| QArray` `(O, I)`, `bias: Array \| None` `(O,)`                                                                               |
| Ephemeral PRNG leaf (0 leaves at rest)                  | `quant_key: PRNGKeyArray \| None = buffer(default=None)`                                                                                       |
| Equinox-compatible static shape metadata                | `in_features: int`, `out_features: int`, `use_bias: bool`                                                                                      |
| Static mathematical recipe (persisted in `config.json`) | `policy: Any` (`lignax.compute.Policy`)                                                                                                        |
| Static runtime execution (never persisted)              | `backend`, `require_hardware`, `shard_axes`, `out_feature_axis`, `vmap_axes`                                                                   |
| Zero-lignax-import `ClassVar` markers                   | `_is_compute_layer = True`, `_is_compute_linear = True`, `_auxinax_layer_kind = "linear"`, `_is_batched_dispatch = True`, `_needs_key = False` |

#### 3.1 Construction and Invariants

- Signature:
  `ComputeLinear(weight, bias=None, *, policy, backend="native", require_hardware=False, shard_axes=None, out_feature_axis=None, vmap_axes="coalesce")`
  (deriving `out_features, in_features = logical_weight_shape(weight)` and `use_bias = bias is not None`).
- `ComputeLinear.from_linear(layer, policy, *, backend="native", require_hardware=False, shard_axes=None, out_feature_axis=None, vmap_axes="coalesce")`
  rejects non-`eqx.nn.Linear` inputs with `TypeError`, and `to_linear()` constructs the returned `eqx.nn.Linear`
  zero-allocation via
  `eqx.filter_eval_shape(eqx.nn.Linear, self.in_features, self.out_features, use_bias=self.use_bias, key=jr.PRNGKey(0))`
  plus `eqx.tree_at` (matching `weight_init.py`, supporting concrete `Array`, `ShapeDtypeStruct`, and `QArray` weights
  zero-copy).
- `without_bias()` returns `self` unchanged when `self.bias is None`, or a zero-copy clone with `bias=None` and
  `use_bias=False` when `self.bias is not None` (used by `DoRALinear`).
- `__init__` validation split:
  - Accepts concrete `jax.Array`, `jax.ShapeDtypeStruct` (required by `from_pretrained` / `eqx.filter_eval_shape`
    abstract templates and abstract `prepare_compute`), and unpacked `QArray` (including `QArray` holding
    `ShapeDtypeStruct` leaves) for `weight`, and `(jax.Array, jax.ShapeDtypeStruct, None)` for `bias`. Validates rank-2
    weight shape, rank-1 `(out_features,)` bias shape when present, and exact floating dtype allowlist
    `{jnp.bfloat16, jnp.float16, jnp.float32}` on concrete/abstract float `weight`, `bias`, and `QArray.compute_dtype`
    (matching `lignax.compute`).
  - Raises `TypeError` for non-array/unsupported weight containers (`FakeQuantized`, `_FixedCodes`,
    non-`Array`/non-`ShapeDtypeStruct`/non-`QArray` objects) or non-`Policy` recipes.
  - Raises `ValueError` for dtypes outside `{jnp.bfloat16, jnp.float16, jnp.float32}` (integers, booleans, `float64`,
    `complex*`, and raw `float8_*`/`float4_*` arrays), bias shape mismatch, `QArray(packed=True)`, invalid `backend` /
    `vmap_axes`, `backend == "emulated" and require_hardware`, `shard_axes is not None and out_feature_axis is not None`
    (eager mutual exclusion matching `lignax.compute`), or invalid `out_feature_axis`.
  - `out_feature_axis` accepts: `None` (omit `out_sharding` so `lignax` infers output sharding), `()` (explicitly
    replicated trailing feature axis `PartitionSpec(*leading, None)`, required by row-parallel `AxisType.Explicit`
    layers), or a non-empty `str` / non-empty `tuple[str, ...]` of non-empty axis names (explicitly sharded trailing
    feature axis `PartitionSpec(*leading, out_feature_axis)`).

#### 3.2 Runtime Execution Mechanics

- `_apply_linear` and `_apply_module_last_dim` call
  `ComputeLinear._call_batched(x, *, key=None, inference=None, site: int | None = 0, flatten_leading=False)`.
- `ComputeLinear._call_batched` ignores `flatten_leading` (`del flatten_leading`, matching `heads.py`) and passes
  arbitrary ND `x` (`x.ndim >= 1`) directly to `lignax.compute.linear`, preserving 1D `(out_features,)` when
  `x.ndim == 1` (e.g., `ViT.head` with `global_pool != ""`, `SAM3` presence/mask heads) and letting `lignax` handle
  arbitrary leading axes natively inside `auto_axes` without collapsing heterogeneous `AxisType.Explicit` leading axes.
  `ComputeLinear.__call__(x, *, key=None, inference=None)` accepts 1D and ND `x` directly by delegating to
  `_call_batched(x, key=key, inference=inference)`.
- **Leading-axis-preserving `AxisType.Explicit` sharding:** When `jax.sharding.get_abstract_mesh().explicit_axes` is
  non-empty and `self.out_feature_axis is not None`, right-pad `raw_spec = jax.typeof(x).sharding.spec` with `None` to
  exact length `x.ndim` before slicing (since JAX strips trailing `None`s from `PartitionSpec`, e.g., `PartitionSpec()`
  has length `0` and `PartitionSpec("dp")` on 3D `(B, T, K)` has length `1`):
  `leading = (*raw_spec, *((None,) * (x.ndim - len(raw_spec))))[:-1]`, and pass
  `out_sharding = PartitionSpec(*leading, None if self.out_feature_axis == () else self.out_feature_axis)` (matching
  `jax.lax.dot_general` / `jax.sharding.auto_axes`). When `self.out_feature_axis is None`, pass `out_sharding=None` so
  `lignax` infers output sharding.
- Lazily imports `lignax.compute` and invokes
  `lignax.compute.linear(x, self.weight, self.bias, policy=self.policy, backend=self.backend, key=self.quant_key, shard_axes=self.shard_axes, out_sharding=out_sharding, require_hardware=self.require_hardware, vmap_axes=self.vmap_axes)`.
- Catches `lignax.ComputeCompatibilityError` and enriches it with canonical `(M, K, N)` shapes, `backend`, `policy`, and
  target device kind.

#### 3.3 Core Predicates, Self-Resolving `QArray` Isolation, and `bind_compute_keys`

In `src/meristax/core/_quantize.py` (zero eager `lignax` import):

- **Zero-`lignax`-import predicates, guards, and key clearing:** `is_compute_layer(node)`, `is_compute_linear(node)`,
  `has_compute_layers(tree)`, `is_linear_module(node)` (`isinstance(node, eqx.nn.Linear) or is_compute_linear(node)`),
  `require_no_compute_layers(tree, api_name)` (right beside `require_unpacked_qarray`, raising `ValueError` naming
  `api_name`, the compute layer type/path, and `meristax.quantize.strip_compute(model)`), and internal
  `clear_compute_keys(tree)` (walking `is_leaf=is_compute_layer` and resetting any non-`None` `quant_key` to `None`,
  reused by `save_model`, `_match_model_template`, and `encoder_array_digest`).
- **Live-path `bind_compute_keys(model, key) -> M`:** Lives in `core._quantize` alongside `resolve_unwrapped` (and is
  re-exported from `meristax.quantize`), keeping `meristax.utils.cost_analysis` free of upward `meristax.quantize`
  imports. Validates `if key is None: raise ValueError(...)` first, then returns `model` immediately when
  `not has_compute_layers(model)` (preserving zero `lignax` import on pure-float models). Otherwise lazily imports
  `lignax.paths`, walks the live PyTree with `jtu.tree_map_with_path(..., is_leaf=is_compute_layer)`, formats
  `canonical_path = lignax.paths.key_path_to_str(key_path)`, and updates `quant_key` via
  `eqx.tree_at(lambda n: n.quant_key, node, subkey, is_leaf=lambda x: x is None)` to
  `jax.lax.stop_gradient(lignax.paths.derive_leaf_key(key, canonical_path, partition_axes=None))` on every compute layer
  where `policy.requires_key` is `True` (and `None` on deterministic layers). Deriving from the live PyTree path
  guarantees unique keys across manually constructed layers and multi-backbone containers (e.g.,
  `DualEncoder(enc_a, enc_b)`).
- **`has_quantized_nodes(tree)` audit:** Returns
  `has_quantized_weights(tree) or has_quantized_activations(tree) or has_compute_layers(tree)`. Every existing caller is
  audited:
  - `serialization.py`: enters the quantization save/load pipeline.
  - `merging.py`: rejects compute models (updated error message directing callers to `mxq.strip_compute(model)`).
  - `utils.py:cost_analysis`: binds compute keys via `core._quantize.bind_compute_keys` alongside `resolve_unwrapped` so
    stochastic `fprop` policies compile without missing-key errors.
  - `quantize/_resolve.py`: enters `call_resolved` even on float-weight compute models so step keys bind automatically.
  - `onnx/_profiles.py`: guards its `if quantized and is_peft_wrapper(node)` check with
    `has_quantized_weights(model) or has_quantized_activations(model)` so float `LoRALinear(ComputeLinear)` emits only
    the accurate `compute_layer` issue (not a spurious `unmerged_peft` quantization error).
  - `onnx/_export.py`: fails closed via `validate_onnx_profile` -> `OnnxProfileIssue(code="compute_layer")`.
  - `onnx/_verify.py`: rejects compute models up front via `has_compute_layers(model)` before `_import_verify_deps()`.
- **Self-resolving `QArray` isolation (`_is_wrapper_or_quantized` and `resolve_unwrapped`):** Adding
  `is_compute_layer(node)` as a stop-leaf in `_is_wrapper_or_quantized` causes `has_unwrapped_quantized_weights(tree)`
  to return `False` for compute-owned `QArray`s (enabling bare `model(x)`, `mxft.extract_features`, and
  `AttentionPoolingProbe`). In `resolve_unwrapped`, also update both the scan loop
  (`elif is_resolution_wrapper(leaf) or is_compute_layer(leaf): needs_rewrite = True`) and `_stash`
  (`if is_resolution_wrapper(node) or is_compute_layer(node): ... return _StashedWrapperSlot(idx)`) so hybrid models
  containing both `ComputeLinear(weight=QArray)` and plain `eqx.nn.Linear(weight=QArray)` stash compute layers intact
  while still resolving non-compute `QArray`/`FakeQuantized` leaves.
- **`logical_param_count(tree)`:** Guards its unimported-`lignax` fast path with
  `if "lignax" not in sys.modules and not has_compute_layers(tree):`, uses its own stop predicate
  (`is_compute_layer(n) or _is_quant_leaf_for_accounting(n)`)—leaving `_is_quant_leaf_for_accounting` unchanged for
  `extract_quantization_fingerprint`—and sums `weight` (via `logical_weight_shape` if `is_quantized_weight`, else
  `.size`, respecting `inexact_only`) plus `bias` while excluding `quant_key`.
- **Descriptor helper `canonical_compute_descriptor(node)`:** Returns a deterministic JSON-encodable dict for
  `encoder_array_digest` (`kind`, `backend`, `require_hardware`, `vmap_axes`, and `policy.fingerprint()` — or
  deterministic type/field repr for custom non-serializable `OperandQuantizer`s — excluding `shard_axes`,
  `out_feature_axis`, and `quant_key`).

### 4. Compute Planning, Lifecycle, and `call_resolved` (`meristax.quantize`)

#### 4.1 Projection Discovery Reuse

`src/meristax/quantize/_compute.py` sits in Row 4+ (strictly below Row-3 `_report.py`, which adds `to_finite_json` to
`__all__`) in `meristax.quantize`'s acyclic module table, reusing `_plan.py`'s exported selection helpers
(`PROJECTION_TYPES`, `is_excluded_by_tags`, `resolve_target_owners`, `count_reasons`) paired with a compact local module
traversal descending into `.base` on all PEFT wrappers except `OrthogonalLinear`. Adding keyword-only
`check_base_free: bool = True` to `peft._common.resolve_module_targets` (gating both `_check_base_is_free` and
`fused_qkv` filtering) and `_plan.resolve_target_owners` lets `_compute.py` call
`resolve_target_owners(..., check_base_free=False)` so `DoRALinear`-wrapped linears resolve cleanly and
`OrthogonalLinear` reports `reads_base_weight_unsupported` without duplicating target selection or altering existing
PEFT/PTQ callers. Existing `_plan.py` and `_act_plan.py` walkers remain untouched (preserving Designs 03–05 skip-reason
behavior verbatim), and `meristax.core._quantize.require_no_compute_layers(model, api_name)` guards all Designs 03–05
public model-taking entry points in `meristax.quantize` (failing closed with an actionable
`meristax.quantize.strip_compute(model)` message).

#### 4.2 Public Compute API Surface (`src/meristax/quantize/_compute.py`)

Filter kwargs live strictly on `compute_plan` (matching Design 04's `activation_plan` separation), while
`prepare_compute` and `explain_compute` accept either a `ComputePlan` or a bare `Policy` (using `compute_plan` defaults
for one-line usage). All symbols below are re-exported from `meristax.quantize.__all__`:

| Symbol                                                                                                                                                                               | Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ComputeSite(path, kind, policy, weight_storage, in_features, out_features)`                                                                                                         | Frozen descriptor for one planned layer (`kind: Literal["linear"]`, `weight_storage: Literal["float", "qarray"]`).                                                                                                                                                                                                                                                                                                                                                                               |
| `ComputePlan(sites: tuple[ComputeSite, ...])`                                                                                                                                        | Immutable plan (canonical `sites` sorted ascending by `path`) supporting `ComputePlan.merge(*plans, conflict: Literal["error", "override"] = "error")`: raises `ValueError` on empty `*plans`, invalid `conflict`, unequal overlapping policies (`conflict="error"`), or identical `(path, policy)` with mismatched `kind`/`weight_storage`/shape; deduplicates identical sites; `conflict="override"` applies right-hand precedence.                                                            |
| `ComputePlanReport(matched, skipped, explanations)`                                                                                                                                  | Frozen subclass of `meristax.quantize._report.Report` with fields `matched: tuple[ComputeSite, ...]`, `skipped: Mapping[str, str]`, and `explanations: Mapping[str, dict[str, Any]]`. Overrides `to_dict()` (converting each `site.policy` via `policy.to_dict()` with deterministic `TypeError` fallback repr before passing to `to_finite_json`) and implements `summary() -> str`.                                                                                                            |
| `compute_plan(model, policy, *, target=None, min_in_features=256, min_out_features=256, include_head=False, include_embeddings=False, backend="native", tagger=None) -> ComputePlan` | Builds a validated `ComputePlan`. `backend` selects which backend's lowering/alignment rules `explain_policy` checks statically using synthetic `lhs = ShapeDtypeStruct((128, in_features), logical_weight_dtype(layer.weight))` (zero GPU probes). Rejects `lignax.QSpec` with `TypeError` pointing to `lignax.compute.presets`. Raises `ValueError` with skip counts if 0 layers match.                                                                                                        |
| `explain_compute(model, policy_or_plan, *, sample_tokens=None, backend="native", capabilities=None) -> ComputePlanReport`                                                            | Pure-Python dry-run inspector delegating per-layer lowering, alignment, and padding analysis to `lignax.compute.explain_policy` using synthetic `lhs = ShapeDtypeStruct((sample_tokens or 128, in_features), logical_weight_dtype(layer.weight))` (zero JIT/GPU probes when `capabilities=None`). For a prebuilt `ComputePlan`, validates each site against `model` and returns `skipped={}`.                                                                                                    |
| `prepare_compute(model, policy_or_plan, *, backend="native", require_hardware=False, shard_axes=None, out_feature_axis=None, vmap_axes="coalesce") -> M`                             | One-line entry point accepting a bare `Policy` (runs `compute_plan` with defaults) or a `ComputePlan`; installs `ComputeLinear` preserving `.weight` and `.bias` zero-copy. `shard_axes` and `out_feature_axis` accept a scalar value or `(path: str, layer) -> value` callable (canonical dotted `str` path matching `call_resolved`). Raises `ValueError` if any `ComputeSite.path` is missing, already a `ComputeLinear`, not an `eqx.nn.Linear`, or mismatched in shape or `weight_storage`. |
| `strip_compute(model) -> M`                                                                                                                                                          | Replaces every `ComputeLinear` with plain `eqx.nn.Linear` reusing the original `weight` and `bias` arrays (zero copy; preserves frozen `QArray`s for Design 04 ONNX export or `call_resolved`).                                                                                                                                                                                                                                                                                                  |
| `with_compute_backend(model, backend=None, *, require_hardware=None, shard_axes=_UNSET, out_feature_axis=_UNSET, vmap_axes=None) -> M`                                               | Updates runtime execution settings across all compute layers without mutating weights or `Policy`. `shard_axes` and `out_feature_axis` accept a scalar value or `(path: str, layer) -> value` callable (canonical dotted `str` path) and enforce `shard_axes`/`out_feature_axis` mutual exclusion on the resulting updated pair. Raises `ValueError` if `model` contains 0 compute layers.                                                                                                       |
| `bind_compute_keys(model, key) -> M`                                                                                                                                                 | Re-exported from `meristax.core._quantize`; binds live-path `stop_gradient(derive_leaf_key(key, canonical_path, partition_axes=None))` onto compute layers with `policy.requires_key == True`.                                                                                                                                                                                                                                                                                                   |

#### 4.3 Planning Validation, Skip Reasons, and Loop-Key Semantics

- **Universal PEFT descent:** `compute_plan` descends into `.base` on **all** `_is_peft_wrapper = True` wrappers (all 8
  call-forwarding wrappers, `DoRALinear`, and the 7 block/model-level wrappers `PromptedModel`, `PrefixTunedModel`,
  `PrefixAttention`, `SerialAdapterBlock`, `OutputAdapterModule`, `ParallelAdapterBlock`, `AdaptFormerBlock`) except
  `OrthogonalLinear` (which skips/fails closed), skipping non-`.base` adapter parameters as `peft_adapter` (evaluated
  before tag filtering).
- **Synthetic `lhs` and ordered skip-reason precedence (`explain_compute` / `compute_plan`):**
  1. Non-`.base` PEFT wrapper parameter -> `peft_adapter`;
  1. Target/tag/projection exclusions -> `excluded_tag`, `head`, `embedding`, `target_mismatch`, `non_projection`;
  1. Existing/conflicting wrapper state -> `already_compute`, `act_quant_conflict`, `reads_base_weight_unsupported`
     (`OrthogonalLinear`);
  1. Unsupported weight container -> `fake_quantized_weight`, `fixed_code_weight`, `packed_qarray_weight`;
  1. Dimension thresholds -> `below_min_in_features`, `below_min_out_features`;
  1. Static `lignax.compute.explain_policy(policy, lhs, layer.weight, backend=backend, capabilities=capabilities)` with
     `lhs = jax.ShapeDtypeStruct((sample_tokens or 128, in_features), logical_weight_dtype(layer.weight))` (default
     `128` satisfies FP8 `16`, MXFP8/NVFP4 `32`, and RHT `128` alignment so `compute_plan` evaluates weight geometry
     rather than an arbitrary dummy token count). When `policy.pad_contracting=True`, non-divisible contracting axes on
     float weights are accepted and annotated with padding inflation; when `not explanation.compatible`, map
     deterministically in priority order:
     - Any pass with `lowering == "unsupported"` -> `incompatible_qarray_encoding` if `is_quantized_weight(weight)` else
       `unsupported_native_policy`;
     - Non-empty `fprop.error` -> `incompatible_qarray_encoding` if `is_quantized_weight(weight)` and `in_features`
       alignment passes, else `in_features_not_divisible` (or `incompatible_qarray_encoding` on frozen `QArray` block
       layout rejection);
     - Non-empty `grad_lhs.error` -> `out_features_not_divisible_for_dgrad` on contracting/free alignment failure (or
       `incompatible_qarray_encoding` on non-transposable `QArray` with `qarray_bwd="error"`);
     - Any remaining error -> `unsupported_native_policy`.
- **Implicit layers (`DEQBlock`) and looped execution:** `banax.adjoint.NeumannPhantom` differentiates strictly through
  `eqx.filter_vjp` (reverse mode, never `jax.jvp`), matching `lignax`'s reverse-mode-only contract. As in `deq.py`, a
  single step-level `quant_key` is reused across forward fixed-point iterations so the Picard map stays deterministic
  per example; note that in `NeumannPhantom`'s $K$-step backward loop, reusing one `quant_key` correlates backward
  stochastic rounding across the $K$ Neumann steps (and `lax.scan`-stacked compute blocks share one `quant_key` unless
  rebound per scan iteration, documented alongside `EmbeddingGemma2` frame-chunking and `Sam3Tracker`).

#### 4.4 `call_resolved` Integration (`src/meristax/quantize/_resolve.py`)

`call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` supports hybrid models:

1. If `has_compute_layers(model)` and `key is not None`:
   - If `partition_axes is not None` and any compute layer has `policy.requires_key == True` with `shard_axes is None`,
     raise `ValueError` explaining that `call_resolved` never folds `partition_axes` into compute keys (which would
     corrupt contracting-shared RHT signs under 2D `shard_map`) and directing callers to configure `ShardAxes` via
     `with_compute_backend(..., shard_axes=...)`.
   - Bind keys via `model = bind_compute_keys(model, key)` without forwarding `partition_axes` (even when
     `has_unwrapped_quantized_weights(model)` is `False`).
1. Continue existing resolution strictly for any remaining non-compute `QArray`/`FakeQuantized` weights (leaving
   compute-owned `QArray`s untouched via `_is_wrapper_or_quantized`, `resolve_unwrapped` stashing, and an early
   `or is_compute_layer(node)` stop in `_stash_selected_projections`).

*Documentation convention:* All guides (`docs/quantization.md`, `docs/finetuning/with_auxinax.md`) place
`bind_compute_keys` and `call_resolved` **outside** `jax.vmap(model)` so `quant_key` remains unmapped across the batch.

### 5. PEFT Composition, Native Bias-Free `DoRALinear`, and Cross-Design Composition Matrix

#### 5.1 Shared `_BatchedPEFTMixin` Across All 8 Call-Forwarding PEFT Wrappers and `DoRALinear`

Add `wants_batched_dispatch(module)` in `src/meristax/core/layers/_apply.py` (routing both `_apply_linear` and
`_apply_module_last_dim` through it) and one field-free `_BatchedPEFTMixin` in `src/meristax/finetune/peft/_common.py`
(mirroring `heads.py:_BatchedQuantHeadMixin`):

```text
_apply_linear / _apply_module_last_dim(wrapper, x, key, inference, site)
  |
  +-> checks wants_batched_dispatch(wrapper)
        := hasattr(wrapper, "_call_batched") and getattr(wrapper, "_is_batched_dispatch", True)
        |
        +-> On PEFT wrapper: _is_batched_dispatch := wants_batched_dispatch(self.base)
              * Pure-float base (eqx.nn.Linear): False -> unchanged 1D vmap / _apply_keyed (0 trace/PRNG drift)
              * ComputeLinear or stacked batched wrapper: True -> _call_batched with site_key + ND x
```

- **Shared `_call_batched` with `site_key` folding and single-fold ND `call_base`:** Add `if site is None: return key`
  to `src/meristax/core/_prng.py:site_key(key, site: int | None, *, inference)` (avoiding `site_key(key, 0)` folding
  `(1 << 30) + 0` a second time on inner stacked wrappers without duplicating `site is None` checks across callers) and
  widen `site: int | None = 0` on `_apply_linear`, `_apply_module_last_dim`, `_apply_keyed`, and `_call_batched`.
  `_BatchedPEFTMixin._call_batched` accepts and ignores `flatten_leading` (`del flatten_leading`), computes
  `call_key = site_key(key, site, inference=inference)` once at entry (preventing correlated dropout across `qkv`/`proj`
  and `fc1`/`fc2`), and invokes `self(x, key=call_key, inference=inference)`. Inside
  `call_base(base, x, *, key=None, inference=None)` (adding `=None` defaults on `key` and `inference`), when
  `x.ndim > 1 and wants_batched_dispatch(base)`, dispatch via
  `_apply_linear(base, x, key=key, inference=inference, site=None)` (keeping `_call_vector_module` unchanged for
  `x.ndim == 1` or non-batched bases) so stacked wrappers preserve arbitrary leading dimensions and never double-fold
  `site`.
- **ND-capable `__call__` on wrapper classes:**
  - `IA3Linear` and `RandLoRALinear` already support arbitrary ND inputs once `call_base` routes through
    `_apply_linear`.
  - `LoRALinear` and `LoRAMergedLinear` preserve 1D `(out,)` when `x.ndim == 1` and compute adapter updates via ND
    right-multiply when `x.ndim > 1` (honoring `fan_in_fan_out`, `rank_mask`, `projection_segments`, `merged`,
    `scaling`, `as_activation`).
  - `LoRAFALinear` generalizes its two existing custom VJPs (`_lora_fa_update_frozen` and `_lora_fa_update_corrected`)
    in place—keeping an explicit `if x.ndim == 1:` branch preserving the original 1D `A @ x` / `jnp.outer` expressions
    for identical 1D StableHLO while contracting leading axes for `grad_B` on `x.ndim > 1`—and adds ND right-multiply
    (`(x @ frozen_A.T) @ self.lora_fa_B.T` on `x.ndim > 1`) in its `not self.custom_vjp` branch.
  - `FourierFTLinear`, `AdaLoRAModule`, and `VeRALinear` compute their small float adapter deltas via ND right-multiply
    on `x.ndim > 1`.
  - `ScaleShiftWrapper` overrides
    `_call_batched(self, x, *, key=None, inference=None, site: int | None = 0, flatten_leading=False)` (invoked only on
    feature-last linear outputs) to ignore `flatten_leading`, fold
    `call_key = site_key(key, site, inference=inference)`, compute
    `y = _common.call_base(self.base, x, key=call_key, inference=inference)`, and scale axis `-1` directly
    (`(y * scale + shift).astype(y.dtype)`), preserving key forwarding on stacked wrappers (such as
    `ScaleShiftWrapper(LoRALinear(ComputeLinear))`) and eliminating the `axis="channel"` broadcast bug under
    `ScaleShiftConfig.paper_lian2022_vit` while leaving channels-first conv `__call__` unchanged.
- **Task heads (`src/meristax/finetune/heads.py`):** `_BatchedQuantHeadMixin._is_batched_dispatch` checks
  `has_quantized_activations(self) or has_compute_layers(self)`, and `_call_head` checks `is_linear_module`.
- **`MaskedKeyAttention._project_qkv` (`src/meristax/vision/layers/attention.py`):** `MaskedKeyAttention` removes key
  biases from `qkv` and subtracts any constant offset added by wrapping PEFT adapters (such as
  `ScaleShiftWrapper.shift`) by evaluating `probe_qkv` on an all-zero input in inference mode. Add a private
  `eqx.Module` `_ZeroProbeLinear(bias, out_features)` (`_is_batched_dispatch = True`, `_needs_key = False`, with
  `__call__` and `_call_batched(self, x, *, key=None, inference=None, site: int | None = 0, flatten_leading=False)`
  returning `jnp.broadcast_to(self.bias.astype(x.dtype), (*x.shape[:-1], self.out_features))` when
  `self.bias is not None` else `jnp.zeros((*x.shape[:-1], self.out_features), dtype=x.dtype)`) and a probe-replacement
  helper next to `_without_key_bias` that stops and substitutes `_ZeroProbeLinear(inner.bias, inner.out_features)` at
  either (a) any `is_compute_layer(node)` leaf (`inner = node`) or (b) any `getattr(node, "_reads_base_weight", False)`
  wrapper (such as `DoRALinear`/`DoRAMergedLinear`, reading `inner = _unwrap_layer(node)` since `DoRALinear` has neither
  `.bias` nor `.out_features`) whose `inner` satisfies `is_compute_layer(inner)`. Because `W @ 0 == 0` and
  `DoRALinear(0) == self.base.bias` identically under all symmetric/RHT compute policies, evaluating `probe_qkv` on zero
  input runs zero `ComputeLinear` GEMMs and zero `DoRALinear` dequantizations, avoids `M = 1` FP8 barriers, preserves
  batched dispatch and exact affine composition across single or stacked wrappers (`DoRAMergedLinear(ComputeLinear)`,
  `ScaleShiftWrapper(DoRAMergedLinear(ComputeLinear))`, `IA3Linear(ScaleShiftWrapper(ComputeLinear))`, or custom
  wrappers), and keeps zero `vision -> finetune` coupling.

#### 5.2 Native Bias-Free `DoRALinear` QDoRA (`src/meristax/finetune/peft/dora.py`)

`DoRALinear` (and `DoRAMergedLinear`) inherits `_BatchedPEFTMixin` and adds a dedicated `is_compute_linear(self.base)`
path with zero new PyTree leaves:

1. **ND adapter delta and `QArray`-safe metadata:**
   - Uses `base_dtype = logical_weight_dtype(self.base.weight)` and
     `base_shape = logical_weight_shape(self.base.weight)` throughout `__call__`, `_direct_norm`, and `_direction_norm`
     (never reading `.dtype`/`.size` directly on `QArray`s or passing `QArray` into `jnp.result_type`), and calls
     `_compat.linear_weight(self.base)` in `DoRALinear.weight()` so direct `.weight()` calls on frozen `QArray` weights
     raise an actionable `ValueError`.
   - Computes adapter updates via ND right-multiply
     (`hidden = jnp.matmul(low_rank_input, layer.lora_A.T, preferred_element_type=dtype)`,
     `delta = (hidden @ layer.lora_B.T) * layer.scaling`) when `x.ndim > 1`, preserving 1D left-multiply when
     `x.ndim == 1`.
1. **Base token projection:** When `is_compute_linear(layer.base)`, bypasses the plain-`Linear` BF16
   `optimization_barrier` and `jax.lax.cond(native, ...)` native-bias-fusion branch and calls
   `layer.base.without_bias()(x).astype(dtype)` directly (handling bias-free layers without error while keeping
   `use_bias=False`), executing the dominant $O(B \cdot T \cdot N \cdot K)$ matmul through `ComputeLinear` on either
   float or frozen `QArray` weights, tagged with `REMAT_SAVE_NAME` (Meristax's checkpoint-policy tag marking values
   retained across rematerialization boundaries).
1. **Exact FP32 direction norm (`_direction_norm`):**
   - *`norm_impl` validation on `QArray`:* `DoRALinear.__init__` raises `ValueError` if `norm_impl == "dense"` when
     `is_quantized_weight(base.weight)` (directing callers to `norm_impl="factored"` or `DoRAConfig(norm_impl="auto")`,
     which already selects `"factored"` for `QArray` weights), and `_direct_norm` returns `False` unconditionally when
     `is_quantized_weight(self.base.weight)` (bypassing `_DIRECT_NORM_BYTES`).
   - *Float `ComputeLinear`:* Reads `self.base.weight` directly into existing FP32 `_factored_norm` / `l2_norm`.
   - *Frozen-`QArray` `ComputeLinear`:* Never computes `W @ lora_A.T` in low precision (which violates non-negativity of
     `base_sq + cross + delta_sq` in `_factored_norm`, double-consumes `quant_key` under default `norm_gradient="full"`,
     and triggers `qarray_bwd="error"` on 1D-block `QArray`s). Instead, always mirrors `_ResolvedLayer`'s remat pattern:
     `dyn, stat = eqx.partition((jax.lax.stop_gradient(self.base.weight), self.lora_A, self.lora_B), eqx.is_array)` and
     inside `_run(d)` executes `d = jax.lax.optimization_barrier(d)` -> `w_q, la, lb = eqx.combine(d, stat)` ->
     `w = materialize_weight_deterministic(w_q, out_dtype=base_dtype)` ->
     `_factored_norm(w, la, lb, self.scaling, acc_dtype=acc_dtype)` under
     `jax.checkpoint(_run, policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME))(dyn)`—preventing XLA
     from hoisting dequantization across layers, preventing non-differentiable `int4`/`float8_e8m0fnu` cotangents under
     bare `jax.grad`, and discarding the dequantized weight immediately after saving `(N,)` `base_sq` and `(N, r)`
     `base_cross`.
1. **Fail-closed `OrthogonalLinear`:** `OrthogonalLinear.__init__`, `apply_orthogonal_adapters`, and
   `_orthogonal_from_state` reject `is_compute_layer(base)` with `ValueError` because orthogonal adaptation multiplies
   $R(\theta) W$ directly into the weight matrix before projection.

#### 5.3 Centralized Linear Recognition and Cross-Design Composition Matrix

Update the **10** compatible `meristax` linear discovery modules (`ia3.py`, `vera.py`, `dora.py`,
`finetune/serialization.py`, `scale_shift.py` \[including `_AFFINE_OUTPUTS` and `_fold_scale_shift`\], `selectors.py`
\[`is_linear` and `_is_selector_module`\], `surgery.py` \[`_head_layer`, `_head_in_features`, `_head_out_features`\],
`heads.py`, `adapters.py`, `prefix.py`) to use `is_linear_module` from `meristax.core._quantize`. Keep `weight_init.py`
and `ffn.py:_quant_scale_bridges` strictly for plain Equinox modules (`init_weights` runs during model construction
before `prepare_compute`; `_quant_scale_bridges` is used only by Design 05 PTQ).

| Combination                                                                                            | Status                                              | Behavior / Guidance                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Float model -> `prepare_compute`                                                                       | **Supported**                                       | Native FP8/MXFP8/NVFP4 training & inference (composes with `with_attention_implementation(..., "cudnn")`).                                                                                                                                                                                       |
| `quantize_ptq` / `lignax.convert` (`QArray`) -> `prepare_compute`                                      | **Supported**                                       | Native frozen-`QArray` inference & QLoRA/QDoRA (validates encoding compatibility upfront via `explain_policy`).                                                                                                                                                                                  |
| `prepare_compute` \<-> 8 call-forwarding PEFT wrappers, `DoRALinear`, & 7 block/model PEFT wrappers    | **Supported (both orders)**                         | Bidirectional order-invariance; PEFT adapter folding (`merge_lora`/`merge_dora`/`merge_scale_shift`) on float compute preserves `ComputeLinear`.                                                                                                                                                 |
| `apply_loftq` / `apply_cloq` -> `prepare_compute`                                                      | **Supported**                                       | Descends into `LoRALinear.base` for native low-precision QLoRA.                                                                                                                                                                                                                                  |
| `prepare_compute` -> `weight_plan` / `activation_plan` / `quantize_ptq` / `apply_loftq` / `apply_cloq` | **Fail closed (`ValueError`)**                      | Directs caller to `mxq.strip_compute(model)` first (or run PTQ/QAT before `prepare_compute`).                                                                                                                                                                                                    |
| `meristax.finetune.merging` (multi-model weight merging, distinct from PEFT adapter folding)           | **Fail closed (`ValueError`)**                      | Updated `_reject_quantized` error message directing callers to `mxq.strip_compute(model)` first.                                                                                                                                                                                                 |
| `ActQuantized` + `ComputeLinear` on same projection                                                    | **Fail closed (`ValueError`)**                      | `ActQuantized.__init__` rejects `has_compute_layers(layer)` (covering direct and PEFT-wrapped `ComputeLinear`) to prevent double activation quantization.                                                                                                                                        |
| `FakeQuantized` / `_FixedCodes` / `QArray(packed=True)` inside compute layer                           | **Fail closed (`ValueError`)**                      | Convert or unpack first (`lignax.convert` / `freeze_codes` / `lignax.unpack_tree`); `prepare_fixed_codes` and `freeze_codes` guard via `require_no_compute_layers`.                                                                                                                              |
| `OrthogonalLinear` over `ComputeLinear`                                                                | **Fail closed (`ValueError`)**                      | Weight-matrix rotation bypasses compute projection.                                                                                                                                                                                                                                              |
| `meristax.onnx` (`validate_onnx_profile`, `export_onnx`, `verify_onnx`)                                | **Fail closed (`OnnxProfileIssue` / `ValueError`)** | Zero-`lignax`-import marker in `_profiles.py:_walk` records `OnnxProfileIssue(code="compute_layer")` and returns immediately (`export_onnx` fails via `raise_for_issues()`); `_verify.py:verify_onnx` checks `has_compute_layers(model)` before `_import_verify_deps()` and raises `ValueError`. |

### 6. Compute Checkpoints (`src/meristax/_compute_serialization.py`) and Identity Digests

Isolate all new compute checkpoint helpers (`_ComputeEntry`, `_ComputeManifest` with `.to_dict()` and pure-stdlib
`.fingerprint()`, `extract_compute_manifest`, `validate_compute_manifest`, `validate_compute_headers`, and post-Pass B
`validate_compute_qarray_compatibility`) in a downward-only private module `src/meristax/_compute_serialization.py`
(importing only `meristax._io`, `meristax._checkpoint_limits`, `meristax.core._quantize`, `meristax.core.paths`, and
`meristax.core.layers._compute`—zero upward imports from `serialization.py` and zero churn in existing Designs 03–04
helpers), then wire `_QuantizationBundle(weights, activations, compute)` in `src/meristax/serialization.py`:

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

- **Schema, zero-`lignax` fingerprint, lazy plumbing, and untrusted-header checks:**
  - `allowed = {"schema_version", "weights", "activations", "compute", "fingerprint"}`, requiring at least one of
    `"weights"`, `"activations"`, or `"compute"` and rejecting explicit `null` or unknown keys. Update
    `_prepare_quantized_save` to check `weights_manifest is None and act_manifest is None and compute_manifest is None`.
  - Omits machine-local runtime fields (`backend`, `require_hardware`, `shard_axes`, `out_feature_axis`, `vmap_axes`,
    `quant_key`) so checkpoints remain portable across CPU CI, Ada, Hopper, and Blackwell. `save_model` (at entry before
    `_validate_quantized_model_for_save` and `named_arrays`) and `_match_model_template` (at entry before
    `_prepare_quantized_template` and `named_arrays`) call `core._quantize.clear_compute_keys(...)` so bound `quant_key`
    buffers never reach `named_arrays` or `_require_storable_dtypes`.
  - `_ComputeManifest` holds `raw_policies: dict[str, dict[str, Any]]`, `policies: dict[str, Any] | None`,
    `entries: dict[str, _ComputeEntry]`, `schema_version=1`, and `lignax_version: str`. Its `section_fp` is computed via
    pure-stdlib `sha256` over
    `canonical_json({"schema_version": 1, "policies": raw_policies, "entries": normalized_entries})` (omitting
    `"lignax_version"`). Plumb `limits` and one single `load_compute: bool` flag (`options.compute` in
    `load_weights`/`from_pretrained`; `model is not None and has_compute_layers(model)` in `inspect_checkpoint`) through
    `_LoadOptions -> _open_source -> _open -> _parse_config -> _validate_quantization_config` AND through
    `_match_model_template -> _prepare_quantized_template`. Gate `import lignax` strictly on
    `"weights" in payload or "activations" in payload or ("compute" in payload and load_compute)`. When
    `load_compute=False`, `_ComputeManifest` retains validated `raw_policies` and `entries` (`policies=None`) so
    `_parse_config()` and `_validate_quantization_headers()` enforce schema structure, `CheckpointLimits`,
    `"fingerprint"`, 2D weight tensor presence, and `"activations"`/`"compute"` path collisions with **zero `lignax`
    imports**. `Policy.from_dict()` static-allowlist deserialization runs only when `"compute" in payload` and
    `load_compute=True`, before reading tensor shards.
  - `_quantization_fingerprint(weights, activations, compute)` returns `str(weights.fingerprint())` whenever
    `activations is None and compute is None` (preserving byte-identical Designs 03–05 fixtures), and otherwise hashes
    sorted `[[section_name, section_fp], ...]` pairs via `canonical_json`.
  - Pre-save validation rejects PEFT wrappers (`has_peft_wrappers`), `ActQuantized` + compute path collision, and
    non-serializable custom `OperandQuantizer`s (`TypeError` directing callers to
    `meristax.quantize.strip_compute(model)`). Built-in serializable `Provisional` presets (`mxfp4`,
    `nvfp4_four_over_six`, `nvfp4_quartet_ii`) are allowed so researchers can checkpoint experimental runs, with
    `docs/checkpoints.md` and `docs/stability.md` noting that `Provisional` presets track `lignax 0.x` schema evolution.
  - Untrusted-header checks (`validate_compute_headers`, called from `_validate_quantization_headers`, without adding
    compute module paths `<P>` to `manifest_paths` so `<P>.weight` and `<P>.bias` are not falsely flagged as stray
    headers) enforce: `1 <= len(entries) <= limits.max_tensor_count`, `1 <= len(policies) <= len(entries)`, every policy
    ID referenced by at least one entry, no bare tensor colliding at `<P>`, `kind == "linear"` requires a 2D weight
    tensor at `<P>.weight` (either a `bundle.weights` entry or a bare float tensor with dtype in
    `{bfloat16, float16, float32}`), and rejects any path `<P>` appearing in both `"compute"` and `"activations"` (or
    `<P>.layer.*` under `"activations"`).

#### 6.2 Load Matrix (`load_weights` and `from_pretrained` With `compute: bool`)

Template reconstruction runs in ordered passes inside `_prepare_quantized_template(..., load_compute)`: **Pass A1**
(projection `ActQuantized`) -> **Pass A2** (`AttentionActQuant`) -> **Pass A3** (`ComputeLinear` reconstruction /
per-path `Policy` check when `load_compute=True`, executed **before** the `bundle.weights is None` early return so
float-only compute checkpoints wrap cleanly) -> **Pass B** (`QArray` weights) -> explicit post-Pass B
`validate_compute_qarray_compatibility` (executed whenever `has_compute_layers(template)` and
`bundle.weights is not None`, even when `bundle.compute is None`, because Pass B installs `QArray` placeholders via
`jtu.tree_map_with_path`, bypassing `ComputeLinear.__init__`). `load_weights` (updating both `@overload` stubs),
`from_pretrained`, and `from_pretrained_with_state` accept keyword-only `compute: bool = True` (default
`compute: bool = True` on `_LoadOptions.of`, preserving `_load_built_components` and
`core/factory.py:build_model_variant`, validated upfront via `isinstance(compute, bool)` to reject non-bool ints and
strings with `TypeError` before downloads). When `compute=True`, Pass A3 constructs
`ComputeLinear(backend="native", require_hardware=False)`—matching `prepare_compute` and `lignax.compute.linear`
defaults so `save_model` -> `load_weights` round-trips identically across CPU, CI, and every GPU tier while executing
native Tensor Cores whenever supported. Callers needing strict hardware enforcement (`require_hardware=True`), FP32
reference emulation (`"emulated"`), or sharding chain the single canonical `mxq.with_compute_backend(model, ...)` API:

| Template supplied                                    | Checkpoint `"compute"`                    | `compute=` | Resulting model & validation                                                                                                                                                                                                                                                                     |
| ---------------------------------------------------- | ----------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Unwrapped float (`from_pretrained` / `load_weights`) | Present                                   | `True`     | Reconstructs `ComputeLinear(backend="native", require_hardware=False)` (zero probes at load time), loads float or `QArray` weights, and validates `QArray`-vs-`Policy` compatibility post-Pass B.                                                                                                |
| Unwrapped float                                      | Present                                   | `False`    | Skips `"compute"` manifest: zero `lignax` import if `"weights"`/`"activations"` absent; loads Design 03 `eqx.nn.Linear(weight=QArray)` if `"weights"` present.                                                                                                                                   |
| Pre-prepared compute template                        | Present                                   | `False`    | Ignores checkpoint `"compute"` metadata and preserves template's existing `ComputeLinear` layers and runtime settings (validating `QArray` compatibility post-Pass B if `"weights"` present).                                                                                                    |
| Pre-prepared compute template                        | Absent (float or Design 03 `QArray` ckpt) | Any        | Preserves template's `ComputeLinear` modules and runtime settings (validating `QArray` encoding compatibility post-Pass B when `"weights"` present).                                                                                                                                             |
| Pre-prepared compute template                        | Present                                   | `True`     | Enforces per-path `Policy` equality on matched paths (under `strict=True`, compute path sets must match after `ignore_mismatched_head`; under `strict=False`, extra/missing paths are skipped) while preserving the template's runtime fields and validating `QArray` compatibility post-Pass B. |

- Under `ignore_mismatched_head=True`, mismatched flat `<P>.weight` compute heads keep the template's head (skipping the
  checkpoint's compute entry on pruned head paths). Under `dtype=` loads, `_restore` validates before reading shards
  that `jnp.dtype(options.placement.dtype) in {jnp.bfloat16, jnp.float16, jnp.float32}` whenever
  `has_compute_layers(prepared)` is `True` (preventing `dtype=jnp.float64` from bypassing `ComputeLinear.__init__`);
  valid float weights/biases cast to `dtype`, while `QArray` weights keep stored code/scale dtypes and update
  `QArray.compute_dtype` via `lignax.with_compute_dtype`.
- `CheckpointInfo` adds two dataclass fields with default `0`: `compute_layer_count: int = 0` and
  `compute_policy_count: int = 0`, populated directly from `config["quantization"]["compute"]` without importing
  `lignax`. `inspect_checkpoint(path, model=...)` passes
  `load_compute=(model is not None and has_compute_layers(model))` to `_open` and `_match_model_template` (zero `lignax`
  import for `model=None` and plain float models, matching flat `.weight`/`.bias` tensor names/shapes directly; when
  `model` already contains `ComputeLinear` layers, `lignax` is already loaded by `model` and Pass A3 validates per-path
  `Policy` equality).
- `src/meristax/_hub.py:render_model_card` inspects `q = config.get("quantization") or {}` without importing `lignax`:
  - Emits the `"quantized"` Hub tag iff `bool(q.get("weights") or q.get("activations"))`.
  - Emits direct `model(x)` serving snippets (using `from_pretrained_with_state` if `config["has_state"]` else
    `from_pretrained`) iff `"compute"` is present, `"activations"` is absent, and every weight entry `"<P>.weight"` in
    `(q.get("weights") or {}).get("entries", {})` has `<P>` in `q["compute"]["entries"]`; otherwise emits
    `meristax.quantize.call_resolved` (for hybrid checkpoints with non-compute `QArray` weights or activation
    quantizers).
  - Detects stochastic compute recipes without importing `lignax` by checking whether any raw policy dict in
    `q["compute"]["policies"].values()` contains `"rounding": "stochastic"` or a non-`None` `"rht"` field (emitting
    `meristax.quantize.bind_compute_keys` when detected), and includes concise comments for
    `meristax.quantize.with_compute_backend(model, require_hardware=True)` and `compute=False` /
    `meristax.quantize.strip_compute`.

#### 6.3 Model-Identity Digests and `auxinax` Fingerprinting

- **`encoder_array_digest` (`src/meristax/vision/_encoder_identity.py`):** Calls `core._quantize.clear_compute_keys` at
  entry (leaving the existing `is_quant_leaf` float/`QArray`/`bias` loop unchanged while skipping ephemeral
  `quant_key`s), adds `sort_keys=True` in `update(descriptor)`'s `json.dumps` (byte-identical on existing encoders since
  `computed_value_settings` emits `str` values), and appends a
  `jtu.tree_leaves_with_path(encoder, is_leaf=is_compute_layer)` pass hashing
  `[jtu.keystr(path), "compute", canonical_compute_descriptor(node)]` (never setting `_has_computed_tables = True`,
  which is reserved for computed parameter tables such as RoPE frequencies and would encode mesh-dependent static
  fields) so PMT feature caches never collide between float, FP8, NVFP4, `"native"`, and `"emulated"` encoders.
- **`ModelLineage.quantization_fingerprint` (`core/_quantize.py:extract_quantization_fingerprint`):** Fingerprints
  weight and activation quantization (`QArray`, `FakeQuantized`, `ActQuantized`) only, omitting runtime compute
  wrappers. Float-weight FP8/NVFP4 LoRA/DoRA deltas therefore load onto both compute-wrapped and
  `strip_compute`-restored plain BF16 bases, while `NVFP4`/`FP8` QLoRA/QDoRA deltas remain pinned to their `QArray`
  base. `TrainableReport` requires no schema change, and `prepare_finetune` succeeds on custom non-serializable
  `OperandQuantizer`s without invoking `Policy.fingerprint()`.
- **`auxinax.finetune.plan_fingerprint`:** `auxinax`'s `encode_treedef` hashes Equinox static PyTree metadata
  generically without inspecting Equinox-private internals (matching existing `with_attention_implementation` behavior).
  Callers configure target backend/sharding (`with_compute_backend`) before calling `prepare_finetune` (or restore
  optimizer state non-strictly across mesh topology changes), and custom `OperandQuantizer` dataclasses obey `lignax`'s
  `validate_aux_data_object` contract so `encode_static` fingerprints them without error.

### 7. `auxinax` Zero-Import Structural Recognition

In `auxinax` `src/auxinax/optim/`:

- Define a domain-neutral structural attribute `_auxinax_layer_kind: Literal["linear", "conv", "conv_transpose"]`
  checked via `getattr` on instances only (`not isinstance(node, type)`, keeping `import auxinax` strictly on `jax` and
  `optax` while generalizing to future spatial compute convolutions or third-party Equinox layers without further
  `auxinax` releases). Ignore `None` or unrecognized values; if an instance declares
  `_auxinax_layer_kind in ("linear", "conv", "conv_transpose")` without the required non-`None` attributes below, raise
  `ValueError` eagerly (before any `skip_depthwise_conv` short-circuit).
- **`convolution.py` (`equinox_convolution_spec`):** Recognize `_auxinax_layer_kind == "linear"` (requiring non-`None`
  `.weight`) alongside `eqx.nn.Linear` as `MatrixDimensionNumbers(1, 0)`, and
  `_auxinax_layer_kind in ("conv", "conv_transpose")` (validating non-`None` `.weight`, `kernel_size`, and `groups`
  eagerly with `ValueError`) alongside `(eqx.nn.Conv, eqx.nn.ConvTranspose)` as `ConvLayout`.
- **`dimension_numbers.py` (`_make_equinox_matrix_spec`):** Simplify `conv_types` to
  `(eqx.nn.Conv, eqx.nn.ConvTranspose)` (subsuming `Conv1d`/`2d`/`3d` and `ConvTranspose1d`/`2d`/`3d`), add
  `not isinstance(x, type) and getattr(x, "_auxinax_layer_kind", None) in ("linear", "conv", "conv_transpose")` to
  `jax.tree.map`'s `is_leaf` predicate so `jax.tree.map` yields `ComputeLinear` nodes to `_layer_to_spec`, validate
  non-`None` `.weight` (and `groups`, `in_channels` for `"conv"`/`"conv_transpose"`) eagerly with `ValueError` before
  the `skip_depthwise_conv` branch, and map `"linear"` -> `MatrixDimensionNumbers(1, 0)` and `"conv"`/`"conv_transpose"`
  -> `MatrixDimensionNumbers(tuple(range(1, inner.ndim)), 0)`.
- Because `ComputeLinear` does not expose `FakeQuantized`'s 2-child `{"weight", "quantizer"}` structure, `auxinax`'s
  BF16+INT8 split-master QAT guard (`_precision.py`) and `CompandedCodec` accept float-weight compute layers with zero
  changes.

### 8. Empirical Hardware Benchmark Gates (Delayed-Scaling FP8 and `ComputeConv1x1`)

| Gate (`benchmarks/low_precision_compute.py`)  | `--model` Presets, Shapes, and Dtype                                                                                                                                                                             | Methodology, Policies, and Pass Criterion                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--gate fp8_amax` (upper-bound profile)       | `vit_l14` (`dinov2_vitl14_reg`, `224px` & `518px`, `B = 64`), `vit_7b` (`VisionTransformer(dim=4096, depth=40, num_heads=32, mlp_ratio=4.0)`, `224px`, `B = 16`, `BlockChunk(..., checkpoint=True)`), `bfloat16` | With `with_attention_implementation(model, "cudnn")` and `auxinax` on Hopper (`sm_90`) and Blackwell (`sm_100`): measure interleaved step delta `(t_current - t_fixed) / t_current` between current-scaling `fp8_tensorwise` and an otherwise-identical fixed-constant-scale `fp8_tensorwise` pass (cross-checked via JAX trace profile), `10` warmup + `>= 50` measured steps with `jax.block_until_ready`. Close delayed scaling permanently if `< 5%`. |
| `--gate fp8_delayed` (conditional 3-GEMM A/B) | Same ViT presets (`AccumulationConfig(steps=1)` and `steps > 1` with `auxinax` `make_leaf_state_aggregator`)                                                                                                     | Run only if `--gate fp8_amax >= 5%`: full 3-GEMM delayed scaling including backward `amax(dY)` via Jaxpr `emit_amax_p` + `harvest_amax`. Promote to `lignax` Design 03 only if delayed FP8 achieves `>= 5%` lower median step time than current FP8 and lower step time than BF16 at equal validation accuracy (`>= 50` interleaved steps, cuBLAS `>= 13.2` on Blackwell).                                                                                |
| `--gate conv1x1` (`ComputeConv1x1`)           | `convnext_base`, `convnext_large` (`224px`, `B = 64`, `bfloat16`)                                                                                                                                                | Compare `moveaxis + lignax.compute.linear + moveaxis` (`fp8_rowwise` on Ada/Hopper/Blackwell; `mxfp8` and `nvfp4` on Blackwell; both forward-only and forward+backward) against BF16 cuDNN `Conv2d` (`10` warmup + `>= 50` steps). Promote `ComputeConv1x1` (and `"kind": "conv1x1"`, `Tensor()` `QArray`s, `in_channels`/`out_channels` min thresholds) only if it beats BF16 cuDNN `Conv2d` end-to-end on at least one standard ConvNeXt stage.         |

Each benchmark run emits a summary table and structured JSON record (`model`, `gate`, `policy`, `median_ms`, `iqr_ms`,
`speedup_vs_bf16`, `verdict: "PASS" | "FAIL"`).

## Alternatives Considered

### Alternative A: Subclassing `eqx.nn.Linear` Instead of a Flat Standalone Module

- **Pros:** Satisfies `isinstance(m, eqx.nn.Linear)` automatically across `auxinax`'s `equinox_convolution_spec` and the
  10 compatible `meristax` modules without updating them.
- **Cons:** Violates the Liskov Substitution Principle whenever an existing or future `isinstance(..., eqx.nn.Linear)`
  check reads `.weight` directly or assumes plain float behavior (`OrthogonalLinear`, `GhostModule`, `weight_init`,
  `weight_plan`, `activation_plan`, `quantize_ptq`, `meristax.onnx`). Relies on `object.__new__` / `__dict__.update`
  construction workarounds coupled to Equinox's internal dataclass field layout.
- **Reason for Rejection:** Safety and maintainability: flat standalone `ComputeLinear` fails closed by default on
  un-updated `.weight` readers, uses ordinary Equinox dataclass constructors, preserves identical `.weight`/`.bias`
  paths and `model_signature`, and requires only a small zero-import `_auxinax_layer_kind` check in `auxinax` plus
  centralized predicates in `meristax.core._quantize`.

### Alternative B: Runtime-Only Checkpoints Without `config.json["quantization"]["compute"]`

- **Pros:** Leaves `serialization.py` and `config.json["quantization"]` untouched at Designs 03–05 schema, avoids
  coupling Meristax checkpoints to `lignax 0.3.0`'s new `Normative` `Policy` JSON schema and `Provisional` preset
  schemas, and forces `strip_compute` before `save_model`.
- **Cons:** Breaks one-line serving for published frozen-`QArray` `NVFP4`/`MXFP8`/`FP8` checkpoints: calling
  `meristax.from_pretrained("org/model-nvfp4")` returns `eqx.nn.Linear(weight=QArray)`, which cannot run `model(x)`
  directly unless the caller knows out-of-band which `lignax.compute.Policy` to pass to `mxq.prepare_compute`. Also
  leaves `lignax` Design 03 CUJ 4 (`Policy.to_json()`) unconsumed by Meristax checkpoints.
- **Reason for Rejection:** One-line `from_pretrained(...)` serving of frozen-`QArray` checkpoints is a core goal.
  Isolating compute manifest and validation helpers in `src/meristax/_compute_serialization.py` keeps `serialization.py`
  changes surgical, deduplicating `"policies"` keeps `config.json` compact, pure-stdlib `section_fp` preserves
  zero-`lignax`-import `compute=False` loading and byte-identical Designs 03–05 fingerprints when `"compute"` is absent,
  and `strip_compute(model)` preserves pure-float publishing.

### Alternative C: Keeping Per-Image `(T, K)` Execution Inside `jax.vmap(model)` Without Coalescing

- **Pros:** Requires zero changes to `lignax` Design 03's `@jax.custom_vjp` engine and introduces no custom JAX
  primitives in `lignax.compute`.
- **Cons:** `lignax` Design 03's compiled `B200` and `RTX 4080` measurements show per-image `(T, K)` emits uncoalesced
  `(B, N, K)` FP32 `wgrad` buffers (`111–115 MiB` vs. `51–52 MiB` coalesced at `B = 8`, scaling to `2.0 GiB/layer` on
  ViT-L `B = 128` and `16.0 GiB/layer` on 7B `B = 64`), runs `1.67x` slower than coalesced `fp8_rowwise` on RTX 4080
  (`0.40 ms` vs. `0.24 ms`, losing to `bfloat16`), and pads non-divisible ViT token counts (`197, 261`) `B` times
  instead of once.
- **Reason for Rejection:** Uncoalesced per-image `wgrad` hits HBM and throughput limits at training scale. Retained as
  the runtime `vmap_axes="independent"` fallback if `lignax`'s `vmap` coalescing pre-release gate encounters an
  unresolvable Blackwell (`sm_100`) / `jax` blocker.

### Alternative D: Raw Nonlinear `ad.primitive_jvps` / `ad.primitive_transposes` Primitives With Naive `(B * T, K)` Scaling

- **Pros:** Coalesces `fprop`, `dgrad`, and `wgrad` with fewer primitive definitions.
- **Cons:** Flattening `(B, T, K) -> (B * T, K)` before outer scaling couples all `B` examples under one `Tensor()` or
  NVFP4 `global_scale`, breaking `vmap` lane independence, leaking outlier degradation across unrelated examples, and
  breaking `vmap(grad(f))` per-example gradients. Registering nonlinear `ad.primitive_jvps` also couples `lignax` to
  volatile JAX AD internals and leaves forward-mode `jvp` unguarded.
- **Reason for Rejection:** Numerical correctness and JAX-internals isolation: replaced by `lignax` Design 03's `vmap`
  coalescing contract (§2.1) with per-example `(B, 1, 1)` outer scale factoring on `fprop`/`dgrad` and fail-closed
  `jvp`/`grad(grad)` rejection.

### Alternative E: Wrapping `eqx.nn.Linear` Under `.layer` (`ActQuantized`-Style Wrapper)

- **Pros:** Reuses the wrapper structure of Design 04 `ActQuantized`.
- **Cons:** Mutates every weight leaf path (`*.weight` -> `*.layer.weight`), breaks `model_signature` parity with plain
  float checkpoints, forces a second round of path-stripping shims across `core`, `finetune`, `quantize`, and
  `serialization`, and complicates `load_weights(prepared_template, float_ckpt)` and `LoRALinear` wrapping.
- **Reason for Rejection:** Avoidable path-translation complexity: flat standalone `ComputeLinear` keeps exact
  `.weight`/`.bias` tensor names and `model_signature`.

### Alternative F: Wiring `ComputeLinear._needs_key = policy.requires_key` Through `_apply_linear`

- **Pros:** Requires no `bind_compute_keys` helper when models already pass a dropout key.
- **Cons:** Reuses the dropout key stream (`RNGStreams.forward`) instead of `auxinax`'s `RNGStreams.quantization`. In
  `src/meristax/core/_prng.py`, `split_for_mode(..., inference=True)` and `site_key(..., inference=True)` return `key`
  unsplit — producing identically correlated backward stochastic rounding and identical RHT signs across every layer
  under `inference=True` training (`PromptedModel(base_mode="inference")`, zero-dropout ViTs), failing when `key=None`,
  and passing mapped per-example keys into coalesced `vmap`.
- **Reason for Rejection:** Silent statistical corruption and PRNG stream conflation: replaced by `_needs_key = False`
  and live-path `bind_compute_keys` (plus `call_resolved` forwarding) consuming `RNGStreams.quantization`.

### Alternative G: Restricting `_BatchedPEFTMixin` to `LoRALinear` Only or Rejecting `DoRALinear`

- **Pros:** Smaller initial implementation and test surface.
- **Cons:** Blocks native FP8/NVFP4 QDoRA and leaves 7 call-forwarding PEFT wrappers (`LoRAFALinear`, `RandLoRALinear`,
  `FourierFTLinear`, `AdaLoRAModule`, `IA3Linear`, `VeRALinear`, `ScaleShiftWrapper`) hitting per-token `M = 1` `wgrad`
  memory blowup silently.
- **Reason for Rejection:** One shared `_BatchedPEFTMixin` (single `_call_batched` with `site_key` folding) covers all 8
  call-forwarding PEFT wrappers and `DoRALinear` without duplicating per-wrapper batching code.

### Alternative H: Computing `DoRALinear` `base_cross = W @ lora_A.T` in 4-Bit NVFP4 With a Stored `base_sq` Buffer

- **Pros:** Avoids transiently dequantizing a frozen `QArray` weight during `_direction_norm`.
- **Cons:** Computing `base_cross` in 4-bit FP4 while keeping `base_sq` and `delta_sq` in FP32 breaks
  `base_sq + cross + delta_sq >= 0` inside `dora.py:_factored_norm` (falsely triggering the `1e-3` cancellation
  fallback), double-consumes `quant_key` under default `norm_gradient="full"`, triggers `qarray_bwd="error"` on 1D-block
  `QArray`s, and adds a new `base_sq` `buffer()` PyTree leaf.
- **Reason for Rejection:** Numerical instability and PyTree churn: running `self.base.without_bias()(x)` natively on
  Tensor Cores while evaluating exact FP32 `_factored_norm` inside a local per-layer `jax.checkpoint`
  (`REMAT_SAVE_NAME`) preserves exact FP32 norm arithmetic, zero extra PyTree leaves, and zero cross-layer HBM growth.

### Alternative I: Unconditional `xla_fp8` Barriers or Fixed-Rank Static `NamedSharding`

- **Pros:** Avoids shape checks on `xla_fp8` or avoids dynamic `PartitionSpec` construction on `ComputeLinear`.
- **Cons:** Unconditional `xla_fp8` barriers slow RTX 4080 `fp8_rowwise` step latency by 6–10%; fixed-rank
  `PartitionSpec` / `NamedSharding` breaks 1D/2D/3D Meristax call sites and cluster portability.
- **Reason for Rejection:** Avoidable GPU latency regression and multi-rank / multi-cluster breakage.

## Risks & Mitigations

| Risk                                                                  | Impact                                                                                                             | Mitigation                                                                                                                                                                                                                                       |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Blackwell cuBLAS `< 13.2` silent concurrent-kernel corruption**     | Silent numerical corruption on concurrent FP8/block-scaled GEMMs (`lignax` Design 03).                             | Require cuBLAS `>= 13.2` on Blackwell in GPU qualification and `docs/gpu-workloads.md`; document version check in runtime diagnostics.                                                                                                           |
| **JAX semi-public primitive API drift in `lignax` `vmap` coalescing** | Internal JAX batcher/transpose hooks used by `lignax` can break across JAX upgrades.                               | Quarantine primitive registrations inside `lignax` Design 03, verify on both `jax==0.11.2` and `0.12.1`, and retain runtime `vmap_axes="independent"` fallback.                                                                                  |
| **XLA compile-time & autotuning growth on dynamic / NaFlex shapes**   | Distinct `(M, K, N)` buckets compile separate cuBLAS/cuDNN/Triton scaled-GEMM kernels.                             | Document fixed shape-bucketing guidance in `docs/gpu-workloads.md`; keep `explain_compute` and `from_pretrained` zero-compile.                                                                                                                   |
| **`Block2D` non-divisible `T` padding overhead**                      | Non-divisible token counts (`197`, `261`) padded per example before coalescing add minor compute overhead.         | Zero-pad per-example `T` to `ceil(T / 16) * 16` before coalescing (preventing uncoalesced `2.0–16.0 GiB/layer` OOM) and surface padding overhead in `explain_compute`.                                                                           |
| **Untrusted checkpoint DoS or arbitrary deserialization**             | Malicious `config.json["quantization"]["compute"]` could exhaust CPU/RAM via huge policy tables or inject classes. | Enforce `CheckpointLimits` (`len(entries) <= max_tensor_count`, `len(policies) <= len(entries)`, no dangling policies) and pure-stdlib `section_fp` before `Policy.from_dict()` static allowlist deserialization and before opening safetensors. |
| **Cross-repo release skew & `lignax 0.3.0` Threefry-2x32-12 shift**   | Out-of-order publishing breaks CI dependency resolution; 12-round Threefry shifts fixed-seed stochastic draws.     | Follow strict publish order (`lignax 0.3.0` -> `meristax 3.0.0` -> `auxinax 3.0.0`) after auditing stochastic-PRNG tests across `meristax` and `auxinax` in editable integration.                                                                |

______________________________________________________________________

## Non-Functional Requirements

- **Import Isolation and Security:**
  - `import meristax`, pure-float `load_weights` / `from_pretrained` (including `compute=False` on float-weight compute
    checkpoints), pure-float `meristax.onnx`, and `import auxinax` must load zero `lignax` modules (verified by
    clean-subprocess tests in `tests/quantize/test_quantized_checkpoints.py`, `tests/interop/test_onnx_quantized.py`,
    and `tests/test_distribution.py`).
  - `ComputeLinear` must import only `lignax.compute` lazily inside calls (zero Design 02 PTQ or `scipy` imports).
  - Untrusted `config.json["quantization"]["compute"]` payloads must pass pure-stdlib schema, `CheckpointLimits`, and
    `section_fp` checks before `Policy.from_dict()`'s static built-in allowlist (and before opening tensor shards), with
    zero dynamic class loading.
- **Performance, HBM, and Compilation Scaling:**
  - Under `grad(vmap(model))`, `ComputeLinear` (`vmap_axes="coalesce"`) must emit one coalesced GEMM for `fprop`,
    `dgrad`, and `wgrad` with zero `B`-way `scaled_matmul` weight broadcast and zero `(B, N, K)` FP32 `wgrad` HBM
    materialization.
  - Pure-float PEFT models (e.g., `LoRALinear(eqx.nn.Linear)`) must keep identical StableHLO and dropout PRNG bitstreams
    (`_is_batched_dispatch == False` whenever `self.base` does not opt into batched dispatch).
  - Native frozen-`QArray` `ComputeLinear` and `DoRALinear` QDoRA must retain zero cross-layer dequantized float weight
    copies in VJP residuals (verified via `jax.make_jaxpr` and `compiled.memory_analysis()`).
  - `explain_compute(..., capabilities=None)` and `from_pretrained` / `load_weights` (including `compute=True`) must
    execute zero JIT compilations or GPU capability probes.
- **Numerical Fidelity and Reference Parity:**
  - Under `vmap_axes="coalesce"`, quantized operands and per-example outer scales on `fprop` and `dgrad` must be
    bit-identical to single-example execution (`jax.vmap` lane independence), with output values matching within FP32
    GEMM accumulation tolerance (`rtol=1e-3, atol=1e-3`).
  - `vmap(grad(f))` per-example gradients must match unbatched single-example `grad(f)` per lane within FP32
    accumulation tolerance.
  - RHT-free deterministic `backend="native"` outputs must match `backend="emulated"` bit-for-bit on quantized operands
    and scales and within FP32 accumulation tolerance (`rtol=1e-3, atol=1e-3` on norm) on GPU GEMMs; 1-row FP8 products
    on `jax==0.11.2` must match `backend="emulated"` without XLA cast-elision error.
  - Native bias-free `DoRALinear` (float and frozen `QArray`) must match `without_bias(ComputeLinear)(x)` plus exact
    FP32 `_direction_norm` under quantized policies (and match dense FP32 DoRA under `HIGH_PRECISION`), and all 8
    call-forwarding `_BatchedPEFTMixin` wrappers must match their 1D reference math on deterministic inputs while
    producing distinct dropout masks across `site=0` vs. `site=1`.
  - Multi-GPU 1-device vs. 4-device GSPMD (`AxisType.Auto` and `AxisType.Explicit` where supported) and 2D manual
    `shard_map` (`ShardAxes` with live-path `bind_compute_keys`) must match within `rtol=1e-3, atol=1e-3` with
    bit-identical cross-rank RHT sign vectors.
- **Compatibility, Rollout, and Rollback (`lignax 0.3.0` -> `meristax 3.0.0` -> `auxinax 3.0.0`):**
  - Designs 03–05 quantized checkpoints (`tests/data/quantized_checkpoint_v0_1_reference.json`) must remain
    byte-identical on save and load (`_quantization_fingerprint` unchanged when `"compute"` is absent).
  - `strip_compute(prepare_compute(model, plan))` must restore the original `weight`/`bias` arrays and PyTree structure
    zero-copy (safe rollback path for any checkpoint or training pipeline).
  - Strict cross-repo publish order:
    1. Complete local editable integration, stochastic-PRNG test audit across `meristax` and `auxinax` (for
       `lignax 0.3.0`'s Threefry-2x32-12 change), and Ada/Hopper/Blackwell GPU qualification (cuBLAS `>= 13.2` on
       Blackwell).
    1. Publish `lignax 0.3.0` to PyPI (`jax>=0.11.2`, wheel excluding `EGM.md`).
    1. Release `meristax 3.0.0` (`jax>=0.11.2`, `jaxlib>=0.11.2`, `lignax>=0.3.0,<0.4.0`, removing `[tool.uv.sources]`,
       updating `.gitlab-ci.yml` `test:minimum-dependencies` assertions, relocking via `.devenv/profile/bin/uv lock`,
       and verifying `build:distribution` + `jax2onnx==0.19.0` interop tests).
    1. Release `auxinax 3.0.0` (`jax>=0.11.2`, `MIN_JAX_VERSION="0.11.2"`, `lignax>=0.3.0,<0.4.0` in `pyproject.toml`
       and `src/auxinax/integrations/lignax.py`, uncommenting `[project.optional-dependencies].lignax` and `.meristax`).

______________________________________________________________________

## Additional Resources

- **Meristax Specifications & Guides:**
  - [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md)
  - [04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)
  - [05-calibration-and-ptq.md](05-calibration-and-ptq.md)
  - [Design Sitemap](SITEMAP.md)
  - [Core Blueprint (`src/meristax/EGM.md`)](../../src/meristax/EGM.md)
  - [Quantize Contract (`src/meristax/quantize/EGM.md`)](../../src/meristax/quantize/EGM.md)
  - [Core Layers Contract (`src/meristax/core/layers/EGM.md`)](../../src/meristax/core/layers/EGM.md)
  - [PEFT Contract (`src/meristax/finetune/peft/EGM.md`)](../../src/meristax/finetune/peft/EGM.md)
- **Sibling Specifications:**
  - `lignax`: `docs/designs/03-low-precision-compute.md` (`0.3.0`)
  - `auxinax`: `docs/designs/01-quantization-routing-and-steps.md`,
    `docs/designs/02-qat-recipes-cautious-adamw-and-dynamic-projection.md`, and
    `docs/designs/03-low-precision-storage-and-codecs.md`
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

- **Benchmark-gated delayed-scaling FP8:** If upper-bound profiling shows `amax` reductions consume `>= 5%` of step time
  and the full 3-GEMM A/B benchmark demonstrates `>= 5%` lower step time than current FP8 plus lower step time than BF16
  at equal accuracy, add `ExternalScales` and Jaxpr `emit_amax_p`/`harvest_amax` hooks to `lignax` Design 03 and wire
  them in `meristax`.
- **Benchmark-gated `ComputeConv1x1`:** If the ConvNeXt-Base/Large GPU benchmark demonstrates an end-to-end win over
  BF16 cuDNN `Conv2d` despite channels-first layout transposes, promote `ComputeConv1x1` (`allow_conv=False`,
  `_auxinax_layer_kind = "conv"`, float + `Tensor()` `QArray` weights, `"kind": "conv1x1"` in `config.json`).
- **Spatial convolutions (`k > 1`) and fused low-precision attention:** Revisit only if JAX/cuDNN exposes native
  block-scaled spatial convolution or native FP8/FP4 FlashAttention primitives that outperform BF16 cuDNN kernels.
- **Direct ONNX lowering of `ComputeLinear`:** Currently `meristax.onnx` fails closed directing callers to
  `strip_compute(model)`. Future ONNX opsets with standardized MXFP8/NVFP4 matmul kernels could add an explicit opt-in
  lowering profile.
- **Deferred cross-library backlog:** Latent-free `lignax.grids()`, `absmean` BitNet, `"noise"` rounding, `Log2Format`,
  autoregressive KV-cache quantization, `OsciReset`, and distributed data-parallel gradient compression codecs.

______________________________________________________________________

## Detailed Implementation Plan

Apply the file changes below in dependency order across `lignax 0.3.0`, `meristax 3.0.0`, and `auxinax 3.0.0`,
cross-referencing the Technical Plan rather than duplicating architectural contracts. Unit and regression tests are
created and extended incrementally inside Sections 2–5 so each section's Exit Gate runs immediately; Section 7 adds
multi-device CPU sharding, GPU qualification, distribution checks, hardware benchmarks, release packaging, and docs.
Throughout this plan, `§N.M` refers to Technical Plan sections and `Step N.M` refers to Detailed Implementation Plan
subsections.

### Target Files to Create/Modify

#### 1. Upstream `lignax 0.3.0` Prerequisites (`lignax` repository)

##### 1.1 `lignax` `docs/designs/03-low-precision-compute.md` and `docs/designs/SITEMAP.md` (Modify — requires prior author approval)

- **Type / Scope:** Upstream Design Spec Update and Index.
- **Proposed Changes:** Update `lignax` Design 03 before implementing `lignax 0.3.0` locally:
  - Document the §2.1 `jax.vmap` batch coalescing design in `03-low-precision-compute.md` (runtime
    `vmap_axes="coalesce" | "independent"` on `linear`/`dot_general`/`einsum`, single-GEMM `fprop`/`dgrad`/`wgrad`
    coalescing with per-example `(B, 1, 1)` outer scales, static `cache_lhs_xq=False` in `defjvp` on coalesced
    outer-scaled formats, `Block2D` `T`-padding, fail-closed `jvp`/`grad(grad)`/mapped-`key`, and multi-layer compiled
    ViT HBM verification).
  - Document the §2.2 symbolic-safe shape-gated 1-row `xla_fp8` barrier (no `jax` version-string parser).
  - Update minimum `jax>=0.11.2` and `jax==0.11.2` pins throughout `03-low-precision-compute.md`, replace stale
    `QuantizedLinear` references with `ComputeLinear`, and update `docs/designs/SITEMAP.md` from `6-module` to
    `7-module` if a dedicated coalescing module is added.

##### 1.2 `lignax` `pyproject.toml`, `src/lignax/compute/`, and `tests/test_export_ops.py` (Modify / Create — Local Prerequisite)

- **Type / Scope:** Local Upstream Implementation Prerequisite (before Meristax development; published to PyPI before
  Step 7.4's Meristax release packaging).
- **Proposed Changes:** Implement `lignax 0.3.0` locally per updated `lignax` `docs/designs/03-low-precision-compute.md`
  (raising `jax>=0.11.2` in `lignax` `pyproject.toml` and updating `_COMPUTE_SUB_TIERS` in `tests/test_export_ops.py`
  when a 7th compute module is added), passing `lignax` Design 03's full verification suite (`ruff check`,
  `ruff format --check`, `mdformat --check`, `ty check`, clean-import check, two-pass `>= 90%` branch coverage,
  `jax==0.11.2` and `0.12.1` CPU + Blackwell (`sm_100`) tests, plus upstream `fouroversix` and `Quartet-II` reference
  parity tests).

#### 2. Meristax Local Dependency Sync, Core Compute Layer, Predicates, and Live-Path Key Binding

##### 2.1 `pyproject.toml` and `uv.lock` (Modify — Pre-Meristax Local Sync)

- **Type / Scope:** Local Development Dependency Alignment.
- **Proposed Changes:** Raise `jax>=0.11.2` and `jaxlib>=0.11.2`, and constrain `lignax>=0.3.0,<0.4.0` in
  `pyproject.toml` while retaining `[tool.uv.sources]` editable path `../lignax`, then relock via
  `.devenv/profile/bin/uv lock` so `uv run` resolves against the local `lignax 0.3.0` checkout throughout Meristax
  implementation.

##### 2.2 `src/meristax/core/_quantize.py` (Modify)

- **Type / Scope:** Zero-`lignax`-Import Core Predicates, Guards, Key Clearing, Self-Resolving Isolation, and
  `bind_compute_keys`.
- **Proposed Changes:** Implement §3.3:
  - Add zero-`lignax`-import boolean predicates `is_compute_layer`, `is_compute_linear`, `has_compute_layers`, and
    `is_linear_module`, guard `require_no_compute_layers(tree, api_name)` (beside `require_unpacked_qarray`), internal
    key-clearing helper `clear_compute_keys(tree)`, and descriptor helper `canonical_compute_descriptor(node)`.
  - Add `bind_compute_keys(model, key)`: reject `key is None` with `ValueError`, return `model` immediately when
    `not has_compute_layers(model)` (avoiding `lignax` import on pure-float models), and otherwise lazily import
    `lignax.paths`, walk via `jtu.tree_map_with_path(..., is_leaf=is_compute_layer)`, derive per-layer keys from
    `lignax.paths.key_path_to_str(key_path)` with `partition_axes=None` wrapped in `stop_gradient`, and update
    `quant_key` via `eqx.tree_at(..., is_leaf=lambda x: x is None)` (setting deterministic layers to `None`).
  - Update both `_is_wrapper_or_quantized` and `resolve_unwrapped` (`needs_rewrite` scan loop and `_stash`) to treat
    `is_compute_layer` alongside `is_resolution_wrapper`, include `has_compute_layers` in `has_quantized_nodes`, and
    update `logical_param_count` (fast-path guard `if "lignax" not in sys.modules and not has_compute_layers(tree):`,
    own stop predicate `is_compute_layer(n) or _is_quant_leaf_for_accounting(n)` leaving `_is_quant_leaf_for_accounting`
    unchanged for `extract_quantization_fingerprint`, honoring `inexact_only` and excluding `quant_key`).

##### 2.3 `src/meristax/core/layers/_compute.py` (Create)

- **Type / Scope:** Flat Standalone `ComputeLinear` Module (lazy `lignax.compute` import inside calls).
- **Proposed Changes:** Implement `ComputeLinear(eqx.Module)` per §3 (table) and §3.1–§3.2 (`__init__` signature,
  `{jnp.bfloat16, jnp.float16, jnp.float32}` allowlist across concrete `Array`, `ShapeDtypeStruct`, `bias`, and unpacked
  `QArray.compute_dtype`, `from_linear` rejecting non-`eqx.nn.Linear` with `TypeError`, zero-allocation
  `eqx.filter_eval_shape` `to_linear()`, `without_bias`, `_call_batched(..., site: int | None = 0)` ignoring
  `flatten_leading`, 1D/ND `__call__`, eager `ValueError` on `shard_axes is not None and out_feature_axis is not None`,
  right-padded `PartitionSpec` `AxisType.Explicit` `out_sharding` with `()` replicated sentinel,
  `_auxinax_layer_kind = "linear"`, no static path field, and enriched `ComputeCompatibilityError`).

##### 2.4 `src/meristax/core/_prng.py` and `src/meristax/core/layers/{_apply.py,__init__.py,_quantize.py}` (Modify)

- **Type / Scope:** Optional-Site PRNG Pass-Through, Batched Dispatch Predicate, Exports, and `ActQuantized` Guard.
- **Proposed Changes:**
  - `core/_prng.py`: allow `site: int | None` in `site_key` (returning `key` unchanged when `site is None`).
  - `core/layers/_apply.py`: add `wants_batched_dispatch(module)`, route both `_apply_linear` and
    `_apply_module_last_dim` through it, and widen `site: int | None = 0` on `_apply_linear`, `_apply_module_last_dim`,
    and `_apply_keyed`.
  - `core/layers/__init__.py`: export `ComputeLinear`.
  - `core/layers/_quantize.py`: reject `has_compute_layers(layer)` in `ActQuantized.__init__` with `ValueError`.

##### 2.5 `tests/quantize/test_compute.py` (Create — Core Unit Tests)

- **Type / Scope:** Section 2 Offline Core, Key-Binding, and Isolation Tests.
- **Proposed Changes:** Create `tests/quantize/test_compute.py` covering `ComputeLinear` 1D/2D/3D parity,
  `jax.ShapeDtypeStruct` abstract construction, `{bfloat16, float16, float32}` allowlist (rejecting `float64` and raw
  `float8_*`/`float4_*`), zero-allocation `to_linear`/`from_linear`, `PyTreeDef` block uniformity, right-padded short
  `PartitionSpec` (`PartitionSpec()` and `PartitionSpec("dp")` on 2D/3D inputs), `bind_compute_keys` (multi-backbone
  `DualEncoder` uniqueness, internal `partition_axes=None`, `key=None` rejection, pure-float zero-`lignax` fast path,
  `inference=True` non-correlation), `resolve_unwrapped` hybrid `QArray` stashing, `logical_param_count` /
  `count_params`, `extract_quantization_fingerprint` invariance on float and `QArray` compute layers, and
  `ActQuantized.__init__` rejection.

**Exit Gate (Section 2):**
`devenv shell -- uv run pytest tests/quantize/test_compute.py -n 0 -q && devenv shell -- uv run ty check src`

#### 3. Meristax Compute Planning, Lifecycle, `call_resolved`, Cost Analysis, and Encoder Digest

##### 3.1 `src/meristax/quantize/_compute.py` (Create)

- **Type / Scope:** Public Compute Planning, Inspection, Preparation, Stripping, and Runtime-Setting APIs (Row 4+, below
  `_report.py`).
- **Proposed Changes:** Implement §4.1–§4.3 (`ComputeSite`, `ComputePlan` with sorted `sites` and `ComputePlan.merge`,
  `ComputePlanReport(Report)` overriding `to_dict()` and implementing `summary() -> str`, `compute_plan`,
  `explain_compute` with synthetic `lhs = ShapeDtypeStruct((sample_tokens or 128, in_features), ...)` and ordered
  skip-reason mapping, `prepare_compute`, `strip_compute`, and `with_compute_backend`), reusing `_plan.py` helpers
  (`PROJECTION_TYPES`, `is_excluded_by_tags`, `resolve_target_owners(..., check_base_free=False)`, `count_reasons`) and
  a local module walk descending into `.base` on all `_is_peft_wrapper` classes except `OrthogonalLinear`.

##### 3.2 `src/meristax/quantize/{__init__.py,_plan.py,_report.py,_act_plan.py,_calibrate.py,_cloq.py,_fixed.py,_input_stats.py,_loftq.py,_migrate.py,_pipeline.py,_ptq.py,_qlora_stream.py,_reconstruct.py,_sensitivity.py,_resolve.py}` (Modify)

- **Type / Scope:** Re-Exports, `_report.py` Export, Fail-Closed Guards, Target Resolution Flag, and `call_resolved` Key
  Forwarding.
- **Proposed Changes:**
  - `__init__.py`: re-export `ComputeLinear`, `ComputeSite`, `ComputePlan`, `ComputePlanReport`, `compute_plan`,
    `explain_compute`, `prepare_compute`, `strip_compute`, `with_compute_backend`, and `bind_compute_keys`.
  - `_report.py`: add `to_finite_json` to `__all__`.
  - `_plan.py`: add keyword-only `check_base_free: bool = True` to `resolve_target_owners` (forwarded to
    `peft._common.resolve_module_targets`).
  - Call `core._quantize.require_no_compute_layers` at every Designs 03–05 public model-taking entry point (leaving
    `_act_plan.py:strip_activations` and `_bias.py:align_biases` unguarded as pass-throughs):
    - `_plan.py`: `weight_plan`.
    - `_act_plan.py`: `activation_plan`, `explain_activations`, `prepare_activations`.
    - `_calibrate.py`: `calibrate_activations`; `_input_stats.py`: `collect_input_stats`.
    - `_fixed.py`: `prepare_fixed_codes`, `freeze_codes` (preventing `_FixedCodes` wrapping inside `ComputeLinear`).
    - `_migrate.py`: `migrate_scales`; `_ptq.py`: `quantize_weights`; `_pipeline.py`: `explain_ptq`, `quantize_ptq`.
    - `_sensitivity.py`: `score_sensitivity`, `allocation_to_quant_plan`.
    - `_qlora_stream.py`: `select_qlora_layers`; `_loftq.py`: `apply_loftq`; `_cloq.py`: `apply_cloq` (guard both
      `model` and `quantized_base`); `_reconstruct.py`: `reconstruct_blocks` (guard both `model` and `warm_start`).
  - `_resolve.py`: implement §4.4 (`call_resolved` calls `core._quantize.bind_compute_keys(model, key)` without
    forwarding `partition_axes`, rejects `partition_axes is not None` when stochastic compute layers lack `ShardAxes`,
    and adds `or is_compute_layer(node)` early stop in `_stash_selected_projections`).

##### 3.3 `src/meristax/utils.py` and `src/meristax/vision/_encoder_identity.py` (Modify)

- **Type / Scope:** Cost Analysis and PMT Feature-Cache Digest.
- **Proposed Changes:**
  - `utils.py`: in `cost_analysis`, call `core._quantize.bind_compute_keys` when `has_compute_layers(model)` is `True`.
  - `vision/_encoder_identity.py`: call `core._quantize.clear_compute_keys(encoder)` at entry, pass `sort_keys=True` in
    `update`'s `json.dumps`, leave the existing `is_quant_leaf` float/`QArray`/`bias` loop unchanged, and append a
    `jtu.tree_leaves_with_path(encoder, is_leaf=is_compute_layer)` pass hashing
    `[jtu.keystr(path), "compute", canonical_compute_descriptor(node)]`.

##### 3.4 `tests/quantize/{test_compute,test_call_resolved,test_weight_plan,test_activation_quantization,test_pipeline}.py` (Modify — Section 3 Tests)

- **Type / Scope:** Planning, Lifecycle, `call_resolved`, Fail-Closed Guard, and Digest Tests.
- **Proposed Changes:**
  - `test_compute.py`: add tests for `compute_plan` / `ComputePlan.merge` edge cases / `ComputePlanReport.to_dict()` &
    `summary()` (including non-serializable custom `OperandQuantizer`) / `explain_compute` (zero JIT/probes when
    `capabilities=None`, ordered skip reasons, prebuilt plan `skipped={}`) / `prepare_compute` / `strip_compute` /
    `with_compute_backend`, coalesced `grad(vmap)` and `grad(vmap(checkpoint))`, per-example `vmap(grad)`, `Block2D`
    `T`-padding, `DEQBlock`, fail-closed `jvp` and `grad(grad)`, `cost_analysis`, `encoder_array_digest` (float and
    `QArray` compute layers, skipping bound `quant_key`), and fail-closed guards (`prepare_fixed_codes`,
    `collect_input_stats`, `apply_cloq`, `reconstruct_blocks`).
  - `test_call_resolved.py`: test `call_resolved` key forwarding (without forwarding `partition_axes`) and hybrid
    `QArray` isolation.
  - `test_weight_plan.py`, `test_activation_quantization.py`, `test_pipeline.py`: test fail-closed PTQ/planner guards
    and audit fixed-seed stochastic-PRNG assertions for `lignax 0.3.0`'s Threefry-2x32-12 change.

**Exit Gate (Section 3):**
`devenv shell -- uv run pytest tests/quantize/test_compute.py tests/quantize/test_call_resolved.py tests/quantize/test_weight_plan.py tests/quantize/test_activation_quantization.py tests/quantize/test_pipeline.py -n 0 -q`

#### 4. Meristax PEFT Composition, Native `DoRALinear`, 10 Linear Discovery Modules, and `MaskedKeyAttention`

##### 4.1 `src/meristax/finetune/peft/_common.py` (Modify)

- **Type / Scope:** Shared `_BatchedPEFTMixin` With `site_key` Folding and `check_base_free` Option.
- **Proposed Changes:** Implement §5.1 (`_BatchedPEFTMixin` with `_is_batched_dispatch` delegating to
  `wants_batched_dispatch(self.base)` and `_call_batched(..., site: int | None = 0)` ignoring `flatten_leading` while
  folding `site_key(key, site, inference=inference)`; add `=None` defaults on `call_base` and dispatch ND batched bases
  via `_apply_linear(base, x, key=key, inference=inference, site=None)`), and add keyword-only
  `check_base_free: bool = True` to `resolve_module_targets` (gating both `_check_base_is_free` and `fused_qkv`
  filtering).

##### 4.2 `src/meristax/finetune/peft/{lora,ia3,vera,scale_shift,dora,adapters,prefix}.py` (Modify)

- **Type / Scope:** PEFT Suite Batched Dispatch, Native QDoRA, Linear Recognition, and Type-Annotation Widening.
- **Proposed Changes:** Implement §5.1–§5.3:
  - `lora.py`: mix `_BatchedPEFTMixin` into `LoRALinear` (covering `LoRAMergedLinear`), `LoRAFALinear`,
    `RandLoRALinear`, `FourierFTLinear`, and `AdaLoRAModule`; add ND right-multiply on `x.ndim > 1` for `LoRALinear`
    (`LoRAMergedLinear`), `FourierFTLinear`, `AdaLoRAModule`, and `LoRAFALinear` (`not self.custom_vjp`) (leaving
    `RandLoRALinear` on `call_base`), and generalize `_lora_fa_update_frozen` and `_lora_fa_update_corrected` in place
    with an explicit `if x.ndim == 1:` branch preserving exact 1D StableHLO.
  - `ia3.py` and `vera.py`: mix `_BatchedPEFTMixin` (ND right-multiply in `VeRALinear`), replace
    `isinstance(..., eqx.nn.Linear)` with `is_linear_module` (including `ia3.py:{apply_ia3, _target_linear_specs}`), and
    widen `base: eqx.nn.Linear` annotations to `eqx.nn.Linear | ComputeLinear`.
  - `scale_shift.py`: mix `_BatchedPEFTMixin`, override `_call_batched(..., site: int | None = 0)` (ignoring
    `flatten_leading`, folding `site_key`, invoking `_common.call_base`, and scaling trailing axis `-1`), register
    `ComputeLinear` in `_AFFINE_OUTPUTS`, and update `isinstance(..., eqx.nn.Linear)` (including `_fold_scale_shift`) to
    `is_linear_module`.
  - `dora.py` (per §5.2): mix `_BatchedPEFTMixin` into `DoRALinear` (covering `DoRAMergedLinear`), replace
    `isinstance(..., eqx.nn.Linear)` with `is_linear_module`, widen `base: eqx.nn.Linear` annotations to
    `eqx.nn.Linear | ComputeLinear`, add ND right-multiply on `x.ndim > 1`, use
    `logical_weight_dtype`/`logical_weight_shape` + `_compat.linear_weight(self.base)` in `weight()`, add the
    `is_compute_linear(layer.base)` `without_bias()(x)` branch, reject `norm_impl="dense"` on `QArray`, and for
    frozen-`QArray` `ComputeLinear` wrap `_factored_norm` with `stop_gradient` + `eqx.partition` +
    `optimization_barrier` inside `jax.checkpoint` (`REMAT_SAVE_NAME`).
  - `adapters.py` and `prefix.py`: update `_infer_dim` and `_is_supported_attention` linear checks to
    `is_linear_module`; reject `is_compute_layer(base)` with `ValueError` in `OrthogonalLinear.__init__`,
    `apply_orthogonal_adapters`, and `_orthogonal_from_state`.

##### 4.3 `src/meristax/finetune/{heads,selectors,surgery,serialization,merging}.py` and `src/meristax/vision/layers/attention.py` (Modify)

- **Type / Scope:** Fine-Tuning Infrastructure, Model Merging Error, and `MaskedKeyAttention` Zero-Input Stub.
- **Proposed Changes:**
  - `heads.py`: include `has_compute_layers(self)` in `_BatchedQuantHeadMixin._is_batched_dispatch` and update
    `_call_head` to `is_linear_module`.
  - `selectors.py`: update `is_linear` and `_is_selector_module` to recognize `ComputeLinear`.
  - `surgery.py`: update `_head_layer`, `_head_in_features`, and `_head_out_features` to `is_linear_module` and widen
    `_head_layer`'s return annotation to `eqx.nn.Linear | ComputeLinear | eqx.nn.Conv | None`.
  - `finetune/serialization.py`: update `_build_ia3_wrapper`, `_build_vera_wrapper`, and `_build_dora_wrapper` to
    `is_linear_module`.
  - `merging.py`: update `_reject_quantized` error message to mention compute layers and
    `meristax.quantize.strip_compute(model)`.
  - `vision/layers/attention.py`: add `_ZeroProbeLinear` and its probe-replacement helper next to `_without_key_bias` in
    `MaskedKeyAttention._project_qkv` (stopping at any `is_compute_layer` leaf or `_reads_base_weight` wrapper around a
    compute layer, reading `(inner.bias, inner.out_features)` from `inner = _unwrap_layer(node)`) per §5.1.

##### 4.4 `tests/quantize/{test_compute,test_peft}.py` (Modify — Section 4 Tests)

- **Type / Scope:** PEFT, QDoRA, `MaskedKeyAttention`, and Linear-Discovery Tests.
- **Proposed Changes:**
  - `test_compute.py`: add tests for all 8 call-forwarding `_BatchedPEFTMixin` wrappers (distinct dropout masks across
    `site=0` vs. `site=1`, non-double-folding on `ScaleShiftWrapper(LoRALinear(ComputeLinear, dropout=0.1))`,
    `ScaleShiftWrapper` `axis="channel"` on 2D tokens, `LoRAFALinear` `custom_vjp=True` and `False` ND paths), 7
    block/model PEFT wrappers, `require_linear_base` and `unwrap_merged` on float vs. `QArray` `ComputeLinear`,
    `DoRALinear` using `self.base.without_bias()` (float and `QArray` bases, bias-free and biased, `norm_impl="dense"`
    rejection on `QArray`, zero cross-layer dequantized residuals), `MaskedKeyAttention` (including
    `DoRAMergedLinear(ComputeLinear)`, `ScaleShiftWrapper(DoRAMergedLinear(ComputeLinear))`, and
    `IA3Linear(ScaleShiftWrapper(ComputeLinear))`), and `ActQuantized(LoRALinear(ComputeLinear))` rejection.
  - `test_peft.py`: verify unchanged pure-float PEFT HLO/dropout PRNG plus `ComputeLinear` PEFT delta save/load and
    `selectors.py`/`surgery.py` discovery.

**Exit Gate (Section 4):**
`devenv shell -- uv run pytest tests/quantize/test_compute.py tests/quantize/test_peft.py -n 0 -q && devenv shell -- uv run ty check src`

#### 5. Meristax Compute Checkpoints, Hub Card, and ONNX Guard

##### 5.1 `src/meristax/_compute_serialization.py` (Create) and `src/meristax/serialization.py` (Modify)

- **Type / Scope:** Compute Manifest Persistence, `compute: bool` Load Mode, and Zero-`lignax`-Import Inspection.
- **Proposed Changes:** Implement §6.1–§6.2:
  - `_compute_serialization.py`: downward-only module implementing `_ComputeEntry`,
    `_ComputeManifest(raw_policies, policies, entries, schema_version, lignax_version)` (with `.to_dict()` and
    pure-stdlib `.fingerprint()`), `extract_compute_manifest`, `validate_compute_manifest`, `validate_compute_headers`
    (untrusted-header checks: `CheckpointLimits`, bare float `<P>.weight` dtype/shape, no `<P>` collision, path
    collisions with `"activations"`), and post-Pass B `validate_compute_qarray_compatibility`.
  - `serialization.py`:
    - Wire `_QuantizationBundle(weights, activations, compute)` and update `_prepare_quantized_save` to check
      `weights_manifest is None and act_manifest is None and compute_manifest is None`.
    - Add keyword-only `compute: bool = True` to `load_weights` (both `@overload` stubs), `from_pretrained`,
      `from_pretrained_with_state`, and `_LoadOptions.of` (default `compute: bool = True`, validated via
      `isinstance(compute, bool)`).
    - Plumb `limits` and one `load_compute: bool` flag (`options.compute` in loads;
      `model is not None and has_compute_layers(model)` in `inspect_checkpoint`) through
      `_open_source -> _open -> _parse_config -> _validate_quantization_config` (gating `import lignax` on
      `"weights" in payload or "activations" in payload or ("compute" in payload and load_compute)`) and through
      `_match_model_template -> _prepare_quantized_template`.
    - Call `core._quantize.clear_compute_keys` at entry to `save_model` (before `_validate_quantized_model_for_save` and
      `named_arrays`) and `_match_model_template` (before `_prepare_quantized_template` and `named_arrays`).
    - In `_validate_quantization_headers`, keep compute paths `<P>` out of `manifest_paths`; in
      `_prepare_quantized_template`, run Pass A3 before the `bundle.weights is None` early return and run post-Pass B
      `validate_compute_qarray_compatibility` whenever `has_compute_layers(template)` and `bundle.weights is not None`;
      in `_restore`, reject `options.placement.dtype` outside `{bfloat16, float16, float32}` before reading shards when
      `has_compute_layers(prepared)` is `True`; expose `compute_layer_count: int = 0` and
      `compute_policy_count: int = 0` on `CheckpointInfo`.

##### 5.2 `src/meristax/_hub.py` and `src/meristax/onnx/{_profiles.py,_verify.py}` (Modify)

- **Type / Scope:** Hub Card Generation and Zero-`lignax`-Import ONNX Guards.
- **Proposed Changes:**
  - `_hub.py`: update `render_model_card` using §6.2's `lignax`-free predicates (`"quantized"` tag, direct `model(x)`
    vs. `call_resolved` for hybrid checkpoints, `has_state=True`, and raw-policy stochastic detection).
  - `onnx/_profiles.py` and `onnx/_verify.py`: in `_profiles.py:_walk`, record
    `OnnxProfileIssue(code="compute_layer", ...)` and return immediately (restricting `unmerged_peft` to
    weight/activation-quantized models so float `PEFT(ComputeLinear)` emits `compute_layer` only); in
    `_verify.py:verify_onnx`, place
    `if has_compute_layers(model): raise ValueError(...meristax.quantize.strip_compute(model)...)` before
    `_import_verify_deps()`.

##### 5.3 `tests/quantize/test_quantized_checkpoints.py` and `tests/interop/{test_onnx_quantized,test_onnx_export}.py` (Modify — Section 5 Tests)

- **Type / Scope:** Checkpoint Matrix, ONNX Guard, and Clean-Subprocess Import-Isolation Tests.
- **Proposed Changes:**
  - `test_quantized_checkpoints.py`: cover the full §6.1–§6.2 checkpoint load matrix (`compute=True` and
    `compute=False`, post-Pass B `QArray` validation, `dtype=jnp.float64` rejection on compute checkpoints, automatic
    ephemeral `quant_key` stripping, rejection of malformed or oversized untrusted checkpoint headers via
    `CheckpointLimits`, `inspect_checkpoint` `compute_layer_count` / `compute_policy_count` on float vs. compute models,
    `render_model_card` across float-compute, QArray-compute, stateful, and hybrid checkpoints, Designs 03–05
    `quantized_checkpoint_v0_1_reference.json` byte-identity, and clean-subprocess `"lignax" not in sys.modules` check
    on `load_weights(..., compute=False)`).
  - `test_onnx_quantized.py` and `test_onnx_export.py`: cover `OnnxProfileIssue(code="compute_layer")` (early return, no
    `unmerged_peft` or `ort_cpu_int4_non_linear` secondary issue), `verify_onnx` pre-import `ValueError`,
    `strip_compute` export recovery (`jax==0.11.2` + `jax2onnx==0.19.0`), and clean-subprocess
    `"lignax" not in sys.modules` check for pure-float `meristax.onnx`.

**Exit Gate (Section 5):**
`devenv shell -- uv run pytest tests/quantize/test_quantized_checkpoints.py tests/interop/test_onnx_quantized.py tests/interop/test_onnx_export.py -n 0 -q`

#### 6. `auxinax` Structural Protocol and Editable Integration (`auxinax` repository)

##### 6.1 `auxinax` `src/auxinax/optim/{convolution.py,dimension_numbers.py,EGM.md}`, `tests/test_convolution.py`, and `tests/integrations/{test_meristax_plan.py,test_lignax_codec.py,test_dora_reference.py}` (Modify)

- **Type / Scope:** Zero-`meristax`/`lignax`-Import `_auxinax_layer_kind` Protocol and Tests (keeping `auxinax`
  `pyproject.toml`/`.gitlab-ci.yml` untouched until Step 7.5 post-publish alignment so `auxinax` CI stays green).
- **Proposed Changes:**
  - `optim/convolution.py`, `optim/dimension_numbers.py`, and `optim/EGM.md` (per §7): recognize `_auxinax_layer_kind`
    (`"linear"`, `"conv"`, `"conv_transpose"`) on non-`type` instances via `getattr`, add the check to
    `_make_equinox_matrix_spec`'s `is_leaf` predicate, validate non-`None` `.weight` plus `kernel_size`/`groups`
    (`convolution.py`) or `groups`/`in_channels` (`dimension_numbers.py`) eagerly with `ValueError` before any
    `skip_depthwise_conv` branch, simplify `conv_types` to `(eqx.nn.Conv, eqx.nn.ConvTranspose)`, and sync
    `optim/EGM.md`.
  - `tests/test_convolution.py` and `tests/integrations/`: add pure-Equinox mock-module unit tests for
    `_auxinax_layer_kind` (including invalid/missing-attribute `ValueError` and `type`-object non-matching) and generic
    `eqx.nn.Conv`, add `ComputeLinear` + `Muon`/`AdamW`/`RNGStreams.quantization` + `DoRALinear` integration tests, and
    audit fixed-seed stochastic-PRNG assertions for `lignax 0.3.0`'s Threefry-2x32-12 change.

**Exit Gate (Section 6):** `pytest tests/test_convolution.py` in `auxinax` plus the cross-repo editable integration
commands in the Verification Plan.

#### 7. Multi-Device Sharding, GPU Qualification, Benchmarks, Docs, and Post-Publish Packaging

##### 7.1 `tests/quantize/test_compute.py` (Modify), `tests/quantize/test_compute_gpu.py` (Create — skipped without CUDA), and `tests/test_distribution.py` (Modify)

- **Type / Scope:** Multi-Device CPU Sharding, Multi-Tier GPU Qualification, and Clean-Wheel Import Check.
- **Proposed Changes:**
  - `test_compute.py`: add 4-CPU-device GSPMD (`AxisType.Auto` and leading-axis-preserving `AxisType.Explicit` including
    row-parallel `out_feature_axis=()`) and 2D `shard_map` tests.
  - `test_compute_gpu.py`: Ada (`sm_89`), Hopper (`sm_90`, 4-GPU NVLink), and Blackwell (`sm_100`, cuBLAS `>= 13.2`,
    `jax==0.11.2` and `0.12.1`) parity (`native` vs. `emulated`), 1-row FP8 accuracy on `jax==0.11.2`,
    `compiled.memory_analysis()` verifying zero `(B, N, K)` FP32 `wgrad` buffer allocation and zero cross-layer QDoRA
    weight retention, and 1-GPU vs. 4-GPU NVLink GSPMD / `shard_map` parity.
  - `test_distribution.py`: extend `test_wheel_imports_from_clean_environment` to assert `import meristax.core.layers`
    loads zero `lignax` modules.

##### 7.2 `benchmarks/low_precision_compute.py` (Create)

- **Type / Scope:** Hardware Benchmark Harness (§8 Delayed-Scaling FP8 and `ComputeConv1x1` Gates).
- **Proposed Changes:** Implement CLI flags `--gate {fp8_amax,fp8_delayed,conv1x1}`, `--model`, and `--steps` per the §8
  harness table (ViT-L `224px`/`518px`, ViT-7B, and ConvNeXt-Base/Large presets, `10` warmup + `>= 50` interleaved steps
  with `jax.block_until_ready`, structured stdout table + JSON verdict output).

##### 7.3 `EGM.md` Contracts and User Docs (Modify — Before or Alongside Release)

- **Type / Scope:** Repository Contracts, User Guides, and API Docs Sync (independent of `lignax 0.3.0` PyPI publish).
- **Proposed Changes:**
  - Update per-directory `EGM.md` contracts
    (`src/meristax/{EGM.md,core/EGM.md,core/layers/EGM.md,quantize/EGM.md,finetune/EGM.md,finetune/peft/EGM.md,onnx/EGM.md,vision/EGM.md,vision/layers/EGM.md}`),
    user guides (`docs/{quantization,checkpoints,export,precision,gpu-workloads,stability,testing,migration-v3}.md`,
    `docs/finetuning/{with_auxinax,lora,peft_methods,serialization}.md`, `README.md`, `CHANGELOG.md`), and run
    `docs/finetuning/generate_api_reference.py --check`.
  - Update `docs/designs/SITEMAP.md` (requires prior author approval), and update `lignax`
    `docs/designs/03-low-precision-compute.md` and `docs/designs/06-low-precision-compute.md` (both requiring prior
    author approval) plus affected `EGM.md` files if Open Question 1 fails on CUDA Shardy or either §8 benchmark gate
    promotes delayed-scaling FP8 or `ComputeConv1x1`.

##### 7.4 `meristax` `pyproject.toml`, `.gitlab-ci.yml`, and `uv.lock` (Modify — Post-`lignax 0.3.0` PyPI Publish)

- **Type / Scope:** Meristax Release Packaging and CI Alignment.
- **Proposed Changes:** Once `lignax 0.3.0` is published on PyPI, drop `[tool.uv.sources]` in `pyproject.toml` (keeping
  `jax>=0.11.2`, `jaxlib>=0.11.2`, `lignax>=0.3.0,<0.4.0`), add `benchmarks` to Ruff lint/format in `.gitlab-ci.yml`,
  update `test:minimum-dependencies` assertions to `jax==0.11.2`, `jaxlib==0.11.2`, and `lignax==0.3.0`, and relock via
  `.devenv/profile/bin/uv lock`.

##### 7.5 `auxinax` `pyproject.toml`, `.gitlab-ci.yml`, and `src/auxinax/integrations/lignax.py` (Modify — Post-`lignax 0.3.0` and `meristax 3.0.0` PyPI Publish)

- **Type / Scope:** Auxinax Release Packaging and CI Alignment.
- **Proposed Changes:** Once `lignax 0.3.0` and `meristax 3.0.0` are published on PyPI, update `auxinax`
  `pyproject.toml` (`jax>=0.11.2`, `lignax>=0.3.0,<0.4.0` in `[dependency-groups].dev`, uncomment
  `[project.optional-dependencies].lignax` and `.meristax`), `.gitlab-ci.yml` (`MIN_JAX_VERSION="0.11.2"`), and
  `src/auxinax/integrations/lignax.py` (`ImportError` version range).

### Verification Plan

- **Upstream `lignax 0.3.0` Verification (`lignax` repository):**
  - Run `lignax` `docs/designs/03-low-precision-compute.md`'s Verification Plan in full (`ruff check`,
    `ruff format --check`, `mdformat --check`, `ty check`, clean-import check, two-pass `>= 90%` branch coverage
    `pytest`, and GPU `tests/test_compute_gpu.py` on `jax==0.11.2` and `0.12.1`).
- **Meristax Static Analysis, Formatting, API Docs, and Shard Validation (`meristax` repository):**
  - `devenv shell -- uv run ruff check src tests examples models benchmarks`
  - `devenv shell -- uv run ruff format --check src tests examples models benchmarks`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run python tests/ci_shards.py validate`
  - `devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check`
- **Meristax Offline Unit, Multi-Device, and Distribution Suites (`meristax` repository):**
  - Focused:
    `devenv shell -- uv run pytest tests/quantize/test_compute.py tests/quantize/test_quantized_checkpoints.py tests/quantize/test_peft.py tests/quantize/test_call_resolved.py tests/quantize/test_weight_plan.py tests/quantize/test_activation_quantization.py tests/quantize/test_pipeline.py tests/interop/test_onnx_quantized.py tests/interop/test_onnx_export.py tests/test_docs_snippets.py -n 0 -q`
  - Multi-device CPU:
    `XLA_FLAGS=--xla_force_host_platform_device_count=4 devenv shell -- uv run pytest tests/quantize/test_compute.py -k "sharding or shard_map" -n 0 -q`
  - Full offline suite: `devenv shell -- uv run pytest -q`
  - Distribution build check (after `lignax 0.3.0` is available on PyPI or a local wheelhouse):
    `devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -n 0 -q`
- **Meristax GPU Qualification and Benchmarks (CUDA Overlay Without Mutating `uv.lock`, `meristax` repository):**
  - Ada (`sm_89`), Hopper (`sm_90`, 4-GPU NVLink), and Blackwell (`sm_100`, cuBLAS `>= 13.2`), run across both JAX
    versions (`0.11.2` and `0.12.1`):
    `for JAX_VER in 0.11.2 0.12.1; do devenv shell -- bash -c "export LD_LIBRARY_PATH=/run/opengl-driver/lib:\$LD_LIBRARY_PATH JAX_DEFAULT_MATMUL_PRECISION=highest; uv run --with \"jax[cuda12]==${JAX_VER}\" pytest tests/quantize/test_compute_gpu.py -n 0 -q"; done`
  - Benchmark gates (`--gate fp8_amax`, conditional `--gate fp8_delayed`, and `--gate conv1x1`):
    `devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; uv run --with "jax[cuda12]==0.11.2" python benchmarks/low_precision_compute.py --gate fp8_amax --model vit_l14 --steps 50'`
- **Cross-Repo `auxinax` Integration Verification:**
  - From the `auxinax` repository (isolated environment with local editable checkouts of `lignax`, `meristax`, and
    `auxinax`):
    - `XLA_FLAGS=--xla_force_host_platform_device_count=4 pytest tests/test_convolution.py tests/integrations/test_meristax_plan.py tests/integrations/test_lignax_codec.py tests/integrations/test_dora_reference.py`
    - `python -c "import sys, auxinax; assert 'meristax' not in sys.modules and 'lignax' not in sys.modules"`
  - From the `meristax` repository root:
    - `devenv shell -- env PYTHONPATH=../auxinax/src uv run pytest tests/test_docs_snippets.py -k auxinax -n 0 -q`

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
