# Low-Precision Hardware Compute

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-17

______________________________________________________________________

## Overview

Meristax adapts [Lignax compute](#2-upstream-contract-in-lignax-030) to Equinox linear projections. It preserves the
model's weight and bias paths when the same model moves between ordinary floating-point execution, emulated
low-precision arithmetic and native kernels. The integration uses `lignax>=0.3.0,<0.4.0` and JAX 0.11.2 or later. `mxq`
denotes `meristax.quantize`, `mxft` denotes `meristax.finetune` and `mxonnx` denotes `meristax.onnx`.

- **Engineers** can start with `mxq.prepare_compute(model, lc.presets.fp8_rowwise)` after importing
  `lignax.compute as lc`. On Blackwell, evaluate `mxfp8` for 32-element scale groups or `nvfp4` for 4-bit training.
  Compare against BF16 at the real sequence lengths and validate gradients and model quality. Bind a fresh step key for
  stochastic backward products. Use `require_hardware=True` to enforce hardware capability on first trace.
- **Researchers** can merge per-family plans, leave selected products in high precision, and compare `"emulated"` and
  `"native"` backends on the same weights and keys. The provisional `mxfp4`, `nvfp4_four_over_six` and
  `nvfp4_quartet_ii` policies and the `OperandQuantizer` protocol expose experimental arithmetic. Delayed FP8 is a
  [benchmark experiment](#delayed-fp8-observation-experiment).

For executable examples see
[the quantization guide](../how-to/quantization.md#low-precision-hardware-compute-fp8-mxfp8-nvfp4). Related designs
cover [weight quantization](03-core-qat-and-qlora.md),
[activation quantization and ONNX](04-activation-quantization-and-onnx.md) and
[PTQ and adapter initialization](05-calibration-and-ptq.md). The [implementation contracts](#implementation-contracts)
document the corresponding modules.

### Conventions and Terminology

- **Three quantization paradigms in `meristax`:**

  1. *Weight storage quantization (Designs 03 and 05):* `eqx.nn.Linear(weight=QArray | FakeQuantized)` stores compressed
     or fake-quantized weights and dequantizes them to `bfloat16`/`float32` via `mxq.call_resolved` before standard
     floating-point matrix multiplications.
  1. *Fake and ONNX activation quantization (Design 04):* `ActQuantized(layer, quantizer)` and `AttentionActQuant`
     insert `QuantizeLinear`/`DequantizeLinear` boundaries for QAT, static PTQ calibration, and ONNX export.
  1. *Low-precision hardware compute (this specification):* `ComputeLinear` can execute the forward pass (`fprop`),
     input gradient (`dgrad` / `grad_lhs`), and weight gradient (`wgrad` / `grad_rhs`) directly on hardware FP8
     (`xla_fp8` -> cuBLASLt) or Blackwell block-scaled (`jax.nn.scaled_matmul` -> cuDNN) kernels, operating on either
     plain floating-point weights (`bfloat16`/`float16`/`float32`) or unpacked frozen `QArray` weights.

- **Unbatched module invariant and batched dispatch (`_apply_linear` / `_call_batched`):** Meristax models process one
  example (`(T, K)` tokens or `(C, H, W)` feature maps), and callers batch externally with `jax.vmap(model)`. Inside a
  model, `_apply_linear` normally `jax.vmap`s a 1D `eqx.nn.Linear` across each token row unless the module opts into
  batched dispatch (`wants_batched_dispatch`) so it receives the full `(T, K)` tensor in one call.

- **Recipe and execution.** A `lignax.compute.Policy` specifies the three products, optional `RHTConfig`,
  `pad_contracting`, `qarray_bwd` and `backward_from_forward`. The following settings remain outside checkpoints.

  - `backend="native", require_hardware=False` (default) requests XLA FP8 or
    [`jax.nn.scaled_matmul`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_matmul.html) with no compile-time
    hardware probes. A compatible graph may run in software. An incompatible recipe raises `ComputeCompatibilityError`.
  - `backend="native", require_hardware=True` checks a representative compiled kernel the first time a lowering family
    is needed. A missing capability raises `ComputeCompatibilityError`. This check is independent of checkpoint loading.
    Verify the actual HLO and GPU profile to confirm each selected kernel.
  - `backend="emulated", require_hardware=False` quantizes and decodes each operand before an FP32 `Precision.HIGHEST`
    reference product. Reuse keys for stochastic comparisons.
  - `vmap_axes` defaults to `"coalesce"` and also accepts `"independent"`. `shard_axes` describes manual `shard_map`
    partitions. `out_feature_axis` controls the trailing feature axis on an explicit mesh.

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
| `auxinax`  | Zero-import structural layer-kind recognition (`_auxinax_layer_kind`) in `optim/convolution.py` and `optim/dimension_numbers.py` (including generic `eqx.nn.Conv`), plus synchronized `jax>=0.11.2` and `lignax>=0.3.0,<0.4.0` in the sibling integration tests.         |

## The Problem

Weight storage, QAT and activation quantization can still execute conventional floating-point products. Routing the same
models through low-precision products introduces six constraints.

1. **Batching and memory.** Meristax models process one example at a time. Mapping a linear over individual tokens can
   create `B * T` separate padded outer products for the weight gradient. Even mapping one matrix per image can
   introduce a `(B - 1) * N * K` partial-gradient buffer. Conversely, flattening examples before computing a tensorwise
   or NVFP4 global scale couples unrelated examples. A reduction over a batch and a batch of independent gradients
   require different rules.
1. **Randomness.** Dropout keys can remain unsplit in inference mode. Quantization still needs distinct site keys for
   stochastic backward passes. Random Hadamard transforms (RHT) require paired signs on both operands and a consistent
   partition of the contracting dimension. Folding a tensor-parallel index into one operand's RHT key breaks that
   identity.
1. **Adapter semantics.** Wrappers must preserve batched projection calls, dropout, bias probes and the feature axis of
   2D tokens. DoRA needs a locally evaluated direction norm with sufficient precision. Running a separate quantized
   projection for the norm can reuse a key and distort the result.
1. **Layer discovery.** Equinox linear weights use `(out, in)`. An unrecognized matrix may inherit generic `(in, out)`
   assumptions in an optimizer. Inheriting from `eqx.nn.Linear` can also route compute weights into code that reads them
   directly and bypasses the selected policy.
1. **Persistence and export.** Checkpoints, feature cache digests and adapter deltas need portable identities. A compute
   policy can change outputs while using the same array values. Existing ONNX profiles cannot represent active compute
   layers.
1. **Backend and shape sensitivity.** JAX 0.11.1 had a batched `scaled_matmul` failure. Some earlier XLA paths dropped
   the peer operand's FP8 cast on single-row products. Even correctly lowered kernels can lose to BF16 at some shapes.
   The [GPU experiments](#8-empirical-hardware-benchmark-gates-and-measured-outcomes) distinguish model-level
   performance from arithmetic support.

______________________________________________________________________

## Goals

- **Hardware-native low-precision execution with zero eager `lignax` import:** Ship flat standalone `ComputeLinear` in
  `meristax.core.layers` preserving exact `.weight`/`.bias` PyTree paths, shapes, uniform block `PyTreeDef`, and
  `model_signature` with `eqx.nn.Linear`, while keeping `import meristax` and pure-float paths free of `lignax`.
- **Efficient `jax.vmap` with independent forward scales.** Support Lignax’s runtime choices
  `vmap_axes="coalesce" | "independent"`, coalescing of eligible forward and backward products, per-example outer scale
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
  wrappers and `DoRALinear` (bias-free native `ComputeLinear` projection + locally rematerialized FP32 `_direction_norm`
  accumulation), keep pure-float PEFT HLO and dropout PRNG unchanged, preserve bidirectional order-invariance (failing
  closed on `OrthogonalLinear`), and bypass `ComputeLinear` GEMMs in `MaskedKeyAttention`'s zero-input probe.
- **Portable compute checkpoints and zero-import `auxinax` alignment:** Persist deduplicated hardware-agnostic
  `config.json["quantization"]["compute"]` with `compute: bool = True` on `load_weights`/`from_pretrained`
  (zero-`lignax` `compute=False` verification on float payloads), add zero-import `_auxinax_layer_kind` recognition in
  `auxinax.optim`, and unify `jax>=0.11.2`.
- **Benchmark boundaries.** Measure the cost of delayed FP8 and channels-first pointwise convolutions separately from
  the supported `ComputeLinear` path. Record comparisons against the same BF16 workload, input shapes, compiler and GPU.

## Non-Goals

- **Attention score and value products.** `ComputeLinear` only changes the selected linear projections.
  `with_attention_implementation(model, "cudnn")` still controls the attention implementation.
- **Convolutions.** Spatial, grouped, transposed and pointwise convolutions remain with their current implementations.
  The benchmark-only channels-first `1x1` conversion measured slower than cuDNN in the
  [historical comparisons](#8-empirical-hardware-benchmark-gates-and-measured-outcomes).
- **Implicit backend changes.** Callers choose `backend` and `require_hardware`.
- **Direct ONNX export or incompatible wrappers.** Use `mxq.strip_compute(model)` before changing weight or activation
  quantization, fitting PTQ or QLoRA initializers, merging multiple models, applying `OrthogonalLinear` or exporting.
  Stripping preserves frozen `QArray` weights. ONNX support depends on the underlying encoding.
- **Public delayed scaling.** Neither the policy registry nor the compute checkpoint stores observation history.

## Open Questions

- **Delayed FP8.** Does collecting real input, weight and output-gradient maxima still improve throughput on
  representative training runs once retries, distributed agreement, clipping and checkpoint recovery are included? The
  earlier [GPU measurements](#8-empirical-hardware-benchmark-gates-and-measured-outcomes) motivated the current
  experiment. Timing alone cannot establish training quality.
- **Explicit sharding.** CUDA `auto_axes` with `jax.nn.scaled_matmul` passed B200 forward and reverse-mode checks on JAX
  0.11.2 and 0.12.1 for MXFP8 and NVFP4. Recheck the CPU Shardy custom-call limitation when JAX changes. Use
  `eqx.filter_jit(eqx.filter_value_and_grad(...))` for the combined transformation.

## Critical User Journeys (CUJs)

### CUJ 1: Train a ViT with Auxinax

- **Given** a BF16 model such as `dinov2_vitl14_reg` with 261 tokens at 224 px, select `fp8_rowwise` on a qualifying Ada
  or Hopper device or test `mxfp8` and `nvfp4` on Blackwell. Keep a BF16 baseline.
- **When** preparing the model, use `mxq.prepare_compute(model, policy, backend="native", require_hardware=True)` before
  `mxft.prepare_finetune`. In `make_finetune_update_step` use `pass_quantization_key=True`. Bind
  `mxq.bind_compute_keys(model, quantization_key)` in the loss outside `jax.vmap`, including under `inference=True` and
  activation checkpointing.
- **Then** eligible shared-weight products coalesce the mapped rows. Outer scales for the forward and input gradient
  remain per example. A reduced weight gradient can pad its combined `B * T` dimension once. Check sharding, compiler
  temporaries and throughput on the intended mesh. Auxinax sees ordinary trainable float leaves and the Equinox weight
  layout. `mxq.strip_compute` restores the plain linear projections.

### CUJ 2: Serve a checkpoint with frozen weights

- **Given** a checkpoint author who combines `lignax.presets.nvfp4_2d` with `lc.presets.nvfp4`, prepare unpacked weights
  before `save_model`. For 1D MXFP8 weights, set `dataclasses.replace(lc.presets.mxfp8, qarray_bwd="dequantize_hp")`
  when planning. Compatibility checks include backward products, even for serving.
- **When** a serving engineer calls `meristax.from_pretrained(source)`, the default `compute=True` restores the policy.
  Set `mxq.with_compute_backend(model, require_hardware=True)` for a native capability check at first trace or
  `mxq.with_compute_backend(model, "emulated")` to run the reference path.
- **Then** ordinary inference with built-in policies needs no random key. Call the model directly if every quantized
  weight belongs to a compute layer. Use `mxq.call_resolved` for a mix with ordinary quantized leaves. Loading with
  `compute=False` preserves the stored weight representation while bypassing the compute policy. See
  [the complete example](../how-to/quantization.md#frozen-qarray-serving-and-native-qlora--qdora).

### CUJ 3: Train QLoRA and QDoRA

- **Given** a compatible frozen backbone, apply a supported adapter before or after `mxq.prepare_compute`. Run
  `mxq.apply_loftq` or `mxq.apply_cloq` before compute preparation when using either initializer.
- **When** training, differentiate the adapter leaves and bind fresh compute keys for stochastic products. The token
  projection runs through the selected backend. DoRA uses a separate, bias-free projection and
  [factored norms](#5-peft-composition-native-bias-free-doralinear-and-composition-matrix).
- **Then** verify equivalent wrapped trees and adapter gradients for both orders. Deltas remain tied to the quantized
  base through `ModelLineage.quantization_fingerprint`. Folding an adapter into a frozen `QArray` requires a separate
  weight transformation.

### CUJ 4: Compare experimental policies

- **Given** candidate attention and MLP policies, select layers independently with `mxq.compute_plan`. Leave sensitive
  projections in BF16. Use `policy.with_high_precision(grad_rhs=True)` for a high-precision weight-gradient control or
  implement a custom `OperandQuantizer`.
- **When** inspecting candidates, pass a policy to `mxq.explain_compute` for matched and skipped layers. Merge plans
  with `mxq.ComputePlan.merge(attn_plan, mlp_plan)` and inspect the resulting entries with
  `mxq.explain_compute(model, plan, sample_tokens=261)`. An explicit plan retains incompatible entries and exposes the
  reasons.
- **Then** compare outputs, gradients, resource use and quality with matched weights and keys. The emulated path
  supplies a portable FP32 product over decoded operands. Rounding, fused scaling and accumulation can differ across
  kernels. Check operand grids independently. Saving unsupported custom quantizers raises `TypeError` and directs the
  caller to `mxq.strip_compute`.

### CUJ 5: Validate portability before deployment

- **Given** a CPU CI job with JAX 0.11.2 or newer and four virtual devices, check pure floating-point imports,
  serialization, emulation, symbolic batch dimensions and sharded gradients.
- **When** targeting a GPU, inspect `mxq.explain_compute(..., capabilities=target_caps)` in advance. Use
  `backend="native", require_hardware=True` at deployment. Check single-row FP8 rounding and benchmark the actual
  products.
- **Then** unsupported block-scaled recipes on CPU, Ada or Hopper raise `ComputeCompatibilityError` with device and
  layer geometry. Validate the planned backend, compiled kernels and end-to-end results independently.

______________________________________________________________________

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
        CSer["_compute_serialization.py (compute manifest, fingerprint, header & QArray checks)"]
        Ser["serialization.py (save_model, load_weights, from_pretrained, inspect_checkpoint)"]
        FT["finetune/ (_BatchedPEFTMixin, DoRALinear, selectors, surgery, heads, merging)"]
        Onnx["onnx/ (zero-lignax-import OnnxProfileIssue guard)"]
        QComp["quantize/_compute.py (compute_plan, explain/prepare/strip, with_compute_backend)"]
        QRes["quantize/_resolve.py (call_resolved key forwarding)"]

        CoreC --> CoreQ
        CoreC -. "lazy inside construction and calls" .-> LC3
        Ser --> CSer
        CSer --> CoreQ
        CSer --> CoreC
        CSer -. "lazy on policy load or QArray checks" .-> LC0
        FT --> CoreQ
        FT --> Apply
        Onnx --> CoreQ
        QComp --> CoreC
        QComp --> CoreQ
        QComp -. "lazy inside plan/explain" .-> LC1
        QRes --> CoreQ
        QRes --> Apply
    end

    subgraph Auxinax["auxinax 3.0.0 (jax>=0.11.2, optax only)"]
        AxOpt["optim/convolution.py & dimension_numbers.py (zero-meristax/lignax-import _auxinax_layer_kind)"]
    end
```

- **Zero eager `lignax` imports:** `import meristax`, pure-float `meristax.core`, pure-float `meristax.serialization`
  (including `compute=False` on float compute checkpoints), and pure-float `meristax.onnx` load zero `lignax` modules.
  `ComputeLinear` imports `lignax.compute` lazily when validating policies and executing products.
- **Meristax import boundaries.** `serialization`, `_compute_serialization`, `finetune`, `onnx` and `utils` share
  `meristax.core` helpers and never import `meristax.quantize`. Explicitly importing `meristax.quantize` imports
  `lignax`. Its `_compute.py` reuses `_report.py` and `_plan.py` for reports and selection.
- **Zero `meristax`/`lignax` imports in `auxinax`:** `auxinax.optim` inspects `_auxinax_layer_kind` via `getattr` only,
  keeping `import auxinax` strictly on `jax` and `optax`.

### 2. Upstream Contract in `lignax 0.3.0`

The mathematical description and supported layouts live in Lignax `docs/designs/03-low-precision-compute.md` and
`src/lignax/compute/EGM.md`. Meristax relies on the following behavior.

- **FP8 formats.** `fp8_rowwise` uses E4M3 in all three products. `fp8_tensorwise` uses E4M3 for the forward operands
  and E5M2 for incoming gradients. `mxfp8` uses E4M3 in every product with a shared power-of-two scale per 32 values.
  Use `mxfp8_hybrid` for E5M2 incoming gradients when within-block range dominates precision. The two MXFP8 presets
  share a forward grid. Compute rounds MX scales up when necessary to cover the block maximum. Storage presets retain
  the exponent-difference floor convention.
- **FP4 training.** `nvfp4` uses 16-element activation groups and 16×16 weight tiles. It stochastically rounds incoming
  derivatives and applies a paired 16-point Hadamard transform for `wgrad`. Its signs depend on the step key.
  `nvfp4_four_over_six` adapts each block scale. `nvfp4_quartet_ii` uses 1D Four Over Six forward casts. Its backward
  products transpose the decoded forward operands and requantize with paired 128-point transforms and MS-EDEN.
  `backward_from_forward=True` requires deterministic forward casts. Compatible activation codes and lane scales can be
  cached. Otherwise the cast is replayed per lane, and weights replay from the original parameter reference.
- **Batching and differentiation.** `vmap_axes="coalesce"` combines eligible mapped inputs with shared, unmapped weights
  and key. For `grad` of an aggregate loss, combining the token and example axes avoids materializing a `(B, N, K)` FP32
  weight-gradient array. `vmap(grad(...))` returns per-example gradients by request. Unmapped weights and per-lane scale
  handling preserve the forward and input-gradient quantization domains. The aggregate weight-gradient grid can depend
  on the batch. A free axis that uses 2D blocks is padded per example before coalescing. A mapped key requires
  `vmap_axes="independent"`.
- **Frozen weights.** The stored encoding determines the forward operand. A tensor scale or square 2D tile can transpose
  directly for a compatible `dgrad`. For 1D-block or per-channel weights, `qarray_bwd="dequantize_hp"` selects a
  high-precision product when transposition would otherwise fail. Resolve this before applying rotations. An active
  rotated product cannot consume a frozen operand.
- **JAX transforms.** The Lignax primitives propagate manual-axis variation through transpose rules for
  `shard_map(..., check_vma=True)`. Reverse-mode AD supports checkpointing and `lax.scan`. Direct `jax.jvp` and `jacfwd`
  raise `TypeError` and second-order gradients raise `NotImplementedError`. FP8 casts use `optimization_barrier` for
  symbolic or one-row free axes where older XLA releases could elide rounding. JAX 0.11.2 is the minimum tested release
  for mapped `scaled_matmul`.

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
  - `compute_plan(model, policy, ...)` owns `target`, `tagger`, `backend`, `min_in_features=256`,
    `min_out_features=256`, `include_head=False` and `include_embeddings=False`. It descends into supported PEFT bases,
    checks geometry and `QArray` compatibility with a 128-token sample and returns sorted sites. Repeated floating-point
    signatures share one explanation within that call. Frozen encodings are checked individually. An empty selection
    raises `ValueError`. Combine plans with `ComputePlan.merge(..., conflict="error" | "override")`.

  - `strip_compute` restores a standard vector projection. A scalar input or output, an overridden `__call__` or
    modified dataclass fields would lose information on conversion. Report these layers as `unsupported_linear` during
    selection. Reject them when inspecting or applying an explicit plan and in `ComputeLinear.from_linear`.

  - `explain_compute(model, policy, sample_tokens=...)` uses the default filters and reports rejected paths, including
    an empty selection. `explain_compute(model, plan, ...)` instead retains every supplied site in `matched` and leaves
    `skipped` empty. Review `explanations[path]["compatible"]`, `errors` and the summary before applying the plan. Each
    product reports `lowering`, `contracting_pad` and `misaligned_axes` (`contracting`, `batch`, `lhs_free` or
    `rhs_free` in that product's canonical coordinates). Check the actual sample length when changing image size,
    context length, backend or mesh. Supply `capabilities=lc.capabilities()` for device checks. Without this argument
    the report uses no GPU probes.

  - `prepare_compute(model, policy_or_plan, ...)` builds a default plan for a bare policy. For an explicit plan it
    resolves the supplied paths, shapes and storage kinds without reselecting sites. It installs `ComputeLinear`
    zero-copy. `shard_axes` and `out_feature_axis` accept constants or `(path, layer) -> value` callbacks.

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
    adapter branches and scales the last axis of batched linear outputs in `ScaleShiftWrapper` even when its
    `ScaleShift` has `axis="channel"`.
  - Task heads (`_BatchedQuantHeadMixin`) likewise activate batched dispatch when `has_compute_layers(self)` is true,
    and `MaskedKeyAttention._project_qkv` substitutes a lightweight `_ZeroProbeLinear` at compute leaves (and
    `_reads_base_weight` wrappers over compute layers) when evaluating its all-zero bias-offset probe — running zero
    `ComputeLinear` GEMMs or `DoRALinear` dequantizations.

- **Native bias-free `DoRALinear` QDoRA:**

  - Runs the dominant $O(B \cdot T \cdot N \cdot K)$ token projection natively through `self.base.without_bias()(x)`
    with zero new PyTree leaves.
  - Evaluates `_direction_norm` with at least FP32 accumulation. The cross term multiplies the decoded weight by
    `lora_A.T` at their promoted precision. Preserve the decoded grid and any wider adapter entries. Use the highest
    matmul precision for the low-rank direction and norm products, as in [QDoRA norms](03-core-qat-and-qlora.md). Near
    cancellation or unsafe squared norms trigger direct recomputation in bounded row tiles. For frozen `QArray` weights,
    `norm_impl="dense"` is rejected. A local `jax.checkpoint` decodes the frozen weight and saves named `(N,)` and
    `(N, r)` intermediates. A compiler memory test checks that temporary storage grows more slowly than retaining every
    decoded matrix. Measure peak allocation separately.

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

This abbreviated example omits the detailed operand descriptors and hashes. The weight and activation sections are
optional and any targets must satisfy the
[composition rules](#5-peft-composition-native-bias-free-doralinear-and-composition-matrix).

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
        "blocks.0.blocks.0.attn.qkv": { "kind": "linear", "policy": "p0" },
        "blocks.0.blocks.0.mlp.fc1": { "kind": "linear", "policy": "p0" }
      }
    },
    "fingerprint": "sha256:..."
  }
}
```

- **Nested policy versions.** The outer compute manifest remains version 1. Its policies contain explicit per-operand
  descriptors. A version 1 policy casts the backward operands independently, so earlier MXFP8 descriptors retain E5M2
  incoming gradients and earlier Quartet-style policies retain their original backward semantics. Version 2 records
  `backward_from_forward=true` for the new `nvfp4_quartet_ii` policy. New all-E4M3 `mxfp8` and hybrid `mxfp8_hybrid`
  descriptors remain distinguishable without a name lookup. Persist the descriptor and compare its fingerprint when
  reusing model features or training state.
- **Portable validation.** Runtime fields (`backend`, `require_hardware`, `shard_axes`, `out_feature_axis`, `vmap_axes`,
  `quant_key`) stay local. `clear_compute_keys` strips bound keys before serialization and matching. The loader checks
  the sizes and references of the policy and entry tables first. With `compute=True`, it then calls `Policy.from_dict`
  on each descriptor. The combined fingerprint and shard headers (limits, dtype, shape, activation collisions) are
  checked before reading tensor payloads. `compute=False` and inspection without a compute template skip policy
  construction and avoid importing `lignax` when both `"weights"` and `"activations"` are absent.
- **Fail-closed custom quantizers; serializable `Provisional` presets:** Non-serializable custom `OperandQuantizer`s
  raise `TypeError` on `save_model` (directing callers to `strip_compute`); built-in `Provisional` presets (`mxfp4`,
  `nvfp4_four_over_six`, `nvfp4_quartet_ii`) serialize so experimental checkpoints persist.

#### 6.2 Load Matrix (`load_weights` and `from_pretrained` With `compute: bool = True`)

Reconstructed `ComputeLinear` layers default to `backend="native", require_hardware=False` (zero load-time probes;
callers chain `mxq.with_compute_backend(model, ...)` for `require_hardware=True`, `"emulated"`, or sharding):

| Template supplied                                    | Checkpoint `"compute"`                    | `compute=` | Resulting model & validation                                                                                                                                                                                                                                                                     |
| ---------------------------------------------------- | ----------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Unwrapped float (`from_pretrained` / `load_weights`) | Present                                   | `True`     | Reconstructs `ComputeLinear(backend="native", require_hardware=False)` (zero probes at load time), loads float or `QArray` weights, and validates `QArray`-vs-`Policy` compatibility post-Pass B.                                                                                                |
| Unwrapped float                                      | Present                                   | `False`    | Checks the manifest and headers but skips policy construction. Loads `eqx.nn.Linear(weight=QArray)` for a quantized linear weight.                                                                                                                                                               |
| Pre-prepared compute template                        | Present                                   | `False`    | Checks the manifest and headers. Preserves template `ComputeLinear` layers and runtime settings and checks `QArray` compatibility after loading the weight manifest.                                                                                                                             |
| Pre-prepared compute template                        | Absent (float or Design 03 `QArray` ckpt) | Any        | Preserves template's `ComputeLinear` modules and runtime settings (validating `QArray` encoding compatibility post-Pass B when `"weights"` present).                                                                                                                                             |
| Pre-prepared compute template                        | Present                                   | `True`     | Enforces per-path `Policy` equality on matched paths (under `strict=True`, compute path sets must match after `ignore_mismatched_head`; under `strict=False`, extra/missing paths are skipped) while preserving the template's runtime fields and validating `QArray` compatibility post-Pass B. |

`CheckpointInfo` exposes `compute_layer_count` and `compute_policy_count` even when policy construction is skipped. When
the resulting template has compute layers, `dtype=` must be one of `bfloat16`, `float16` or `float32`. The loader checks
this before reading tensor payloads. `render_model_card` generates direct `model(x)` or `call_resolved` /
`bind_compute_keys` Hub snippets without importing `lignax` ([src/meristax/EGM.md](../../src/meristax/EGM.md)).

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

[GPU workload profiling](../dev/gpu-workloads.md#low-precision-hardware-compute-ada-hopper-blackwell) gives the commands
for [the current harness](../../benchmarks/low_precision_compute.py). Use synthetic BF16 workloads and record the
device, JAX and CUDA library versions, input shape, selected projections, warmup count, median, interquartile range and
speed relative to BF16. The defaults interleave 50 synchronized steps per arm after 10 warmups, alternating order.
Compilation and validation are outside the timed interval. Record compiled memory and GPU peak memory separately.
Forward logits and scalar training losses must be finite.

The original comparisons below use JAX 0.12.1 on Ada RTX 4080, Hopper H100 and Blackwell B200 (the CUDA 13 runs used
`nvidia-cublas==13.11.0.59`). They predate the current observation, key handling and validation checks. Each group uses
its own BF16 and current-scaling baselines. Ratios divide that group's BF16 median by the corresponding candidate
median. These comparisons measure latency. Assess training quality on separate, independently optimized trajectories.

#### Pointwise convolutions on ConvNeXt

The benchmark-only conversion replaces 72 eligible ungrouped `1x1` convolutions with an axis move, a linear projection
and an axis move back. Base and Large have 88,591,464 and 197,767,336 parameters at 224 px. `forward_backward` includes
an AdamW update. Current comparisons use independent optimizer states and fresh stochastic keys per step and site. The
earlier training loop captured the key and could allow constant folding. The earlier MXFP8 policy corresponds to
`mxfp8_hybrid`.

| GPU (`sm`)      | Model (`224px`)           | Mode    | BF16 (ms) | `fp8_rowwise` (ms, vs BF16) | `mxfp8_hybrid` (ms, vs BF16) | `nvfp4` (ms, vs BF16) | Verdict |
| --------------- | ------------------------- | ------- | --------: | --------------------------: | ---------------------------: | --------------------: | ------- |
| RTX 4080 (`89`) | `convnext_base` (`B=32`)  | fwd     |    16.243 |           18.584 (`0.874x`) |                            — |                     — | FAIL    |
| RTX 4080 (`89`) | `convnext_base` (`B=32`)  | fwd+bwd |    64.841 |           99.469 (`0.652x`) |                            — |                     — | FAIL    |
| H100 (`90`)     | `convnext_base` (`B=64`)  | fwd     |     7.421 |           13.140 (`0.565x`) |                            — |                     — | FAIL    |
| H100 (`90`)     | `convnext_base` (`B=64`)  | fwd+bwd |    35.618 |           70.918 (`0.502x`) |                            — |                     — | FAIL    |
| H100 (`90`)     | `convnext_large` (`B=64`) | fwd     |    12.718 |           18.314 (`0.694x`) |                            — |                     — | FAIL    |
| H100 (`90`)     | `convnext_large` (`B=64`) | fwd+bwd |    53.860 |          104.365 (`0.516x`) |                            — |                     — | FAIL    |
| B200 (`100`)    | `convnext_base` (`B=64`)  | fwd     |     5.276 |            7.878 (`0.670x`) |             8.548 (`0.617x`) |     11.052 (`0.477x`) | FAIL    |
| B200 (`100`)    | `convnext_base` (`B=64`)  | fwd+bwd |    23.214 |           37.952 (`0.612x`) |            46.067 (`0.504x`) |     69.067 (`0.336x`) | FAIL    |
| B200 (`100`)    | `convnext_large` (`B=64`) | fwd     |     8.041 |           11.232 (`0.716x`) |            12.496 (`0.643x`) |     15.725 (`0.511x`) | FAIL    |
| B200 (`100`)    | `convnext_large` (`B=64`) | fwd+bwd |    32.884 |           47.028 (`0.699x`) |            67.951 (`0.484x`) |     95.528 (`0.344x`) | FAIL    |

These channels-first conversions were slower than BF16 cuDNN in the measured configurations. The production planner
still selects linear projections only.

#### Current, fixed and delayed tensorwise FP8 on ViTs

The `vit_l14` workload is `dinov2_vitl14_reg(pretrained=False, num_classes=1000)` with 24 blocks, 304,258,024 parameters
at 224 px and 96 selected projections. Its sequences have 261 tokens at 224 px or 1374 at 518 px, including the class
and four register tokens. The historical `vit_7b` CLI name denotes a separate ViT with 40 blocks, width 4096, 32 heads,
patch size 14, MLP ratio four and per-block rematerialization. It has 8,062,784,488 parameters and 160 selected
projections at 224 px. Both use cuDNN attention.

Today each gate interleaves three arms on a **shared donated AdamW trajectory** to bound memory. The inputs and labels
are synthetic. `fp8_amax` fixes scales to one, changing rounding and eliminating current-scale reductions. The timing
difference includes other compilation and kernel changes. The harness reports a pass when the step time decreases by at
least 5% relative to current FP8.

| GPU (`sm`)   | Model & Shape                    | BF16 (ms) | Current FP8 (ms, vs BF16) | Fixed-Scale FP8 (ms, vs BF16) | Savings vs current | Verdict |
| ------------ | -------------------------------- | --------: | ------------------------: | ----------------------------: | -----------------: | ------- |
| H100 (`90`)  | `vit_l14` `224px` (`B=64`)       |    99.195 |        114.221 (`0.868x`) |             92.107 (`1.077x`) |             19.36% | PASS    |
| H100 (`90`)  | `vit_7b` `224px` (`B=16`, remat) |   488.224 |        444.390 (`1.099x`) |            370.972 (`1.316x`) |             16.52% | PASS    |
| B200 (`100`) | `vit_l14` `224px` (`B=64`)       |    59.649 |         68.790 (`0.867x`) |             49.659 (`1.201x`) |             27.81% | PASS    |
| B200 (`100`) | `vit_l14` `518px` (`B=64`)       |   305.905 |        327.567 (`0.934x`) |            254.487 (`1.202x`) |             22.31% | PASS    |
| B200 (`100`) | `vit_7b` `224px` (`B=16`, remat) |   254.645 |        241.336 (`1.055x`) |            175.328 (`1.452x`) |             27.35% | PASS    |

For `fp8_delayed`, a pass also requires lower latency than BF16. Both FP8 arms combine the mapped examples before
casting, producing one X, W and dY scale per projection. This is a benchmark-specific current-scale control. The
ordinary `vmap` policy preserves per-example scales in the forward and dX products. Calibration uses the shared current
scales and requires a positive finite maximum for every operand. Only the delayed candidate keeps history, with 16
samples per operand, one update per invocation of that arm and a margin of one power of two. It retains the previous
reference through an all-zero history. Missing observations, nonfinite peaks or clipping in the delayed arm invalidate
the comparison. The timed current-scale arm discards per-step peaks after calibration.

The earlier prototype below initialized history and scales to one. Its current arm used per-example X and dY scales
while delayed scaling pooled examples. This changes rounding and the cost of the reductions, so the results cannot
isolate the benefit of updating scales later. The savings column uses `100 × (current − candidate) / current`.

| GPU (`sm`)   | Model & Shape              | BF16 (ms) | Current FP8 (ms, vs BF16) | Delayed FP8 (ms, vs BF16) | Savings vs current | Verdict |
| ------------ | -------------------------- | --------: | ------------------------: | ------------------------: | -----------------: | ------- |
| B200 (`100`) | `vit_l14` `224px` (`B=64`) |    60.117 |         69.594 (`0.864x`) |         56.208 (`1.070x`) |             19.23% | PASS    |
| B200 (`100`) | `vit_l14` `518px` (`B=64`) |   306.891 |        329.544 (`0.931x`) |        287.144 (`1.069x`) |             12.87% | PASS    |
| H100 (`90`)  | `vit_l14` `518px` (`B=32`) |   273.893 |        295.612 (`0.927x`) |        262.232 (`1.044x`) |             11.29% | PASS    |
| H100 (`90`)  | `vit_l14` `224px` (`B=64`) |    99.696 |        115.244 (`0.865x`) |        100.182 (`0.995x`) |             13.07% | FAIL    |

Three historical comparisons beat both thresholds. The 224 px H100 result was slower than BF16. Repeat the measurements
with matching scale granularity and check quality on independent trajectories before considering a public
delayed-scaling policy.

The shared-batch ViT-L/14 benchmark covered all 96 projections on an RTX 4080, with 224 px inputs, batch 16, ten warmups
and 50 interleaved steps per arm. The table shows median latency in milliseconds with interquartile range in
parentheses. Both runs completed with finite observations. Neither reached the required 5% gain over current scaling.

| JAX    |            BF16 |     Current FP8 |     Delayed FP8 | Savings vs current |
| ------ | --------------: | --------------: | --------------: | -----------------: |
| 0.11.2 | 125.326 (0.577) | 122.885 (0.586) | 121.384 (0.699) |              1.22% |
| 0.12.1 | 120.372 (0.501) | 121.976 (0.865) | 120.124 (0.406) |              1.52% |

CUDA issued an autotuning timing warning on the 0.11.2 run. The harness times synchronized calls with a host clock. The
arms share donated parameters and optimizer state to bound memory, so compare latency only. Use separate trajectories
for convergence.

On 18 December 2026 the same shared-batch gate ran on one GPU per node with batch 64, 224 px inputs, ten warmups and 50
timed steps per arm. The nodes used CUDA 13 JAX wheels and driver 580.196.07. Other GPUs on each node ran independent
checks. These are within-node timings with the same scale granularity on both FP8 paths.

| GPU  | JAX    |       BF16 (ms) | Current FP8 (ms) | Delayed FP8 (ms) | Savings vs current |
| ---- | ------ | --------------: | ---------------: | ---------------: | -----------------: |
| H100 | 0.11.2 | 101.439 (0.852) |  119.688 (0.968) |  121.023 (1.294) |             −1.12% |
| B200 | 0.12.1 |  60.113 (1.262) |   70.692 (0.842) |   64.547 (1.431) |              8.69% |

Both failed the combined criterion. The B200 delayed path improved on current scaling but still took 4.434 ms longer
than BF16. Keep delayed scaling experimental and check the independent training control below before drawing any
conclusion about quality.

The 518 px measurements below use the same shared scale rule on **both** FP8 paths, 1,374 tokens per image and all 96
projections. They were run on individual GPUs on 18 December 2026 with CUDA 13, cuBLAS 13.11.0.59, driver 580.196.07,
ten warmups and 50 alternating steps per arm. Each time is the median in milliseconds with interquartile range in
parentheses. Peak is the live high-water mark of the JAX allocator for the entire three-arm process, including
initialization and compilation. It cannot establish the memory cost of any one arm.

| GPU  | JAX    | Batch |       BF16 (ms) | Current FP8 (ms) | Delayed FP8 (ms) | Savings vs current | Peak (GiB) |
| ---- | ------ | ----: | --------------: | ---------------: | ---------------: | -----------------: | ---------: |
| H100 | 0.11.2 |    32 | 278.315 (4.573) |  315.300 (0.688) |  309.459 (0.595) |              1.85% |      54.31 |
| B200 | 0.11.2 |    64 | 320.997 (1.590) |  328.002 (1.637) |  329.363 (2.817) |             −0.41% |     118.66 |
| B200 | 0.12.1 |    64 | 305.546 (2.944) |  341.220 (3.993) |  316.120 (2.796) |              7.36% |     111.71 |

None beat BF16. The B200 runs used different JAX versions and allocator settings. Compare the three policies within each
row. These timings do not predict time to a validation score.

Use the [benchmark driver](../../benchmarks/low_precision_compute.py) with the matching Lignax checkout. A run on an 80
GB H100 with GPU preallocation off failed to allocate a 46.91 GiB buffer. On dedicated GPUs the 0.11.2 runs used a
preallocated pool of 92% and completed. This is a reproduction setting for an otherwise empty device. Leave room for
other processes when choosing a pool size.

```bash
export PYTHONPATH="$PWD/../lignax/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_COMPILATION_CACHE=false
XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.92 \
  python benchmarks/low_precision_compute.py --gate fp8_delayed --model vit_l14 \
  --img-size 518 --batch-size 32 --warmup 10 --steps 50
```

For B200 set `--batch-size 64`. The 0.12.1 B200 run used `XLA_PYTHON_CLIENT_PREALLOCATE=false` and left
`XLA_CLIENT_MEM_FRACTION` unset.

A smaller RTX 4080 smoke test exercised the shared-batch observer with eight projections on a two-block ViT (64 px,
batch 8, patch 16, width 256, four heads). On JAX 0.11.2 and 0.12.1 it completed two warmups and six timed steps per arm
with finite observations. Both delayed runs were slower than BF16. CUDA reported timing warnings, so use this as a
functional check only.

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
  `_compute_serialization.py` with deduplicated policies and a pure-stdlib `_ComputeManifest.fingerprint()` preserves
  zero-`lignax` `compute=False` loading and byte-identical Designs 03–05 fingerprints.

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
- **Reason for Rejection:** The projection through `without_bias()(x)` and the locally checkpointed `_factored_norm`
  isolate norm computation from quantized projection arithmetic without adding a persistent buffer. Measure temporary
  memory across depths and test cancellation in the direction norm.

### Alternative I: Unconditional `xla_fp8` Barriers or Fixed-Rank Static `NamedSharding`

- **Pros:** Simpler lowering or sharding plumbing.
- **Cons:** Unconditional barriers regress RTX 4080 `fp8_rowwise` latency by 6–10%; fixed-rank sharding breaks 1D/2D/3D
  call sites and cluster portability.
- **Reason for Rejection:** Shape-gated barriers and dynamic right-padded `out_feature_axis` avoid both regressions.

## Risks & Mitigations

| Risk                          | Impact                                                                                                        | Mitigation                                                                                                                                                                                                                                                  |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Concurrent cuBLAS kernels     | NVIDIA documented incorrect results for some algorithm 66 launches sharing Tensor Memory on SM 10.x and 11.x. | Review [NVIDIA's patch notes](https://docs.nvidia.com/cuda/archive/13.4.3/cublas-patch-release-notes/index.html) for the specific 13.2.2 fix and later issues. Use a recent patched stack. Record library versions independently of JAX's capability probe. |
| JAX internal API changes      | The batcher, transpose and VMA rules depend on JAX internals.                                                 | Isolate primitive registrations in Lignax and check both supported JAX versions. Compare with `vmap_axes="independent"` where appropriate.                                                                                                                  |
| Compilation and autotuning    | Distinct `(M, K, N)` values can compile separate GPU kernels.                                                 | Bucket variable-resolution inputs and verify common shapes with `explain_compute`.                                                                                                                                                                          |
| Incomplete tiles              | Per-example free-axis padding and whole-product contracting padding have different costs.                     | Inspect per-product axes and compare aggregate training on actual token counts. A planning report describes one sample geometry.                                                                                                                            |
| Untrusted checkpoint metadata | Invalid paths, unsupported policies or oversized tables can fail at load.                                     | Bound the policy tables before reconstructing policies. Validate fingerprints and headers before loading tensors.                                                                                                                                           |
| Version skew                  | Preset names and fixed-seed draws can change between releases.                                                | Store policy descriptors, test round trips and record JAX, Lignax, Meristax and Auxinax versions with experiment results.                                                                                                                                   |

______________________________________________________________________

## Non-Functional Requirements

- **Imports and checkpoints.** Keep Lignax out of Meristax's pure floating-point import path. A float payload loaded
  with `compute=False` needs no Lignax policy deserialization. Verify `strip_compute` shares the original leaves and
  that key binding, runtime backends and mesh choices stay out of the checkpoint.
- **Performance.** In [the GPU tests](../../tests/quantize/test_compute_gpu.py), compare coalesced and independent
  compiler temporary bytes for four residual MLP blocks of width 1024 at `(B,T)=(16,64)`. For QDoRA at width 1024,
  increasing depth from two to eight blocks must add less than half the bytes of 12 decoded BF16 weight matrices. These
  are compiler estimates of temporary storage. Measure resident model memory and peak GPU allocation separately. Check
  cold compilation, forward and full-step throughput on a dedicated device.
- **Numerics.** Compare finite losses and each weight-gradient norm in the residual stack with matched input, key,
  accumulation and operand formats. The native/emulated tests bound relative gradient error at 5% for FP8 and MXFP8 and
  15% for the stochastic FP4 recipes. Exact operand-grid tests live in Lignax. Exercise single-row casts, prime token
  counts and reverse-mode rematerialization. Test both sharding directions and explicit collectives. The
  [shared FP8 test](../../tests/quantize/_compute_sharding.py) uses 1×2, 2×2 or 2×4 meshes. It checks both column- and
  row-parallel gradients against the single-device run. The relative error bounds are 5% for automatic and explicit
  sharding, and 10% for manual `shard_map` where local maxima can change the quantization grid.
- **Maintenance.** Reuse Lignax's policy checks, casting primitives and sharding rules. Keep one Equinox adapter and one
  planning traversal. Prefer independently computed oracles and multi-library integration tests for new recipes, with
  targeted coverage for historical numerical failures.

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
- **Papers and reference implementations**
  - Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433),
    [Transformer Engine recipes](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py)
    and
    [TorchAO rowwise FP8](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/float8/config.py#L127-L160).
  - Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537),
    [OCP MX 1.1, section 6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf)
    and the
    [JAX scaled product implementation](https://github.com/jax-ml/jax/blob/2fee902bd0f9fb59e281783b61b9c36d6f03e54f/jax/_src/cudnn/scaled_matmul_stablehlo.py#L814-L822).
  - NVIDIA, [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149) and
    [Transformer Engine's NVFP4 recipe](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py).
  - Cook et al., [Four Over Six](https://arxiv.org/abs/2512.02010) and
    [reference FP4 quantization](https://github.com/mit-han-lab/fouroversix/blob/dadfad6901d473a734fe71e0b082e70ee993e23a/src/fouroversix/quantize/pytorch/fp4.py).
  - Panferov et al., [Quartet II](https://arxiv.org/abs/2601.22813),
    [native training layer](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/kernels/python/quartet2/linear.py#L180-L230)
    and
    [simulated path](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/src/models/quantization/schemes/quartet_2.py#L263-L328).
  - Liu et al., [DoRA](https://arxiv.org/abs/2402.09353) and the
    [official implementation](https://github.com/NVlabs/DoRA).
  - Lian et al., [Scaling & Shifting Your Features](https://arxiv.org/abs/2210.08823) and
    [reference implementation](https://github.com/dongzelian/SSF).

______________________________________________________________________

## Delayed FP8 observation experiment

The [small training control](../../benchmarks/delayed_fp8.py) joins a Meristax trainable plan, Lignax operand
observations and Auxinax accumulation. From a Meristax checkout with matching sibling sources, run the default
one-device emulation or the native control on a CUDA host that supports FP8.

```bash
export PYTHONPATH="src:../lignax/src:../lignax/benchmarks:../auxinax/src:../auxinax/benchmarks/finetuning"
python benchmarks/delayed_fp8.py --width 128 --steps 6
python benchmarks/delayed_fp8.py --width 128 --steps 6 --devices 4 --backend native
python benchmarks/delayed_fp8.py --devices 2 --resume-devices 4 --backend native
python benchmarks/delayed_fp8.py --devices 2 --resume-devices 4 --backend native --flora-rank 16
```

BF16, current FP8 and delayed FP8 start from the same model and follow independent trajectories. Both FP8 arms use all
32 rows of the microbatch for a single scale per operand and the same observation bookkeeping. Emulation decodes
operands to FP32 before each product. The native control disables Triton GEMMs at compile time for all three arms. This
lets it require at least five cuBLAS FP8 call sites per compiled FP8 update. The two forward products, both weight
gradients and one input gradient would give five calls. The total alone cannot identify the role of each product. Check
operand types and result shapes in compiled HLO before attributing calls to particular gradients. XLA's normal kernel
selection may choose a different mix. This restriction applies only to the benchmark.

A site tracks X, W and incoming dY maxima, with loss scaling removed once in FP32. Repeated calls merge by maximum.
Require a positive finite calibration maximum for each operand. A real zero later counts as observed. The four-slot
history advances once per accepted optimizer window, and the delayed candidate uses a margin of three powers of two. The
[reference JAX quantizer](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/jax/quantize/quantizer.py#L293-L429)
uses the previous multiplier and updates its maximum history on each call. Our accumulation and recovery rules are
experimental.

The delayed arm multiplies the last row of the input by 128 partway through a three-microstep window. With row
partitioning only the last shard sees the spike. A finite range rejection must discard the window, leave parameters and
the history cursor unchanged, double the first input's backoff on every replica and allow a fresh window to commit.
Count the rejection separately in `probe_range_rejections` and keep the recovery probe outside the timed trajectory. The
timed run must finish with finite loss and the requested accepted updates. Each replica must see the global peak in the
first input history. `compile_s` includes lowering and compilation of the update and excludes calibration.

With `--resume-devices`, take two checkpoints after timing. The first follows the finite rejection. The second follows
the third accepted window, just before the history wraps. Bind the optimizer to the weight file's SHA-256 and store the
ordered projection paths, X/W/dY order and margin in checkpoint metadata. Reject changed metadata. Load into a fresh
replicated state on the destination mesh and compare with a direct transfer to that mesh. Check every buffer's
placement, the complete state and the next three microsteps through the commit, including the ring cursor. Use the same
destination mesh on both sides to isolate restart from changes to the reduction tree. `restart_checks=2` means both
probes passed in a single process.

For 128-wide inputs, 256 hidden features and FP32 accumulation, the two weights and biases require 263,680 bytes of
gradient storage. With [Flora](https://arxiv.org/abs/2402.03293) rank 16 the two projected matrices, dense biases and
default key require 34,312 bytes. `accumulator_bytes` excludes moments, activations and scratch. The projected updates
follow a different optimization trajectory.

On two H100s with JAX 0.11.2 and two B200s with 0.12.1, both delayed FP8 checkpoints replayed exactly on four GPUs of
the same kind for dense and rank-16 Flora accumulation. Each run rejected one bad window and then committed a clean
window. Both FP8 methods retained five native call sites and accepted all six timed updates. The smaller sketch did not
reduce the compiler's scratch estimate. These results cover a single process.

| Two-device source | JAX    | Accumulation | Delayed FP8 final loss | Temporary bytes per GPU | Restarts on four GPUs |
| ----------------- | ------ | ------------ | ---------------------: | ----------------------: | --------------------: |
| H100              | 0.11.2 | Dense        |               0.826641 |              33,565,424 |                   2/2 |
| H100              | 0.11.2 | Flora 16     |               0.946154 |              34,094,840 |                   2/2 |
| B200              | 0.12.1 | Dense        |               0.826882 |              33,564,336 |                   2/2 |
| B200              | 0.12.1 | Flora 16     |               0.946173 |              34,092,248 |                   2/2 |

All dense configurations below accepted six updates per arm. The separate delayed probe rejected one window and
recovered. Each cell reports loss on the final microstep and compiler temporary bytes per device. The native rows each
had five cuBLAS FP8 call sites in both FP8 arms. Single-device and two-device runs on H100 and B200 and two- and
four-device CPU emulation also passed these checks with their respective backends. The RTX 4080 used JAX's CUDA 12
plugin with `nvidia-cublas-cu12==12.9.3.13`. H100 and B200 used CUDA 13.

| Device   | JAX               | FP8      |                  BF16 |           Current FP8 |           Delayed FP8 |
| -------- | ----------------- | -------- | --------------------: | --------------------: | --------------------: |
| CPU      | 0.11.2 and 0.12.1 | Emulated |    0.828512 / 527,536 |    0.828770 / 527,664 |    0.828511 / 527,792 |
| RTX 4080 | 0.11.2            | Emulated |      0.828398 / 5,784 |      0.826787 / 6,896 |    0.827908 / 139,504 |
| RTX 4080 | 0.12.1            | Emulated |      0.828389 / 5,552 |     0.826702 / 23,984 |    0.827915 / 156,592 |
| RTX 4080 | 0.11.2            | Native   |  0.828426 / 4,202,136 |  0.826720 / 4,204,016 |  0.827700 / 4,220,144 |
| RTX 4080 | 0.12.1            | Native   |  0.828403 / 4,201,392 |  0.826777 / 4,203,440 |  0.827739 / 4,203,184 |
| 4 × H100 | 0.11.2            | Native   | 0.828508 / 33,563,032 | 0.826321 / 33,564,400 | 0.826751 / 33,564,912 |
| 4 × B200 | 0.12.1            | Native   | 0.828475 / 33,562,288 | 0.826515 / 33,564,592 | 0.826973 / 33,564,336 |

This synthetic control checks dense weights with automatic partitioning. It cannot establish convergence, peak GPU
memory or speed with default kernel selection. Independent batching, manually sharded products and whole-model scans
need separate qualification. The Lignax observer uses JAX internals and remains outside library imports.

An earlier RTX 4080 run reported losses near 0.8284, 0.8270 and 0.8279 with compiler temporaries of 5,784, 7,400 and
4,203,496 bytes. That comparison used different scale granularities and a raw FP8 product in the delayed arm while the
current arm used emulation. Its measurements cannot establish a memory advantage.

### Independent allocator peaks

Run each command in a fresh process. Use the import paths above and one supported GPU.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for arm in bf16 current delayed; do
    python benchmarks/delayed_fp8.py --width 1024 --backend native --arm "$arm"
    python benchmarks/delayed_fp8.py --width 1024 --backend native --arm "$arm" --flora-rank 16
done
```

`device_peak_bytes` records each participating JAX device allocator's `peak_bytes_in_use` after synchronizing the timed
run and before the rejection or restart probes. The peak includes initialization, calibration, compilation and warm-up,
and excludes allocations outside the JAX allocator. An unavailable counter reads `null`. Running all arms together
reports `null` because earlier runs would affect the high-water mark.

The 32-row control below used one GPU per process, width 1024, six accepted updates, CUDA 13 and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Entries are peak bytes. BF16 and delayed FP8 reproduced the same peaks on a
second launch. The JAX versions and GPUs vary together, so compare columns within a row.

| Device | JAX    | Accumulation |        BF16 | Current FP8 | Delayed FP8 |
| ------ | ------ | ------------ | ----------: | ----------: | ----------: |
| H100   | 0.11.2 | Dense        | 285,608,704 | 285,684,224 | 285,684,992 |
| H100   | 0.11.2 | Flora 16     | 269,668,096 | 269,677,824 | 269,677,824 |
| B200   | 0.12.1 | Dense        | 415,631,104 | 440,664,576 | 440,664,576 |
| B200   | 0.12.1 | Flora 16     | 416,020,480 | 424,149,504 | 424,149,504 |

Delayed FP8 saved no peak memory over current FP8 here. Flora reduced the accumulator from 16,789,504 to 274,440 bytes,
but its delayed FP8 final training loss was about 0.92 on both devices, against about 0.071 for dense accumulation. This
is a fixed-step comparison. Keep dense accumulation as the default. Measure time and peak memory to a common held-out
quality target before recommending a different configuration.

### Held-out classification with independent trajectories

The [validation benchmark](../../benchmarks/fp8_validation.py) fits a two-block
[Vision Transformer](https://arxiv.org/abs/2010.11929) from scratch with width 128, four heads, 4 × 4 patches and mean
pooling. It uses [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training rows 24,576 through 35,903 inclusive
in this
[pinned training shard](https://huggingface.co/datasets/uoft-cs/cifar10/blob/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet).
Take 64 rows for calibration, 9,216 for fitting and 2,048 for validation. The benchmark checks the digest of the RGB
bytes and labels. These rows have no exact image duplicates and do not overlap the MobileNet recovery splits by index.

Use a CUDA-enabled JAX environment with PyArrow, Pillow and the three sibling sources. Put the shard under
`$HUB/datasets--cifar10/snapshots/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/`. No download happens during
timing. Run each arm in a separate process. Use `--smoke` for one accumulation window, including on CPU.

```bash
export PYTHONPATH="src:../lignax/src:../lignax/benchmarks:../auxinax/src:../auxinax/benchmarks/finetuning"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
for trial in '17 bf16 current delayed' '37 current delayed bf16' '71 delayed bf16 current'; do
    set -- $trial
    seed=$1
    shift
    for arm in "$@"; do
        python -m benchmarks.fp8_validation --hub "$HUB" --arm "$arm" --seed "$seed" --devices 1
    done
done
```

- Repeat with two and four devices. Match the initial BF16 parameter digest and permutations within each seed, device
  count and software stack. A seed alone does not ensure the same initialization across JAX versions.
- Train on three passes in shuffled order. Accumulate three 64-image microbatches per update with FP32 masters, FP32
  moments and constant-rate AdamW at `7e-4` without weight decay. Both FP8 arms measure the same eight projections with
  calibration and a 16-slot history. The delayed arm uses margin three. The model runs with stochastic layers disabled.
  Assess the parameters of every arm under the same BF16 inference policy.
- Validate after each 3,072 training images. The first check at or above 30% is a development target. The `to_target`
  record contains accepted updates, synchronized training seconds, elapsed seconds including validation, and that
  elapsed time plus setup. Setup covers model creation, calibration, compilation and a discarded warm-up. Data loading,
  device discovery and shuffling are outside those timers. Compare first crossings separately from final accuracy. Two
  runs fell below the target again.
- Verify eight FP8 calls per role using the compiled E4M3 and E5M2 operand types and result dimensions. The local token
  count is `4096 / devices`, larger than every projection width here. This lets the benchmark separate input and weight
  gradients. Check the history separately with Auxinax’s `tests/finetune/test_observed_step.py` and the restart controls
  above. An interval of 16 accepted updates can leave the ring cursor at its starting point.

All 72 initial runs reached the target. Each cell gives median final accuracy in percent and median training seconds to
the first observed crossing, across three seeds. Peak is the largest per-device JAX allocator reading in MiB rounded to
the nearest MiB, the same at that resolution in all three arms. It includes setup and evaluation. Cloud runs used
disjoint GPUs but shared a host, and CUDA autotuning reported timing warnings on some launches. Use these measurements
to compare the policies on this workload only.

| Devices      | JAX    |          BF16 |   Current FP8 |   Delayed FP8 | Peak MiB |
| ------------ | ------ | ------------: | ------------: | ------------: | -------: |
| 1 × RTX 4080 | 0.11.2 | 36.23 / 0.416 | 35.99 / 0.634 | 35.99 / 0.599 |      610 |
| 1 × RTX 4080 | 0.12.1 | 36.18 / 0.436 | 35.89 / 0.615 | 36.08 / 0.527 |      722 |
| 1 × H100     | 0.11.2 | 36.13 / 0.697 | 35.69 / 1.142 | 36.23 / 1.084 |      610 |
| 2 × H100     | 0.11.2 | 36.13 / 0.844 | 35.60 / 1.270 | 36.13 / 1.242 |      610 |
| 4 × H100     | 0.11.2 | 36.23 / 1.007 | 35.74 / 1.549 | 36.38 / 1.459 |      610 |
| 1 × B200     | 0.12.1 | 36.23 / 0.705 | 36.04 / 1.009 | 36.57 / 0.851 |      847 |
| 2 × B200     | 0.12.1 | 36.18 / 1.151 | 35.99 / 1.292 | 36.23 / 1.196 |      847 |
| 4 × B200     | 0.12.1 | 36.13 / 1.232 | 36.04 / 1.676 | 36.67 / 1.714 |      847 |

Six delayed runs rejected one window apiece after the first crossing and accepted 143 updates. The other 66 runs
accepted all 144 updates. No gradient overflows were recorded.

Repeating all 18 RTX runs in fresh processes matched every initial parameter digest and first crossing update. Final
accuracy changed by up to 15 of 2,048 images (0.73 percentage points). The repeated delayed run with seed 17 on JAX
0.11.2 accepted all 144 windows where the first run accepted 143. Identical seeds and input order do not guarantee
bitwise replay across fresh compilations.

On both multi-GPU systems the update HLO contained 18 all-reduce sites for current scaling and three for delayed
scaling. In the seed 71 traces, beyond the two common large reductions, the small FP32 operands totaled 224 bytes across
16 sites for current and 96 bytes in one site for delayed. These are compiler operand sizes. Actual link traffic depends
on collective algorithms and topology.

Keep delayed FP8 experimental. The reduced collective count did not establish a peak-memory advantage. BF16 reached the
target sooner by median training time in every row. The three seeds and small network do not establish quality
equivalence or predict performance on larger models.

## Future Improvements

- Revisit delayed scaling after device-loop execution and a fresh-process restart on a full model. Compare a larger
  workload against uninstrumented current scaling with the default kernel selection.
- Revisit pointwise convolutions or fused low-precision attention when a suitable backend can avoid the layout and cast
  costs measured here.
- Consider a separate, opt-in ONNX profile for native low-precision products when target runtimes can represent the
  policy and verify its lowering. Current export requires stripping compute layers.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
