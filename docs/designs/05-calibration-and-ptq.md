# Calibration, Cross-Layer PTQ, and Calibrated Low-Bit Initialization

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-18

______________________________________________________________________

## Overview

`meristax.quantize` fits lower-precision models from representative inputs. The default weight solver needs neither
labels nor training. A specific model may still do better with plain rounding. Use
[recipe comparison](08-recipe-comparison.md) to measure task quality after saving and reloading. This design builds on
[quantized weights](03-core-qat-and-qlora.md), [activation quantizers](04-activation-quantization-and-onnx.md) and
`lignax>=0.3.0,<0.4.0`. Here `mxq` means `meristax.quantize`, `mxft` means `meristax.finetune` and `mxonnx` means
`meristax.onnx`.

- **Engineers** can start with `mxq.quantize_ptq` and a weight spec, inspect fallback and coverage reports, and save
  `report.to_provenance_dict()` in the checkpoint. Add activation calibration after checking the weights alone. Use
  `mxq.compare_ptq` for a bounded comparison of four weight-only recipes.
- **Researchers** can call `explain_ptq`, `collect_input_stats`, `migrate_scales`, `score_sensitivity`, `score_fitted`,
  `allocation_to_quant_plan`, `quantize_weights`, `reconstruct_blocks`, `calibrate_activations` and `apply_cloq`
  separately. Calibration inputs, local ranking data and task evaluation serve different purposes. Keep independent
  units and explicit provenance for each.

Signatures, report fields, and internals are documented next to the code, in
[src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md). This document explains the problem, the decisions,
and the algorithms.

### Conventions

- Meristax modules process one example. `fn(model, *batch)` supplies the batch axis, usually with `jax.vmap`.
- A **projection** is an `eqx.nn.Linear`, `eqx.nn.Conv`, or `eqx.nn.ConvTranspose` whose weight can be quantized.
- A **trunk** is a stack of blocks that can run one block at a time.
- A **bridge** is a place where a positive scale can move from one layer to the next without changing the model's
  function.
- $X$ holds the inputs of a projection, one per row, and $N$ is their number. $W$ is the weight, with one row per
  output, and $\hat{W}$ the quantized weight. Convolution kernels are folded to
  $(C_{\text{out}}, C_{\text{in}} \prod k)$, and the rows of $X$ are then patches.

### Ownership Across Libraries

| Library    | Owns                                                                                                                                                                                            |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lignax`   | Everything about **one** array: formats, histograms, ranges, Hessian factorization, GPTQ, error-propagation target, MagR, soft-rounding primitives, sensitivity tables, and allocation solvers. |
| `meristax` | Everything about a **model**: finding arrays, observing their inputs, moving scales between layers, training the rounding of a block, and fitting adapters.                                     |
| `auxinax`  | Training steps and optimizers. This design needs no change there.                                                                                                                               |

`lignax` ships no iterative optimizer loop and never couples two parameters. MagR fits this rule because it handles one
array with a fixed number of iterations.

## The Problem

Rounding to nearest (RTN), LoftQ, and min-max calibration leave four gaps.

**Min-max ranges break on outliers.** Vision Transformers such as DINOv2 and SigLIP 2 produce a few activations that are
orders of magnitude larger than the rest. One such value stretches a static range and leaves only a few integer levels
for all others. Padding tokens bias ranges and means in the same way, without any sign in the report.

**Independent rounding is inaccurate below 8 bits.** It ignores that input channels are correlated, and that the errors
of earlier layers change the inputs of later ones. On DINOv2 ViT-S with 4-bit weights, the relative output error is
0.376 with RTN and 0.102 with GPTQ.

**The obvious collectors do not fit in memory.** For `dinov3_vit7b16` (40 blocks, width 4096, SwiGLU width 8192):

- The distinct `float32` Hessians take 448 MiB per block and 17.5 GiB for the model; error propagation doubles this.
- Gathering one 8192 x 8192 Hessian from 8 hosts takes 2 GiB on each of them.
- Output gradients of all blocks for 128 images take 15.7 GiB at 224 x 224 and 107 GiB at 518 x 518.
- Per-example gradients with `jax.vmap(eqx.filter_grad(...))` multiply model-sized buffers by the batch size. Squaring a
  mean gradient loses variance and can cancel opposing examples completely.

Convolutions have the same problem. Unfolding the inputs of one 3 x 3 convolution of the `Sam3` pyramid (16 images, 256
channels, 288 x 288 positions) takes 11.4 GiB.

**Language-model recipes assume one architecture.** Meristax models differ from a decoder-only stack in ways that make
such recipes wrong, sometimes silently:

- The attention projections of `dinov3_vit7b16` and the layers of EmbeddingGemma 2 have no bias, so a shift has nowhere
  to go.
- `ClippableLinear` clips its input to a fixed range, `MaskedKeyAttention` ignores part of its bias, and `GRN` and final
  norms feed residual connections or the caller.
- `CrossAttention` may receive different tensors for keys and values, so a class cannot declare that both share their
  inputs.
- Few blocks have the signature `block(x)`. Many take masks, positional factors, per-layer inputs, or carrier tokens,
  and some models change the hidden state between blocks (`EoMT`, the `Sam3` decoder).
- `DEQBlock` evaluates its cell many times on its way to a fixed point, so naive probes mostly see transient states.

Stages also depend on each other. AWQ needs the target formats, mixed precision needs the migrated weights, and static
activation ranges must be measured after the weights are quantized. Statistics of old weights have the right shapes for
new weights, so stale ones cause no error on their own.

## Goals

- **Accuracy at low bit widths** from unlabeled calibration data, for weights and activations, in all modalities.
- **Bounded memory:** quantize a model that lives in host memory with a GPU that holds about one block and its
  statistics.
- **One correct order:** a single call that runs the stages so that no stage invalidates the result of an earlier one.
- **Composable stages** that detect statistics of other weights, and that can be previewed without running the model.
- **No model-specific code** in `meristax.quantize`: it works on user-defined Equinox modules, and never imports a
  modality package.
- **Nothing silent:** each layer that a method skips, rounds, or observes in another way is reported with a reason.
- **Stable artifacts:** the checkpoint schema, the model signature, and the format of plans stay as designs 03 and 04
  define them.
- **No new dependency:** neither `optax`, `auxinax`, nor SciPy.

## Non-Goals

- **Conv-BN folding:** the convolutional backbones of Meristax use norms whose statistics depend on the input, which
  cannot be folded (see [Alternative A](#alternative-a-conv-bn-folding)).
- **Guessing validity:** masked observation requires a known model-level geometry. Generic inputs and loss functions
  cannot derive padding from zeros or causal visibility.
- **Cross-layer equalization and global rotations** (QuaRot, SpinQuant, FlatQuant, DuQuant): equalization is invalid
  across GELU and SiLU, and rotations do not commute with several Meristax layers (see
  [Alternative B](#alternative-b-global-rotations-and-runtime-hadamard-transforms)).
- **$\log_2$ grids for attention probabilities:** ONNX has no matching operator.
- **Low-precision compute kernels** (FP8, MXFP8, NVFP4): these belong to `06-low-precision-compute.md`.
- **Gradient-based adapter initialization (ApiQ):** hours of joint training are a training recipe, not an
  initialization.
- **KV-cache quantization:** Meristax has no autoregressive decoder with a cache.
- **Statistics on disk:** `InputStats` and histograms only live in memory (see
  [Alternative K](#alternative-k-statistics-on-disk-and-a-meristaxmilp-extra)).

## Open Questions

How much additional held-out accuracy does a fitted allocation buy over a uniform grouped recipe at the same measured
cost? Which workloads justify the extra replay passes for error propagation or block reconstruction? Resolve these
questions per task. The [comparison protocol](08-recipe-comparison.md) separates screening from confirmation.

- Meristax owns the private Adam step for reconstruction (alternatives
  [H](#alternative-h-optax-or-auxinax-for-block-reconstruction) and [I](#alternative-i-an-adam-step-in-lignaxptq)).
- `magr=True` and `loss="fim"` remain experimental. The latter requires a differentiable scalar task loss.
- Store sensitivity tables and reports. Keep input statistics and histograms in memory.
- A model with `eqx.nn.StateIndex` uses whole-model passes. Reconstruction requires independently runnable blocks.

## Critical User Journeys (CUJs)

### CUJ 1: 7B `W4A8` Checkpoint on One GPU

- **Given:** `dinov3_vit7b16` in `bfloat16` and in host memory, one GPU with 16 to 24 GiB, and a list of calibration
  batches.
- **When:** The engineer runs the pipeline and saves the result:
  ```python
  q_model, report = mxq.quantize_ptq(
      model,
      fn,
      batches,
      weights=lignax.presets.w4_per_channel,
      activations=lignax.presets.a8_static_per_tensor,
      migration="smoothquant",
      device=gpu,
  )
  save_model(out_dir, q_model, config, provenance=report.to_provenance_dict())
  mxonnx.validate_onnx_profile(q_model, "onnx_qdq")
  ```
- **Then:**
  - Check options and selections before numerical passes. Validate finite observations and resource use during the run.
  - Migration moves scales where it can, such as from `w2` to `w3` in SwiGLU layers, and reports why it skips the other
    bridges.
  - Blocks move to the GPU one at a time. Hessians are summed and used there, and the new weights return to host memory.
  - Activation ranges are measured on the model with quantized weights.
  - The checkpoint uses the same schema as any other quantized model, and the report is in its provenance.

### CUJ 2: Biased ViT with `repq_ln` and Error Propagation

- **Given:** DINOv2 or SigLIP 2, whose LayerNorms and projections have biases, and EmbeddingGemma 2, whose norms and
  projections have none.
- **When:** The engineer calls `quantize_ptq` on both with `migration="repq_ln"`,
  `weights=mxq.WeightPTQConfig(spec=w4, error_prop_alpha=0.5)`, and
  `activations=mxq.ActivationPTQConfig(spec=a8, method="mse")`.
- **Then:**
  - On eligible ViT bridges, the norm and projections absorb the scale and shift. In streamed blocks, GPTQ targets half
    of the damped input-error correction. The resulting task accuracy must be measured.
  - On EmbeddingGemma 2, the call raises a `ValueError` that suggests `"smoothquant"` or `"awq"`.

### CUJ 3: Mixed Precision on `Sam3`

- **Given:** `Sam3`, with a ViT trunk, large convolutions, and decoder layers whose keys and values have different
  inputs, and candidate formats `{"w4": w4, "w8": w8, "keep_float": None}`.
- **When:** The researcher previews the model with `mxq.explain_ptq(model, fn, batch)`, scores it with
  `table = mxq.score_sensitivity(model, candidates, fn=fn, batches=batches, allow_conv=True)`, sweeps budgets offline
  with `lignax.allocate.allocate_lp_hull(table, budget=...)`, and quantizes with
  `mxq.quantize_weights(model, mxq.allocation_to_quant_plan(model, alloc, table, candidates), fn=fn, batches=batches)`.
- **Then:**
  - Keys and values share a Hessian only where they receive the same tensor.
  - Convolution patches are contracted in chunks of at most 64 MiB.
  - Blocks that can run on their own are streamed, the other layers are observed with whole-model passes, and the report
    tells which is which.
  - The table is saved as JSON, so a new budget needs no new calibration.

### CUJ 4: `W4A4` with Learned Rounding

- **Given:** A ViT, a differentiable scalar `loss_fn(model, *batch)`, and a model with a stateful BatchNorm.
- **When:** The researcher calls `mxq.reconstruct_blocks` with
  `mxq.ReconstructionConfig(loss="fim", activation_aware=True)`, an activation plan, `loss_fn`, and a `key` on the ViT,
  and tries both weight methods on the stateful model.
- **Then:**
  - One backward pass per example yields a compact Fisher summary for each block.
  - Each block learns its rounding. A block that does not improve keeps its initial weights and is reported as
    `"rolled_back"`.
  - On the stateful model, `quantize_weights` works, and `reconstruct_blocks` raises an error that names the state.

### CUJ 5: QLoRA from Calibration Data

- **Given:** A float model, optionally with a quantized version of it, a plan, and a `LoRAConfig`.
- **When:** The engineer runs
  `cloq_model, report = mxq.apply_cloq(model, plan, lora_config, fn=fn, batches=batches, key=key, device=gpu)`, saves
  the base with `save_model(base_dir, mxft.strip_lora(cloq_model), config)`, and saves the adapters with
  `mxft.save_delta`.
- **Then:**
  - Each adapter fits a low-rank residual in the metric of the observed inputs. Compare the measured output errors
    before and after the stored adapter is applied.
  - The default GPTQ path reuses one factorization per shared input for the base and adapters.
  - Base and delta load again and match by their lineage.

## Technical Plan (Architecture)

### Implementation Contracts

The `EGM.md` files describe signatures, reports, private helpers, and invariants. This specification does not repeat
them:

- [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md): all functions and settings
  ([Interface](../../src/meristax/quantize/EGM.md#interface)), the modules and their order
  ([Overview](../../src/meristax/quantize/EGM.md#overview)), the collectors, the model analysis, and block streaming
  ([Shared Internals](../../src/meristax/quantize/EGM.md#shared-internals)), and what must not change
  ([Invariants](../../src/meristax/quantize/EGM.md#invariants)).
- [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md): the `_quant_scale_bridges()` hook and the
  activation containers.
- [src/meristax/vision/layers/EGM.md](../../src/meristax/vision/layers/EGM.md),
  [src/meristax/vision/models/EGM.md](../../src/meristax/vision/models/EGM.md), and
  [src/meristax/multimodal/models/embeddinggemma2/EGM.md](../../src/meristax/multimodal/models/embeddinggemma2/EGM.md):
  the layers that declare or withdraw bridges.

### 1. Package Boundaries

```mermaid
flowchart TD
    LIG["lignax: formats, histograms, GPTQ, allocation"]
    CORE["meristax.core: layers, paths, activation containers"]
    OBS["Observation: collectors, model analysis, block streaming"]
    METH["Methods: calibration, migration, GPTQ, reconstruction, scores, CLoQ"]
    PIPE["quantize_ptq, explain_ptq"]
    MOD["Modality packages"]
    FT["meristax.finetune"]

    LIG --> OBS
    CORE --> OBS
    OBS --> METH --> PIPE
    MOD -.->|"declare bridges with a method, no import"| OBS
    FT -.->|"imported inside functions for target and LoRA"| METH
```

- `import meristax` and float workflows never import `lignax` or `meristax.quantize`.
- `meristax.quantize` never imports a modality package, `meristax.onnx`, `optax`, or `auxinax`. Layers describe
  themselves through methods that need no import.
- The calibration artifacts of `meristax.finetune.calibration` (for EVA) and the statistics here are unrelated, and
  share no code or names.

Meristax uses the public path, dtype and integrity helpers of `lignax` 0.3. The asymmetric target is a normative
primitive and `magr` is provisional. The [checkpoint fixture](../../tests/quantize/test_quantized_checkpoints.py)
verifies reload and reserialization of the specific earlier configuration in
`tests/data/quantized_checkpoint_v0_1_reference.json`. That check covers the stored format independently of current
Python APIs.

### 2. Paths, Plans, and Model Identity

**Logical paths.** Wrapping a projection in `ActQuantized` inserts a `layer` segment into the paths of its weight.
Reports, statistics, and tables use the path without this segment, so they do not depend on whether activation
quantizers are installed. Weight methods take all activation quantizers off, work on the bare model, and put them back
unchanged. This includes the quantizers of attention operands, which would otherwise distort the statistics.

Plans are matched against both spellings of a path, so a plan works whether it was built before or after
`prepare_activations`. It is an error if both spellings select a weight with different specs, or if a rule selects
nothing.

**Model digest.** Statistics carry a digest of all parameter values, and every method that receives statistics compares
it with its model. This catches the case that shapes cannot: statistics collected before a migration and used after it.
`allow_stale=True` disables the check.

The digest reduces each leaf on its device to two wrapping `uint32` sums of hashes that depend on the value and its
position, and combines them with paths, shapes, and dtypes. Only 8 bytes per leaf reach the host. Sums make it
independent of sharding. A sum and an XOR would be the usual pair, but XLA has no XOR all-reduce, so that version does
not compile for sharded arrays.

### 3. Observing a Model

The model converts padding to positive validity and passes rows of shape `(..., tokens, 1)` to the vector dispatch
helpers. Only wrappers that declare support consume the extra argument. A resolved projection carries the mask through
rematerialization. Probes reduce only valid elements or whole vectors, merging sums and counts across batches. All-zero
valid rows count. Empty total support cannot calibrate a scale. Input reports include `excluded_rows`, activation
reports `excluded_elements`. The caller records the mask convention and preprocessing in provenance. See
[calibration data](../how-to/calibration.md#padding) for model coverage and [EmbeddingGemma 2](07-embeddinggemma2.md)
for chunk rules.

#### 3.1 Collectors

Probes hand activations to a reducer from inside `jit`, nested `vmap`, `jax.checkpoint`, and control flow. The reducer
runs on the device and sees each batch once as a whole, and only its small result goes to the host. This is the
debug-effect mechanism of design 04, shared by all collectors. Counters are pairs of `uint32` words, so they are exact
without 64-bit mode.

**`DEQBlock`.** The block first solves its fixed point $z^*$ without probes. The cell then runs once more at $z^*$ with
probes, so transient states are never observed. Solves that miss the tolerance cause a warning, and an error if they are
more than 10% or if one diverges, unless `allow_nonconverged_deq=True`. With `tol=0` the solver reports no residual, so
the residual is measured with one more evaluation of the cell. Nearly every such solve counts as not converged, so
solvers with a fixed number of steps need `allow_nonconverged_deq=True`.

**Several JAX processes.** Each process should see independent examples in the same number of batches. Duplicating data
over hosts inflates counts. Before collecting projection inputs, hosts compare projection order, shared inputs, bridges
and block routes. This single exchange permits different local example counts. A collective for each change of shape
could strand a host with fewer shapes. At the end of each model pass, processes exchange batch counts and errors. They
sum large statistics on devices one site at a time, exchange the two-word counters on the host and merge small
activation summaries on the host. A live fit needs its selected weights locally addressable on each process. For weights
partitioned across processes, collect and pass a statistics bundle where the API allows it.

**Determinism.** Run the model in inference mode. Active dropout, stochastic depth and unfused training branches produce
warnings in ordinary collection and errors for reconstruction or paired error propagation. Probes reject packed weights
and fused cuDNN attention that hides the observed tensors. Use unpacked checkpoints and the XLA attention path during
collection. Activation calibration and weight plans reject stochastic rounding. A caller's custom random forward or
shuffled data loader can still change across passes. Freeze them for comparisons.

#### 3.2 Activation Ranges

The standalone `calibrate_activations` defaults to `"minmax"`, which uses observed extrema. `ActivationPTQConfig`
defaults to `"mse"` with 100 candidate ranges. `"percentile"` defaults to 99.99%. The latter two methods use Lignax
log-linear histograms, one per scale with a default ceiling of 4,096 channels per site. Both can collect ranges in one
pass per site without a preliminary extrema pass. The pipeline follows the spec in `mode="auto"`. Dynamic activations
bypass calibration. Fixed ranges become static and learned ranges become trainable.

A valid NaN or infinity aborts calibration. If any scale at a site has no observations, fail or leave the site unwrapped
when `allow_unobserved=True`. When clipping alone would make a nondegenerate range empty, keep its full observed range
and warn. Report the clipping fraction, epsilon clamping, exclusions and zero rows. Warn above 25% all-zero rows without
a validity mask.

After static calibration, `align_biases=True` rounds eligible FP32 biases to the accumulator grid with nearest-even
ties. Require static integer inputs with one FP32 scale and integer weights with one FP32 scale per tensor or per
output. Leave biases unchanged when the step is subnormal or the rounded result or int32 code is unrepresentable. This
alignment differs from correcting the mean output error in [weight fitting](#7-weight-quantization). Learned ranges can
move during training, so they skip alignment.

#### 3.3 Input Statistics

`collect_input_stats` can keep the full input second moment $H=X^\top X/N$, its diagonal, absolute peaks, or signed
extrema. A full record also holds raw sums and absolute sums. Only requested statistics get buffers. Accumulate in FP32
with highest-precision matrix products. Reject nonfinite unmasked vectors, including the reference input during paired
collection. Finite vectors can still overflow on accumulation. Check the Gram diagonal, any separate sums of squares,
and the full cross moment and reference sums for paired observations. Transfer one finite flag with the counters. The
Gram diagonal bounds the other entries by Cauchy-Schwarz, so it avoids another dense scan.

Count each valid row, including zeros. An input patch is excluded if any covered position is invalid. A zero introduced
by convolutional padding is part of the mathematical operation.

- Shared-input projections use one record and can reuse a Hessian factor.
- By default a chunk contains up to 64 MiB of FP32 vectors per stream, or at least one vector. Read patches directly
  from the convolution geometry. A final overlapping chunk counts only new positions.
- Read-only collection streams eligible trunks when `device` is supplied. Weight fitting can stream without a device
  override. Other sites are observed by whole-model passes.
- Windows target a default 1 GiB of live statistics. A single input group can exceed this budget. Independent fit and
  scoring records share the limit. Solver buffers, compiled executables, model arrays and host caches have their own
  costs. A returned bundle keeps all requested records in host memory.

Grouped convolutions, convolutions with padding other than zeros, and weights stacked for a scan or an ensemble have no
Hessian here. They are reported with a reason, and each method decides what to do with them.

### 4. Model Analysis

An abstract trace of `fn` on the first batch determines the candidate stacks, weight coverage and estimated MACs. A
`vmap` over examples allows a per-example count. Otherwise the estimate can cover the whole sample batch. Profile the
deployment shapes separately when sequence lengths or routing vary.

- **Input sharing** requires the same source vectors, axes, clamp limits, call multiplicities, control-flow branches,
  validity masks and convolution geometry. Compatible reshapes and views preserve identity. Stop at dtype casts and
  precision reduction because the observed values can change. Distinct K and V inputs or different masks require
  separate probes.
- **Norm migration** requires every consumer of the norm output to reach an eligible projection and every use of that
  projection to receive the matched input. Residual fanout or a separate read of a parameter can invalidate the bridge.
  Multiplication and division along a compatible channel axis can carry a positive scale while preventing a shift.
- **Independent block execution** follows the connectivity checks in [section 5](#5-block-streaming).

A short final batch can follow a different path. With a materialized list or tuple, recheck sharing and eligible scale
bridges on new signatures before installing probes. Keep only the common input groups, splitting them where needed. Mark
a bridge that loses its proof as `batch_dependent_bridge`. With an iterator or loader, inspect new signatures as batches
arrive. If a probe would need splitting or a bridge becomes unsafe, fail and ask for stable routing or a materialized
list or tuple. This preserves one-pass iterators for single-window observation. Keep a bounded history of signatures
without retaining batch arrays. For independent fitted ranking, sharing must also hold on both splits. These checks
cover the supplied signatures. Test other deployment routes before moving scales.

Bridges inside a module, where an activation or a product lies between two projections, cannot be read off the graph.
Classes declare them with `_quant_scale_bridges()`:

| Class                                     | Scale moves from             | to     |
| ----------------------------------------- | ---------------------------- | ------ |
| `SwiGlu`                                  | `w2`, the linear gate branch | `w3`   |
| `SwiGluFused`                             | second half of `w12`         | `w3`   |
| `TextMLP`, `VisionMLP` (EmbeddingGemma 2) | `up`                         | `down` |
| `Attention`                               | value rows of `qkv`          | `proj` |
| `CrossAttention`                          | `v`                          | `proj` |

Attention has no such bridge while its values or probabilities are quantized, because their ranges fit the old scales.
`PMDAttention` withdraws the bridge, as its separate value bias would keep the old scale. A subclass that overrides a
method of the declaring class loses the bridge until it declares it again, because its forward pass may differ.

`explain_ptq` reports the sample trace, or static structure without a sample. It cannot certify later batches.

### 5. Block Streaming

```mermaid
flowchart LR
    IN["Model in host memory, batches"] --> CAP["One pass with blocks disabled: capture outside inputs"]
    CAP --> CACHE["Host cache"]
    CACHE --> OBS["Run block k on the device: observe"]
    OBS --> ACT["Quantize, calibrate, or reconstruct block k"]
    ACT --> NEXT["Run new block k: inputs of block k + 1"]
    NEXT --> CACHE
```

Streaming needs no knowledge of the model. One pass per batch with disabled blocks records what each block gets from
outside: the input of the first block, masks, positional factors, and per-layer inputs. The output of a block then
replaces the hidden state in the cache. The GPU holds one block, its statistics, and the inputs of one batch. Blocks of
equal structure share one compiled program.

Asymmetric GPTQ and [block reconstruction](https://github.com/yhhhli/BRECQ/blob/main/quant/data_utils.py#L103-L119) pair
the current network and its floating reference on the same examples. Run their prefixes on one raw batch before
requesting another from the loader. Capture an identical starting model only once. The two streams advance
independently, each with half of the host budget or a separate temporary directory for mapped files. Keep the loader
deterministic across passes for different trunks and calibration stages.

A stack is streamed if the trace shows that each block runs exactly once, in order, and passes its output unchanged to
the next. Stacks are not streamed if:

- the model holds `eqx.nn.StateIndex`, as updates of the state would be lost;
- values change between the blocks, as in `EoMT` and the `Sam3` decoder;
- blocks run in control flow or in a nested or named `vmap`;
- they contain a `DEQBlock`, or have fewer than two projections per block on average.

Of nested stacks, the inner ones are used if they hold at least half of the targeted weights.

Everything that is not streamed, including stems and heads, is observed with passes of the whole model where it is. For
a given model, both routes measure the same statistics. The quantized weights can still differ: weights that are
observed in the same pass do not see each other's errors, and error propagation needs streaming.

The cache holds at most 4 GiB of host memory. Beyond that, statistics and calibration fall back to the whole model with
a warning. `reconstruct_blocks` has no fallback and raises an error, because leaving weights in float would go
unnoticed; its settings can raise the limit or move the cache to disk (`memmap_dir`).

The shapes of a batch can change how blocks are connected, so the layout of a stack is traced again for each new batch
shape. A batch on which the stack cannot be streamed has the same effect as a full cache.

### 6. Scale Migration

`migrate_scales` reparameterizes a bridge. In exact arithmetic a positive scale $s$ and shift $\delta$ per channel
preserve the function when the upstream layer produces $x' = (x - \delta) / s$ and all downstream layers use

$$
W' = W \operatorname{diag}(s), \qquad b' = b + W \delta.
$$

Bridges that leave norms are migrated first, then those between projections, with the updated weights. Changes are
collected in `float32` and each parameter is rounded to its dtype once.

**`"smoothquant"`** balances activations and weights:

$$
s_j = \frac{\left(\max |X_j|\right)^{\alpha}}{\left(\max |W_j|\right)^{1 - \alpha}}, \qquad \alpha = 0.5,
$$

where the maximum over $W_j$ covers all downstream weights. A dead input or a column that no weight reads keeps
$s_j = 1$. Reduce channel peaks on device and compute the ratio in host FP64.

**AWQ** uses the mean input magnitude per channel to propose $s(\gamma) \propto \overline{|X|}^{\gamma}$. Normalize
active channels to geometric mean one in log space and leave inactive channels at one before clipping. Test 20 evenly
spaced exponents including 0 and 1 by default. This is a local linear-output objective. The upstream
[AWQ search](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py) instead evaluates modules,
normalizes by the geometric mean of the extrema and excludes the upper endpoint. Meristax uses each consumer's own
second moment and clipped scale in

$$
\sum_{d} \operatorname{tr}\left(\Delta_d H_d \Delta_d^\top\right), \qquad
\Delta_d = W_d - Q\left(W_d \operatorname{diag}(s)\right) \operatorname{diag}(s)^{-1}.
$$

If the upstream projection will also be quantized, add its per-row errors weighted by the squared norms of the
downstream columns. The search uses FP32 rounded-weight proxies and fails if any candidate has a nonfinite objective. It
does not replay attention or a full nonlinear block. When a bridge covers only some upstream rows, as in `w12` and
`qkv`, skip it if those rows share their weight scale with other rows.

**RepQ-ViT LayerNorm migration** (`"repq_ln"`) aims to align channel ranges. Extend each observed range to include zero.
Let $r_c$ be the resulting width and $z_c$ the fractional position of zero. For nonzero widths use

$$
s_c = \frac{r_c}{\operatorname{mean}(r)}, \qquad \delta_c = r_c \left(\operatorname{mean}(z) - z_c\right).
$$

Take arithmetic means only over active channels, with scale one and zero shift for an empty range. Use continuous zero
positions. This approximation avoids dependence on a grid's bit width and zero-point rounding. Zero inclusion also keeps
a nearly constant channel from dominating the mean. Compute widths and ratios in host FP64.

Require biases on the norm and downstream projections and a shift that reaches every output. A masked key bias, zero
padding or inserted zeros between input positions can invalidate the shift. All three methods clip scales to
$[10^{-3},10^{3}]$ by default, so complete range alignment is conditional. Reject parameters that overflow on return to
their storage dtype. If no bridge qualifies, fail unless `allow_empty=True`.

**Statistics after a migration.** Statistics can follow the model instead of being collected again. With
$D = \operatorname{diag}(s)$:

$$
X'^\top X' = D^{-1}\left(X^\top X - \Sigma\delta^\top - \delta\Sigma^\top + N\delta\delta^\top\right)D^{-1}, \qquad
\Sigma = \sum_n x_n.
$$

Accumulate the two symmetric cross terms in bounded FP64 row blocks and round the transformed moments once to FP32.
Reject overflow. A nonzero shift invalidates the available mean magnitudes and extrema. Recompute the diagonal from the
transformed full Gram matrix or drop a diagonal-only estimate. A shift larger than ten times the input spread flags
possible cancellation even if every number is finite. Weights sharing a record continue to share it only for identical
transforms. Prefer fresh collection after migration, as in the pipeline.

**Lineage.** Rescaling changes parameter values and can change finite-precision outputs. Reference fine-tuning deltas
and cached `PMT` features against the migrated model.

### 7. Weight Quantization

`min_filter_fan_in` replaces the channel threshold for convolutions only when set. A filter sees (input channels /
groups) × kernel volume. The topology report records both dimensions even for retained weights. A 128-channel depthwise
3 × 3 kernel has width nine. A 7 × 7 RGB kernel has width 147. Grouped scale blocks over spatial axes remain
unsupported, including on pointwise convolutions. Keep the unselected weight in the byte budget.

For each transposed-convolution axis, count the kernel taps satisfying (output + tap × dilation − low padding) mod
stride = 0 for each residue. Multiply per-axis counts and channels per group for interior support. Edges can reduce
support further. The [folded Hessian test](../../tests/quantize/test_input_stats.py) checks pooled products against
actual layer outputs. The four phases of a stride-two 2 × 2 kernel have disjoint support and can still produce a
full-rank pooled Gram.

**Packed lookups** require an explicit plan and `packed_embeddings="rtn"` or `"mse"`. A discrete ID lookup has no dense
input covariance. Require ordinary unshared sub-byte embedding tables with last-axis packing. A lookup-only plan cannot
request MagR, error propagation or explicit bias correction. The pipeline disallows combining this option with
allocation or reconstruction, measures drift before packing, and reports the requested and effective methods. See
[logical identity](03-core-qat-and-qlora.md).

**Weight fitting.** For a group of shared inputs $\tilde{x}$, let $\tilde H = \mathbb{E}[\tilde x\tilde x^\top]$ denote
the undamped second moment. Plain rounding (`"rtn"`) uses the range of the weight. `"mse"` searches a weight-only range
minimizing reconstruction error. These methods need no input statistics unless another option requires them. A
deterministic floor spec retains its rounding rule even in the plain baseline. Nearest is the default.

**GPTQ** is the default solver. It greedily quantizes columns and feeds each error back to the remaining columns. Use
activation order by default, decouple dead channels and initially damp the active diagonal by 1% of its mean, with a
floor of $10^{-30}$. Lignax retries failed factorizations with tenfold damping up to six times. Denote the resulting
matrix by $\tilde H_\lambda$. Reuse one reversed Cholesky factorization per shared input for all selected weights.
Retain the direct triangular root only when a CLoQ solve also needs it. Zero inputs or a failed factorization fall back
to plain rounding with a recorded reason. Nonfinite inputs, outputs or proxy errors are errors.

Use the stored compute dtype when decoding a candidate. Report $\operatorname{tr}((T-\hat W)\tilde H(T-\hat W)^\top)$
for both the actual fit and the plain rounding of the original weight. This is mean squared vector error before bias
correction, summed over output components. The solver uses damping and the reported metric uses the observed moment. If
the two candidates coincide, reuse the error. Keep writing and reducing 2-bit codes in separate programs on paths where
CUDA fusion is unsafe.

**Error propagation** is optional. For input $x$ from the floating prefix and $\tilde x$ from the current prefix, use
the QEP target

$$
T = W + \alpha W G^\top \tilde{H}_\lambda^{-1}, \qquad G = \mathbb{E}\left[\tilde{x}(x - \tilde{x})^\top\right].
$$

With zero damping, invertible $\tilde H$ and $\alpha=1$ this is the continuous least-squares solution in
[QEP, equation 6](https://arxiv.org/html/2504.09629v3). The implementation scales the correction and uses the damped
factor. GPTAQ studies the same asymmetric calibration problem with a different update during quantization. The default
`error_prop_alpha=0` avoids a second activation stream and its dense cross moment.

With error propagation, each group is observed again after the earlier groups of its block are quantized. If a whole
block is observed at once, several of its layers compensate the same error. Relative output error of DINOv2 ViT-S with
4-bit weights:

| Method                                                                 | Error |
| ---------------------------------------------------------------------- | ----- |
| Rounding                                                               | 0.376 |
| GPTQ, one pass per block (the default)                                 | 0.102 |
| GPTQ, one pass per group                                               | 0.097 |
| Error propagation, $\alpha = 0.5$, one pass per group (as implemented) | 0.073 |
| Error propagation, one pass per block                                  | 0.139 |
| The same with bias correction                                          | 1.46  |

Plain GPTQ keeps one pass per block if the statistics fit in memory, as more passes gain little. Error propagation only
works in streamed trunks. Other weights get plain GPTQ, and the report says so. The cells of a `DEQBlock` have no order
of layers to propagate along.

**MagR** (`magr=True`, experimental) applies a row-wise proximal update after target correction. It penalizes the row
infinity norm while controlling the change in outputs under the original second moment with a small ridge. Defaults are
200 iterations, penalty $10^{-4}$ and ridge $10^{-4}$. Record the largest magnitude before and after. The reported
quantization error still uses the target before magnitude reduction.

**Bias correction** removes the mean output error: $\Delta b = W \bar{x} - \hat{W} \bar{\tilde{x}}$.

- Without error propagation, both means are the observed one. A second stream for the float mean alone would double the
  cost of plain rounding.
- `"auto"` turns it on where mean inputs exist, except for plain GPTQ, whose uncentered Hessian already penalizes mean
  errors. `True` can still help GPTQ if inputs have large means.
- Biases are never created, as this would change the model signature. The key bias that `MaskedKeyAttention` ignores
  stays as it is.

Check the corrected bias in its original dtype. For an unobserved fit with no output proxy, check the source in FP32 and
separately check the decoded weight in its deployed dtype. A saturating format can otherwise hide invalid input values.

**Weights without a Hessian.** Grouped convolutions use weight-only rounding or MSE. For unsupported or unobserved
weights that need GPTQ or MagR, `unobserved_weights` chooses an error by default, `"skip"` to retain floating weights or
`"rtn"` to round them.

### 8. Block Reconstruction

`reconstruct_blocks` learns for each weight whether it rounds up or down, so that the output of the whole block stays
close to that of the float block. Scales stay those of the initial weights, which come from another method
(`warm_start`) or from rounding to nearest. Each block is trained on the outputs of the quantized blocks before it.

**Rounding.** A variable $V$ per weight places it between its two neighbors on the grid, as in AdaRound:

$$
h(V) = \operatorname{clip}\left(1.2 \, \sigma(V) - 0.1, \; 0, \; 1\right), \qquad
R = \lambda \operatorname{mean}\left(1 - |2 h(V) - 1|^{\beta}\right).
$$

Average penalties within each weight and then equally across weight leaves. Count updates from one. The penalty is zero
before the 20% warmup boundary. At the boundary it takes weight $\lambda=0.05$ by default and $\beta$ decays linearly
from 20 to 2 on the last update. The defaults are 1,000 FP32 Adam updates, learning rate 0.02, moment coefficients 0.9
and 0.999 and epsilon $10^{-8}$. Use 16 examples per microbatch and 50 updates per compiled scan. These are Meristax
defaults. The optimizer parity control below uses its own fixed learning rate.

Lignax supplies `ptq.rectified_sigmoid` for both interpolation and this penalty. The private Adam step was checked
against [Optax](https://github.com/google-deepmind/optax) 0.2.8 on CPU with JAX 0.11.2. Starting at zero, 1000 updates
at learning rate 0.01 on 128 FP32 coordinates differed by at most 3.28 × 10⁻⁷. The control used standard normal
gradients (NumPy seed 42), a zero coordinate, two coordinates scaled by 10⁻⁸ and 10⁴, and 60 zero-gradient steps for the
remaining coordinates starting at step 400. The permanent test checks the published Adam and AdaRound equations
independently.

**Rollback.** Evaluate the initial, soft and hard weights on all replay examples. Fail if the initial loss is nonfinite.
Use the sign of the logit to choose a hard neighbor, breaking zero upward. This avoids misclassifying a tiny negative
logit when the sigmoid rounds to 0.5. Accept only finite logits, a finite soft loss and a strictly smaller hard loss.
Ties and divergence keep the initial codes. Report the hard versus soft gap, the fraction near binary and the decision.

**Loss.** The default `loss="mse"` compares the valid elements of every inexact output. The experimental `loss="fim"`
borrows the diagonal-plus-low-rank idea from FIMA-Q. It uses a task-gradient sketch of the first output. For error
vectors $e\in\mathbb R^D$ the term is

$$
\frac{1}{D}\left(e^\top \operatorname{diag}(d) \, e + \lVert F^\top e \rVert^2\right), \qquad
F \in \mathbb{R}^{D \times r}, \quad r = 16.
$$

The default rank is capped at the output width. Differentiate `loss_fn` on one example at a time. Summarize the FP32
gradient rows with a host FP64 [Frequent Directions](https://arxiv.org/abs/1501.01711) sketch. Diagonalize a row Gram
matrix of at most $2r$ rows, subtract the next squared singular value and keep the leading $r$ directions. Track exact
sums of squares separately and clip the residual diagonal $d$ at zero. Normalize the resulting matrix to mean diagonal
one. Reject zero or nonfinite gradient energy. The FP32 summaries for 40 blocks of width 4096 and rank 16 take about
10.6 MiB. Compression depends on row order. Fold mapped axes before sending the gradients to the host with
[ordered I/O](https://docs.jax.dev/en/latest/external-callbacks.html#exploring-io-callback). On an explicit mesh, both
Fisher estimators replicate the batch axis for the sequential per-example scan. Budget for that gather or use smaller
batches.

**Padded outputs.** This is a local extension to the block objective. Read the block's boolean `valid_mask` keyword or
its `_quant_output_mask` declaration for a different call signature. Never infer validity from zero values or attention
visibility. Require consistent mask presence across batches, identical float and student masks, a mask broadcastable to
every scored output and positive total support. Mask both operands before subtraction and mask the first output's task
gradient before sketching. The tap passes the original derivative to earlier blocks. The caller must also mask the task
loss. The block remains responsible for numerical safety inside its own computation.

For a group of equal shapes with $N$ scored elements including padding and $V$ valid elements, zero invalid residuals
and scale the mean error by $N/V$ during training. This keeps uniform sampling of examples unbiased for the valid
element mean. Allocate scan chunks in proportion to $V$, skip empty groups and evaluate hard and soft objectives over
all valid elements across shapes. Preserve the same normalization on device, in RAM and on disk. For Fisher weighting
count only the first output. The report records mask presence, included elements and exclusions. These counts describe
the objective, independently of any task-loss reduction or the size of the activation calibration set.

**Activation noise and evaluation.** `activation_aware=False` by default. When enabled, require an activation plan and a
key. Draw independent Bernoulli masks per activation element with probability 0.5, including token axes under nested
`vmap`, as in QDrop equation 9. A masked-in element uses its quantized value and the other branch keeps the original
value. During reconstruction, fixed and learned specs use dynamic absmax or minmax ranges. Reported losses and rollback
always apply the full activation grid without random bypass. The temporary quantizers disappear after reconstruction.
Calibrate the final activation ranges separately on the resulting weights.

**Replay.** `ReconstructionConfig.replay_chunk_size` bounds the examples joined on the device (256 by default, at least
`micro_batch_size`). Each source batch must also fit for a forward pass. Without a mapped example axis a batch is one
indivisible example. Small sets stay on the device. Larger sets borrow the current block's inputs from the quantized
stream and cache float targets once, within the host budget left by both streams or under `memmap_dir`. The two streams
advance independently. A changed quantized prefix determines the next block's inputs. No replay data survives its block
or crosses a model, split or call. Temporary files are cleaned up on success and failure.

Group examples by their shapes, dtypes, call configuration and shared values. Draw the same shuffled row indices and
QDrop decisions for a full `scan_chunk` before splitting its optimizer steps for transfer. Gather only those rows on the
host. Evaluate in original order with a running sum across chunks, including a partial final microbatch. Weight groups
by their output element counts for both scheduling and rollback. Smaller chunks trade device memory for synchronization
and transfers. Shuffling still needs integer indices for a full permutation.

On one RTX 4080 with JAX 0.11.2, reconstructing the first fixture block from
[`test_reconstruct_blocks.py`](../../tests/quantize/test_reconstruct_blocks.py) gave the following measurements. Each
row ran twice in a fresh process, using NumPy standard normal FP32 batches of shape `(32, 512, 8)` seeded with 42, 20
Adam steps, microbatches of 16, scans of 10 and a RAM cache. GPU peak is JAX's allocator peak minus live bytes after
model construction. RSS includes the process and compiler. Times include collection, transfers and loss checks.

| Examples | Device limit | GPU peak (MiB) | Host peak (MiB) | First / warm run (s) |
| -------- | ------------ | -------------- | --------------- | -------------------- |
| 256      | 64           | 183.0          | 1132            | 3.090 / 0.148        |
| 1024     | 64           | 183.0          | 1179            | 3.100 / 0.270        |
| 1024     | 1024         | 197.3          | 1158            | 2.806 / 0.226        |

Both 1024-example runs accepted the same hard loss (0.00284077). The lower peak cost 44 ms in the warm measurement. This
small block illustrates the transfer tradeoff. Retest on the intended sequence lengths and hardware.

**Independent rollback control.** The [rollback benchmark](../../benchmarks/reconstruction_rollback.py) adds a
validation veto to the hard W4 blocks that improved on the fit split. It fits once from RTN, replays validation through
the accepted prefix and compares both roundings against the floating target. A rejection cannot be reversed, and later
blocks keep their original fitted parameters. The control reuses inputs from the fit-only prefix, which become stale as
soon as the veto changes an earlier block. Test rows are drawn after both decisions.

Across ten random three-block MLPs with one fit row, 128 validation rows and 512 test rows per model, the veto rejected
5 of 22 fit approvals. Mean final test MSE rose from 6.45e-5 to 6.62e-5 (6.90e-5 with stale inputs). With 16 fit rows
all 30 blocks passed both checks and mean MSE stayed 3.61e-5. A local validation gain can worsen end-to-end error. Keep
this experiment separate from the fit-only decision in `reconstruct_blocks`.

**Reconstruction and fixed-code recovery on a pretrained encoder.** Better agreement with the teacher did not reliably
improve retrieval. Keep RTN as a control even when all blocks accept reconstruction. Compare the final artifact with the
actual serving index.

A descriptive single-RTX 4080 run used JAX 0.11.2, FP32 DINOv2 ViT-S/14 with registers and the input snapshots from the
[encoder comparison](../../benchmarks/ptq_comparison.py). It took consecutive CIFAR-10 training rows from offset 36,000
for 1,024 documents, 64 calibration images, 256 recovery images and 2,048 evaluation queries. There were no duplicate
RGB hashes within this split. Images were resized to 112 × 112 with bicubic interpolation, then normalized as in the
comparison. Ten nearest normalized class-token embeddings vote by cosine similarity, breaking distance ties by document
order and class ties by lowest label. The FP32 teacher got 1,389 of 2,048 right (67.82%).

For 48 W4 per-output linear weights in 12 blocks, start from the fractional gate initialization with the same scales as
RTN. Use
`ReconstructionConfig(loss=..., num_steps=..., scan_chunk=50, micro_batch_size=8, replay_chunk_size=16, fim_rank=16)`
with eight calibration batches. The MSE path uses no labels. The experimental Fisher sketch uses 64 calibration labels
and class prototypes computed from the 1,024 labeled teacher documents. Normalize each class sum and use ten times
cosine similarity as the logits for cross-entropy. This changes both the objective and supervision.

A timing-only run at seed 31 interpolated between 200 and 1,000 MSE updates per block and rounded to the closest 50.
This chose 450 updates before query evaluation. With arm order rotated across seeds 17, 37 and 71, median warm times
including collection were 2.76 s for 200 MSE updates, 5.86 s for 450 MSE updates and 5.82 s for 200 Fisher updates.
These exclude shared document encoding, prototype preparation, recovery and initial compilation. Every block passed the
fit-only hard check. Every saved directory used 14,116,443 bytes, including metadata.

Recovery trained only the scales with Auxinax AdamW, constant learning rate 2e−5, no decay and 32 batches of eight. The
objective was mean squared Euclidean distance to the normalized teacher embeddings. All 48 scale arrays changed and
every integer code stayed fixed. All 20 checkpoints were reloaded in a separate process with matching digests. Each cell
gives the mean before and after recovery. RTN has one pair.

| Initial model | Query cosine to teacher | Accuracy with teacher index | Accuracy with rebuilt index |
| ------------- | ----------------------: | --------------------------: | --------------------------: |
| RTN           |         0.6842 → 0.8325 |             66.80% → 64.94% |             69.29% → 69.48% |
| MSE, 200      |         0.8598 → 0.8843 |             64.62% → 66.72% |             66.13% → 69.40% |
| MSE, 450      |         0.8696 → 0.8893 |             64.81% → 67.53% |             66.98% → 69.74% |
| Fisher, 200   |         0.8582 → 0.8828 |             64.84% → 67.90% |             67.09% → 70.57% |

After recovery the Fisher advantage over MSE at similar elapsed time was 0.37 percentage points with the teacher index
and 0.83 after rebuilding. Individual seeds gained 23, 3 and −3 correct queries in the first case, then 0, 52 and −1 in
the second. Averaging the paired differences across seeds first gave query-level standard errors of 0.53 and 0.55
points. The same 2,048 queries were reused. This measures query variability conditional on the fitted models and index.
It does not account for training or document sampling uncertainty. Retain the Fisher option for experiments and confirm
decisions on fresh data.

**Limits.** Only streamed trunks are reconstructed. `non_sequential` decides about the other weights (float by default,
initial quantized values or an error). Only one JAX process may run, because processes would learn different roundings.

### 9. Mixed Precision

#### Candidate scores

`score_sensitivity` is a deterministic rounding proxy. Let $E=W-\hat W$, with the candidate decoded in its deployment
dtype before FP32 scoring. Each group represents one logical weight. The float option `None` has zero damage. A
candidate format must have a supported storage width of 2, 4, 8, 16 or 32 bits and a layout that fits that weight.
`candidate_filter` can further restrict proxy scoring. An empty candidate set is an error.

| Metric                         | Estimated damage                | Inputs                                                                     |
| ------------------------------ | ------------------------------- | -------------------------------------------------------------------------- |
| `"hessian_trace"`, the default | $\operatorname{tr}(E H E^\top)$ | Floating-prefix observations or full or diagonal moments                   |
| `"fisher_diagonal"`            | $\sum F \odot E^2$              | A scalar task loss and examples, or a supplied finite nonnegative diagonal |
| `"sse"`                        | $\sum E^2$                      | The weights alone                                                          |

The input moment describes local linear-output error. HAWQ's task Hessian and this matrix measure different quantities.
A diagonal approximation drops feature correlations. Empirical Fisher uses the mean of squared per-example gradients,
with rematerialized blocks and FP32 accumulation. Donate only the running sums to the compiled update. Preserve model
and example buffers. When only operation counts are needed, Fisher and SSE read the first trace without rechecking
shared probes. Reject nonfinite damage and, by default, weights with zero damage for every quantized choice. Use
`allow_zero_sensitivity=True` only after checking coverage and exact representability.

`score_fitted` fits linear candidates with GPTQ by default, or weight MSE, with a default minimum input width of 64.
Detach activation wrappers, use a floating prefix and omit bias correction. Pass independent units as `PTQBatch`
objects. With no `score_batches`, score on all fitting rows and label the estimate `in_sample`. Otherwise require
nonempty disjoint IDs and coverage in both splits. Snapshot each split's batch references and IDs together before
computing either moment. Keep the input contents stable. Neither mode creates a hidden split.

- GPTQ factors the fitted second moment once per shared input and tries each candidate against that factor. Use the
  separate scoring moment for the output error. Both moments count against the window budget. MSE needs only diagonal
  coverage statistics on a separate fit split and uses the full scoring moment for ranking.
- For both, compute the trace in the table with the actual fitted residual and the undamped scoring moment. Permit
  finite zero damage on this path and record GPTQ fallbacks to plain rounding. Include split IDs, fitting counts, fit
  rows per feature, exclusions, scoring counts and `fixed_storage_bits`. Keep the table private when IDs are sensitive.
- Earlier quantized layers, bias correction and joint format choices can change downstream error. Refit the whole plan
  and score the resulting artifact on independent task data. See [recipe comparison](08-recipe-comparison.md).

#### Costs and search

`storage_bits` counts the canonical packed payload of selected arrays including scales, zero points, global scales and
row padding. A 1 × 1 convolution under default last-axis packing can cost one byte per code even with W2 or W4. For an
OIHW kernel an explicit compatible `row_ndim=3` packs IHW together. `weight_bitops` multiplies the logical weight width
by estimated MACs. Treat this as a workload proxy. Neither measure predicts serialized metadata, device replication,
workspace or latency.

Serialize the `lignax.allocate.SensitivityTable` with the original named specs and model identity for repeated budget
sweeps. For one cost use `allocate_lp_hull`. Its relaxation provides a lower bound and a feasible discrete selection
gives an upper bound. For multiple constraints use `allocate_milp` with `lignax[milp]`. Inspect solver status, stop
reason, bounds and realized costs before claiming an optimum. `allocation_to_quant_plan` validates selected names,
adapts convolution scales and omits floating choices from the plan. Each scored option carries `weight_layout` metadata
with the shape, source dtype and adapted spec. A custom estimator may only have a portable encoding, rounding mode and
scale floor. Preserve weight identity and custom callables separately. Recompute each selected group's reported
`storage_bits` across all its members, including float choices. This also applies to external tables without layout
metadata.

The pipeline's `MixedPrecisionConfig` uses proxy scores. Set exactly one of `avg_bits`, `max_bytes` or `budgets`. The
budget covers targeted weights including any that an otherwise applicable metric skipped. These consume their widest
available quantized candidate if present. For a whole-model payload limit, reserve all untouched arrays separately and
check packed bytes of the completed tree. Measure actual files for file limits. The
[encoder benchmark](../../benchmarks/ptq_comparison.py) compares proxy and fitted selections under identical
targeted-weight budgets and checks the packed bound after refitting.

#### Ranking controls

[Hu and Ramachandran](https://arxiv.org/abs/2609.01587) evaluate the accuracy recovered by raising individual layers to
higher precision. A large local residual alone does not establish a model-level benefit. Compare the chosen precision
mix with a uniform change at the same realized cost when one is feasible.

Run `python -m benchmarks.fitted_ablation --seeds 20` with Auxinax and `lignax[milp]`. The
[two-block control](../../benchmarks/fitted_ablation.py) uses a correlated input and the first output coordinate of a
floating teacher. Each seed has 32 rows for fitting and ranking, 16 for a veto and learning-rate selection, 32 for four
scale updates and 128 reserved until all choices are frozen. Each 768-byte model has 192 fixed bytes and upgrades two of
four equal-sized projections from W4 to W8. Refit all four methods using the same 32 rows after ranking.

With JAX 0.11.2 at highest matmul precision, CPU and RTX 4080 chose the same allocations for all 20 seeds. The exact
solver matched enumeration of additive damage. The hull solution had zero excess on this equal-cost problem. Regret
compares each model with the lowest **actual** readout MSE among the six equal-byte models. Errors are means across
seeds in units of `1e-6`.

| Ranking            | Fit and score rows | Readout MSE | Regret | Best of six |
| ------------------ | ------------------ | ----------: | -----: | ----------: |
| Rounding proxy     | 32 shared          |       17.20 |  10.94 |        1/20 |
| Fitted GPTQ        | 32 shared          |       17.23 |  10.97 |        2/20 |
| Fitted GPTQ        | 16 + 16            |       15.97 |   9.71 |        2/20 |
| Masked readout MSE | 16 + 16            |        8.72 |   2.46 |        9/20 |

Only the last arm ranks by the downstream readout. It excludes two NaN padding rows, agrees with direct scoring and
rejects an empty mask. Save and reopen its table and allocation without the custom scorer. Keep this plan fixed for two
100-step reconstruction runs per block, using chunks of eight, microbatches of four and rank two for Fisher. An
independent deliberately poor block tests the veto. MSE reconstruction reverted 32 of 40 blocks and reduced mean readout
error from 8.72 to 8.51. Fisher reverted 24 and reached 7.22. Fresh fixed-code AdamW recovery then reached 6.98 and 6.12
respectively. The common pilot chose `1e-4` in just one seed. In the rest it chose the smaller rate derived from the
minimum physical scale and half a code bin over four updates. This control measures the value of matching a known
readout on a synthetic task. It does not justify a default ranking or recovery rate.

The [encoder benchmark](../../benchmarks/ptq_comparison.py) also checks whether local W4 damage predicts the effect of
returning a group to floating point. This follows the operation-level control described by
[NNCF](https://github.com/openvinotoolkit/nncf/discussions/2639). Fit a W4 GPTQ baseline with explicit bias correction
using moments collected from the floating model. Select the three largest fitted W4 errors before looking at task
metrics, breaking ties by group ID. Independently restore each group's original weights and any biases the fit
corrected. Keep every other group fixed. Verify the raw features on all documents and queries against rebuilding that
plan from the original model with the same input moments. A sequential refit can change later weights and belongs in a
separate experiment. Report the full model's packed bytes, frozen and rebuilt index results, restoration and refit times
and the number of weights refitted. These trials test sensitivity. They do not select a deployment.

On the [512-query DINOv2 workload](../research/performance.md#quantized-encoder-comparison), each trial restored one
weight and one bias among 48 fitted weights. The raw features of all 1,024 corpus and query images matched a fresh
47-weight fit exactly. Each change improved mean cosine agreement with the float encoder and reduced accuracy on the
frozen index. RTX 4080 timings below exclude inference. The initial fit warmed compilation caches.

| Restored weight                           | Packed bytes | Frozen correct | Rebuilt correct | Restore ms | Fresh fit ms |
| ----------------------------------------- | -----------: | -------------: | --------------: | ---------: | -----------: |
| None, fixed-input W4 with bias correction |   14,080,512 |            312 |             310 |          — |            — |
| Block 10 MLP input                        |   16,138,752 |            307 |             311 |       3.22 |          467 |
| Block 9 MLP input                         |   16,138,752 |            304 |             313 |       3.31 |          378 |
| Block 3 attention QKV                     |   15,624,192 |            306 |             312 |       3.43 |          474 |

The [independent projection benchmark](../../benchmarks/sensitivity.py) fits W4 and W8 with shared factors. Across ten
seeds it upgrades the eight largest estimated benefits among 32 equal-cost 64 × 128 projections. Use only the last 2,048
rows for final errors and the hindsight oracle. Report regret relative to that oracle, rank correlation and overlap of
the eight selected projections. The 16+16 and 32+0 runs share the same 32 training vectors and test rows. For 32 or 512
fitting rows the separate ranking diagnostic draws 256 additional samples.

On an RTX 4080 with JAX 0.11.2 and highest matmul precision, 512 independent fit rows gave test errors of 3080.22 using
the rounding proxy and 3080.65 after fitting. With correlated features the same two methods gave 638.18 and 347.79.
Their average top-eight overlaps with the oracle were 1.9 and 8.0 for correlated inputs. With only 32 available
correlated rows, fitting all 32 gave 1535.05. Using 16 for fitting and 16 for independent ranking gave 2113.48. These
synthetic controls motivate reserving extra ranking data deliberately.

### 10. CLoQ

`apply_cloq` fits LoRA factors for the observed projection inputs. Let $R=W-\hat W$ use the actual decoded base, $c$ the
LoRA multiplier and $H$ the undamped input second moment. Respect transposed storage and restrict the fit to the
configured projection segments. Zero the columns of $R$ for dead inputs before fitting so they do not consume rank. Use
the same activity permutation $\pi$ and damped factor as GPTQ. In permuted coordinates let
$U^\top U=H_{\lambda,\pi}^{-1}$, with dead channels decoupled. Lignax's reversed Cholesky directly supplies $C=U^{-1}$
and $C C^\top=H_{\lambda,\pi}$.

1. Minimize $\|(R-cBA)_{:,\pi}C\|_F$ over the requested adapter rank. A single factorization serves every projection
   sharing the observed input. Retain $C$ only for a group containing an adapter.
1. Compute the rank-$r$ SVD approximation $R_{:,\pi}C \approx P\Sigma Q^\top$. With `svd="full"` the truncated SVD
   solves the damped objective in exact arithmetic. The default `"lowrank"` uses eight extra directions and two
   QR-stabilized power iterations. Apply $C$ to thin matrices during projection and back-projection to avoid
   materializing the full whitened residual. Use a full SVD when $r+8$ reaches the smaller matrix dimension.
1. Set $B=P\Sigma^{1/2}/\sqrt c$ and $A_{:,\pi}=\Sigma^{1/2} Q^\top U/\sqrt c$. Undo the permutation and mask dead
   columns of $A$ and excluded rows of $B$. Round factors to the base compute dtype before computing diagnostics.

Report `whitened_residual_norm` and `whitened_error_norm` from the **undamped** moment. For the segment-restricted
residual $D$ before or after applying the stored factors, these are $\sqrt{\operatorname{tr}(D H D^\top)}$. Compute the
remaining error directly. Recover the initial norm with low-rank cross terms, reusing one dense product with $H$.
Rescale before squaring and accumulate products in FP32. `relative_base_residual` measures the full weight mismatch
$\|W-\hat W\|_F/\|W\|_F$ before segment masking. A supplied base triggers a warning if this exceeds both 0.5 and twice
the plain rounding ratio. Check model lineage, especially after scale migration.

Default `base_method="gptq"` fits a base progressively when observing live blocks. `"rtn"` and `quantized_base` observe
an already quantized prefix. A saved input bundle instead fixes the moments to its source model and must match the
floating reference digest unless `allow_stale=True`. Require positive support, a nonzero Hessian, a converged
factorization and `percdamp >= 0.01`. Reject unrepresentable factors and nonfinite diagnostics. A key is required for
randomized SVD and for ordinary floating LoRA targets outside the plan. Unadapted planned layers still receive quantized
weights.

`apply_loftq` is the data-free alternative. It alternates dynamic nearest quantization of the unadapted remainder with a
Euclidean residual SVD, one iteration by default. The unweighted subproblem corresponds to $H=I$. Both initializers
share the SVD and placement helpers. Wait for each fitted layer before starting more device transfers so workspaces do
not accumulate across layers.

To compare independently fitted adapters, check the decoded base, the scaled product $cBA$ and its residual on the same
inputs. Singular vectors can change sign or rotate within a repeated singular subspace. Different factors can therefore
represent the same update. A fixed key controls the random sketch, while
[GPU kernel selection](../research/performance.md#quantized-encoder-comparison) can still affect the numerical result.
For a checkpoint round trip, compare the actual stored factors exactly.

Adapters carry metadata with the prefix `cloq_`. The prefix `calibration_` is taken: fine-tuning bundles read such keys
as references to EVA artifacts. To save the result, save the stripped base with `save_model` and the adapters with
`save_delta`.

### 11. Pipeline and Public API

```mermaid
flowchart LR
    CHECK["Check options"] --> MIG["Migration: smoothquant or repq_ln"]
    MIG --> ALLOC["Allocation"]
    ALLOC --> AWQ["Migration: awq"]
    AWQ --> W["Weights or reconstruction"]
    W --> ACT["Activations"]
    ACT --> AUDIT["Audit and report"]
```

`quantize_ptq` takes `weights`, `activations`, `migration`, and `reconstruct`, and needs at least one of the first
three. Each is a frozen settings object. The first three also accept a shorthand for their main field: a `lignax.QSpec`,
a plan, or the name of a migration method. The order follows from what each stage needs:

- SmoothQuant and RepQ-ViT do not depend on weight formats, so they run first, and all later statistics describe the
  migrated model.
- AWQ optimizes for the target formats, so it waits for the allocation. With the Hessian metric, one set of statistics
  serves both.
- Reconstruction starts from the weights that `weights` describes, without bias correction. It excludes error
  propagation and MagR, which move the target away from the float weight that it rounds.
- Activation ranges come last, because quantized weights change the activations. Dynamic ranges need no calibration.

**Checks.** Validate options before numerical passes. Use a representative first batch including every modality and
projection. The pipeline can classify a weight reached only on later batches as unobserved, even though a standalone
collector can observe it later. The extra signature checks protect shared inputs and bridges. They do not expand the
initial pipeline selection. Check budget feasibility and chosen formats at allocation time. Reject unused arguments or
layer filters beside an explicit plan. A single-use iterator works only for one pass. Check quantizer health after the
last stage, reusing the weight audit when it is already final.

**Reports.** All reports use logical paths and convert to JSON without NaN or infinity. The topology report, which
`explain_ptq` returns and the pipeline report contains, names each weight that the plan or the layer filters leave in
float, with the reason. Summaries count these reasons. `to_provenance_dict()` gives a compact form for `save_model`.
`measure_stage_drift=True` adds the relative output error after each stage, on the first batch.

**Placement.** Use `device` to stage blocks and solves. For host-side solvers, let the compiler infer intermediate
sharding under a local automatic mesh. Restore the caller's mesh for model execution. When returning replacements,
restore the original sharding for equal shapes and replicate different shapes such as compact scales over the original
devices. With an explicit destination, `apply_loftq` and `apply_cloq` place the returned model there. Without one,
adapter factors follow the same shape rule. Require local ownership of live fit weights when combining them with
device-bound statistics. Verify explicit and automatic meshes against a one-device reference.

## Alternatives Considered

### Alternative A: Conv-BN Folding

- [BatchNorm folding](https://arxiv.org/abs/1712.05877)
  ([AIMET implementation](https://qualcomm.github.io/aimet-pages/releases/latest/techniques/transforms/bnf.html))
  requires fixed statistics. MobileNetV3 uses GroupNorm and ConvNeXt uses LayerNorm. Both depend on the input.
  [PMD's reference BatchNorm](../../src/meristax/vision/models/pmd.py) sits on a residual path. Revisit folding for a
  single-use convolution followed by frozen BatchNorm. Verify float equivalence with nonzero bias and variance near zero
  before recalibration.
- [Cross-layer equalization](https://arxiv.org/abs/1906.04721)
  ([AIMET implementation](https://qualcomm.github.io/aimet-pages/releases/latest/techniques/transforms/cle.html)) needs
  a rescaling that preserves every intervening operation and consumer. Positive scaling does not generally commute with
  GELU or hard-swish. Test equalization separately when the graph permits it.

### Alternative B: Global Rotations and Runtime Hadamard Transforms

[QuaRot](https://arxiv.org/abs/2404.00456) uses [fixed rotations](https://github.com/spcl/QuaRot) to reduce outliers.
[SpinQuant](https://arxiv.org/abs/2405.16406) [learns rotations](https://github.com/facebookresearch/SpinQuant). A
change of basis across a residual stream must preserve all consumers, including adapters. Check float equivalence
through LayerScale, rotary embeddings and residual joins before fitting. Compare a foldable basis with learned and
online transforms only if every path passes. Charge for the transforms left at inference. The
[paired operand transforms](06-low-precision-compute.md) operate on individual products.

### Alternative C: Classes Declare Which Projections Share Inputs

- **Pros:** Explicit, and needs no trace.
- **Cons:** Sharing depends on the call, not on the class. `CrossAttention` gives keys and values the same tensor only
  if the caller passes no separate values, and `Sam3` does pass them. A wrong declaration feeds one projection the
  Hessian of another, without an error. Every class, including those of users, would need a declaration.
- **Reason for Rejection:** One abstract trace gives the answer for the actual call, costs no computation, and also
  finds the bridges out of norms.

### Alternative D: One Runner per Modality

- **Pros:** A loop `for block in model.blocks: x = block(x)` is simple to read.
- **Cons:** Few blocks take one argument. Runners would copy the forward pass of each model, drift from it, and make
  `meristax.quantize` import modality packages.
- **Reason for Rejection:** Capturing the inputs of blocks from outside works for any signature. Whole-model passes
  cover the rest.

### Alternative E: Rewriting Plans for Wrapped Paths

- **Pros:** Solvers could work on models with activation quantizers directly.
- **Cons:** Rules can be globs, regular expressions, or predicates, and cannot be rewritten in general. Models may be
  wrapped in part, and wrapper segments would leak into reports.
- **Reason for Rejection:** Taking the wrappers off and matching both spellings of a path is exact for all rules.

### Alternative F: Gathering Hessians and Vectorized Fisher Gradients

- **Pros:** Little code: extend the gathering of ranges to Hessians, and use `jax.vmap(eqx.filter_grad(...))`.
- **Cons:** Vectorized gradients multiply the size of the model by the batch size. Gathering brings the Hessians of all
  hosts to each host: with 8 hosts and `dinov3_vit7b16`, 140 GiB in total and 2 GiB at a time for the largest (see
  [The Problem](#the-problem)).
- **Reason for Rejection:** Streaming, sums on devices, one example per gradient, and Fisher sketches keep the same
  statistics, or a close approximation for `loss="fim"`, in bounded memory.

### Alternative G: Flat Keywords and Aggressive Defaults

- **Pros:** One function without settings objects, with error propagation and bias correction on by default for the best
  accuracy at low bit widths.
- **Cons:** `method` would mean different things for migration, weights, and activations. Error propagation doubles the
  statistics and only works in streamed trunks. Bias correction overlaps with what GPTQ already penalizes.
- **Reason for Rejection:** Frozen settings follow the pattern of `meristax.finetune`, and the defaults stay on the path
  that works for all models.

### Alternative H: `optax` or `auxinax` for Block Reconstruction

- **Pros:** No optimizer code to maintain.
- **Cons:** `optax` would add a training dependency to a modeling library for a few lines of Adam. `auxinax` builds on
  Meristax, so depending on it would be circular.
- **Reason for Rejection:** A private `float32` Adam step is small and has no public interface.

### Alternative I: An Adam Step in `lignax.ptq`

- **Pros:** All rounding math in one library.
- **Cons:** `lignax` rules out iterative optimizers, and would have to keep their settings stable. Reconstruction trains
  several weights at once, which is the concern of a model library.
- **Reason for Rejection:** `lignax` provides the stateless rounding functions, and Meristax the training loop.

### Alternative J: RepQ-ViT Without Shifts on Bias-Free Models

- **Pros:** `"repq_ln"` would accept every model.
- **Cons:** Without a bias, only the scale can move. The shift defines the method, so the result would be another
  heuristic close to SmoothQuant under a wrong name. Adding biases would change the model signature.
- **Reason for Rejection:** An error that names the two other methods is clearer.

### Alternative K: Statistics on Disk and a `meristax[milp]` Extra

- **Pros:** Hessians could be reused between sessions, and SciPy installed through Meristax.
- **Cons:** Hessians of a 7B model take 17.5 GiB and would need a versioned format. Meristax itself never imports SciPy,
  and each extra adds jobs to the test matrix.
- **Reason for Rejection:** Sensitivity tables are small and enough for budget sweeps. The solver and its extra belong
  to `lignax`.

## Risks & Mitigations

- **Padding biases the statistics.** Use explicit lengths or masks and check site counts. For models with no reliable
  validity signal, calibrate on unpadded examples. Check block-output counts separately and mask the task loss. A
  projection observer cannot determine loss geometry.
- **Migration in low precision.** Extreme scales can overflow `bfloat16`, and repeated rounding adds up. *Mitigation:*
  Scales are clipped, changes are collected in `float32`, and each parameter is rounded once.
- **Fixed points under quantized weights.** A quantized `DEQBlock` may stop converging, and ranges would then be
  measured at the wrong point. *Mitigation:* Convergence is measured, reported, and enforced.
- **Learned rounding gets worse.** Training can diverge or fit the calibration data only in soft form. *Mitigation:* The
  loss after hard rounding decides, and blocks roll back. The report has the losses before and after.
- **Files of the disk cache.** A cache directory could fill up memory, follow a link, or stay behind after an error.
  *Mitigation:* `memmap_dir` must be an existing directory and no link, free space is checked, `tmpfs` causes a warning,
  and the stream removes its own subdirectory.
- **GPU compilers and sub-byte types.** On CUDA, some programs with 2-bit or 4-bit arrays return wrong codes or do not
  compile, which tests on a CPU cannot show. *Mitigation:* An [invariant](../../src/meristax/quantize/EGM.md#invariants)
  of the package says which programs to avoid, and changes to programs that run on the device need tests on a GPU.

______________________________________________________________________

## Non-Functional Requirements

### Performance and Memory

Measured on an RTX 4080 with 4-bit weights and 128 images of 224 x 224. The models are in `bfloat16` and in host memory,
and `device` is the GPU:

| Model           | Parameters | Method                       | Time  | Peak GPU memory |
| --------------- | ---------- | ---------------------------- | ----- | --------------- |
| DINOv2 ViT-g/14 | 1.1B       | GPTQ                         | 43 s  | 0.8 GiB         |
| DINOv3 ViT-7B   | 6.7B       | GPTQ                         | 92 s  | 3.3 GiB         |
| DINOv3 ViT-7B   | 6.7B       | GPTQ with error propagation  | 152 s | 3.6 GiB         |
| DINOv3 ViT-7B   | 6.7B       | SmoothQuant, GPTQ, static A8 | 142 s | 3.3 GiB         |

Methods that differentiate the whole model need more. Estimates for DINOv3 ViT-7B, which were not measured:

| Work                                         | Main contents of GPU memory                                       | Estimate      |
| -------------------------------------------- | ----------------------------------------------------------------- | ------------- |
| `metric="fisher_diagonal"`                   | Weights (12.5 GiB), gradients (12.5 GiB), `float32` sums (25 GiB) | About 50 GiB  |
| `loss="fim"`, gradients at the block outputs | Weights (12.5 GiB) and checkpoints; no parameter gradients        | Over 12.5 GiB |

Both Fisher methods run the backward pass where the model is, also if `device` is given.

Statistics, input chunks, histograms, and the host cache have default limits. The
[contract](../../src/meristax/quantize/EGM.md#memory-limits) lists them, and what happens beyond them.

### Validation, Determinism, and Integrity

- **Arithmetic.** Use highest precision for second moments, adapter projections and error contractions. Fit in FP32.
  Keep FP64 on the host for transported moments and small Fisher sketches. Check finite values after storage casts.
- **Repeatability.** Use inference-mode data and replay the same batches. Reconstruction defaults to key zero for
  shuffling. QDrop and randomized SVD require explicit keys. Check deterministic inference separately.
- **Integrity.** Match model digests, candidate specs and logical paths. Verify reload, measure errors on the deployed
  dtype and qualify runtime behavior separately from the solver's local objective.
- **Independent checks.** Compare [input moments](../../tests/quantize/test_input_stats.py) with explicit rows and
  patches across masks, ragged batches, shards and processes. Verify [migration](../../tests/quantize/test_migrate.py)
  against transformed weights, include varying fanout and overflow. Compare
  [GPTQ and bias correction](../../tests/quantize/test_ptq_weights.py) with direct output errors. Check
  [reconstruction](../../tests/quantize/test_reconstruct_blocks.py) against the published optimizer and rounding
  equations, hard rollback and chunk-invariant sampling. Compare [CLoQ](../../tests/quantize/test_cloq.py) with direct
  whitening and replay after narrowing. Check [candidate damage](../../tests/quantize/test_sensitivity.py) per layer and
  compare small allocations with exhaustive search.
- **Performance checks.** Record cold compilation separately from synchronized steady throughput, device peak memory and
  host cache use. Include full and short final batches. Confirm that shared factors and stable traces are reused. Keep
  device-specific timings outside portable correctness assertions.

### Compatibility

- `config.json["quantization"]` stays at `schema_version = 1`, and reports go to the open `provenance` field. The
  results load like any other quantized checkpoint.
- Quantization never changes the model signature, and migration changes values only.
- `lignax` is pinned to `>=0.3.0,<0.4.0`. Local development uses the sibling checkout. Test release artifacts from
  isolated wheels.
- `magr=True` and `loss="fim"` are [experimental](../reference/stability.md#explicitly-experimental-surface) and may
  change in a minor release. The other functions and settings are part of the stable public API.

______________________________________________________________________

## Additional Resources

- **Internal specifications and contracts:**
  - [docs/designs/SITEMAP.md](SITEMAP.md), [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md),
    [docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)
  - [docs/reference/stability.md](../reference/stability.md), [docs/dev/testing.md](../dev/testing.md),
    [docs/research/performance.md](../research/performance.md)
  - [src/meristax/EGM.md](../../src/meristax/EGM.md),
    [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md),
    [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md),
    [src/meristax/core/implicit/EGM.md](../../src/meristax/core/implicit/EGM.md)
  - Sibling `lignax` Design 02 (`docs/designs/02-calibration-and-ptq.md` in `lignax`)

### Papers and implementations

The links identify the source algorithms. Local defaults, diagnostics and the approximations described above are
Meristax or Lignax choices. Use the independent checks above to compare the overlapping mathematical contracts.

| Method                 | Source                                                                                                        | Reference implementation                                                                                                                                                                                                   |
| ---------------------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPTQ                   | [Frantar et al.](https://arxiv.org/abs/2210.17323)                                                            | [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)                                                                                                                                                    |
| Patch curvature        | [Optimal Brain Compression](https://arxiv.org/abs/2208.11580)                                                 | [OBC](https://github.com/IST-DASLab/OBC)                                                                                                                                                                                   |
| Asymmetric calibration | [QEP](https://arxiv.org/abs/2504.09629), [GPTAQ](https://proceedings.mlr.press/v267/li25dn.html)              | [QEP](https://github.com/FujitsuResearch/qep), [GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ)                                                                                                           |
| Bias correction        | [Nagel et al.](https://arxiv.org/abs/1906.04721)                                                              | [AIMET](https://github.com/qualcomm/aimet), [local observed-mean variant](../../src/meristax/quantize/_ptq.py)                                                                                                             |
| Magnitude reduction    | [MagR](https://arxiv.org/abs/2406.00800)                                                                      | [AozhongZhang/MagR](https://github.com/AozhongZhang/MagR)                                                                                                                                                                  |
| SmoothQuant            | [Xiao et al.](https://arxiv.org/abs/2211.10438)                                                               | [Channel balancing](https://github.com/mit-han-lab/smoothquant/blob/main/smoothquant/smooth.py)                                                                                                                            |
| AWQ                    | [Lin et al.](https://arxiv.org/abs/2306.00978)                                                                | [Scale search](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)                                                                                                                                |
| RepQ-ViT               | [Li et al.](https://arxiv.org/abs/2212.08254)                                                                 | [LayerNorm reparameterization](https://github.com/zkkli/RepQ-ViT/blob/main/classification/test_quant.py)                                                                                                                   |
| Learned rounding       | [AdaRound](https://arxiv.org/abs/2004.10568), [BRECQ](https://arxiv.org/abs/2102.05426)                       | [AIMET](https://github.com/qualcomm/aimet), [BRECQ block reconstruction](https://github.com/yhhhli/BRECQ/blob/main/quant/block_recon.py)                                                                                   |
| QDrop                  | [Wei et al.](https://arxiv.org/abs/2203.05740)                                                                | [wimh966/QDrop](https://github.com/wimh966/QDrop)                                                                                                                                                                          |
| Adam                   | [Kingma and Ba](https://arxiv.org/abs/1412.6980)                                                              | [Optax](https://github.com/google-deepmind/optax)                                                                                                                                                                          |
| Output Fisher sketch   | [FIMA-Q](https://arxiv.org/abs/2506.11543), [Frequent Directions](https://arxiv.org/abs/1501.01711)           | [FIMA-Q](https://github.com/ShiheWang/FIMA-Q), [Frequent Directions](https://github.com/edoliberty/frequent-directions)                                                                                                    |
| Sensitivity            | [HAWQ-V2](https://arxiv.org/abs/1911.03852), [empirical Fisher limitations](https://arxiv.org/abs/1905.12558) | [HAWQ](https://github.com/Zhen-Dong/HAWQ), [local output and gradient criteria](../../src/meristax/quantize/_sensitivity.py)                                                                                               |
| Allocation             | [HAWQ-V3](https://arxiv.org/abs/2011.10680), [Sinha and Zoltners](https://doi.org/10.1287/opre.27.3.503)      | [HAWQ](https://github.com/Zhen-Dong/HAWQ), [SciPy MILP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html), [pipeline allocation](../../src/meristax/quantize/_allocate.py)                    |
| Adapter initialization | [CLoQ](https://arxiv.org/abs/2501.18475), [LoftQ](https://arxiv.org/abs/2310.08659)                           | [CLoQ author repository](https://github.com/AozhongZhang/CLoQ/tree/5eddc67a9434b4817f7d329c271ec1d8de184324) (README only), [local CLoQ](../../src/meristax/quantize/_cloq.py), [LoftQ](https://github.com/yxli2123/LoftQ) |
| Randomized SVD         | [Halko et al., algorithm 4.4](https://arxiv.org/abs/0909.4061)                                                | [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/utils/extmath.py), [local implicit root products](../../src/meristax/quantize/_qlora_stream.py)                                              |

## Future Improvements

- **Fixed rotations for frozen weights.** [Low-precision compute](06-low-precision-compute.md) already supports online
  random Hadamard transforms on compatible operands. Lignax rejects online rotation on a pass with a frozen `QArray`. A
  distinct experiment would persist a fixed orthogonal basis, fit GPTQ on inputs and weights in that basis and rotate
  the deployed inputs identically. Compare extra transforms, latency, memory and task quality against an unrotated W4A8
  control.
- **Additional storage widths.** Extending mixed precision to 3-bit or 6-bit choices would need a canonical packed
  representation, checkpoint round-trip tests and cost checks before widening the allowed candidate widths.
- **Statistics on disk:** a versioned file format for Hessians, if reusing them between sessions becomes a common need
  (see [Alternative K](#alternative-k-statistics-on-disk-and-a-meristaxmilp-extra)).

### When to change the calibration sample

[A PyTorch calibration study](https://arxiv.org/abs/2612.26652) found that changing the execution backend can affect the
fitted checkpoint. Repeat the same build first under
[controlled JAX settings](../research/performance.md#quantized-encoder-comparison). Then compare random sampling with
explicit strata by domain or sequence length. For a reusable vision encoder,
[VLE-Quant](https://arxiv.org/abs/2612.21345) selects diverse images by maximizing a regularized log determinant of the
embedding Gram matrix ([code](https://github.com/snudatalab/VLE-Quant)). Separate this choice from its alignment and
distillation losses. [COVERCAL](https://arxiv.org/abs/2604.24008) instead targets coverage of outlier channels in
language models. Check its greedy weighted set cover against exact enumeration on a tiny pool before adapting it to
encoders. The comparison still needs verified author code. Compare at equal sample counts on held-out domains and
include the cost of scanning the full pool.

### When to change the sensitivity score

These alternatives need evidence of lower task regret than [fitted scoring](#candidate-scores) and uniform grouping
under equal byte and time limits. Test them on Meristax encoders before adopting them.

- **Joint weight and activation choices.** Begin with legal [precision pairs](https://arxiv.org/abs/2302.05397) as in
  [AIMET](https://qualcomm.github.io/aimet-pages/releases/latest/techniques/mixed_precision/amp.html). Compare exact
  output replay with the
  [Model Optimizer gradient score](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html)
  ([source](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/algorithms.py)). Weight each
  squared output error by its squared loss gradient. Test an activation-only change and a zero-gradient objective.
  Include backward passes and the cost of enumerating each feasible pair.
- **Type and output effects.** Compare [LampQ](https://arxiv.org/abs/2511.10004)
  [type-aware Fisher scoring](https://github.com/snudatalab/LampQ) with raw Fisher scores across operator types.
  [Quantize by Drift](https://arxiv.org/abs/2610.09227) instead measures the displacement of deployed embeddings. Its
  three held-out encoders all scored below uniform precision at the main budget. Replicate the score from the paper and
  test retrieval on a fixed index before relying on it.
- **Interactions.** [Where Compression Hurts](https://arxiv.org/abs/2612.03270) propagates the actual weight
  perturbation through the output Jacobian. Check a
  [JAX directional derivative](https://docs.jax.dev/en/latest/_autosummary/jax.jvp.html) on the smooth float model
  against central differences, then replay pairs of hard substitutions to detect cancellation. Compare with
  [saturation-aware attribution](https://nvidia.github.io/Model-Optimizer/announcements/20260928-saturation-aware-autoquantize.html)
  in [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/hf_ptq/README.md) when isolated
  scores overestimate combined damage. Without verified author code for drift and directional scoring, check both
  against independent calculations from the papers. Account for retained output vectors and extra passes.
- **Routed experts.** Revisit the [Mixture Compressor](https://arxiv.org/abs/2410.06270)
  [expert selection strategy](https://github.com/Aaronhuang-778/Mixture-Compressor-MoE) only with a routed model.
  Compare against uniform widths at equal total storage. Check rare and unused experts, token alignment, routing
  imbalance and tail latency as traffic changes.

### When to change block reconstruction

Keep the same block inputs, final grid, hardening rule and independent evaluation. Compare with the
[existing rollback](#8-block-reconstruction) at equal elapsed time. Count optimizer state and teacher passes.

- **Clipping and rounding.** Compare [SignRound](https://aclanthology.org/2024.findings-emnlp.662/) and the current Adam
  update with both fixed and learned clipping bounds. Use [Intel AutoRound](https://github.com/intel/auto-round) to
  check the signed step. Then compare [OmniQuant](https://arxiv.org/abs/2308.13137)
  [learned transformations](https://github.com/OpenGVLab/OmniQuant) against clipping alone. Verify float equivalence
  first and charge for transforms that survive deployment.
- **Block training.** [EfficientQAT](https://arxiv.org/abs/2407.11062)
  [Block-AP](https://github.com/OpenGVLab/EfficientQAT) updates weights and quantization parameters together. Check both
  on one step. Measure gains after hardening and again after identical fixed-code recovery so the two effects remain
  distinguishable.
- **Output curvature.**
  [LS-ViT](https://openaccess.thecvf.com/content/CVPR2026/papers/Hwang_LS-ViT_Least-Squares_Hessian_Based_Block_Reconstruction_for_Low-Bit_Post-Training_Quantization_CVPR_2026_paper.pdf)
  [fits diagonal and low-rank terms](https://github.com/hhh7748/LS-ViT/blob/main/utils/block_recon.py) from absolute
  block output changes and KL gradients against the float predictions. Replaying only the unchanged teacher yields zero
  KL gradient. Compare with a dense least-squares solve on tiny cases including zero perturbations. Measure the cost of
  refreshing the estimate against the existing Fisher sketch. The
  [authors' ImageNet results](https://github.com/hhh7748/LS-ViT#results) give 80.41% top-1 at W4A4 and 76.57% at W3A3 on
  DeiT-B. These are external results. Changing the local loss alone would reproduce only part of the method.

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
