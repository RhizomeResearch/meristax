# Calibration, Cross-Layer PTQ, and Calibrated Low-Bit Initialization

- **Author:** clementpoiret
- **Status:** Implemented
- **Date:** 2026-12-14

______________________________________________________________________

## Overview

This specification covers post-training quantization (PTQ) in `meristax.quantize`: how a float model becomes a 2-bit to
8-bit model without labels or training, and with better accuracy than rounding each weight to the nearest level. It
builds on the quantized weights of [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) and the activation quantizers of
[04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md), and on the solvers of
`lignax>=0.2.0,<0.3.0`. Throughout, `mxq` is `meristax.quantize`, `mxft` is `meristax.finetune`, and `mxonnx` is
`meristax.onnx`.

It provides:

- **Activation calibration** from histograms, with min-max, percentile, and mean-squared-error (MSE) ranges.
- **Input statistics** of weights: Hessians $H = \frac{1}{N} X^\top X$, means, and extrema, in bounded memory.
- **Scale migration** between layers: SmoothQuant, AWQ, and the LayerNorm step of RepQ-ViT.
- **Weight quantization** with GPTQ, optional error propagation (QEP and GPTAQ), MagR, and bias correction.
- **Block reconstruction**: learned rounding in the style of AdaRound and BRECQ, with QDrop and a Fisher-weighted loss
  after FIMA-Q.
- **Mixed precision**: sensitivity scores for each weight and format, and allocation under a budget.
- **CLoQ**: closed-form initialization of QLoRA adapters from calibration data.

The design serves two audiences with the same code:

- **Engineers** call `mxq.quantize_ptq`, which runs the stages in a valid order, checks the options before it runs the
  model, and returns a JSON-serializable report that `save_model(..., provenance=...)` accepts.
- **Researchers** call the stages themselves: `explain_ptq`, `collect_input_stats`, `migrate_scales`,
  `score_sensitivity`, `allocation_to_quant_plan`, `quantize_weights`, `reconstruct_blocks`, `calibrate_activations`,
  and `apply_cloq`.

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
- Per-example parameter gradients with `jax.vmap(eqx.filter_grad(...))` multiply the size of the model by the batch
  size. Squaring a batch gradient instead underestimates the Fisher information by about the batch size.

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
- **Padding masks for projections:** no model passes a token mask to its projections. Attention probabilities still
  respect their mask. Calibrate with unpadded or packed sequences (see [Risks & Mitigations](#risks--mitigations)).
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

There are no open questions. Four were settled during the design:

- **Where the rounding optimizer lives:** in Meristax, as a private Adam step (Alternatives
  [H](#alternative-h-optax-or-auxinax-for-block-reconstruction) and [I](#alternative-i-an-adam-step-in-lignaxptq)).
- **Which upstream interfaces stable code may use:** defaults only call interfaces that `lignax` declares `Normative`.
  `magr=True` (a `Provisional` function) and `loss="fim"` are experimental.
- **Whether statistics are stored:** no. `SensitivityTable` and the reports are the stored forms.
- **What happens to models with `eqx.nn.State`:** all methods work with whole-model passes, except `reconstruct_blocks`,
  which needs to run blocks on their own and raises an error.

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
  - Invalid options fail before the model runs on any batch.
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
  - On the ViT, LayerNorms absorb the scale and the shift of each channel, so that one range per tensor fits all
    channels. GPTQ then compensates half of the error that earlier quantized layers pass on.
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
  - Each adapter cancels the part of the quantization error that matters most for the observed inputs.
  - One factorization of each Hessian serves GPTQ and the adapter.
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

The design relies on these properties of `lignax` 0.2:

- Plans, specs, and encodings of version 0.1 serialize to the same bytes, so fingerprints and delta lineages of older
  quantized checkpoints stay valid. `tests/data/quantized_checkpoint_v0_1_reference.json` pins this on the side of
  Meristax.
- Path, dtype, and integrity helpers are public, so Meristax uses no private function of `lignax`.
- `asymmetric_weight_target` is `Normative`, and `magr` is `Provisional`.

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

**Several JAX processes.** Statistics are always merged over all processes. There is no option to turn this off: if
hosts read identical batches, means and extrema do not change and only the counts are multiplied, and one rule also
covers global arrays. Hosts first exchange batch counts and errors, so that a failure on one host is reported by name
and does not leave the others waiting. Hessians are then summed on the devices, one at a time, and never gathered.

**Unsuitable models.** Packed weights, and cuDNN attention at probed sites, are rejected. Active dropout causes a
warning, or an error for methods that compare several passes.

#### 3.2 Activation Ranges

`calibrate_activations` measures each site in one pass:

- `"minmax"` keeps the extrema.
- `"percentile"` clips the tails of a histogram, by default at the 99.99th percentile.
- `"mse"` picks the range with the smallest quantization error on the histogram. It is the default of `quantize_ptq`.

Histograms are log-linear, so they need no second pass to find their limits. Ranges with one scale per channel keep one
histogram per channel, up to 4096 per site.

`"percentile"` and `"mse"` can clip a range to nothing if nonzero values are rare, and the quantizer would then map all
values to zero. Such a scale keeps its whole observed range, and a warning is logged.

The report has the share of all-zero vectors at each site. Above 25% without a mask, it warns that padding is likely.

#### 3.3 Input Statistics

`collect_input_stats` and the weight methods need $X^\top X$ for each projection. Memory stays bounded in four ways:

- **Sharing:** projections that receive the same tensor share one Hessian.
- **Chunks:** inputs are converted to `float32` and contracted in chunks of at most 64 MiB. Convolution patches are
  gathered per chunk, so the unfolded input never exists as a whole.
- **Streaming:** in a trunk, only the statistics of the current block are on the device. `collect_input_stats` streams
  if `device` is given; the methods that change weights always do.
- **Windows:** without streaming, weights are split into groups whose statistics fit in 1 GiB, with one pass over the
  data for each group.

Grouped convolutions, convolutions with padding other than zeros, and weights stacked for a scan or an ensemble have no
Hessian here. They are reported with a reason, and each method decides what to do with them.

### 4. Model Analysis

The structure comes from an abstract trace of `fn` on the first batch, which computes nothing. Norms, projections, and
blocks are marked in the trace, and the use-def graph between the marks answers three questions:

- **Which projections share their input?** Those that read the same value through casts and reshapes. Clamp limits and
  the settings of convolutions must match as well. This finds `q`, `k`, and `v` of EmbeddingGemma 2 or `w1` and `w2` of
  SwiGLU, and keeps keys and values apart when a caller passes different tensors.
- **Where can a scale leave a norm?** Only if every use of the norm's output ends in a targeted projection. An output
  that also reaches a residual connection or the caller has no bridge. A product or division on the way, as in
  `Mamba2Mixer`, lets a scale pass but not a shift, so such a bridge is open to `"smoothquant"` and `"awq"` but not to
  `"repq_ln"`.
- **Which stacks can run one block at a time?** See [section 5](#5-block-streaming).

The analysis is conservative. What the trace does not prove is skipped with a reason, never assumed.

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

`explain_ptq` returns the result of this analysis without running the model.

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

`migrate_scales` changes the parameters of a model without changing its function. For a positive scale $s$ and a shift
$\delta$ per channel, the upstream layer produces $x' = (x - \delta) / s$ and the downstream layers compensate:

$$
W' = W \operatorname{diag}(s), \qquad b' = b + W \delta.
$$

Bridges that leave norms are migrated first, then those between projections, with the updated weights. Changes are
collected in `float32` and each parameter is rounded to its dtype once.

**`"smoothquant"`** balances activations and weights:

$$
s_j = \frac{\left(\max |X_j|\right)^{\alpha}}{\left(\max |W_j|\right)^{1 - \alpha}}, \qquad \alpha = 0.5,
$$

where the maximum over $W_j$ covers all downstream weights. Channels that are always zero keep $s_j = 1$.

**`"awq"`** searches $s(\gamma) \propto \overline{|X|}^{\gamma}$, normalized to a geometric mean of 1, over 20 values of
$\gamma \in [0, 1]$. It minimizes the exact output error

$$
\sum_{d} \operatorname{tr}\left(\Delta_d H \Delta_d^\top\right), \qquad
\Delta_d = W_d - Q\left(W_d \operatorname{diag}(s)\right) \operatorname{diag}(s)^{-1}
$$

from the Hessian, so no block has to run during the search. If the upstream layer is a quantized projection, its own
error counts too, weighted by the squared norms of the weights that read it. If the bridge covers only some of its rows,
as in fused layers (`w12`, `qkv`), these rows need scales of their own: with a shared one, changing them would change
the grid of the other rows, and the bridge is skipped.

**`"repq_ln"`** gives all channels of a LayerNorm the same range, so that one scale per tensor is enough. With the
observed range of channel $c$ extended to include zero, $r_c$ its width, and $z_c$ the position of zero within it as a
fraction of the width:

$$
s_c = \frac{r_c}{\operatorname{mean}(r)}, \qquad \delta_c = r_c \left(\operatorname{mean}(z) - z_c\right).
$$

- The means are arithmetic, as in RepQ-ViT. The number of quantization levels cancels, so no bit width is needed.
- Ranges include zero because the zero point of a nearly constant channel is otherwise unbounded and dominates the mean.
- The norm and all downstream projections need a bias, and the shift must reach all outputs of these projections.
  Bridges that fail this are skipped, such as those into a `MaskedKeyAttention` or a padded convolution.

Scales are clipped to $[10^{-3}, 10^{3}]$. All three methods raise an error if no bridge can be migrated, unless
`allow_empty=True`.

**Statistics after a migration.** Statistics can follow the model instead of being collected again. With
$D = \operatorname{diag}(s)$:

$$
X'^\top X' = D^{-1}\left(X^\top X - \Sigma\delta^\top - \delta\Sigma^\top + N\delta\delta^\top\right)D^{-1}, \qquad
\Sigma = \sum_n x_n.
$$

This runs in `float64`. A shift makes mean magnitudes and extrema unknown, so they are dropped. If the shift is more
than ten times as large as the spread of the inputs, the subtraction loses precision and the report warns. The pipeline
avoids the problem and collects Hessians after the migration.

**Lineage.** A migrated model computes the same function from other parameters. Fine-tuning deltas and cached `PMT`
features of the original model do not fit it.

### 7. Weight Quantization

`quantize_weights` handles each group of projections with a shared input in four steps. Error propagation, MagR, and
bias correction are optional.

1. Factor the damped Hessian $\tilde{H} = \mathbb{E}[\tilde{x}\tilde{x}^\top]$ of the inputs $\tilde{x}$ that the
   projections receive from the layers quantized so far.
1. Choose the target $T$: the weight itself, or a corrected one.
1. Quantize $T$ with GPTQ, or by rounding with the range of its spec (`"rtn"`) or the one with the least MSE (`"mse"`).
1. Correct the bias.

**GPTQ** minimizes $\operatorname{tr}\left((T - \hat{W}) \tilde{H} (T - \hat{W})^\top\right)$ one column at a time, and
moves the error of each column into the columns that are still free.

**Error propagation** (`error_prop_alpha`, QEP and GPTAQ) also makes up for the errors of earlier layers. With the float
input $x$, the best target for the output $W x$ given the input $\tilde{x}$ is

$$
T = W + \alpha W G^\top \tilde{H}^{-1}, \qquad G = \mathbb{E}\left[\tilde{x}(x - \tilde{x})^\top\right].
$$

$\alpha = 1$ is the full correction of GPTAQ, and QEP uses a milder one with $\alpha < 1$. The default is 0, because the
second stream of float activations doubles the statistics.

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

**MagR** (`magr=True`, experimental) shrinks the largest weights of each row before quantization, in directions that
hardly change the outputs. It runs after error propagation, which could otherwise bring the outliers back.

**Bias correction** removes the mean output error: $\Delta b = W \bar{x} - \hat{W} \bar{\tilde{x}}$.

- Without error propagation, both means are the observed one. A second stream for the float mean alone would double the
  cost of plain rounding.
- `"auto"` turns it on where mean inputs exist, except for plain GPTQ, whose uncentered Hessian already penalizes mean
  errors. `True` can still help GPTQ if inputs have large means.
- Biases are never created, as this would change the model signature. The key bias that `MaskedKeyAttention` ignores
  stays as it is.

**Weights without a Hessian.** Grouped convolutions are always rounded. For other weights, such as those that never run,
`unobserved_weights` decides between an error (the default), rounding, and leaving them in float.

### 8. Block Reconstruction

`reconstruct_blocks` learns for each weight whether it rounds up or down, so that the output of the whole block stays
close to that of the float block. Scales stay those of the initial weights, which come from another method
(`warm_start`) or from rounding to nearest. Each block is trained on the outputs of the quantized blocks before it.

**Rounding.** A variable $V$ per weight places it between its two neighbors on the grid, as in AdaRound:

$$
h(V) = \operatorname{clip}\left(1.2 \, \sigma(V) - 0.1, \; 0, \; 1\right), \qquad
R = \lambda \operatorname{mean}\left(1 - |2 h(V) - 1|^{\beta}\right).
$$

$R$ pushes $h$ to 0 or 1. It is off for the first 20% of the steps, then $\beta$ falls from 20 to 2. Adam runs for 1000
steps in `float32`. The learning rate is $10^{-2}$, not the usual $10^{-3}$: with $\lambda = 10^{-2}$ and 1000 steps,
the smaller one leaves many roundings undecided, and rounding them at the end loses much of the gain.

**Rollback.** After training, every $h$ is rounded. If the block is then worse than with its initial weights, or if the
training diverged, it keeps the initial weights.

**Loss.** `loss="mse"` compares block outputs. `loss="fim"` (experimental) weighs their errors $e \in \mathbb{R}^{D}$ by
the Fisher information of a task loss, as FIMA-Q does:

$$
\frac{1}{D}\left(e^\top \operatorname{diag}(d) \, e + \lVert F^\top e \rVert^2\right), \qquad
F \in \mathbb{R}^{D \times r}, \quad r = 16.
$$

- $F$ is a running Frequent-Directions sketch of the gradients at the block output, and $d$ the part of their exact
  second moments that $F$ misses. For 40 blocks of width 4096 they take 10.6 MiB, instead of the 15.7 GiB of the
  gradients themselves.
- Gradients are those of `loss_fn` on batches of one example, so a mean over a batch does not shrink them.
- The matrix is scaled to a mean diagonal of 1. An identity matrix then gives exactly the MSE, and the scale of
  `loss_fn` does not change the strength of $R$.

**Activation-aware training.** `activation_aware=True` quantizes the activations of the block while it learns, each site
for a random half of the examples (QDrop). It needs an activation plan and a `key`. The reported losses, and the
rollback, quantize all activations.

**Limits.** Only streamed trunks are reconstructed. `non_sequential` decides about the other weights: float (the
default), initial quantized values, or an error. The inputs and outputs of the current block are on the device for all
batches at once. Only one JAX process may run, because processes would learn different roundings.

### 9. Mixed Precision

`score_sensitivity` estimates the damage of each candidate format for each weight, with $E = W - \hat{W}$ from plain
rounding:

| Metric              | Damage                                                  | Needs                  |
| ------------------- | ------------------------------------------------------- | ---------------------- |
| `"hessian_trace"`   | $\operatorname{tr}(E H E^\top)$, the output error       | Unlabeled data         |
| `"fisher_diagonal"` | $\sum F \odot E^2$, with $F$ the mean squared gradients | A loss, or a given $F$ |
| `"sse"`             | $\sum E^2$                                              | Nothing                |

- Gradients for $F$ are taken per example. Squares of batch gradients would underestimate $F$.
- Candidates have 2, 4, 8, 16, or 32 bits, the widths that checkpoints store, or `None` for float. Each weight drops the
  candidates that do not fit it, and `candidate_filter` can drop more, for example formats that a runtime does not
  support.
- A weight whose candidates all have zero damage is an error unless allowed. It usually means that the data never uses
  that part of the model, and it would get the fewest bits.
- Costs are the stored bits, and multiply-accumulates times weight bits if `fn` or statistics tell how often a weight is
  used.

Storage is the true size in a checkpoint, with scales and padding, so that an allocation never pays accuracy for bits
that are not saved. A 1 x 1 convolution, for example, is no smaller with 2-bit or 4-bit codes than with 8-bit ones (see
[Storage cost](../../src/meristax/quantize/EGM.md#invariants)).

The result is a `lignax.allocate.SensitivityTable`, which can be saved as JSON and solved for many budgets. `lignax`
provides a solver for one budget on the convex hull of the candidates, and an exact integer program for several budgets
with `lignax[milp]`. `allocation_to_quant_plan` turns the solution into a plan, and adapts formats to convolutions.

In the pipeline, the budget must hold for all targeted weights. A weight that the metric cannot score, such as a grouped
convolution, therefore counts with its widest quantized candidate, and settings that would leave an allocated weight in
float are rejected.

### 10. CLoQ

`apply_cloq` initializes the adapters of QLoRA so that they cancel as much of the quantization error as their rank
allows, for the inputs seen in calibration. With the residual $R = W - \hat{W}$ and the LoRA scaling $c$, it minimizes

$$
\left\lVert (R - c \, B A) \, H^{1/2} \right\rVert_F.
$$

LoftQ solves the same problem with $H = I$. With the factor $U^\top U = H^{-1}$ that GPTQ already uses, the solution is
closed-form:

1. Whiten the residual, $R_w = R \, U^{-1}$, with a triangular solve.
1. Truncate its SVD to the adapter rank, $R_w \approx P \Sigma Q^\top$.
1. Set $B = P \Sigma^{1/2} / \sqrt{c}$ and $A = \Sigma^{1/2} Q^\top U / \sqrt{c}$.

Two details keep this correct and finite:

- The residual of inputs that are always zero is removed before the SVD. It never reaches an output, but would take up
  rank.
- Damping is at least 1%, and an adapter that its dtype cannot represent is an error.

The base is quantized in the same call with GPTQ or by rounding, or given as `quantized_base`, for instance from
`quantize_weights` with error propagation. `model` must then hold the float weights that the base was made from. After a
migration these are the migrated ones, and a suspiciously large residual causes a warning.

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

**Checks.** Options are validated before the model runs on any batch. Checks that depend on the structure of the model
use an abstract trace of the first one, which should therefore use as much of the model as possible: a weight that only
later batches reach counts as one without input statistics, and the error says so. Infeasible budgets, and formats that
the allocation chooses but a stage cannot use, are found later. An argument that no stage would use (`loss_fn`,
`fisher`, `key`, `compute_dtype`, `target`, `tagger`), or a layer filter next to a ready-made plan, is an error rather
than ignored. A single-use iterator is rejected if the stages read the data more than once. After the last stage, a
scale that is not finite is an error.

**Reports.** All reports use logical paths and convert to JSON without NaN or infinity. The topology report, which
`explain_ptq` returns and the pipeline report contains, names each weight that the plan or the layer filters leave in
float, with the reason. Summaries count these reasons. `to_provenance_dict()` gives a compact form for `save_model`.
`measure_stage_drift=True` adds the relative output error after each stage, on the first batch.

**Placement.** `device` is where blocks are staged to compute. Results go where the old weights were, so a model in host
memory stays there. `apply_loftq` and `apply_cloq` return a model on `device`, ready for training.

## Alternatives Considered

### Alternative A: Conv-BN Folding

- **Pros:** The usual first step for convolutional networks with BatchNorm, whose cost it removes.
- **Cons:** The convolutional backbones of Meristax (`MobileNetV3`, `SHViT`, `AttNet`, `FasterViT`, `LowFormer`,
  `ConvNeXt`) use `GroupNorm` or per-position norms such as `LayerNorm2d`. Their statistics depend on the input, so they
  cannot be folded. The only BatchNorm, `ReferenceBatchNorm` in [pmd.py](../../src/meristax/vision/models/pmd.py),
  follows a residual addition. Folding would also remove state and change the model signature.
- **Reason for Rejection:** No shipped model would benefit.

### Alternative B: Global Rotations and Runtime Hadamard Transforms

- **Pros:** Rotating the residual stream (QuaRot, SpinQuant, FlatQuant) suppresses outliers, and helps decoder-only
  language models at 4 bits.
- **Cons:** A global rotation does not commute with `LayerScale`, 2D rotary embeddings, `GRN`, `ClippableLinear`, or
  spatial convolutions. Local Hadamard transforms (MR-GPTQ, Quartet) need a transform before each matrix product at run
  time, for which the ONNX export has no form.
- **Reason for Rejection:** Global rotations are wrong for Meristax models. Local transforms belong to
  `06-low-precision-compute.md`.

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

- **Padding biases the statistics.** Projections do not know which tokens are padding. All-zero vectors are detected,
  but padding often becomes nonzero after the first norm or attention layer, and no warning appears. *Mitigation:*
  Calibrate with unpadded or packed sequences. Reports show the share of zero vectors and whether a mask was used.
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

- **Precision:** Hessians, factorizations, and updates run in `float32`, and results are cast once. Inputs and gradients
  that are not finite raise an error that names the layer.
- **Determinism:** `reconstruct_blocks` uses a fixed key unless one is given. Randomized SVD and QDrop require a key.
  Quantized models need no key for inference.
- **Integrity:** Statistics are bound to a model by its digest, plans are checked against each weight, and quantized
  models are audited before they are returned.
- **Tests:** Methods are compared with independent implementations of their published equations, and allocations with
  exhaustive search. Statistics and weights are compared across one and several devices, and statistics also across two
  processes.

### Compatibility

- `config.json["quantization"]` stays at `schema_version = 1`, and reports go to the open `provenance` field. The
  results load like any other quantized checkpoint.
- Quantization never changes the model signature, and migration changes values only.
- `lignax` is pinned to `>=0.2.0,<0.3.0`. Until version 0.2.0 is on PyPI, `pyproject.toml` points to a local checkout.
- `magr=True` and `loss="fim"` are [experimental](../stability.md#explicitly-experimental-surface) and may change in a
  minor release. The other functions and settings are part of the stable public API.

______________________________________________________________________

## Additional Resources

- **Internal specifications and contracts:**
  - [docs/designs/SITEMAP.md](SITEMAP.md), [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md),
    [docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)
  - [docs/stability.md](../stability.md), [docs/testing.md](../testing.md), [docs/performance.md](../performance.md)
  - [src/meristax/EGM.md](../../src/meristax/EGM.md),
    [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md),
    [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md),
    [src/meristax/core/implicit/EGM.md](../../src/meristax/core/implicit/EGM.md)
  - Sibling `lignax` Design 02 (`docs/designs/02-calibration-and-ptq.md` in `lignax`)
- **Primary papers and reference implementations:**
  - **GPTQ:** Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR
    2023, `arXiv:2210.17323`, `IST-DASLab/gptq`).
  - **GPTAQ / QEP:** Li et al., *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration* (ICML 2025,
    `arXiv:2504.02692`); Arai & Ichikawa, *Quantization Error Propagation: Revisiting Layer-Wise Post-Training
    Quantization* (NeurIPS 2025, `arXiv:2504.09629`, `FujitsuResearch/qep`).
  - **SmoothQuant:** Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language
    Models* (ICML 2023, `arXiv:2211.10438`, `mit-han-lab/smoothquant`).
  - **AWQ:** Lin et al., *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*
    (MLSys 2024, `arXiv:2306.00978`, `mit-han-lab/llm-awq`).
  - **RepQ-ViT:** Li et al., *RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers*
    (ICCV 2023, `arXiv:2212.08254`, `zkkli/RepQ-ViT`).
  - **AdaRound / BRECQ / QDrop:** Nagel et al., *Up or Down? Adaptive Rounding for Post-Training Quantization* (ICML
    2020, `arXiv:2004.10568`, `quic/aimet`); Li et al., *BRECQ: Pushing the Limit of Post-Training Quantization by Block
    Reconstruction* (ICLR 2021, `arXiv:2102.05426`); Wei et al., *QDrop: Randomly Dropping Quantization for Extremely
    Low-Bit Post-Training Quantization* (ICLR 2022, `arXiv:2203.05740`).
  - **FIMA-Q:** Wu et al., *FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix
    Approximation* (CVPR 2025, `arXiv:2506.11543`, `ShiheWang/FIMA-Q`).
  - **MagR:** Zhang et al., *MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization* (NeurIPS 2024,
    `arXiv:2406.00800`, `AozhongZhang/MagR`).
  - **CLoQ:** Deng et al., *CLoQ: Enhancing Fine-Tuning of Quantized LLMs via Calibrated LoRA Initialization* (TMLR
    2025, `arXiv:2501.18475`).
  - **Mixed-Precision Allocation:** Dong et al., *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks*
    (NeurIPS 2020, `arXiv:1911.03852`); Yao et al., *HAWQ-V3: Dyadic Neural Network Quantization* (ICML 2021,
    `arXiv:2011.10680`, `Zhen-Dong/HAWQ`); Sinha & Zoltners, *The Multiple-Choice Knapsack Problem* (*Operations
    Research* 27(3), 1979, `DOI:10.1287/opre.27.3.503`).

## Future Improvements

- **Hadamard transforms at run time:** FP4 and FP8 kernels could rotate the inputs of each layer in small blocks before
  the product, with weights that GPTQ quantizes in the rotated basis. This belongs to `06-low-precision-compute.md` (see
  [Alternative B](#alternative-b-global-rotations-and-runtime-hadamard-transforms)), and Meristax has to own the
  rotation:
  - `lignax.compute` (Lignax design 03, a draft) rejects its own random Hadamard transform on a pass with a frozen
    `QArray`. It draws new signs on every call, while the codes of a quantized weight are fixed in one basis.
  - The layer instead uses a fixed Hadamard matrix `H` without random signs. GPTQ quantizes `W @ H` with input
    statistics in the same basis, the layer records the rotation, and its forward pass gives `x @ H` to `compute.linear`
    with `rht=None`. `H` is orthogonal, so the product stays the same up to quantization error.
  - The rotation acts on blocks of 16 to 128 input features, so the input width must be a multiple of the block size, or
    be padded before GPTQ runs.
  - The gain is expected mainly for 4-bit activations, whose native kernels need Blackwell GPUs. Measure it against
    plain W4A8 before building it.
- **3-bit and 6-bit weights:** these need packed storage in `lignax`, and then support in checkpoints and in the
  candidates of `score_sensitivity`.
- **KV-cache quantization:** calibrated ranges for cached keys and values, if Meristax gets autoregressive decoders with
  a cache.
- **Statistics on disk:** a versioned file format for Hessians, if reusing them between sessions becomes a common need
  (see [Alternative K](#alternative-k-statistics-on-disk-and-a-meristaxmilp-extra)).

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
