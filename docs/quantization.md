# Quantization

Quantization stores numbers in few bits: a weight takes 8, 4 or 2 bits instead of 32 or 16. `meristax.quantize` (`mxq`)
does this for any Equinox model, on top of [Lignax](https://github.com/RhizomeResearch/lignax), which defines the number
formats. Choose the workflow that fits your model.

- **Post-training quantization (PTQ)** fits a trained model to a storage or inference target.
  [Start with W8 without data or W4 with calibration](#quick-start).
- **Adapters on a quantized model (QLoRA / QDoRA)** train a few extra parameters, and leave the quantized weights
  frozen: [QLoRA](#qlora-qdora-and-quantized-peft), [LoftQ](#loftq-initialization), [CLoQ](#cloq-initialization).
- **Quantization-aware training (QAT)** trains the weights while the model already computes with rounded values:
  [QAT](#quantization-aware-training-qat).
- **Low-precision hardware compute** executes floating-point models, frozen `QArray` checkpoints, and PEFT adapters
  directly on native FP8, MXFP8, and NVFP4 Tensor Cores (plus experimental MXFP4, Four-Over-Six, Quartet II, and custom
  quantizers): [Low-precision hardware compute](#low-precision-hardware-compute-fp8-mxfp8-nvfp4).

Some terms used throughout:

- A **format** stores each weight as a small integer, its **code**, and a **scale** for many of them:
  `weight ≈ scale * code`. An **asymmetric** format also has a **zero point**, the code that stands for zero.
- **Per channel** means one scale for each output of a layer, and **per tensor** one scale for the whole array.
- **W8A8** stands for 8-bit weights and 8-bit **activations**, which are the inputs of the layers. **W4** means that
  only the weights are quantized.
- A **projection** is a linear or convolution layer, the kind of layer whose weights are quantized.
- A **site** is a place where activations are quantized: the input of a projection, or an operand of an attention
  product.
- **Calibration** runs the model on example inputs to measure these activations. See [Calibration data](calibration.md)
  for which data to use and how to load it.

With weight-only PTQ or QAT (`QArray` / `FakeQuantized`), JAX still computes in floating point by converting codes back
inside `call_resolved`; to run integer kernels on CPU/GPU runtimes,
[export to ONNX](export.md#run-on-onnx-runtime-integer-kernels). To run matrix multiplications natively on GPU FP8,
MXFP8, or NVFP4 Tensor Cores in JAX, wrap eligible linear layers with
[`mxq.prepare_compute`](#low-precision-hardware-compute-fp8-mxfp8-nvfp4).

Importing `meristax` or running a floating-point model never imports `lignax`. That happens only when you import
`meristax.quantize` or `lignax`, or open a quantized or compute checkpoint (with `compute=True`).

## Quick Start

The examples on this page use a small model with random weights and random inputs, so they show the calls and not their
benefit:

```python
import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np

import meristax
import meristax.finetune as mxft
import meristax.quantize as mxq
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.serialization import (
    from_pretrained,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.utils import cost_analysis, count_params

config = {
    "img_size": 32,
    "in_channels": 3,
    "dim": 64,
    "patch_size": 8,
    "num_heads": [2],
    "depths": [2],
    "num_classes": 4,
}
model = mxvm.VisionTransformer(**config, key=jr.key(0))
images = np.random.default_rng(0).normal(size=(32, 3, 32, 32)).astype(np.float32)
batches = [(images[i : i + 8],) for i in range(0, 32, 8)]
image = images[0]


@eqx.filter_jit
def forward(model, images):
    return jax.vmap(lambda image: model(image, inference=True))(images)


w4, w8 = lignax.presets.w4_per_channel, lignax.presets.w8_per_channel
q_model, ptq_report = mxq.quantize_ptq(model, forward, batches, weights=w4)
print(ptq_report.summary())
```

This fits W4 with GPTQ by default. For a W8 baseline without calibration, use
`mxq.quantize_ptq(model, weights=mxq.WeightPTQConfig(w8, method="rtn"))`. For a real comparison, use
[representative inputs](calibration.md) and evaluate on separate data. The report lists quantized weights, fallbacks and
layers left in floating point.

**Run the result with `call_resolved`,** which converts the codes back for the duration of the call. Calling the
quantized model directly raises a `TypeError` (see [below](#run-a-quantized-model)). Put `call_resolved` inside the
compiled function:

```python
@eqx.filter_jit
def predict(model, images):
    return mxq.call_resolved(model, lambda m: forward(m, images))


logits = predict(q_model, images[:2])
assert logits.shape == (2, 4)
print(lignax.tree_nbytes(model), lignax.tree_nbytes(q_model, packed=True))  # bytes
```

**Preview layer coverage with `explain_ptq`.** It traces one sample batch without running the model. Include all target
modalities. The result describes that sample. See [routing across batches](calibration.md#when-routing-varies) when
shapes or static arguments change.

```python
topology = mxq.explain_ptq(model, forward, batches[0], weights=w4)
print(topology.summary())
assert topology.unselected_weights["head.weight"] == "head"
```

By default, heads, embeddings, convolutions and linear layers with fewer than 64 inputs stay in floating point.
[Select the weights](#select-weights-with-weight_plan) to change this.

## Compare reloaded checkpoints

Use `compare_ptq` to compare W8 RTN against per-channel W4 GPTQ and W4 GPTQ with groups of 128 or 64. Use stable IDs for
independent examples. The comparison records the order of batches and IDs once per split. It borrows inputs and targets,
so keep their contents stable. [Record the actual inputs](calibration.md#record-the-inputs-used) to catch preprocessing
or padding changes. Run `compare_ptq` and `score_fitted` in one JAX process so the ID checks cover all rows. Return one
finite, real metric value per ID in input order. Remove missing observations and their IDs together before evaluation.
Predictions must be finite even when your metric returns only a class label. Scores must convert exactly to float64. For
large integer counts, subtract a common integer offset from both sides before converting to preserve small differences.
The example uses synthetic binary outcomes. For continuous values set `binary=False`, and for losses set
`higher_is_better=False`.

```python
fit = [
    mxq.PTQBatch([f"train-{k}" for k in range(i, i + 8)], images[i:i+8])
    for i in (0, 8)
]
dev = [mxq.PTQBatch([f"test-{k}" for k in range(16)], images[16:], np.arange(16) % 4)]
comparison = mxq.compare_ptq(
    model, forward, calibration=fit, evaluation=dev,
    metric=lambda logits, labels: logits.argmax(-1) == labels,
    directory="vit_trials", model_config=config, provenance={"dataset": "synthetic, seed 0"},
)
print(comparison.summary())
assert comparison.selected is None
```

Use a new directory each time. Each fitted trial records retained weights, fallbacks and byte counts. Incompatible
layers stay in float. Inspect `trial.provenance["topology"]` for the reasons. Reload a saved trial with
`trial.load_weights(model, directory="vit_trials")` to verify its size and digest before inference. The menu disables
bias correction and includes convolutions with a filter fan-in of at least 64 where the format permits them.

For a decision, predeclare `max_quality_drop` and one mode.

- `mode="fixed_menu"` adjusts for all four candidates on an untouched evaluation split.
- `mode="two_stage"` screens on development data, then calls the `holdout` factory at most once to evaluate the smallest
  eligible artifact. A failed or inconclusive confirmation returns `selected=None`.

After a decision, check `comparison.selected is not None` and call
`comparison.load_selected(model, directory="vit_trials")`. This verifies the chosen files against the report. The
[offline classifier](../examples/finetuning/quantized_classifier.py) trains a head with Auxinax, sets a 20 KiB file
limit and a one-percentage-point accuracy margin, and runs an independent confirmation before reloading the winner. Run
`python examples/finetuning/quantized_classifier.py OUTPUT` with a fresh directory.

For replay, save `comparison.to_dict()` as JSON outside the checkpoint subdirectories. Keep that report with your run
metadata. In a new process, rebuild the original architecture and use your trusted report as the source of expected
hashes. The loader checks the menu and decision. It cannot authenticate an edited report or reproduce the evaluation.

```python
import json
from pathlib import Path
import meristax.quantize as mxq

def reload_winner(template, directory):
    path = Path(directory) / "comparison.json"
    report = mxq.PTQComparison.from_dict(json.loads(path.read_text()))
    return report.load_selected(template, directory=directory)
```

A missing selection raises `ValueError`. To inspect an unselected trial, use its `load_weights` method explicitly.

Keep calibration, ranking, evaluation and holdout units disjoint. `max_file_bytes` caps the serialized artifact. For
runtime limits, pass a `measure(net)` function returning finite, nonnegative costs for the reloaded model and matching
`limits` such as `{"p95_ms": 5}`. Use nonempty string keys with one unmasked real scalar each. Return integer byte
counts to keep exact limits even above 2⁵³. The [comparison design](designs/08-recipe-comparison.md) covers sample
planning, group checks and paired confidence bounds. Small samples can leave every trial inconclusive.

For ablations, `mxq.score_sensitivity` gives an RTN proxy. Use
`mxq.score_fitted(model, {"w4": w4, "w8": w8}, forward, fit, method="gptq")` to rank fitted linear layers by local
output error. These scores use floating inputs before bias correction. They use all fit rows in-sample unless you pass
separate `score_batches=`. Table metadata includes raw IDs. Reserve `table.metadata["fixed_storage_bits"]` for
unselected arrays in a whole-model budget. Refit and evaluate the combined plan. The
[encoder benchmark](../benchmarks/ptq_comparison.py) compares both rankings with `--rank`. Add `--restore` to measure
each of the three highest-error groups in isolation. This restores its floating weights and any corrected bias, then
checks every prediction against a fresh fit with the same input statistics. See
[training and recovery](finetuning/quantized-recovery.md) to compare teacher-guided updates when the static recipes fall
short.

## Choose a Method

1. **Start with W8.** In all measurements below, 8-bit weights left the quality almost unchanged.
1. **Go to W4 for a smaller model.** Use GPTQ, the default of `quantize_ptq`, with about 128 real examples. It was
   better than plain rounding on each of the four models where both were measured.
1. **Quantize activations only if your runtime needs it,** which means that it has integer kernels. Try dynamic ranges
   first. If the runtime needs static ranges, expect to [tune them](#activations).
1. **Mix formats if W4 is slightly too coarse.** Give the most sensitive layers 8 bits within a
   [size budget](#mixed-precision).
1. **Train if that is not enough.** [Learned rounding](#learned-rounding) needs only the calibration data,
   [adapters](#qlora-qdora-and-quantized-peft) and [QAT](#quantization-aware-training-qat) need a training set.

Always compare the quantized model with the floating-point model on held-out data, with the metric of your task.

### Measured results

**DINOv2 ViT-S/14 with registers,** at 224 x 224 pixels, calibrated on 128 training images of
[Fashion-MNIST](calibration.md#images). Cosine is the mean cosine similarity between the class tokens of the quantized
and the floating-point model on the 10,000 test images. 10-NN is the accuracy of a nearest-neighbour classifier on these
tokens, with 5,000 labelled training images. Each row is one run on an RTX 4080. The standard error of each accuracy is
about 0.4 percentage points. The uncertainty of a difference depends on how often the two classifiers disagree on the
same images. Treat these totals as descriptive and use [paired comparisons](#compare-reloaded-checkpoints) for
decisions. Cosine measures the change in the features directly. W2 is the W4 preset with `bits=2`. The example for
[CLoQ](#cloq-initialization) has a finer 2-bit format.

| Model                                                          |     Size | Cosine | 10-NN |
| -------------------------------------------------------------- | -------: | -----: | ----: |
| float32                                                        | 84.1 MiB |  1.000 | 82.9% |
| **Weights only**                                               |          |        |       |
| W8                                                             | 23.6 MiB |  1.000 | 83.0% |
| W4, plain rounding (`"rtn"`)                                   | 13.4 MiB |  0.787 | 82.0% |
| W4, range with the least squared error (`"mse"`)               | 13.4 MiB |  0.780 | 81.7% |
| W4, GPTQ                                                       | 13.4 MiB |  0.974 | 82.9% |
| W4, GPTQ, then learned rounding, 1,000 steps per block         | 13.4 MiB |  0.978 | 83.0% |
| W4, GPTQ, then learned rounding, 5,000 steps per block         | 13.4 MiB |  0.983 | 83.4% |
| W2, GPTQ                                                       |  8.4 MiB | -0.028 | 26.1% |
| **Mixed precision**                                            |          |        |       |
| W4 and W8, 4.5 bits on average                                 | 14.5 MiB |  0.973 | 82.6% |
| W4 and W8, 5.5 bits on average                                 | 17.0 MiB |  0.986 | 82.4% |
| W2, W4 and W8, 3.5 bits on average                             | 12.0 MiB |  0.744 | 80.2% |
| W2, W4 and W8, 4.5 bits on average                             | 14.5 MiB |  0.956 | 82.6% |
| **Weights and activations**                                    |          |        |       |
| W8A8, dynamic ranges                                           | 23.6 MiB |  0.992 | 83.1% |
| W8A8, static ranges                                            | 23.6 MiB |  0.900 | 82.5% |
| W8A8, static, attention probabilities in float                 | 23.6 MiB |  0.932 | 83.0% |
| W8A8, the same with SmoothQuant migration                      | 23.6 MiB |  0.942 | 82.6% |
| W8A8, the same with zero points instead                        | 23.6 MiB |  0.943 | 83.1% |
| W8A8, the same with zero points and RepQ migration             | 23.6 MiB |  0.962 | 83.3% |
| W8A8, static, attention probabilities and first block in float | 23.6 MiB |  0.980 | 83.3% |
| W4A8, static, with SmoothQuant migration                       | 13.4 MiB |  0.847 | 81.4% |

**Other modalities,** one run each, calibrated on the data of the [calibration page](calibration.md):

| Model and metric                                                                                                     | Configuration            |    Size |            Result |
| -------------------------------------------------------------------------------------------------------------------- | ------------------------ | ------: | ----------------: |
| EmbeddingGemma 2, text: nDCG@10 on the 300 test queries of SciFact                                                   | bfloat16                 | 517 MiB |             0.842 |
|                                                                                                                      | W8                       | 393 MiB |             0.842 |
|                                                                                                                      | W4 plain rounding / GPTQ | 331 MiB |     0.779 / 0.819 |
|                                                                                                                      | W4A8, dynamic            | 331 MiB |             0.816 |
| EmbeddingGemma 2, text and vision: the right one of 500 Flickr8k photos comes first (R@1) or among the first 5 (R@5) | bfloat16                 | 837 MiB |     80.6% / 97.4% |
|                                                                                                                      | W8                       | 569 MiB |     81.0% / 97.0% |
|                                                                                                                      | W4, GPTQ                 | 435 MiB |     80.6% / 96.6% |
| AST-B (audio): largest change of a class probability on 40 clips of one speaker, calibrated on 32 clips              | float32                  | 330 MiB |                 - |
|                                                                                                                      | W8A8, dynamic            |  88 MiB |              0.10 |
|                                                                                                                      | W8A8, static             |  88 MiB |              0.54 |
|                                                                                                                      | W4, GPTQ                 |  47 MiB |              0.09 |
| T0-alpha (time series): pinball loss on 512 windows of HAR, lower is better                                          | float32                  | 388 MiB |           0.02730 |
|                                                                                                                      | W8                       |  98 MiB |           0.02730 |
|                                                                                                                      | W4 plain rounding / GPTQ |  50 MiB | 0.02754 / 0.02727 |
|                                                                                                                      | W8A8, static             |  98 MiB |           0.02748 |
| TabPFN-3 classifier: accuracy on 16 tables of HAR with 128 rows to classify, calibrated on 8 tables                  | float32                  | 203 MiB |             87.8% |
|                                                                                                                      | W8                       |  53 MiB |             87.8% |
|                                                                                                                      | W4 plain rounding / GPTQ |  28 MiB |     86.6% / 87.5% |
|                                                                                                                      | W8A8, dynamic            |  53 MiB |             87.9% |

EmbeddingGemma 2 shrinks less because its large token embedding is not a projection and stays in `bfloat16`.

Quantizing took 2 to 80 seconds per model on the GPU, including compilation, except for learned rounding, which took 160
seconds with 5,000 steps per block.

## The Stages of `quantize_ptq`

`quantize_ptq` validates options before running the model. It checks allocated formats once selected. Configure the
stages you want.

| Stage           | Argument                                 | What it does                                         | Function of its own     |
| --------------- | ---------------------------------------- | ---------------------------------------------------- | ----------------------- |
| Scale migration | `migration="smoothquant"`                | Evens out channels without changing the model output | `migrate_scales`        |
| Allocation      | `weights=mxq.MixedPrecisionConfig(...)`  | Chooses a format for each weight                     | `score_sensitivity`     |
| Weights         | `weights=w4`                             | Rounds the weights                                   | `quantize_weights`      |
| Reconstruction  | `reconstruct=mxq.ReconstructionConfig()` | Learns whether each weight rounds up or down         | `reconstruct_blocks`    |
| Activations     | `activations=...`                        | Quantizes the inputs of layers                       | `calibrate_activations` |

AWQ needs the chosen formats, so it runs after allocation. In the example below, `measure_stage_drift=True` reports the
relative change in first-batch outputs after migration, weight fitting and activation calibration.

```python
a8_static = lignax.presets.a8_static_per_tensor
q_w4a8, w4a8_report = mxq.quantize_ptq(
    model,
    forward,
    batches,
    weights=w4,
    activations=a8_static,
    migration="smoothquant",
    measure_stage_drift=True,
)
assert w4a8_report.stages_executed == ("migration", "weights", "activations")
print(w4a8_report.stage_drift)
```

Each stage also exists as a function, for when you want to keep intermediate results or try several settings on one of
them.

### Weights

`weights=` takes a format such as `w4`, a [plan](#select-weights-with-weight_plan), or a `WeightPTQConfig` with more
settings:

```python
fast, _ = mxq.quantize_ptq(model, weights=mxq.WeightPTQConfig(spec=w4, method="rtn"))  # no data
careful, _ = mxq.quantize_ptq(
    model,
    forward,
    batches,
    weights=mxq.WeightPTQConfig(spec=w4, method="gptq", error_prop_alpha=0.5),
)
```

- **`method="rtn"`** rounds each weight to the nearest code. **`"mse"`** first searches the scale with the least squared
  error of the weights. Neither needs data.
- **`method="gptq"`**, the default, follows [GPTQ](https://arxiv.org/pdf/2210.17323). It rounds the weights of a layer
  one column after the other, and moves the remaining ones so that the output on the calibration data changes least.
- **`error_prop_alpha`**, from 0 to 1, adjusts GPTQ targets for upstream errors within streamed stacks. It needs a
  second floating stream. In whole-model fallback and DEQ cells, the effective value is zero. Check
  `error_prop_alpha_effective` and `fallback_reason` per weight. The measurements above used zero.
- **`bias_correction`** shifts biases to remove mean output error. `"auto"` does so when input means are available,
  except for plain GPTQ. A reconstruction warm start leaves the biases alone.
- **`unobserved_weights`** controls missing statistics for GPTQ and MagR. The default `"error"` points out missing
  coverage. `"skip"` leaves those weights in float and `"rtn"` permits rounding.

For the best starting point, pass `fn` and `batches`. Each streamed block then sees inputs from the preceding quantized
blocks. To reuse floating inputs across trials, call `mxq.collect_input_stats(model, forward, batches)` once and pass
its result as `stats=` to `quantize_weights`, `score_sensitivity` or `apply_cloq`. Recollect after changing the model,
inputs, masks or forward path. The digest checks array values, logical paths, shapes and dtypes. Track the data and
preprocessing separately. See [memory limits](#large-models).

`lignax.convert(lignax.prepare(model, plan))`, which some examples below use, is plain rounding too. It is short and
exact enough for W8, but at 4 bits it gives up what GPTQ gains.

### Scale migration

With one scale per tensor, a single large channel can make the grid coarse for all others. Migration divides that
activation channel by a positive scale and multiplies the corresponding downstream weight column by the same scale. The
floating result stays the same up to rounding. This can help static activation ranges.

```python
(scale_level,) = a8_static.encoding.scales
a8_zero_point = dataclasses.replace(
    a8_static,
    encoding=dataclasses.replace(
        a8_static.encoding, scales=(dataclasses.replace(scale_level, symmetric=False),)
    ),
)
q_repq, repq_report = mxq.quantize_ptq(
    model, forward, batches, weights=w8, activations=a8_zero_point, migration="repq_ln"
)
print(repq_report.migration.summary())
```

| Method          | Evens out                                                                                 | Use it with                                                                                               |
| --------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `"smoothquant"` | Large activations against large weights ([paper](https://arxiv.org/pdf/2211.10438))       | Static or dynamic activations                                                                             |
| `"repq_ln"`     | Scale and offset of each channel after a norm ([paper](https://arxiv.org/pdf/2212.08254)) | Static ranges with a zero point, as above. The presets have none. Needs norms and projections with biases |
| `"awq"`         | Weights, by the error of the rounded layer ([paper](https://arxiv.org/pdf/2306.00978))    | Low-bit weights. Not part of the measurements above                                                       |

A factor can move only along an eligible connection, for example from a norm to all projections that read it. Check
`report.migration.bridges` for skipped connections. `batch_dependent_bridge` means another calibration signature
invalidated the connection. Include all deployment routes in your
[calibration data](calibration.md#when-routing-varies). If no connection qualifies, the call raises unless
`MigrationConfig.allow_empty` is true.

When reusing input statistics, `migrate_scales(model, stats, config=...)` returns the migrated model, an updated bundle
and the report. Recollect after a `shift_cancellation_warning` or if you need extrema or mean magnitudes after a nonzero
shift. AWQ needs `plan=` and full moments. Its local scale search and the continuous zero points of RepQ-LN are detailed
in the [PTQ design](designs/05-calibration-and-ptq.md).

### Mixed precision

`MixedPrecisionConfig` estimates local damage from rounding and chooses a format per targeted weight within a budget. By
default it uses input second moments and a single storage budget.

```python
mixed, mixed_report = mxq.quantize_ptq(
    model,
    forward,
    batches,
    weights=mxq.MixedPrecisionConfig(candidates={"w4": w4, "w8": w8}, avg_bits=6.0),
)
print(mixed_report.allocation.choice_histogram)  # how many weights got which format
assert set(mixed_report.allocation.choice_histogram) == {"w4", "w8"}
```

- **Budget the selected weights.** `avg_bits` per selected scalar or `max_bytes` includes scales, zero points and row
  padding. A `None` candidate keeps a targeted layer in float and counts its bytes. Reserve space separately for
  unselected arrays. The pipeline charges the widest available quantized candidate for layers it cannot score.
- **Check the realized cost.** For multiple constraints, use `budgets=` with `allocator="milp"` and install
  `lignax[milp]`. `weight_bitops` is a proxy based on first-batch MAC estimates. Profile actual deployment shapes for
  latency and memory.
- **Do not add a 2-bit candidate without checking the result.** With W2, W4 and W8 at 4.5 bits on average, the DINOv2
  model above was larger and worse (14.5 MiB, cosine 0.956) than with W4 alone (13.4 MiB, 0.974).
- **Leave room above the narrowest format.** With W4 and W8, 4.5 bits gained nothing over W4, and 5.5 bits did.

To try several budgets, score the model once. The solver then needs no model and no data:

```python
candidates = {"w4": w4, "w8": w8}
table = mxq.score_sensitivity(model, candidates, fn=forward, batches=batches)
choice = lignax.allocate.allocate_lp_hull(
    table, budget=lignax.allocate.budget_from_bytes(100 * 2**10)
)
mixed_plan = mxq.allocation_to_quant_plan(model, choice, table, candidates)
mixed, _ = mxq.quantize_weights(model, mixed_plan, fn=forward, batches=batches)
```

Reuse the original weights and specs. A choice name alone cannot identify its scale rule or storage cost.
`allocation_to_quant_plan` checks the scored weight layout and rechecks the group's packed cost, including members left
in float. A table cannot verify weight values or a custom estimator's implementation. Score again when either changes.

The default `metric="hessian_trace"` estimates local output error. A bundle collected with `stats=("hessian_diag",)`
saves memory by dropping correlations. Use `metric="sse"` for data-free weight error, or `metric="fisher_diagonal"` with
a scalar task `loss_fn` or a supplied finite nonnegative `fisher` diagonal. Estimating Fisher uses per-example gradients
through the full model. Check coverage before enabling `allow_zero_sensitivity=True`. For a known selection, write the
plan [by hand](#several-formats-by-hand).

### Learned rounding

`reconstruct=` learns whether each weight rounds up or down, one block at a time. With the default GPTQ start and output
MSE loss this needs only calibration inputs. The method follows [AdaRound](https://arxiv.org/pdf/2004.10568) and
[BRECQ](https://arxiv.org/pdf/2102.05426).

```python
rounded, rounding_report = mxq.quantize_ptq(
    model,
    forward,
    batches,
    weights=w4,
    reconstruct=mxq.ReconstructionConfig(num_steps=10, scan_chunk=10),  # use thousands of steps
    key=jr.key(1),  # orders the calibration examples
)
print(rounding_report.reconstruction.summary())
assert len(rounding_report.reconstruction.blocks) == 2
```

- **Start with 1,000 steps per block** (the default, with Adam learning rate 0.02 and rounding penalty weight 0.05).
  Only a strict improvement in hard loss keeps the new codes. Ties and divergent fits roll back to the initial codes. If
  many blocks roll back, try `num_steps=5000`. On DINOv2 above, all 12 blocks rolled back after 200 steps, 6 after
  1,000, and 4 after 5,000.
- **Weights outside of the stack of blocks stay in float** by default. `ReconstructionConfig(non_sequential="rtn")`
  rounds them instead.
- **It needs a stack of blocks** that can run one after the other, no stateful layers, and a single JAX process.
- **For padded inputs**, check `valid_mask_active` and `excluded_elements` on each block. Reconstruction weights
  [valid output elements](calibration.md) across the entire replay set. A causal attention mask alone leaves all
  positions in the loss.
- **For long sequences**, lower `replay_chunk_size` in `ReconstructionConfig` from 256 to limit how many examples are
  joined on the device. Keep it at least as large as `micro_batch_size` (16 by default). A source batch must still fit.
  Larger sets replay from RAM, preserving shuffle order and QDrop draws. Set `memmap_dir` to an existing directory on
  disk if inputs and targets would exceed the 4 GiB host cache.
- **With `activation_aware=True`**, supply `activations=` and a PRNG `key`. Training uses dynamic ranges and bypasses
  quantization independently for each activation element with probability 0.5
  ([QDrop](https://arxiv.org/pdf/2203.05740)). Initial and final losses use full grids without random dropping. Static
  or learned ranges are calibrated after reconstruction.

### Activations

`activations=` takes a format, an [activation plan](#choose-the-sites-with-activation_plan), or an
`ActivationPTQConfig`. The range of the format decides when the scale is chosen:

| Range   | Preset                                 | Scale                                                                   | Data                  |
| ------- | -------------------------------------- | ----------------------------------------------------------------------- | --------------------- |
| Dynamic | `lignax.presets.a8_dynamic_per_token`  | Computed from each token, in each call                                  | none                  |
| Static  | `lignax.presets.a8_static_per_tensor`  | One constant per site, from calibration                                 | calibration           |
| Learned | `lignax.presets.a8_learned_per_tensor` | Starts from calibration, then [trained](#train-from-a-calibrated-model) | calibration, training |

```python
q_dynamic, _ = mxq.quantize_ptq(
    model, forward, batches, weights=w8, activations=lignax.presets.a8_dynamic_per_token
)
q_static, static_report = mxq.quantize_ptq(
    model,
    forward,
    batches,
    weights=w8,
    activations=mxq.ActivationPTQConfig(spec=a8_static, include_attention_probs=False),
)
print(static_report.activation_calibration.summary())
```

If static ranges cost too much quality, try these in turn, and measure each one:

1. **Keep attention probabilities in float** with `include_attention_probs=False`, as above. With many tokens, most
   probabilities are far below one step of an 8-bit grid (see
   [long sequences](#attention-probabilities-on-long-sequences)).
1. **Use zero points and migration,** as in [Scale migration](#scale-migration).
1. **Keep single layers in float.** In DINOv2, one input channel of the first block reaches -52, which makes the grid
   coarse for all other channels. Build a plan with `mxq.activation_plan(..., target=mxft.TargetSpec(exclude=(...,)))`,
   where `exclude=("blocks.0.blocks.0.*",)` names the first block.
1. **Use learned ranges and train** for a while.

A model with static ranges reacts strongly to tiny changes of its input, because values can cross a rounding boundary.
On DINOv2 with W8A8, noise of 1e-6 in the input changed the output by 14%, and by less than 0.01% with W4. So two
evaluations of one such model, for example in `bfloat16` and `float32`, may differ a lot and still be equally good.
Compare each with the floating-point model, not with each other.

### Large models

With `device=`, a model in host memory can be larger than the GPU. Its blocks move to the device one at a time, and the
new weights return to host memory:

```python
cpu = jax.devices("cpu")[0]
host_model = eqx.filter_shard(model, cpu)  # or from_pretrained(..., device=cpu)
q_host, _ = mxq.quantize_ptq(host_model, forward, batches, weights=w4, device=jax.devices()[0])
```

Measured on an RTX 4080 with 16 GB, with 128 images of 224 x 224 pixels and models in `bfloat16`:

| Model           | Parameters | Method                          |  Time | Peak GPU memory |
| --------------- | ---------: | ------------------------------- | ----: | --------------: |
| DINOv2 ViT-g/14 |       1.1B | W4, GPTQ                        |  43 s |         0.8 GiB |
| DINOv3 ViT-7B   |       6.7B | W4, GPTQ                        |  92 s |         3.3 GiB |
| DINOv3 ViT-7B   |       6.7B | W4, GPTQ with error propagation | 152 s |         3.6 GiB |
| DINOv3 ViT-7B   |       6.7B | W4A8, static, with SmoothQuant  | 142 s |         3.3 GiB |

- Only stacks of blocks that run one after the other move to the device. Other layers are observed by running the whole
  model where it is, so on the CPU for a model in host memory.
- Use a [repeatable loader](calibration.md#the-form-of-a-batch) and a small set of shapes to limit recompilation.
  Streaming uses a 4 GiB host cache by default. If a stack no longer fits or cannot be streamed on a later batch,
  statistics and calibration can fall back to whole-model passes. Reconstruction raises instead. Its
  `max_host_cache_bytes` and `memmap_dir` settings apply only to reconstruction.
- `collect_input_stats` keeps full FP32 moments on the host. For each distinct input of width `d`, allow `4 * d**2`
  bytes for the matrix. Projections that share inputs and masks across batches can share a matrix.
  `max_stats_device_bytes` defaults to 1 GiB for live statistics in `collect_input_stats` and `score_fitted`. It
  includes both splits when collected together. A single group can exceed it. Budget separately for model arrays,
  compiled programs and solver workspaces.
- Across JAX processes, match calls, routing and batch counts. Give each host distinct examples. Live GPTQ and
  `score_fitted` need process-local copies of the affected weights. With weights spread over processes, collect a host
  bundle first and pass `stats=` to `quantize_weights`, `score_sensitivity` or `apply_cloq`. Reconstruction runs on one
  process.

## Select Weights with `weight_plan`

`mxq.weight_plan(model, spec, ...)` decides which weights get a format, and returns a `lignax.QuantPlan`. `quantize_ptq`
builds one from a format by itself, with the same options in `WeightPTQConfig`. Build it yourself for the other
functions, or to combine formats.

For convolutions, `min_filter_fan_in=64` tests input channels per group times kernel volume. Without it,
`min_in_features` still tests total channels. `mxq.explain_ptq(...).filter_dimensions` lists both quantities and
`transpose_phase_support` gives the interior spatial support of each output phase by axis.

By default it selects the weights of `eqx.nn.Linear` layers with at least 64 inputs (`min_in_features=64`). An Equinox
`"scalar"` input counts as one for weight selection. Use QAT or direct rounding for scalar inputs or outputs because the
second-order solver needs vector projections. The plan skips heads (`include_head`), embeddings (`include_embeddings`),
norms, biases, buffers, `WeightNormLinear` and PEFT wrappers. `target=mxft.TargetSpec(...)` narrows the selection by
path or tag. `allow_conv=True` includes convolutions, also depthwise, grouped and transposed ones. A format per output
channel, `Channel((-1,))`, is then adapted to `Channel(tuple(range(-(ndim - 1), 0)))` on kernels with `ndim > 2`, and
formats with spatial `Block` or `Block2D` scales skip convolutions:

```python
nf4 = lignax.presets.nf4  # 4-bit codes that are dense around zero, one scale per 64 weights
plan = mxq.weight_plan(model, nf4)
print(len(lignax.explain(model, plan).matched))

# Models with convolutions and linear layers, such as ConvNeXt:
convnext = mxvm.ConvNeXt(
    in_channels=3, depths=[1, 1], dims=[32, 64], num_classes=4, key=jr.key(10)
)
convnext_plan = mxq.weight_plan(convnext, w8, min_in_features=16, allow_conv=True)
q_convnext = lignax.convert(lignax.prepare(convnext, convnext_plan))
assert mxq.call_resolved(q_convnext, lambda m: m(image, inference=True)).shape == (4,)
```

**Check what stays in float.** The summaries of `explain_ptq` and `quantize_ptq` count the weights that the settings
leave out, and `report.topology.unselected_weights` maps each of them to its reason. Two common ones are
`min_in_features`, in narrow models, and `incompatible_layout`, if blocks of 64 weights do not divide the width of a
layer. `lignax.presets.make_nf4(block_size=16)` has smaller blocks.

### Several formats by hand

A plan is a list of rules, and the first rule that matches a weight wins. So concatenate the rules of several plans,
from the most specific one to the most general:

```python
attention_plan = mxq.weight_plan(
    model, w8, target=mxft.TargetSpec(tags_any=("attention.qkv", "attention.proj"))
)
mlp_plan = mxq.weight_plan(model, w4, target=mxft.TargetSpec(tags_any=("mlp.fc1", "mlp.fc2")))
by_hand = lignax.QuantPlan(rules=(*attention_plan.rules, *mlp_plan.rules))
q_by_hand, _ = mxq.quantize_ptq(model, forward, batches, weights=by_hand)
```

### Packed token tables

Name each eligible table explicitly. For a model with `tokens` and `proj` layers, build a `lignax.QuantPlan` with
`lignax.Rule(pattern="tokens.weight", spec=w4)` and the desired projection rules. Pass
`weights=mxq.WeightPTQConfig(plan, packed_embeddings="rtn")`. This authorizes rounding the table while GPTQ still fits
the selected projections. Choose `"mse"` for grid fitting. Check
`mxq.explain_ptq(model, weights=options).embedding_methods` before collecting data.

Only ordinary unshared `eqx.nn.Embedding` lookups with supported last-axis sub-byte codes can stay packed. The model
must call the layer on valid scalar token IDs, possibly under `vmap`. Direct weight reads or a tied classifier require a
separate representation. Choose a compute dtype that can represent NaN for invalid token IDs, such as BF16 or FP32.
[Checkpoint loading](checkpoints.md) preserves table residency. Use a concrete template or the registered constructor
when checking for tied weights. Passing an abstract template that has already lost shared identity can hide a tie.
Reusing an adapter still requires identical logical weights.

## Run a Quantized Model

A quantized weight is a `lignax.QArray`, or a `FakeQuantized` during [QAT](#quantization-aware-training-qat). Both raise
a `TypeError` on direct arithmetic, so that weights are never converted to full precision without you noticing. Wrap
each call in `mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)`, and compile around it,
like `predict` in the [quick start](#quick-start). Supported packed `eqx.nn.Embedding` tables gather only the requested
rows in either mode, even outside of `jax.jit`. In eager execution, converting all dense weights at once can put a full
floating-point copy of those weights in device memory.

- **`checkpoint=False`** (the default) converts the dense weights at once before the call. This suits inference and
  small models.
- **`checkpoint=True`** converts the weights of each layer inside a `jax.checkpoint` of its own, and again during the
  backward pass. This limits the memory for converted weights in training. Activations and the total training memory
  still depend on depth, batch size, and the compiler.
- **`key=`** is needed if the model rounds stochastically in QAT. The keys of the layers derive from their paths, so
  both settings of `checkpoint` draw the same values.

**To compute in `bfloat16`,** load the checkpoint with `from_pretrained(path, dtype=jnp.bfloat16)`
([example](#packed-safetensors-checkpoints)), or quantize a model that is in `bfloat16` already, and cast the inputs as
well. Codes and scales keep their types. `lignax.with_compute_dtype(q_model, jnp.bfloat16)` is not enough: it only sets
the dtype that the quantized weights convert to, and leaves norms, biases and layers in float as they are.

`count_params` and `cost_analysis` work on quantized models and count the logical parameters and operations.
`lignax.tree_nbytes(q_model, packed=True)` is the storage size:

```python
assert count_params(q_model) == count_params(model)
assert cost_analysis(q_model, image)["gflops"] > 0
```

## Save, Load and Export

`save_model` and `from_pretrained` work as for any model. Store the report as `provenance`, so that the checkpoint tells
how it was made:

```python
path = save_model(
    Path("vit-w4a8"), q_w4a8, config, provenance=w4a8_report.to_provenance_dict()
)
assert "migration" in inspect_checkpoint(path).provenance["stages_executed"]
loaded = from_pretrained(path)
np.testing.assert_array_equal(predict(loaded, images[:2]), predict(q_w4a8, images[:2]))
```

`save_model` needs the constructor arguments of the model. For a published model, read them from its checkpoint and add
your own changes. `EmbeddingGemma2` has them as `model.model_config`. An existing checkpoint at the same path is
replaced without asking:

```python docs-test:network
from huggingface_hub import snapshot_download

dinov2 = meristax.from_pretrained("dinov2_vits14_reg", dynamic_img_size=True)
photos = np.random.default_rng(0).normal(size=(16, 3, 224, 224)).astype(np.float32)  # use real images
q_dinov2, report = mxq.quantize_ptq(dinov2, forward, [(photos[:8],), (photos[8:],)], weights=w4)

published = inspect_checkpoint(snapshot_download("RhizomeResearch/dinov2-vits14-reg"))
dinov2_config = published.model_config | {"dynamic_img_size": True}
save_model("dinov2-vits14-w4", q_dinov2, dinov2_config, provenance=report.to_provenance_dict())
half = from_pretrained("dinov2-vits14-w4", dtype=jnp.bfloat16)
tokens = predict(half, photos[:2].astype(jnp.bfloat16))
```

A model with static activation ranges can run on the integer kernels of ONNX Runtime. See
[ONNX export](export.md#export-and-verify-quantized-models) for the profiles and for the switches that move more layers
to integers. With `profile="auto"`, the graph computes in floating point if the installed `jax2onnx` has no plugins for
`lignax`:

```python docs-test:requires=jax2onnx,onnx,onnx_ir,onnxruntime
import meristax.onnx as mxonnx

onnx_path = mxonnx.export_onnx(
    q_static,
    forward,
    inputs=[("B", 3, 32, 32)],
    output_path=Path("vit_w8a8.onnx"),
    profile="auto",
    opset=21,
)
onnx_report = mxonnx.verify_onnx(onnx_path, q_static, forward, [(images[:1],), (images[:4],)])
print(onnx_report.fused_quant_ops, onnx_report.float_kernel_ops)
```

### Packed `safetensors` checkpoints

`save_model` recognizes unpacked `QArray` weights, eligible packed lookup tables and activation quantizers
(`StaticQuantizer`, and `DynamicQuantizer`, which has no arrays). It describes them in the `"weights"` and
`"activations"` sections of `config.json["quantization"]`. Codes of 4 bits or fewer are packed into bytes, and zero
points of such formats are widened to `int8` or `uint8`, one leaf at a time on the host. Checkpoints of floating-point
models have no `"quantization"` entry, and the fingerprint of a weight-only checkpoint covers the weights alone.

- **`save_model` rejects** `FakeQuantized` weights and unconverted `LearnedQuantizer`s (call `lignax.convert(model)`
  first), packed codes outside supported embedding tables, 0-D `QArray`s of 4 bits or fewer, and quantized models with
  PEFT wrappers (strip or merge them, or save the adapters with `mxft.save_delta`).
- **`from_pretrained`, `from_pretrained_with_state` and `load_weights`** rebuild the `ActQuantized` and
  `AttentionActQuant` containers, retain explicitly packed lookups, unpack the remaining weights into 64-byte-aligned
  host buffers, validate the padding bits and the range of the codes, check the unpacked size against `CheckpointLimits`
  before reading any tensor, and place the leaves on `device=`.
- **`dtype=jnp.bfloat16`** sets `QArray.compute_dtype`. Codes, and the scales and zero points of activation quantizers,
  keep their stored dtypes (`float32` or integer).
- **`ignore_mismatched_head=True`** with a resized head, such as `num_classes=2`, keeps a new floating-point head, and
  loads the quantized backbone.

```python
resized = from_pretrained(path, dtype=jnp.bfloat16, num_classes=2, ignore_mismatched_head=True)
qkv = resized.blocks[0].blocks[0].attn.qkv
assert qkv.quantizer.scale.dtype == jnp.float32
assert qkv.layer.weight.compute_dtype == "bfloat16"
assert qkv.layer.weight.scale.dtype == jnp.float32
assert resized.head.weight.shape == (2, 64)
assert resized.head.weight.dtype == jnp.bfloat16
assert predict(resized, images[:2].astype(jnp.bfloat16)).dtype == jnp.bfloat16
```

Models with state, such as BatchNorm, save it in `state.safetensors` beside the quantized weights:

```python
class StatefulNet(eqx.Module):
    fc: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    head: eqx.nn.Linear

    def __init__(self, key):
        k1, k2 = jr.split(key)
        self.fc = eqx.nn.Linear(64, 64, key=k1)
        self.norm = eqx.nn.BatchNorm(64, axis_name="batch", mode="batch")
        self.head = eqx.nn.Linear(64, 4, key=k2)

    def __call__(self, x, state, *, inference=True):
        h, state = self.norm(self.fc(x), state, inference=inference)
        return self.head(h), state


net, net_state = eqx.nn.make_with_state(StatefulNet)(jr.key(11))
q_net = lignax.convert(lignax.prepare(net, mxq.weight_plan(net, nf4)))
net_dir = save_model(Path("q-stateful"), q_net, {}, state=net_state)
loaded_net, loaded_state = load_weights(net, path=net_dir, state=net_state)
assert isinstance(loaded_net.fc.weight, lignax.QArray)
```

## Activation Quantization in Detail

### Choose the sites with `activation_plan`

Activation quantizers sit on **sites**: the inputs of projections (`ActQuantized`), and the operands of attention
products (`AttentionActQuant` with the slots `q`, `k`, `v` and `probs`). They work under `jax.vmap` and need no change
to the model.

`mxq.activation_plan(model, spec, ...)` selects the inputs of `eqx.nn.Linear`, `eqx.nn.Conv` and `eqx.nn.ConvTranspose`,
and the attention probabilities (`include_attention_probs=True`). It leaves out heads, embeddings, norms, biases and
PEFT internals. Linear layers with `in_features="scalar"` have no input feature axis and are skipped as `scalar_input`.
`ActivationPTQConfig` has the same options.

- **`include_qkv_inputs=True`:** quantizes the operands of the attention products, the `q`, `k` and `v` slots. A layer
  can name a projection whose result is such an operand in `_product_operand_children()`; the audio attention of
  `EmbeddingGemma2` does for its relative position table, which then gets `relative_k_proj.output_quantizer`.

- **`include_conv_outputs=True`:** also quantizes the result of every selected convolution, transposed or not
  (`ActQuantized.output_quantizer`). It is off by default because a second quantizer per convolution costs accuracy;
  turn it on when the target runtime only runs a convolution on its integer kernel if both sides are quantized, as ONNX
  Runtime's `QLinearConv` does (see [ONNX export](export.md)).

- **`asymmetry="auto"` (default):** switches post-Softmax attention `probs` and one-sided post-activation projections
  (declared via `_one_sided_input_children()` on `Mlp`, ConvNeXt V1 `ConvNeXtBlock`, `SEModule`, `SQA`, `MMSA`,
  `FasterNetBlock`, `ATConv`, `ShiftNeck`, `ShiftFFN`, `ConvNeXtOverlapStem`, `ConvPatchEmbed`, `SEPatchMerging`, SAM 3
  `SegmentationHead`, and `EmbeddingGemma2` audio `AudioFeedForward` / `AudioLightConv1d` / `AudioSubsampleConvStem`) to
  unsigned asymmetric `uint8` (`MinMax` / `Learned(init="minmax")`), reclaiming the ~50% unused negative integer range
  while leaving gated (`SwiGlu`, `TextMLP`, `VisionMLP`) and post-norm/GRN (`NormFormer`, ConvNeXt V2) two-sided inputs
  symmetric `int8`. Pass `asymmetry="from_spec"` or `"symmetric_only"` to override.

- **Bidirectional order-invariance:** `activation_plan` and `prepare_activations` / `calibrate_activations` compose in
  either order with `weight_plan` (`W <-> A`) and PEFT wrappers (`PEFT <-> A`); `mxq.strip_activations(model)` removes
  all activation wrappers.

- **Attention sites:** every softmax attention layer has the four slots: core `Attention` / `CrossAttention`,
  `EmbeddingGemma2` text, vision and audio attention, vision `WindowedAttention`, `SHSA`, `SHMA`, `MMSA`, `SQA`,
  `ConvAttention`, and tabular `Attention`, `CrossAttention`, `InContextAttention`, `AttentionDecoder`. `SHSA` and
  `SHMA` keep their operands channels-first, so give them per-tensor specs: a per-token dynamic spec would reduce over
  the token axis. The decoder attends to the one-hot labels: its `v` slot quantizes them and its `probs` slot the
  head-averaged weights. Other attention layers have no slots: see
  [Limitation: only softmax attention has attention sites](#limitation-only-softmax-attention-has-attention-sites).

- **cuDNN attention:** fused cuDNN attention (`implementation="cudnn"`) cannot run with active `act_quant`; switch to
  `with_attention_implementation(model, "xla")` before installing activation quantizers.

```python
a_plan = mxq.activation_plan(q_model, lignax.presets.a8_dynamic_per_token, asymmetry="auto")
a_report = mxq.explain_activations(q_model, a_plan)
assert len(a_report.matched) == len(a_plan.sites)

w4a8_dynamic = mxq.prepare_activations(q_model, a_plan)
dynamic_out = mxq.call_resolved(w4a8_dynamic, lambda m: m(image, inference=True))
assert jnp.all(jnp.isfinite(dynamic_out))

# Back to the model with quantized weights only:
assert mxq.strip_activations(w4a8_dynamic).blocks[0].blocks[0].attn.act_quant is None
```

### Limitation: only softmax attention has attention sites

The four attention slots (`q`, `k`, `v`, `probs`) describe one computation: a query-key product, a softmax (or the
sigmoid of `ConvAttention`), and a product of the resulting weights with the values. Only layers that compute attention
this way have them. The layers below do not, and `activation_plan` gives them no attention site whatever its switches:

| Layer                                             | Used by          | What it computes instead                                                                   |
| ------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------ |
| `LinearAttention`                                 | `Mlla`           | Kernel attention: `q (kᵀ v)` with a normaliser, no softmax                                 |
| `RFAttention`                                     | `ReduceFormer`   | ReLU linear attention built from sums over tokens, no query-key product                    |
| `LinearAngularAttention`                          | no bundled model | Angular kernel `kᵀ v`; its optional `sparse_reg=True` softmax term is not quantized either |
| `AttentionPool`, `AttentionPoolingClassifierHead` | pooling heads    | Softmax attention over a learned query, written without slots                              |

What this means in practice:

- **The projections remain eligible.** Ordinary `Linear` and `Conv` layers can still have quantized inputs and weights.
  Check the [target runtime](export.md#run-on-onnx-runtime-integer-kernels) for actual integer execution.
- **The products between activations stay in floating point.** Their operands are not quantized, so in an exported graph
  they remain `MatMul` or `Einsum` nodes and `verify_onnx` counts them in `float_kernel_ops`. A W8A8 `Mlla` keeps three
  per `LinearAttention` layer, for example. The state-space mixer of `VSSD` (`Mamba2Mixer`) is in the same situation for
  its two products, although it is not an attention layer.
- **The report tells you where.** `mxq.explain_activations(model, plan).skipped` lists each such module once as
  `unsupported_attention`: the innermost module whose class name contains `attention` and that declares no `act_quant`
  field. A block that merely contains attention layers is not listed.
- **Check quality on held-out data.** The unsupported products keep their floating arithmetic. Their inputs can still
  change with quantization elsewhere.

### Static and learned calibration

Static and learned plans need the range of each site, which
`mxq.calibrate_activations(model, plan, fn, batches, *, mode="static", method="minmax", percentile=99.99, num_candidates=100, max_histogram_channels=4096, allow_unobserved=False, allow_nonconverged_deq=False, align_biases=True, device=None)`
measures. `quantize_ptq` calls it after the weights are quantized.

- **Choose a range.** Standalone `calibrate_activations` uses `"minmax"`, covering all observed valid values.
  `ActivationPTQConfig` defaults to `"mse"` with 100 candidate ranges. `"percentile"` and `"mse"` use a histogram per
  scale, up to `max_histogram_channels`. If clipping would collapse a nonempty range, keep the observed range for that
  scale.
- **Plan for summaries.** Reduction runs on device under `jax.jit`, nested `vmap`, rematerialization and `lax.map`.
  Min-max needs only a few values per scale. Histograms use more memory per scale and merge across batches and JAX
  processes. A `DEQBlock` is observed at its fixed point.
- **Check coverage.** Pass a static `inference=True` inside `fn` to disable dropout and drop-path. Each scale needs
  valid samples. `allow_unobserved=True` leaves a site with missing coverage in float. Valid NaNs and infinities always
  raise. Inspect `sample_count` and `excluded_elements` on [padded batches](calibration.md#padding).
- **Check bias alignment.** Static calibration calls `mxq.align_biases` after any bias correction. It rounds eligible
  biases to the nearest multiple of `input scale * weight scale`, as in an integer accumulator. This requires FP32
  biases and scales, an integer `QArray` with one scale per tensor or output channel, and static integer inputs with one
  scale. Unrepresentable steps and codes leave the bias unchanged. Pass `align_biases=False` to opt out. If you convert
  weights or change biases later, call `mxq.align_biases` again.
- **Watch outliers.** Min-max ranges cover extreme values of outlier or register tokens in DINOv2 and DINOv3, and any
  unmasked padding. Try `method="mse"`, dynamic ranges per token (`lignax.presets.a8_dynamic_per_token`), or learned
  ranges (LSQ/LSQ+) that start from calibration.

```python
static_plan = mxq.activation_plan(q_model, a8_static, asymmetry="auto")
w4a8_static, cal_report = mxq.calibrate_activations(
    q_model, static_plan, forward, batches, mode="static", method="mse"
)
assert cal_report.batches_processed == 4
assert all(site.observed for site in cal_report.sites)
assert mxq.call_resolved(w4a8_static, lambda m: m(image, inference=True)).shape == (4,)
```

### Attention probabilities on long sequences

A row of probabilities over `n` tokens averages `1 / n`. On a uniform 8-bit grid spanning `[0, 1]`, values below half a
step (`1 / 510`) round to zero. A long row can therefore lose much of its small probability mass. Measured on the
pretrained TIPS ViT-B/14 at 448 px (1026 tokens, 24 calibration images, 12 held out; cosine similarity between quantized
and floating-point features): 0.999 with 8-bit per-channel weights alone, 0.97 with static min-max activations and
`include_attention_probs=False`, 0.88 with the probability sites, 0.87 with every switch of the
[integer kernel plan](export.md#run-on-onnx-runtime-integer-kernels), and 0.97 with dynamic per-token activations at the
default sites. Without probability sites the probability-value product stays in floating point, so measure both before
choosing.

On DINOv2 ViT-S/14 with 261 tokens, leaving the probabilities in float raised the cosine similarity from 0.90 to 0.93
([measured results](#measured-results)).

## Quantization-Aware Training (QAT)

QAT trains a model whose weights are rounded in each forward pass. `lignax.prepare(model, plan)` wraps the selected
weights in `FakeQuantized`, which keeps the trainable floating-point weight (the **latent** weight) and passes gradients
through the rounding. `lignax.convert` then freezes the result to codes. `mxft.prepare_finetune` recognizes the new
parameters by tag: learned scales are `quant.scale` and zero points `quant.zero_point`, both without weight decay by
default. Latent weights are `quant.latent`, with normal decay unless you change it. Frozen anchors such as `base_scale`
are `quant.frozen` and `buffer`.

- **Learned scales:** [LSQ](https://arxiv.org/pdf/1902.08153) motivates `grad_scale="lsq"`. Lignax learns normalized
  scale multipliers and starts from the largest magnitude or the minimum and maximum, where LSQ starts from the mean
  absolute weight. The asymmetric format below learns rounded integer zero points for weights.
  [LSQ+](https://arxiv.org/pdf/2004.09576) uses real offsets for activations and symmetric weights.
- **No weight decay on latent weights:** add `quant.latent` to `LLRDConfig.no_weight_decay_tags`, or use an Auxinax
  group rule. This is one optimizer choice of [ParetoQ](https://arxiv.org/pdf/2502.02631). The signed two-bit integers
  here are −2, −1, 0 and 1, and differ from the balanced two-bit SEQ grid of that paper.
- **Stochastic rounding:** set `rounding="stochastic"` on the `QSpec`, and pass a new key in each step with
  `mxq.call_resolved(m, fn, key=q_key, checkpoint=True)`.
- **Train only some parameters:** `mxft.quant_scales_trainable_spec()` selects the learned scales and any learned zero
  points. Use `mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False, train_quant_scales=True)` to train
  these parameters together with LoRA adapters.

```python
asymmetric_w4 = lignax.QSpec(
    encoding=lignax.Encoding(
        format=lignax.IntFormat(bits=4, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Block(axis=-1, size=16),
                scale_dtype="float32",
                symmetric=False,
            ),
        ),
    ),
    range=lignax.Learned(init="minmax", grad_scale="lsq"),
)
qat_model = lignax.prepare(model, mxq.weight_plan(model, asymmetric_w4))
few_images, few_labels = images[:4], jnp.arange(4)

# Full QAT trains latent weights, head, scales and zero points:
qat_plan = mxft.prepare_finetune(qat_model, trainable=mxft.TrainableSpec(mode="full"))
assert {"quant_scale_no_decay", "quant_zero_point_no_decay"} <= set(qat_plan.group_specs)


def qat_loss(trainable, frozen, batch_x, batch_y):
    m = eqx.combine(trainable, frozen)
    out = mxq.call_resolved(m, lambda m: forward(m, batch_x), checkpoint=True)
    return softmax_cross_entropy_with_integer_labels(out, batch_y).mean()


loss, grads = eqx.filter_value_and_grad(qat_loss)(
    qat_plan.trainable, qat_plan.frozen, few_images, few_labels
)
assert jnp.isfinite(loss)

# Stochastic rounding takes a key per step:
stochastic = lignax.prepare(
    model, mxq.weight_plan(model, dataclasses.replace(asymmetric_w4, rounding="stochastic"))
)
stochastic_out = mxq.call_resolved(
    stochastic, lambda m: m(image, inference=True), key=jr.key(7), checkpoint=True
)
assert jnp.all(jnp.isfinite(stochastic_out))

# The learned grid can move. The frozen latent weights are rounded again when it changes.
scale_plan = mxft.prepare_finetune(qat_model, trainable=mxft.quant_scales_trainable_spec())
assert set(scale_plan.group_specs) == {"quant_scale_no_decay", "quant_zero_point_no_decay"}

# Train the LoRA adapters, scales and zero points together.
qat_lora = mxft.apply_lora(qat_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.key(8))
qat_lora_plan = mxft.prepare_finetune(
    qat_lora,
    trainable=mxft.TrainableSpec(
        mode="peft", method_name="lora", train_head=False, train_quant_scales=True
    ),
)
assert "quant_scale_no_decay" in qat_lora_plan.group_specs
assert any(label.startswith("lora_A") for label in qat_lora_plan.group_specs)

# After training, freeze the weights to codes:
converted = lignax.convert(qat_model)
```

### Train from a calibrated model

Learned activation ranges start from a calibration. With a learned format, `quantize_ptq` installs trainable quantizers
(`calibrate_activations(..., mode="learned")` does the same). Then wrap the weights, train both, and convert the model
once:

```python
calibrated, _ = mxq.quantize_ptq(
    model, forward, batches, activations=lignax.presets.a8_learned_per_tensor
)
joint_qat = lignax.prepare(calibrated, mxq.weight_plan(calibrated, asymmetric_w4))
joint_plan = mxft.prepare_finetune(joint_qat, trainable=mxft.TrainableSpec(mode="full"))
assert {"quant_act_scale_no_decay", "quant_act_zero_point_no_decay"} <= set(joint_plan.group_specs)
assert "quant.activation" in joint_plan.group_specs["quant_act_scale_no_decay"].tags

joint_loss, _ = eqx.filter_value_and_grad(qat_loss)(
    joint_plan.trainable, joint_plan.frozen, few_images, few_labels
)
assert jnp.isfinite(joint_loss)

# `convert` turns FakeQuantized into QArray, and LearnedQuantizer into StaticQuantizer.
frozen = mxq.align_biases(lignax.convert(joint_plan.combine(joint_plan.trainable)))
assert isinstance(frozen.blocks[0].blocks[0].attn.qkv.quantizer, lignax.StaticQuantizer)
```

`align_biases` at the end puts the biases on the grid of the integer kernels, which static calibration does by itself
(see [Static and learned calibration](#static-and-learned-calibration)).

**Learning rate of activation scales under `jax.vmap`:** because unbatched Meristax modules evaluate `n_group` per
example inside `jax.vmap(model)(batch)`, activation `LearnedQuantizer` LSQ step-size gradients scale by `sqrt(B)`
relative to batch-wide weight LSQ. Activation scales land in disjoint `quant_act_scale_no_decay` /
`quant_act_zero_point_no_decay` groups preserving the `"quant.activation"` tag so you can scale their learning rate
independently (for example `axft.GroupRule(tag="quant.activation", lr_multiplier=1.0 / math.sqrt(batch_size))` in
Auxinax).

### Fixed-code scale tuning

For the fixed-code update in [EfficientQAT §3](https://arxiv.org/pdf/2407.11062), start with converted, unpacked
single-level integer weights with FP32 scales. Use `quantize_ptq` or `lignax.convert` after QAT. If a checkpoint holds
packed tables, apply `lignax.unpack_tree` to the training copy first.
`prepare_fixed_codes(model, *, train_zero_points=False, min_scale=1e-8)` retains the frozen `QArray` and creates a
trainable copy of each scale. The forward pass only dequantizes (clamping scales below at `min_scale` via an
inward-passing straight-through floor so recovery gradients pass back upward), and `freeze_codes` hard-clamps
`scale >= min_scale`. No latent weight or straight-through rounding of the weight is involved. The optimizer sees
physical scales, so choose the learning rate accordingly (and optionally project `scale >= min_scale` in parameter space
to prevent negative-scale drift). Asymmetric zero points stay frozen unless you opt into `train_zero_points=True`, which
uses clipped, rounded zero points with a straight-through gradient. An exact-path `buffer` tag on a weight also freezes
its copied scale and zero point. Use `call_resolved` during training and `freeze_codes` to finalize weights. If the
model also has activation quantizers, the scale selector includes their learned parameters. Finish with
`mxq.align_biases(lignax.convert(mxq.freeze_codes(model)))` to freeze any learned activation ranges and realign eligible
biases to the updated accumulator grid.

```python
tuning = mxq.prepare_fixed_codes(q_model)  # the GPTQ model from the quick start
fixed_plan = mxft.prepare_finetune(tuning, trainable=mxft.quant_scales_trainable_spec())
assert set(fixed_plan.group_specs) == {"quant_scale_no_decay"}
loss, grads = eqx.filter_value_and_grad(qat_loss)(fixed_plan.trainable, fixed_plan.frozen, few_images, few_labels)
updated = jax.tree.map(lambda s, g: jnp.maximum(s - 1e-5 * g, 1e-8), fixed_plan.trainable, grads)
deployed = mxq.freeze_codes(fixed_plan.combine(updated))
assert jnp.isfinite(loss)
```

## QLoRA, QDoRA, and Quantized PEFT

Apply `mxft.apply_lora`, `mxft.apply_dora`, `mxft.apply_lora_fa` or any other PEFT method to a quantized model. The
`QArray` weights carry the tag `quant.frozen`. `TrainableSpec(mode="peft")` includes the task head by default. Set
`train_head=False` to train only the adapters. Reuse the training plan when saving so the delta includes every selected
parameter.

- **Compute dtype:** to train in `bfloat16`, load the quantized base with `from_pretrained(path, dtype=jnp.bfloat16)`
  before you add the adapters. Codes and scales (`float32` or E8M0) stay as they are
  ([details](#run-a-quantized-model)).
- **QDoRA:** `DoRAConfig` defaults to `norm_impl="auto"`, which selects `"factored"` row norms for `QArray` and
  `FakeQuantized` weights, and dense norms for float weights. The factored implementation computes small directions (up
  to 2 MiB) directly to avoid extra GPU dispatches. If the low-rank update nearly cancels a row, the norms are computed
  directly in bounded tiles. The default differentiates the norm, and `norm_gradient="detached"` stops the gradient of
  the denominator. Dropout applies only to the low-rank input.
- **Merging:** adapters cannot be merged into a frozen `QArray` (`merge_lora`, `merge_peft` and the routines of
  `meristax.finetune.merging` raise `ValueError`). Keep them separate and save them with `mxft.save_delta`.
- **Lineage:** a saved delta records `ModelLineage.quantization_fingerprint` of its base, without `compute_dtype`. So a
  delta trained on an NF4 base loads onto the same base after `lignax.with_compute_dtype(..., jnp.bfloat16)`.

```python
q_base = lignax.convert(lignax.prepare(model, plan))  # NF4
base_out = mxq.call_resolved(q_base, lambda m: m(image, inference=True))
qlora = mxft.apply_lora(q_base, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.key(3))
delta_spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)
qlora_plan = mxft.prepare_finetune(qlora, trainable=delta_spec)
assert qlora_plan.report.mergeable is False
qlora_out = mxq.call_resolved(qlora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qlora_out, base_out, atol=1e-5)  # new adapters start at zero

qdora = mxft.apply_dora(q_base, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.key(4))
assert qdora.blocks[0].blocks[0].attn.qkv.norm_impl == "factored"
qdora_out = mxq.call_resolved(qdora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qdora_out, base_out, atol=1e-5)

# Save the adapters, and load them onto the same base, also if its weights convert to another dtype:
bundle = mxft.save_delta(qlora, Path("qlora-delta"), base_model=q_base, spec=qlora_plan)
assert bundle.lineage.quantization_fingerprint is not None
q_base_bf16 = lignax.with_compute_dtype(q_base, jnp.bfloat16)
reloaded_qlora = mxft.load_delta(q_base_bf16, Path("qlora-delta"))
assert mxq.call_resolved(reloaded_qlora, lambda m: m(image, inference=True)).shape == (4,)
```

New LoRA adapters start at zero, so training first has to make up for the rounding error. LoftQ and CLoQ start from
adapters that already cancel part of it. Both quantize all weights of the plan, but add adapters only to the layers in
`LoRAConfig.target`, which by default are those of attention. Name the MLP layers too, as in the example for
[CLoQ](#cloq-initialization), if you want to correct their errors.

## LoftQ Initialization

[LoftQ](https://arxiv.org/pdf/2310.08659) needs no data.
`mxq.apply_loftq(model, plan, lora_config, *, num_iters=1, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None)`
alternates between quantizing a weight `W` to `Q` and fitting the adapter to the error `W - Q` with a truncated singular
value decomposition (SVD). Layers are processed one at a time on `device`, so its memory use stays bounded. The format
must compute its range from the weight, as `nf4` does. `w4_per_channel` has a learned range and is rejected:

```python
loftq_model = mxq.apply_loftq(
    model,
    plan,
    mxft.LoRAConfig(rank=4, alpha=4.0),
    num_iters=3,
    compute_dtype=jnp.bfloat16,
    device=jax.devices()[0],
    key=jr.key(5),
)
loftq_out = mxq.call_resolved(loftq_model, lambda m: m(image, inference=True))
assert jnp.all(jnp.isfinite(loftq_out))
```

With 2-bit formats such as the one [below](#cloq-initialization), more iterations can make the result worse. For one
random matrix of 64 x 64 and symmetric 2-bit codes, the error was 0.28 after 3 iterations and 0.15 after one. Compare
`num_iters=1` first.

### Host memory for large models

`apply_loftq` reads the weights from a floating-point model in host memory, and computes the SVD in `float32` on
`device`. A model of the 7B class needs about 14 GB (`bfloat16`) to 27 GB (`float32`) of host memory for its weights,
plus buffers for one layer. Device memory stays near the size of the final 4-bit model plus the workspace of one layer.
Allow additional room for the allocator and compiler. The exact peak depends on the largest layer, solver and backend.

### Save the result

- **`num_iters=1`:** the base equals `lignax.convert(lignax.prepare(model, plan))`. Several adapters can share one
  published base checkpoint, so save only the delta with
  `mxft.save_delta(loftq_model, delta_dir, base_model=q_base, spec=delta_spec)`.
- **`num_iters >= 2`:** the base is a different one. Extract it with `mxft.strip_lora(loftq_model)`, save it with
  `save_model`, and save the delta against it:

```python
loftq_base = mxft.strip_lora(loftq_model)
loftq_base_dir = save_model(Path("loftq-base"), loftq_base, config)
mxft.save_delta(loftq_model, Path("loftq-delta"), base_model=loftq_base, spec=delta_spec)

reloaded_loftq = mxft.load_delta(from_pretrained(loftq_base_dir), Path("loftq-delta"))
assert jnp.allclose(
    mxq.call_resolved(reloaded_loftq, lambda m: m(image, inference=True)), loftq_out, atol=1e-5
)
```

## CLoQ Initialization

[CLoQ](https://arxiv.org/pdf/2501.18475) uses calibration data. `mxq.apply_cloq` quantizes the weights with GPTQ, and
fits each adapter to the error that the rounded layer makes on the calibration inputs, instead of the error of the
weights. With 2-bit weights, there is more error to correct than with 4 bits. `lignax.presets` has no such format, so
this example defines one, with a scale and a zero point for every 64 weights:

```python
int2 = lignax.QSpec(
    encoding=lignax.Encoding(
        format=lignax.IntFormat(bits=2, signed=True),
        scales=(
            lignax.ScaleLevel(
                granularity=lignax.Block(axis=-1, size=64),
                scale_dtype="float32",
                symmetric=False,
            ),
        ),
    ),
    range=lignax.MinMax(),
)
cloq, cloq_report = mxq.apply_cloq(
    model,
    mxq.weight_plan(model, int2),
    mxft.LoRAConfig(rank=4, alpha=4.0, target=mxft.TargetSpec(tags_any=("attention", "mlp"))),
    fn=forward,
    batches=batches,
    key=jr.key(2),
)
assert len(cloq_report.leaves) == 8  # one adapter for each quantized weight
entry = cloq_report.leaves["blocks.0.blocks.0.attn.qkv.weight"]
assert entry.whitened_error_norm < entry.whitened_residual_norm  # output error with and without adapter

cloq_base = mxft.strip_lora(cloq)
cloq_base_dir = save_model(Path("cloq-base"), cloq_base, config)
mxft.save_delta(cloq, Path("cloq-delta"), base_model=cloq_base)
restored = mxft.load_delta(from_pretrained(cloq_base_dir), Path("cloq-delta"))
assert jnp.array_equal(predict(restored, images[:2]), predict(cloq, images[:2]))
```

You can use `w4_per_channel` here. The default GPTQ start fits to the inputs of each streamed block. Use
`base_method="rtn"` for plain rounding, or pass `quantized_base=` with the same plan and its floating source model after
any migration. `device=` works as for LoftQ. The default `svd="lowrank"` uses a randomized approximation on large
layers. Use `svd="full"` for a dense reference.

CLoQ fits with damping (`percdamp` at least 0.01). Check `whitened_residual_norm` and `whitened_error_norm` for the
local RMS output error before and after the stored adapter. Both use undamped calibration moments and only the rows the
adapter can change. If every input to a layer is zero, supply data that exercises it. Validate the final model
separately on held-out examples.

**What it gained:** DINOv2 ViT-S/14 was trained as a Fashion-MNIST classifier for 300 steps with rank-8 adapters on all
attention and MLP layers, from 128 calibration images. One run each, accuracy on the 10,000 test images:

| Base weights                    | Adapters start at zero | Adapters start from CLoQ |
| ------------------------------- | ---------------------: | -----------------------: |
| NF4                             |                  90.9% |                    90.6% |
| 2 bits, `int2` from the example |                  85.8% |                    89.0% |

So CLoQ shows no advantage at 4 bits here. At 2 bits it was ahead in this run, and by only 0.5 points in an earlier one,
so the size of the gain is uncertain.

## Training with Auxinax 3.0

When paired with [Auxinax 3.0](finetuning/with_auxinax.md#quantized-fine-tuning-qat-and-qlora), Meristax's quantization
tags automatically drive optimizer routing and training-step hooks:

- `quant.scale` and `quant.zero_point` groups automatically route to zero-decay FP32 AdamW even inside matrix-shaped
  structured optimizers (`axft.muon_adam_from_plan`) or low-precision moment policies
  (`axft.PrecisionConfig(moment_dtype=jnp.bfloat16)`). Learned activation quantizer leaves additionally preserve
  `quant.activation` in disjoint `quant_act_scale_no_decay` / `quant_act_zero_point_no_decay` groups so you can apply a
  dedicated learning-rate multiplier via `axft.GroupRule(tag="quant.activation", lr_multiplier=...)`.
- `axft.GroupRule(tag="quant.latent", weight_decay_value=0.0)` disables latent weight decay, and
  `axft.GroupRule(tag="quant.scale", freeze_after_steps=...)` freezes quantizer scales after a cooldown horizon.
- `axft.compile_optimizer(..., project_params_fn=lignax.clip_latent, project_params_takes_frozen=True)` uses the frozen
  tree passed to each step. This keeps frozen arrays out of the compiled constants. After each applied update, the
  projection clips `FakeQuantized` latent weights and clamps standalone `LearnedQuantizer` activation scales and zero
  points.
- `axft.make_finetune_update_step(..., pass_quantization_key=True)` feeds Auxinax's dedicated `"quantization"` RNG
  stream to `loss_fn(..., quantization_key=...)` for `mxq.call_resolved(..., key=quantization_key, checkpoint=True)`.

```python docs-test:requires=auxinax,optax
import math

import auxinax.finetune as axft

# Calibrate learned activation scales, then prepare stochastic 4-bit weights (A -> W composition):
act_cal, _ = mxq.calibrate_activations(
    model,
    mxq.activation_plan(model, lignax.presets.a8_learned_per_tensor, asymmetry="auto"),
    forward,
    batches,
    mode="learned",
)
joint_qat = lignax.prepare(
    act_cal,
    mxq.weight_plan(act_cal, dataclasses.replace(asymmetric_w4, rounding="stochastic")),
)
ax_plan = mxft.prepare_finetune(
    joint_qat,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.8),
)
ax_optim = axft.compile_optimizer(
    ax_plan,
    recipe=axft.full_ft_adamw(total_steps=4, base_lr=1e-3, weight_decay=0.01),
    method=axft.MuonConfig(),
    precision=axft.PrecisionConfig(moment_dtype=jnp.bfloat16),
    group_rules=(
        axft.GroupRule(tag="quant.latent", weight_decay_value=0.0, name="latent_no_decay"),
        axft.GroupRule(tag="quant.scale", freeze_after_steps=2, name="scale_cooldown"),
        axft.GroupRule(
            tag="quant.activation",
            lr_multiplier=1.0 / math.sqrt(few_images.shape[0]),
            name="act_vmap_lr",
        ),
    ),
    project_params_fn=lignax.clip_latent,
    project_params_takes_frozen=True,
)


def ax_stoch_loss(m, model_state, forward_key, batch_x, batch_y, *, quantization_key):
    out = jax.vmap(
        lambda x: mxq.call_resolved(
            m, lambda mod: mod(x, inference=True), key=quantization_key, checkpoint=True
        )
    )(batch_x)
    return softmax_cross_entropy_with_integer_labels(out, batch_y).mean(), model_state


step_state = axft.init_finetune_step_state(ax_optim, ax_plan.trainable, rng_seed=0)
step_fn = eqx.filter_jit(
    axft.make_finetune_update_step(
        ax_stoch_loss, ax_optim, pass_quantization_key=True
    )
)
ax_trainable, step_state, step_info = step_fn(ax_plan.trainable, step_state, ax_plan.frozen, few_images, few_labels)
assert bool(step_info.update_applied) and jnp.isfinite(step_info.value)
assert step_info.quantization_key is not None
```

## Limits

- **2-bit weights need training.** GPTQ at 2 bits destroyed the DINOv2 features above (cosine -0.03). Combine 2-bit
  weights with adapters or QAT.
- **Default 1x1 packing wastes space.** Convolutions stay in float unless you set `allow_conv=True`. Codes are packed
  along the last axis of a weight, which has length one in such a kernel, so each code takes a whole byte. ConvNeXt-T
  takes 28.9 MiB at W4 and 29.8 MiB at W8, and on 384 photos of Flickr8k, W4 kept the predicted class in 67% and W8 in
  97%. A separate `row_ndim=3` encoding reduces on-disk padding for eligible OIHW filters. This changes neither the
  rounding nor the measured accuracy.
- **Grouped and depthwise convolutions** have no input Hessian here. GPTQ falls back to nearest rounding. You can also
  choose weight MSE explicitly.
- **Learned rounding runs in one JAX process.** Budget steps per block (see [above](#learned-rounding)).
- **Some attention layers have no attention sites** (see
  [above](#limitation-only-softmax-attention-has-attention-sites)).
- **2-bit codes on NVIDIA GPUs:** XLA can return wrong codes if one compiled program converts values to a 2-bit type and
  also reduces over them. The functions of `mxq` keep these steps in separate programs. If you put `lignax` functions
  for 2-bit formats into a `jax.jit` of your own, compare the result with the CPU.
- **Two settings are [experimental](stability.md#explicitly-experimental-surface):** `WeightPTQConfig(magr=True)` and
  `ReconstructionConfig(loss="fim")`.

## Low-Precision Hardware Compute (FP8, MXFP8, NVFP4)

Use `mxq.prepare_compute(model, lc.presets.fp8_rowwise)` to try FP8 on a model with large linear projections. Compare
training quality and step time with BF16 first. `ComputeLinear` keeps the same weight and bias leaves and uses
`lignax.compute` to choose the forward product (`fprop`), input gradient (`grad_lhs` or `dgrad`) and weight gradient
(`grad_rhs` or `wgrad`). A prepared floating-point weight stays trainable in its original dtype.

### Recipes and execution backends

| Preset in `lignax.compute.presets` | What changes                                                                                                                 | GPU targets for native execution   | Step key for gradients |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ---------------------- |
| `fp8_rowwise`                      | E4M3 per row of each operand, all three products                                                                             | Ada, Hopper, Blackwell             | No                     |
| `fp8_tensorwise`                   | One scale per tensor, E4M3 forward, E5M2 incoming gradients                                                                  | Ada, Hopper, Blackwell             | No                     |
| `mxfp8`                            | E4M3 with power-of-two scales per 32 values in all products                                                                  | Blackwell                          | No                     |
| `mxfp8_hybrid`                     | Same forward, E5M2 incoming gradients for a wider range within blocks                                                        | Blackwell                          | No                     |
| `nvfp4`                            | 16×16 weight tiles, stochastic rounding on incoming gradients, paired Hadamard transform for `wgrad`                         | Blackwell                          | Yes                    |
| `mxfp4`                            | Experimental FP4 with power-of-two scales per 32 values                                                                      | Blackwell with JAX 0.12.1 or later | Yes                    |
| `nvfp4_four_over_six`              | Experimental choice of four or six as each block's target maximum                                                            | Blackwell                          | Yes                    |
| `nvfp4_quartet_ii`                 | Experimental backward pass requantizes the transposed decoded forward operands with MS-EDEN and a paired 128-point transform | Blackwell                          | Yes                    |

Compute MX presets use ceiling scale rounding. The storage presets in `lignax.presets` retain floor rounding.
Checkpoints store explicit policies. Older E5M2 gradient descriptors still select the hybrid arithmetic. Older
Quartet-style descriptors still cast backward operands independently. See the
[compute design](designs/06-low-precision-compute.md) for serialization and reference implementations.

- `backend="native"` uses XLA FP8 or
  [`jax.nn.scaled_matmul`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_matmul.html). By default
  `require_hardware=False` leaves kernel selection to XLA. A compatible graph can run in software.
- Set `require_hardware=True` with `backend="native"` to check a representative kernel on first trace. Unsupported
  devices raise `lignax.ComputeCompatibilityError`. Verify the compiled code and timings for your shapes as described in
  [GPU workload profiling](gpu-workloads.md#low-precision-hardware-compute-ada-hopper-blackwell).
- `backend="emulated"` decodes quantized operands and multiplies them in FP32. Use the same key and inputs when
  comparing stochastic recipes. Allow for differences in accumulation and output rounding.

### Plan, inspect, prepare, and switch backends

By default, `mxq.compute_plan` skips heads and embeddings and requires both input and output widths of at least 256.
Keep scalar inputs or outputs and `Linear` subclasses with custom calls or fields outside compute plans. Conversion can
only preserve standard vector projections. The automatic planner skips these layers as `unsupported_linear`.
`mxq.explain_compute(model, policy)` reports default matches and skip reasons even when nothing qualifies. For a smaller
model or different policies per projection type, supply an explicit plan. This example continues from
[Quick Start](#quick-start). Its 32×32 images produce 16 patches and a class token.

```python
import lignax.compute as lc

attn_compute = mxq.compute_plan(
    model,
    lc.presets.fp8_rowwise,
    target=mxft.TargetSpec(tags_any=("attention.qkv", "attention.proj")),
    min_in_features=32,
    min_out_features=32,
)
mlp_compute = mxq.compute_plan(
    model,
    lc.presets.nvfp4,
    target=mxft.TargetSpec(tags_any=("mlp.fc1", "mlp.fc2")),
    min_in_features=32,
    min_out_features=32,
)
mixed_compute = mxq.ComputePlan.merge(attn_compute, mlp_compute)

compute_report = mxq.explain_compute(model, mixed_compute, sample_tokens=17)
print(compute_report.summary())
assert all(item["compatible"] for item in compute_report.explanations.values())

compute_model = mxq.prepare_compute(model, mixed_compute, backend="emulated")
native_model = mxq.with_compute_backend(compute_model, "native")
assert mxq.strip_compute(native_model).blocks[0].blocks[0].attn.qkv.weight is model.blocks[0].blocks[0].attn.qkv.weight
```

Pass `sample_tokens` for your real sequence length. The default planning sample is 128. For a supplied `ComputePlan`,
`matched` lists its sites and `skipped` is empty. Check `explanations[path]["compatible"]`, the individual products'
`contracting_pad` and `misaligned_axes`, and any errors before changing shapes or backends. Pass
`capabilities=lc.capabilities()` when checking the active device. Omitting it keeps inspection free of GPU probes.

### Step-level PRNG keys and `jax.vmap` batch coalescing

The built-in recipes have deterministic forward passes. Bind a fresh step key for stochastic backward products, even
with `inference=True`. Keep the quantization key separate from dropout and bind it **outside** `jax.vmap(model)`. With
Auxinax use `pass_quantization_key=True` in `make_finetune_update_step` and bind the supplied quantization key inside
the loss.

- `vmap_axes="coalesce"` combines the example and token axes for eligible products with shared weights and an unmapped
  step key. This avoids a separate weight gradient per example for `grad(vmap(...).sum())`. Use
  `vmap_axes="independent"` when mapping distinct keys or comparing per-example behavior.
- `mxq.bind_compute_keys` derives one key per live projection path. A repeated site in a fixed-point loop or `lax.scan`
  uses the same key until explicitly rebound. Use `shard_axes` for manual mesh partitioning.

```python
def compute_loss(trainable, frozen, batch_x, batch_y, step_key):
    m = eqx.combine(trainable, frozen)
    bound = mxq.bind_compute_keys(m, step_key)
    logits = jax.vmap(lambda x: bound(x, inference=True))(batch_x)
    return softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), batch_y).mean()


few_images, few_labels = images[:4], jnp.arange(4)
compute_plan_ft = mxft.prepare_finetune(compute_model, trainable=mxft.TrainableSpec(mode="full"))
c_loss, c_grads = eqx.filter_jit(eqx.filter_value_and_grad(compute_loss))(
    compute_plan_ft.trainable, compute_plan_ft.frozen, few_images, few_labels, jr.key(12)
)
assert jnp.isfinite(c_loss)
```

### Frozen-`QArray` serving and native QLoRA / QDoRA

An unpacked `QArray` supplies its own encoding. Call `lignax.unpack_tree` on packed checkpoints before preparing compute
layers. For training, freeze the codes and scales and differentiate only the trainable leaves.

- `lignax.presets.nvfp4_2d` provides square weight tiles for `lc.presets.nvfp4`. They can be transposed for the input
  gradient, and a frozen weight needs no weight gradient.
- A 1D-block MXFP8 or per-channel FP8 weight cannot be reused directly in its transposed layout. Meristax checks
  backward compatibility during planning, including for serving. To allow high-precision `dgrad` with a 1D MXFP8 weight,
  plan with `dataclasses.replace(lc.presets.mxfp8, qarray_bwd="dequantize_hp")`. This decodes the weight for that
  backward product. An active low-precision product with an online rotation cannot consume a frozen operand.
- When every quantized weight belongs to a compute layer, call the model directly. Use `mxq.call_resolved` for a mixture
  of compute layers and ordinary quantized layers.

This example uses emulation so that it runs on CPU. The checkpoint stores the policy and restores the default native
backend on load. Switch back to emulation for the example's forward checks.

```python
q_nvfp4_plan = mxq.weight_plan(model, lignax.presets.nvfp4_2d, min_in_features=32)
q_nvfp4_base = lignax.convert(lignax.prepare(model, q_nvfp4_plan))

nvfp4_compute_plan = mxq.compute_plan(
    q_nvfp4_base, lc.presets.nvfp4, min_in_features=32, min_out_features=32
)
nvfp4_serving = mxq.prepare_compute(q_nvfp4_base, nvfp4_compute_plan, backend="emulated")
nvfp4_dir = save_model(Path("vit-nvfp4-compute"), nvfp4_serving, config)

reloaded_nvfp4 = mxq.with_compute_backend(from_pretrained(nvfp4_dir), "emulated")
assert reloaded_nvfp4(image, inference=True).shape == (4,)  # direct call, no call_resolved needed

qdora_compute = mxft.apply_dora(reloaded_nvfp4, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.key(13))
assert qdora_compute(image, inference=True).shape == (4,)
```

Apply supported PEFT wrappers such as LoRA and DoRA before or after `mxq.prepare_compute`. DoRA uses at least FP32
accumulation for its direction norm, which can require a local decode. The underlying projection uses the selected
backend. `with_attention_implementation(model, "cudnn")` also composes with compute-wrapped `qkv` and `proj` layers.

Supported adapter merges on floating-point bases preserve `ComputeLinear`. Frozen `QArray` bases reject direct adapter
merging. Use `mxq.strip_compute(model)` before changing weight or activation quantization, running PTQ, merging multiple
models, applying `OrthogonalLinear` or exporting to ONNX. Stripping leaves frozen `QArray` weights intact. Check the
[export limits](#save-load-and-export) for the resulting storage encoding.

## Custom PEFT Wrapper Markers

Custom PEFT modules that wrap quantized or compute linear layers participate cleanly in `call_resolved`, `save_model`,
`compute_plan`, and PEFT stacking checks by declaring class attributes:

- `_is_peft_wrapper: ClassVar[bool] = True`: tells `save_model` (without importing `meristax.finetune`) to refuse saving
  a quantized or compute model that still contains unstripped PEFT wrappers, lets `compute_plan` descend into `.base`
  while skipping adapter parameters, and allows `PromptedModel` to detect nested adapters.
- `_reads_base_weight: ClassVar[bool] = True`: set on wrappers that read `self.base.weight` directly (like `DoRALinear`
  and `OrthogonalLinear`) rather than calling `self.base(x)`. `call_resolved` wraps the outer PEFT wrapper instead of
  its inner `base` so `self.base.weight` is materialized inside the layer's checkpoint boundary, and
  `resolve_module_targets` refuses to nest incompatible wrappers underneath it.
- `_supports_compute_base: ClassVar[bool] = True`: paired with `_reads_base_weight = True` on wrappers (like
  `DoRALinear`) that explicitly handle `ComputeLinear` bases natively rather than failing closed like
  `OrthogonalLinear`.
