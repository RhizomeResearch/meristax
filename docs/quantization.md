# Quantization

Quantization stores numbers in few bits: a weight takes 8, 4 or 2 bits instead of 32 or 16. `meristax.quantize` (`mxq`)
does this for any Equinox model, on top of [Lignax](https://github.com/RhizomeResearch/lignax), which defines the number
formats. This guide covers three ways to get a quantized model:

- **Post-training quantization (PTQ)** takes a trained model and a few example inputs, and needs no training:
  [`quantize_ptq`](#quick-start).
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

`quantize_ptq` calls `forward(model, *batch)` on each batch, and returns a new model with a report. The summary says how
each weight was quantized, and how many weights stay in floating point and why.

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

**Look before you run with `explain_ptq`.** It takes one batch and the options that select layers (`weights`,
`activations`, `migration`, `target` and `tagger`), and runs nothing: JAX only traces the function. Its report tells
what would be quantized and what not:

```python
topology = mxq.explain_ptq(model, forward, batches[0], weights=w4)
print(topology.summary())
assert topology.unselected_weights["head.weight"] == "head"
```

By default, heads, embeddings, convolutions and linear layers with fewer than 64 inputs stay in floating point.
[Select the weights](#select-weights-with-weight_plan) to change this.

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
tokens, with 5,000 labelled training images. Each row is one run on an RTX 4080. The accuracy has a standard error of
about 0.4 points, so differences below one point mean nothing. The cosine is the more sensitive number. W2 is the W4
preset with `bits=2`. The example for [CLoQ](#cloq-initialization) has a finer 2-bit format.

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

`quantize_ptq` runs the stages that you configure, always in this order. Options that contradict each other raise an
error before the model runs on any batch:

| Stage           | Argument                                 | What it does                                         | Function of its own     |
| --------------- | ---------------------------------------- | ---------------------------------------------------- | ----------------------- |
| Scale migration | `migration="smoothquant"`                | Evens out channels without changing the model output | `migrate_scales`        |
| Allocation      | `weights=mxq.MixedPrecisionConfig(...)`  | Chooses a format for each weight                     | `score_sensitivity`     |
| Weights         | `weights=w4`                             | Rounds the weights                                   | `quantize_weights`      |
| Reconstruction  | `reconstruct=mxq.ReconstructionConfig()` | Learns whether each weight rounds up or down         | `reconstruct_blocks`    |
| Activations     | `activations=...`                        | Quantizes the inputs of layers                       | `calibrate_activations` |

`"awq"` migration is the exception: it depends on the formats, so it runs after the allocation. This runs three stages,
and `measure_stage_drift=True` adds how far the outputs on the first batch are from the original ones after each stage:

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
- **`error_prop_alpha`**, from 0 to 1, lets GPTQ also compensate this share of the error that earlier quantized layers
  pass on. It takes longer, because the floating-point model runs alongside. The measurements above did not use it.
- **`bias_correction`** shifts biases to remove the mean output error. The default `"auto"` does so when there is data,
  except for GPTQ without `error_prop_alpha`.
- **`unobserved_weights`** tells what happens to selected weights that no calibration input reaches: `"error"`, `"skip"`
  (they stay in float) or `"rtn"`.

Pass `fn` and `batches` instead of statistics that you collected before. With `fn`, each block is fitted to what the
quantized blocks before it produce. `collect_input_stats` collects statistics of the floating-point model, which
`quantize_weights`, `score_sensitivity` and `apply_cloq` accept as `stats=` to save time when you try many settings.

`lignax.convert(lignax.prepare(model, plan))`, which some examples below use, is plain rounding too. It is short and
exact enough for W8, but at 4 bits it gives up what GPTQ gains.

### Scale migration

With one scale per tensor, a single input channel with large values makes the grid coarse for all others. Migration
divides such a channel by a factor, and moves this factor into the layer before it. The function that the model computes
stays the same, up to floating-point rounding. It mostly helps static activation ranges.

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

A factor can move only between certain pairs of layers, for example from a norm into the projections that read it. The
report lists each pair, and the reason for each one that was skipped. If no pair fits, the call raises an error unless
you pass `mxq.MigrationConfig(allow_empty=True)`.

### Mixed precision

`MixedPrecisionConfig` takes several formats and a budget. It estimates for each weight how much each format would harm
the model, and picks the best combination within the budget:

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

- **The budget** is either `avg_bits` per selected weight or `max_bytes` for all of them. Both include the scales, so W4
  alone needs slightly more than 4 bits. Layers that stay in float come on top. A candidate `None` keeps a layer in
  float.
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

If you already know which layers need more bits, write the plan [by hand](#several-formats-by-hand).

### Learned rounding

`reconstruct=` starts from the GPTQ weights and then trains, one block after the other, whether each weight rounds up or
down. The loss is the difference between the outputs of the quantized and the floating-point block, so this needs no
labels. The method follows [AdaRound](https://arxiv.org/pdf/2004.10568) and [BRECQ](https://arxiv.org/pdf/2102.05426).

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

- **It needs thousands of steps per block.** The default is 1,000. Use `num_steps=5000` if the report shows many blocks
  that were rolled back. A block that ends no better than it started keeps its GPTQ weights, and the report calls it
  `rolled_back`. On the DINOv2 model above, all 12 blocks were rolled back after 200 steps, 6 after 1,000, and 4 after
  5,000.
- **Weights outside of the stack of blocks stay in float** by default. `ReconstructionConfig(non_sequential="rtn")`
  rounds them instead.
- **It needs a stack of blocks** that can run one after the other, no stateful layers, and a single JAX process.
- **With `activation_aware=True`** and `activations=`, the blocks learn with randomly dropped activation quantization
  ([QDrop](https://arxiv.org/pdf/2203.05740)).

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
- `batches` is read several times, so a generator does not work.
- With several JAX processes, all of them must make the same calls with the same number of batches. Statistics are
  merged over all processes. Functions that fit weights while they run `fn`, such as `quantize_ptq` with GPTQ, need the
  whole model on the devices of each process. For weights that are spread over several processes, call
  `collect_input_stats` first, and pass the result as `stats=` to `quantize_weights`, `score_sensitivity` or
  `apply_cloq`.

## Select Weights with `weight_plan`

`mxq.weight_plan(model, spec, ...)` decides which weights get a format, and returns a `lignax.QuantPlan`. `quantize_ptq`
builds one from a format by itself, with the same options in `WeightPTQConfig`. Build it yourself for the other
functions, or to combine formats.

By default it selects the weights of `eqx.nn.Linear` layers with at least 64 inputs (`min_in_features=64`). It skips
heads (`include_head`), embeddings (`include_embeddings`), norms, biases, buffers, `WeightNormLinear` and PEFT wrappers.
`target=mxft.TargetSpec(...)` narrows the selection by path or tag. `allow_conv=True` includes convolutions, also
depthwise, grouped and transposed ones. A format per output channel, `Channel((-1,))`, is then adapted to
`Channel(tuple(range(-(ndim - 1), 0)))` on kernels with `ndim > 2`, and formats with spatial `Block` or `Block2D` scales
skip convolutions:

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

## Run a Quantized Model

A quantized weight is a `lignax.QArray`, or a `FakeQuantized` during [QAT](#quantization-aware-training-qat). Both raise
a `TypeError` on direct arithmetic, so that weights are never converted to full precision without you noticing. Wrap
each call in `mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)`, and compile around it,
like `predict` in the [quick start](#quick-start). Outside of `jax.jit`, each call first converts all weights one by
one, and puts the whole floating-point model in device memory. These are its options:

- **`checkpoint=False`** (the default) converts all weights at once before the call. This suits inference and small
  models.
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

`save_model` recognizes unpacked `QArray` weights and activation quantizers (`StaticQuantizer`, and `DynamicQuantizer`,
which has no arrays). It describes them in the `"weights"` and `"activations"` sections of
`config.json["quantization"]`. Codes of 4 bits or fewer are packed into bytes, and zero points of such formats are
widened to `int8` or `uint8`, one leaf at a time on the host. Checkpoints of floating-point models have no
`"quantization"` entry, and the fingerprint of a weight-only checkpoint covers the weights alone.

- **`save_model` rejects** `FakeQuantized` weights and unconverted `LearnedQuantizer`s (call `lignax.convert(model)`
  first), `QArray(packed=True)`, 0-D `QArray`s of 4 bits or fewer, and quantized models with PEFT wrappers (strip or
  merge them, or save the adapters with `mxft.save_delta`).
- **`from_pretrained`, `from_pretrained_with_state` and `load_weights`** rebuild the `ActQuantized` and
  `AttentionActQuant` containers, unpack the weights into 64-byte-aligned host buffers, validate the padding bits and
  the range of the codes, check the unpacked size against `CheckpointLimits` before reading any tensor, and place the
  leaves on `device=`.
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
PEFT internals. `ActivationPTQConfig` has the same options.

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

- **The projections are still quantized.** The `Linear` and `Conv` layers inside these modules are ordinary projection
  sites: their inputs get `ActQuantized`, their weights are selected by `weight_plan`, and they run on integer kernels
  after export.
- **The products between activations stay in floating point.** Their operands are not quantized, so in an exported graph
  they remain `MatMul` or `Einsum` nodes and `verify_onnx` counts them in `float_kernel_ops`. A W8A8 `Mlla` keeps three
  per `LinearAttention` layer, for example. The state-space mixer of `VSSD` (`Mamba2Mixer`) is in the same situation for
  its two products, although it is not an attention layer.
- **The report tells you where.** `mxq.explain_activations(model, plan).skipped` lists each such module once as
  `unsupported_attention`: the innermost module whose class name contains `attention` and that declares no `act_quant`
  field. A block that merely contains attention layers is not listed.
- **Accuracy is unaffected by the missing sites**, since nothing is quantized there; the cost is integer-kernel
  coverage, not correctness.

### Static and learned calibration

Static and learned plans need the range of each site, which
`mxq.calibrate_activations(model, plan, fn, batches, *, mode="static", method="minmax", percentile=99.99, num_candidates=100, max_histogram_channels=4096, allow_unobserved=False, allow_nonconverged_deq=False, align_biases=True, device=None)`
measures. `quantize_ptq` calls it after the weights are quantized.

- **How the range is chosen:** `method="minmax"` covers all observed values. `"percentile"` covers the central
  `percentile` percent, and `"mse"` picks the range with the least squared error among `num_candidates`. The last two
  ignore rare outliers. Note the different defaults: `calibrate_activations` uses `"minmax"`, and `ActivationPTQConfig`
  uses `"mse"`.
- **Constant memory:** statistics are reduced on the device, also under `jax.jit`, nested `jax.vmap`, `jax.checkpoint`,
  `lax.map`, in a `DEQBlock` and on meshes over several hosts. `"minmax"` transfers a few numbers per batch for a site
  with one scale. The other methods collect a histogram for each scale of a site, up to `max_histogram_channels`.
- **Always pass a static `inference=True` inside `fn`.** This disables dropout and drop-path, and needs no PRNG key.
  Pass `allow_unobserved=True` when you calibrate only one tower of a multimodal model. The sites that never run then
  stay in float.
- **Biases on the accumulator grid:** an integer kernel adds its bias to a sum of `input code * weight code` products,
  so it rounds the bias to a multiple of `input scale * weight scale` first, while the floating-point model adds the
  bias as it is. With `mode="static"`, calibration ends with `mxq.align_biases(model)`, which rounds the bias of every
  `ActQuantized` `Linear`, `Conv` and `ConvTranspose` that has a static per-tensor input quantizer and a converted
  `QArray` weight to that multiple, so both compute the same number. A bias moves by at most half such a step, far below
  one activation step. Pass `align_biases=False` to keep the biases, and call `mxq.align_biases` yourself when the
  weights are converted after the activations are calibrated: layers whose weights are still floating point are left
  alone.
- **Outliers in Vision Transformers:** min-max ranges also cover the extreme values of outlier or register tokens in ViT
  backbones such as DINOv2 and DINOv3, and of padding tokens. For such models, prefer `method="mse"`, dynamic ranges per
  token (`lignax.presets.a8_dynamic_per_token`), or learned ranges (LSQ/LSQ+) that start from a calibration.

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

A row of probabilities over `n` tokens averages `1 / n`, which is below one step of an 8-bit grid over `[0, 1]` once `n`
exceeds 255, so most of a row rounds to zero. Measured on the pretrained TIPS ViT-B/14 at 448 px (1026 tokens; 24
calibration images, 12 held out; cosine similarity between quantized and floating-point features): 0.999 with 8-bit
per-channel weights alone, 0.97 with static min-max activations and `include_attention_probs=False`, 0.88 with the
probability sites, 0.87 with every switch of the [integer kernel plan](export.md#run-on-onnx-runtime-integer-kernels),
and 0.97 with dynamic per-token activations at the default sites. Without probability sites the probability-value
product stays in floating point, so measure both before choosing.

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
- **Train only some parameters:** `mxft.quant_scales_trainable_spec()` trains the scales alone.
  `mxft.TrainableSpec(mode="peft", train_quant_scales=True)` trains adapters together with the scales.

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

# Scales alone. The frozen latent weights are rounded again each time the scales change.
scale_plan = mxft.prepare_finetune(qat_model, trainable=mxft.quant_scales_trainable_spec())
assert set(scale_plan.group_specs) == {"quant_scale_no_decay", "quant_zero_point_no_decay"}

# LoRA adapters together with the scales:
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

For the fixed-code update in [EfficientQAT §3](https://arxiv.org/pdf/2407.11062), start with converted single-level
integer weights with FP32 scales, such as the result of `quantize_ptq` or of `lignax.convert` after QAT.
`prepare_fixed_codes(model, *, train_zero_points=False, min_scale=1e-8)` retains the frozen `QArray` and creates a
trainable copy of each scale. The forward pass only dequantizes (clamping scales below at `min_scale` via an
inward-passing straight-through floor so recovery gradients pass back upward), and `freeze_codes` hard-clamps
`scale >= min_scale`. No latent weight or straight-through rounding of the weight is involved. The optimizer sees
physical scales, so choose the learning rate accordingly (and optionally project `scale >= min_scale` in parameter space
to prevent negative-scale drift). Asymmetric zero points stay frozen unless you opt into `train_zero_points=True`, which
uses clipped, rounded zero points with a straight-through gradient. Use `call_resolved` during training and
`freeze_codes` before deployment.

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
`QArray` weights carry the tag `quant.frozen`, so `TrainableSpec(mode="peft")` trains only the adapters, and the head if
you want.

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
qlora_plan = mxft.prepare_finetune(
    qlora, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
)
assert qlora_plan.report.mergeable is False
qlora_out = mxq.call_resolved(qlora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qlora_out, base_out, atol=1e-5)  # new adapters start at zero

qdora = mxft.apply_dora(q_base, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.key(4))
assert qdora.blocks[0].blocks[0].attn.qkv.norm_impl == "factored"
qdora_out = mxq.call_resolved(qdora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qdora_out, base_out, atol=1e-5)

# Save the adapters, and load them onto the same base, also if its weights convert to another dtype:
delta_spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)
bundle = mxft.save_delta(qlora, Path("qlora-delta"), base_model=q_base, spec=delta_spec)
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
  `mxft.save_delta(loftq_model, delta_dir, base_model=q_base, spec=spec)`.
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

It accepts any weight format, also `w4_per_channel`, which LoftQ rejects. `base_method="rtn"` rounds instead of GPTQ,
and `quantized_base=` takes a version of the model that you quantized before with the same plan. `device=` works as for
LoftQ.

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
- `axft.compile_optimizer(..., project_params_fn=lambda p: lignax.clip_latent(p, frozen=ax_plan.frozen))` runs
  post-update feasibility projection across partitioned `(trainable, frozen)` trees (clipping `FakeQuantized` latent
  weights and clamping standalone `LearnedQuantizer` activation scales/zero-points), and
  `axft.make_finetune_update_step(..., pass_quantization_key=True)` feeds Auxinax's dedicated `"quantization"` RNG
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
    project_params_fn=lambda p: lignax.clip_latent(p, frozen=ax_plan.frozen),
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
- **1x1 convolutions save nothing at 4 bits.** Convolutions stay in float unless you set `allow_conv=True`. Codes are
  packed along the last axis of a weight, which has length one in such a kernel, so each code takes a whole byte.
  ConvNeXt-T takes 28.9 MiB at W4 and 29.8 MiB at W8, and on 384 photos of Flickr8k, W4 kept the predicted class in 67%
  and W8 in 97%. Use W8 for ConvNeXt.
- **Grouped and depthwise convolutions are always rounded to the nearest code,** because GPTQ does not support them.
- **Learned rounding runs in one JAX process** and needs thousands of steps (see [above](#learned-rounding)).
- **Some attention layers have no attention sites** (see
  [above](#limitation-only-softmax-attention-has-attention-sites)).
- **2-bit codes on NVIDIA GPUs:** XLA can return wrong codes if one compiled program converts values to a 2-bit type and
  also reduces over them. The functions of `mxq` keep these steps in separate programs. If you put `lignax` functions
  for 2-bit formats into a `jax.jit` of your own, compare the result with the CPU.
- **Two settings are [experimental](stability.md#explicitly-experimental-surface):** `WeightPTQConfig(magr=True)` and
  `ReconstructionConfig(loss="fim")`.

## Low-Precision Hardware Compute (FP8, MXFP8, NVFP4)

`meristax.quantize` wraps eligible `eqx.nn.Linear` layers in flat standalone `ComputeLinear` modules backed by
`lignax.compute` (`>=0.3.0`). Unlike weight-only `QArray` resolution, `ComputeLinear` executes the forward pass
(`fprop`), input gradient (`dgrad`), and weight gradient (`wgrad`) directly on hardware FP8 (`xla_fp8` -> cuBLASLt on
Ada, Hopper, and Blackwell) or block-scaled (`jax.nn.scaled_matmul` -> cuDNN on Blackwell) kernels, while keeping exact
`.weight` and `.bias` PyTree paths and checkpoint signatures.

### Recipes and execution backends

A hardware-agnostic `lignax.compute.Policy` specifies the mathematical 3-GEMM recipe, while execution settings
(`backend`, `require_hardware`, `vmap_axes`, `shard_axes`, `out_feature_axis`) stay runtime-only and are never written
to checkpoints:

| Preset (`lignax.compute.presets`)         | Stability                    | Native hardware tier         | Stochastic key required? |
| ----------------------------------------- | ---------------------------- | ---------------------------- | ------------------------ |
| `fp8_tensorwise`, `fp8_rowwise`           | Stable                       | Ada, Hopper, Blackwell       | No                       |
| `mxfp8`                                   | Stable                       | Blackwell (cuBLAS `>= 13.2`) | No                       |
| `nvfp4`                                   | Stable                       | Blackwell (cuBLAS `>= 13.2`) | Yes (backward SR / RHT)  |
| `mxfp4`                                   | Experimental (`Provisional`) | Blackwell (`jax>=0.12.1`)    | Yes                      |
| `nvfp4_four_over_six`, `nvfp4_quartet_ii` | Experimental (`Provisional`) | Blackwell                    | Yes                      |

- **`backend="native", require_hardware=False` (default):** lowers directly to native XLA FP8 or `scaled_matmul` with
  zero compile-time hardware probes (keeping `jax.eval_shape`, `cost_analysis`, and cross-platform `jax.export`
  working); on CPU or pre-Blackwell GPUs, XLA uses its portable software lowering.
- **`backend="native", require_hardware=True`:** lazily verifies Tensor Core support on first trace and raises
  `lignax.ComputeCompatibilityError` if the active device lacks hardware support (zero silent fallback).
- **`backend="emulated"`:** deterministic integer-ALU FP32 reference oracle across CPU and GPU.

### Plan, inspect, prepare, and switch backends

`mxq.prepare_compute(model, policy)` enables compute layers in one call using default thresholds (`min_in_features=256`,
`min_out_features=256`, skipping heads and embeddings). For mixed-precision recipes across layer families or smaller
widths, build per-target `ComputePlan`s with `mxq.compute_plan`, merge them with `mxq.ComputePlan.merge`, inspect
matched/skipped layers and padding offline with `mxq.explain_compute`, switch execution backends zero-copy with
`mxq.with_compute_backend`, and restore plain `eqx.nn.Linear` layers with `mxq.strip_compute`:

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

# Pure-Python dry run (zero JIT compilations or GPU probes when capabilities=None):
compute_report = mxq.explain_compute(model, mixed_compute)
print(compute_report.summary())

# Prepare in emulated mode for CPU reference checking, then switch to native without copying weights:
compute_model = mxq.prepare_compute(model, mixed_compute, backend="emulated")
native_model = mxq.with_compute_backend(compute_model, "native")
assert mxq.strip_compute(native_model).blocks[0].blocks[0].attn.qkv.weight is model.blocks[0].blocks[0].attn.qkv.weight
```

### Step-level PRNG keys and `jax.vmap` batch coalescing

Stochastic compute recipes (`nvfp4`, `mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`) keep quantization randomness
separate from dropout (`_needs_key = False`). Always bind step keys **outside** `jax.vmap(model)` with
`mxq.bind_compute_keys(model, step_key)`:

- Keeping `quant_key` unmapped across the batch lets `lignax.compute` coalesce `(B, T, K)` inputs into single hardware
  GEMMs (`vmap_axes="coalesce"`, default) with per-example outer scaling (exact `vmap` lane independence) and zero
  `(B, N, K)` temporary `wgrad` HBM blowup.
- Keys derive from live PyTree paths (`partition_axes=None`), staying distinct across layers even under `inference=True`
  and keeping Random Hadamard Transform (RHT) sign vectors bit-identical across tensor-parallel shards.
- Inside `DEQBlock` or `lax.scan`-stacked compute blocks, one bound `quant_key` is reused across fixed-point or scan
  iterations unless rebound per iteration.

```python
def compute_loss(trainable, frozen, batch_x, batch_y, step_key):
    m = eqx.combine(trainable, frozen)
    # Bind compute keys once outside jax.vmap so quant_key stays unmapped across the batch:
    bound = mxq.bind_compute_keys(m, step_key)
    logits = jax.vmap(lambda x: bound(x, inference=True))(batch_x)
    return softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), batch_y).mean()


compute_plan_ft = mxft.prepare_finetune(compute_model, trainable=mxft.TrainableSpec(mode="full"))
c_loss, c_grads = eqx.filter_jit(eqx.filter_value_and_grad(compute_loss))(
    compute_plan_ft.trainable, compute_plan_ft.frozen, few_images, few_labels, jr.key(12)
)
assert jnp.isfinite(c_loss)
```

### Frozen-`QArray` serving and native QLoRA / QDoRA

`ComputeLinear` also runs directly over unpacked frozen `QArray` weights (such as `lignax.presets.nvfp4_2d`, `mxfp8`, or
tensorwise/channelwise FP8). Compute-owned `QArray`s are self-resolving, so bare `model(x)` and `mxft.extract_features`
run directly without `call_resolved` and without dequantizing frozen weights into floating-point HBM. All 8
call-forwarding PEFT wrappers (`LoRALinear`, `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`,
`IA3Linear`, `VeRALinear`, `ScaleShiftWrapper`) and `DoRALinear` (bias-free native projection with locally
rematerialized FP32 direction norms) compose with `mxq.prepare_compute` in either order (`PEFT -> prepare_compute` or
`prepare_compute -> PEFT`):

```python
q_nvfp4_plan = mxq.weight_plan(model, lignax.presets.nvfp4_2d, min_in_features=32)
q_nvfp4_base = lignax.convert(lignax.prepare(model, q_nvfp4_plan))

# Wrap frozen NVFP4 QArrays for native compute and save as a portable compute checkpoint:
nvfp4_compute_plan = mxq.compute_plan(
    q_nvfp4_base, lc.presets.nvfp4, min_in_features=32, min_out_features=32
)
nvfp4_serving = mxq.prepare_compute(q_nvfp4_base, nvfp4_compute_plan, backend="emulated")
nvfp4_dir = save_model(Path("vit-nvfp4-compute"), nvfp4_serving, config)

# One-line reload reconstructs ComputeLinear(backend="native", require_hardware=False); switch as needed:
reloaded_nvfp4 = mxq.with_compute_backend(from_pretrained(nvfp4_dir), "emulated")
assert reloaded_nvfp4(image, inference=True).shape == (4,)  # direct call, no call_resolved needed

# Native QDoRA over frozen NVFP4 ComputeLinear (order-invariant with prepare_compute):
native_qdora = mxft.apply_dora(reloaded_nvfp4, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.key(13))
assert native_qdora(image, inference=True).shape == (4,)
```

**Composition boundaries (fail closed):**

- Designs 03–05 weight/activation planners, PTQ solvers, `ActQuantized`, `OrthogonalLinear`,
  `meristax.finetune.merging`, and `meristax.onnx` reject active compute layers with an actionable error. Call
  `mxq.strip_compute(model)` first (on frozen-`QArray` models, `strip_compute` preserves the `QArray` weights zero-copy
  for ONNX export or `call_resolved`).
- `mxq.call_resolved(model, fn, key=step_key)` handles hybrid models containing both compute layers and plain
  weight-quantized layers automatically (binding compute keys without folding `partition_axes`, and resolving only
  non-compute `QArray`/`FakeQuantized` weights).
- `meristax.core.layers.with_attention_implementation(model, "cudnn")` composes cleanly with compute-wrapped `qkv` and
  `proj` layers.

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
