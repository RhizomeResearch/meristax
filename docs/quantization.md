# Quantization (Weights, Activations, Calibration, QAT, QLoRA, and Checkpoints)

Meristax integrates with [Lignax](https://github.com/RhizomeResearch/lignax) to provide weight and activation
quantization, streaming O(1)-memory activation calibration, Quantization-Aware Training (QAT), QLoRA, QDoRA, LoftQ
initialization, and host-streamed packed `safetensors` checkpoints across every modality. Import the Equinox integration
surface as `mxq`:

```python
import dataclasses
import gzip
import struct
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np

import meristax
import meristax.audio.models as mxam
import meristax.finetune as mxft
import meristax.language.models as mxlm
import meristax.quantize as mxq
import meristax.tabular.models as mxtm
import meristax.timeseries.models as mxtsm
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.serialization import (
    from_pretrained,
    from_pretrained_with_state,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.utils import cost_analysis, count_params
```

Importing `meristax` or running pure-float models never imports `lignax`; quantization code stays lazy until you call
`meristax.quantize`, `lignax`, or open a quantized checkpoint.

## Select Weights with `weight_plan`

`mxq.weight_plan(model, spec, ...)` bridges Meristax's semantic taggers and `TargetSpec` selectors to a declarative
`lignax.QuantPlan`. By default it targets 2-D `eqx.nn.Linear` weights while skipping heads, embeddings, norms, biases,
buffers, `WeightNormLinear`, PEFT wrappers, and narrow layers (`min_in_features=64` by default). Set `allow_conv=True`
to also include convolutions, depthwise, grouped and transposed ones included (automatically adapting per-output-channel
`Channel((-1,))` specs to `Channel(tuple(range(-(ndim - 1), 0)))` on `ndim > 2` kernels while skipping spatial
`Block`/`Block2D` scales):

```python
vit_cfg = {
    "img_size": 32,
    "in_channels": 3,
    "dim": 32,
    "patch_size": 8,
    "num_heads": [2],
    "depths": [2],
    "num_classes": 4,
}
model = mxvm.VisionTransformer(**vit_cfg, key=jr.PRNGKey(0))
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))
images = jr.normal(jr.PRNGKey(2), (4, 3, 32, 32))
labels = jnp.array([0, 1, 2, 3])

nf4 = lignax.presets.make_nf4(block_size=16)
plan = mxq.weight_plan(model, nf4, min_in_features=16)
report = lignax.explain(model, plan)
print(len(report.matched))

# Hybrid Conv + Linear models (such as ConvNeXt) adapt per-channel specs automatically:
convnext = mxvm.ConvNeXt(in_channels=3, depths=[1, 1], dims=[32, 64], num_classes=4, key=jr.PRNGKey(10))
cnx_plan = mxq.weight_plan(
    convnext, lignax.presets.w8_per_channel, min_in_features=16, allow_conv=True
)
q_convnext = lignax.convert(lignax.prepare(convnext, cnx_plan))
assert mxq.call_resolved(q_convnext, lambda m: m(image, inference=True)).shape == (4,)
```

### Mixed-precision composition

Because `mxq.weight_plan` returns a standard first-match-wins `lignax.QuantPlan`, compose mixed-precision policies by
concatenating rule tuples from more-specific to more-general plans:

```python
attn_plan = mxq.weight_plan(
    model,
    lignax.presets.w8_per_channel,
    target=mxft.TargetSpec(tags_any=("attention.qkv", "attention.proj")),
    min_in_features=16,
)
mlp_plan = mxq.weight_plan(
    model,
    nf4,
    target=mxft.TargetSpec(tags_any=("mlp.fc1", "mlp.fc2")),
    min_in_features=16,
)
mixed_plan = lignax.QuantPlan(rules=(*attn_plan.rules, *mlp_plan.rules))
mixed_q = lignax.convert(lignax.prepare(model, mixed_plan))
```

## Run Forward Passes with `call_resolved`

`QArray` and `FakeQuantized` intentionally raise `TypeError` on direct matrix arithmetic so weights are never silently
dequantized once into full-precision device memory. Wrap forward calls with
`mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)`:

- With `checkpoint=False` (the default), unwrapped weights resolve once up front via `lignax.resolve` (ideal for
  inference and small models) while preserving any outer resolution wrappers already installed.
- With `checkpoint=True`, each quantized layer resolves its weights inside a per-layer `jax.checkpoint` boundary,
  rematerializing dequantization during the backward pass to limit temporary weight storage. Activations and total
  training memory still depend on depth, batch size, and the compiler.
- Pass `key=` whenever `model` holds stochastic QAT (`rounding="stochastic"`) nodes; per-leaf keys derive
  deterministically from canonical PyTree paths so `checkpoint=True` and `checkpoint=False` produce identical draws.
- `count_params` and `cost_analysis` work directly on quantized models, reporting logical parameter counts and
  non-constant-folded FLOPs, while `lignax.tree_nbytes(q_model, packed=True)` reports the packed storage footprint.

```python
q_model = lignax.convert(lignax.prepare(model, plan))
logits = mxq.call_resolved(q_model, lambda m: m(image, inference=True))
assert logits.shape == (4,)
assert count_params(q_model) == count_params(model)
assert lignax.tree_nbytes(q_model, packed=True) < lignax.tree_nbytes(model)
assert cost_analysis(q_model, image)["gflops"] > 0
```

## Activation Quantization and Streaming Calibration

Meristax quantizes projection inputs (`ActQuantized`) and XLA attention operands (`AttentionActQuant`: `q`, `k`, `v`,
`probs`) without modifying model definitions or breaking `jax.vmap` per-token/per-tensor scaling.

### Dynamic W8A8 / W4A8 with `activation_plan`

`mxq.activation_plan(model, spec, ...)` targets `eqx.nn.Linear`, `eqx.nn.Conv` and `eqx.nn.ConvTranspose` inputs
alongside consolidated attention `probs` (`include_attention_probs=True`, `include_qkv_inputs=False` by default) while
excluding heads, embeddings, norms, biases, and PEFT internals.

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
a_plan = mxq.activation_plan(
    q_model,
    lignax.presets.a8_dynamic_per_token,
    asymmetry="auto",
)
a_report = mxq.explain_activations(q_model, a_plan)
assert len(a_report.matched) == len(a_plan.sites)

w4a8_dyn = mxq.prepare_activations(q_model, a_plan)
dyn_out = mxq.call_resolved(w4a8_dyn, lambda m: m(image, inference=True))
assert dyn_out.shape == (4,) and jnp.all(jnp.isfinite(dyn_out))

# Strip activation quantizers cleanly back to the weight-only model:
assert mxq.strip_activations(w4a8_dyn).blocks[0].blocks[0].attn.act_quant is None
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

### Streaming O(1)-Memory Static Calibration and Learned QAT Warm-Start

Static (`lignax.presets.a8_static_per_tensor`) and learned (`lignax.presets.a8_learned_per_tensor`) plans require
observed activation bounds via
`mxq.calibrate_activations(model, plan, fn, batches, *, mode="static" | "learned", allow_unobserved=False, align_biases=True)`:

- **O(1) device memory and transform safety:** range probes reduce `(r_min, r_max, sample_count, nonfinite_count)`
  on-device across `jax.vmap` (transferring 16 bytes per per-tensor site per batch) and compose cleanly through
  `jax.jit`, nested `jax.vmap`, `jax.checkpoint`, `lax.map`, `DEQBlock`, and multi-host meshes.
- **Always pass static `inference=True` inside `fn`:** disables dropout/drop-path and avoids PRNG-key errors. Pass
  `allow_unobserved=True` when calibrating only one tower of a multimodal model (unvisited sites stay unwrapped).
- **Biases on the accumulator grid:** an integer kernel adds its bias to a sum of `input code * weight code` products,
  so it rounds the bias to a multiple of `input scale * weight scale` first, while the floating-point model adds the
  bias as it is. With `mode="static"`, calibration ends with `mxq.align_biases(model)`, which rounds the bias of every
  `ActQuantized` `Linear`, `Conv` and `ConvTranspose` that has a static per-tensor input quantizer and a converted
  `QArray` weight to that multiple, so both compute the same number. A bias moves by at most half such a step, far below
  one activation step. Pass `align_biases=False` to keep the biases, and call `mxq.align_biases` yourself when the
  weights are converted after the activations are calibrated: layers whose weights are still floating point are left
  alone.
- **Min-max outlier note on Vision Transformers:** min-max static calibration captures extreme outlier or register
  tokens on ViT backbones (such as DINOv2/DINOv3) and any unmasked padding tokens fed to projections; for outlier-heavy
  backbones, prefer `mode="learned"` LSQ/LSQ+ QAT warm-started by `calibrate_activations` or dynamic per-token
  activations (`lignax.presets.a8_dynamic_per_token`).
- **Attention probabilities on long sequences:** a row of probabilities over `n` tokens averages `1 / n`, which is below
  one step of an 8-bit grid over `[0, 1]` once `n` exceeds 255, so most of a row rounds to zero. Measured on the
  pretrained TIPS ViT-B/14 at 448 px (1026 tokens; 24 calibration images, 12 held out; cosine similarity between
  quantized and floating-point features): 0.999 with 8-bit per-channel weights alone, 0.97 with static min-max
  activations and `include_attention_probs=False`, 0.88 with the probability sites, 0.87 with every switch of the
  [integer kernel plan](export.md#run-on-onnx-runtime-integer-kernels), and 0.97 with dynamic per-token activations at
  the default sites. Without probability sites the probability-value product stays in floating point, so measure both
  before choosing.
- **Activation LSQ learning-rate scaling under `jax.vmap`:** because unbatched Meristax modules evaluate `n_group` per
  example inside `jax.vmap(model)(batch)`, activation `LearnedQuantizer` LSQ step-size gradients scale by `sqrt(B)`
  relative to batch-wide weight LSQ. Activation scales land in disjoint `quant_act_scale_no_decay` /
  `quant_act_zero_point_no_decay` groups preserving the `"quant.activation"` tag so you can scale their learning rate
  independently (for example `axft.GroupRule(tag="quant.activation", lr_multiplier=1.0 / math.sqrt(batch_size))` in
  Auxinax).
- **Single-call freeze:** after joint weight + activation QAT, a single `lignax.convert(qat_model)` freezes both
  `FakeQuantized -> QArray` and standalone `LearnedQuantizer -> StaticQuantizer`.

```python
static_plan = mxq.activation_plan(
    q_model, lignax.presets.a8_static_per_tensor, asymmetry="auto"
)
cal_batches = [(images[:2],), (images[2:],)]


@eqx.filter_jit
def cal_forward(m, batch_x):
    return jax.vmap(lambda x: m(x, inference=True))(batch_x)


w4a8_static, cal_report = mxq.calibrate_activations(
    q_model, static_plan, cal_forward, cal_batches, mode="static"
)
assert cal_report.batches_processed == 2
assert all(site.observed for site in cal_report.sites)
assert mxq.call_resolved(w4a8_static, lambda m: m(image, inference=True)).shape == (4,)

# Warm-start learned activation scales for QAT (LSQ/LSQ+), route via quant_act_* groups, then convert:
learned_plan = mxq.activation_plan(
    q_model, lignax.presets.a8_learned_per_tensor, asymmetry="auto"
)
w4a8_learned, _ = mxq.calibrate_activations(
    q_model, learned_plan, cal_forward, cal_batches, mode="learned"
)
act_ft_plan = mxft.prepare_finetune(
    w4a8_learned, trainable=mxft.quant_scales_trainable_spec()
)
assert "quant_act_scale_no_decay" in act_ft_plan.group_specs
assert "quant_act_zero_point_no_decay" in act_ft_plan.group_specs
assert "quant.activation" in act_ft_plan.group_specs["quant_act_scale_no_decay"].tags
frozen_w4a8 = lignax.convert(w4a8_learned)
assert isinstance(frozen_w4a8.blocks[0].blocks[0].attn.qkv.quantizer, lignax.StaticQuantizer)
```

## Quantization-Aware Training (QAT)

`lignax.prepare(model, plan)` replaces selected weights with `FakeQuantized` wrappers for QAT. Meristax's parameter
taggers automatically tag learned quantization scales as `quant.scale`, zero-points as `quant.zero_point` (both excluded
from default weight decay), master weights as `quant.latent` (keeping normal decay unless overridden), and frozen anchor
buffers such as `base_scale` as `quant.frozen` + `buffer`:

- [LSQ](https://arxiv.org/pdf/1902.08153) motivates `grad_scale="lsq"`. Lignax learns normalized scale multipliers with
  absmax or min/max initialization. LSQ initializes its step from mean absolute weights. The asymmetric example learns
  rounded integer zero points for weights. [LSQ+](https://arxiv.org/pdf/2004.09576) uses real offsets for activations
  and symmetric weights.
- To disable latent decay, include `quant.latent` in `LLRDConfig.no_weight_decay_tags` or use an Auxinax group rule.
  This implements one optimizer choice from [ParetoQ](https://arxiv.org/pdf/2502.02631). Signed two-bit integer
  quantization uses −2, −1, 0, 1 and differs from the paper's balanced two-bit SEQ grid.
- **Stochastic QAT:** set `rounding="stochastic"` on the `QSpec` and pass a per-step PRNG key via
  `mxq.call_resolved(m, fn, key=q_key, checkpoint=True)`.
- **Learned quantizer parameters:** freeze base weights and optimize only the learned quantization scales using
  `mxft.quant_scales_trainable_spec()`, or combine PEFT adapters with trainable scales using
  `mxft.TrainableSpec(mode="peft", train_quant_scales=True)`.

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
qat_model = lignax.prepare(model, mxq.weight_plan(model, asymmetric_w4, min_in_features=16))

# Full QAT trains master weights, head, and learned scales/zero-points (scales stay in *_no_decay groups):
qat_plan = mxft.prepare_finetune(qat_model, trainable=mxft.TrainableSpec(mode="full"))
assert "quant_scale_no_decay" in qat_plan.group_specs
assert "quant_zero_point_no_decay" in qat_plan.group_specs


def qat_loss(trainable, frozen, batch_x, batch_y):
    m = eqx.combine(trainable, frozen)
    out = jax.vmap(
        lambda x: mxq.call_resolved(m, lambda mod: mod(x, inference=True), checkpoint=True)
    )(batch_x)
    return softmax_cross_entropy_with_integer_labels(out, batch_y).mean()


loss, grads = eqx.filter_value_and_grad(qat_loss)(qat_plan.trainable, qat_plan.frozen, images, labels)
assert jnp.isfinite(loss)

# Stochastic QAT passes a per-step quantization key into call_resolved:
stoch_qat = lignax.prepare(
    model, mxq.weight_plan(model, dataclasses.replace(asymmetric_w4, rounding="stochastic"), min_in_features=16)
)
stoch_out = mxq.call_resolved(
    stoch_qat, lambda m: m(image, inference=True), key=jr.PRNGKey(7), checkpoint=True
)
assert jnp.all(jnp.isfinite(stoch_out))

# The frozen latent weights are requantized each time the scales change.
scale_plan = mxft.prepare_finetune(qat_model, trainable=mxft.quant_scales_trainable_spec())
assert set(scale_plan.group_specs) == {"quant_scale_no_decay", "quant_zero_point_no_decay"}

# Hybrid QAT + LoRA: train LoRA adapters alongside learned quantization scales:
hybrid_qat_lora = mxft.apply_lora(qat_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(8))
hybrid_plan = mxft.prepare_finetune(
    hybrid_qat_lora,
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False, train_quant_scales=True),
)
assert "quant_scale_no_decay" in hybrid_plan.group_specs
assert any(label.startswith("lora_A") for label in hybrid_plan.group_specs)

# Export QAT weights to frozen QArray storage after training:
converted = lignax.convert(qat_model)
```

### Fixed-code scale tuning

For the fixed-code update in [EfficientQAT §3](https://arxiv.org/pdf/2407.11062), start with converted single-level
integer weights with FP32 scales. `prepare_fixed_codes(model, *, train_zero_points=False, min_scale=1e-8)` retains the
frozen `QArray` and creates a trainable copy of each scale. The forward pass only dequantizes (clamping scales below at
`min_scale` via an inward-passing straight-through floor so recovery gradients pass back upward), and `freeze_codes`
hard-clamps `scale >= min_scale`. No latent weight or straight-through rounding of the weight is involved. The optimizer
sees physical scales, so choose the learning rate accordingly (and optionally project `scale >= min_scale` in parameter
space to prevent negative-scale drift). Asymmetric zero points stay frozen unless you opt into `train_zero_points=True`,
which uses clipped, rounded zero points with a straight-through gradient. Use `call_resolved` during training and
`freeze_codes` before deployment.

```python
tuning = mxq.prepare_fixed_codes(converted)
fixed_plan = mxft.prepare_finetune(tuning, trainable=mxft.quant_scales_trainable_spec())
assert set(fixed_plan.group_specs) == {"quant_scale_no_decay"}
loss, grads = eqx.filter_value_and_grad(qat_loss)(fixed_plan.trainable, fixed_plan.frozen, images, labels)
updated = jax.tree.map(lambda s, g: jnp.maximum(s - 1e-5 * g, 1e-8), fixed_plan.trainable, grads)
deployed = mxq.freeze_codes(fixed_plan.combine(updated))
assert jnp.isfinite(loss)
```

## QLoRA, QDoRA, and Quantized PEFT

Apply `mxft.apply_lora`, `mxft.apply_dora`, `mxft.apply_lora_fa`, or any other Meristax PEFT method directly on top of a
frozen `QArray` backbone. `QArray` leaves carry `quant.frozen` so `TrainableSpec(mode="peft")` automatically freezes the
quantized base and trains only the adapters (and optional head).

- **Compute precision (`with_compute_dtype`):** cast dequantized activations and compute to `bfloat16` via
  `lignax.with_compute_dtype(q_model, jnp.bfloat16)` while keeping quantized codes and FP32/E8M0 scales untouched.
- **QDoRA (`norm_impl="auto"`):** `DoRAConfig` defaults to `norm_impl="auto"`, which selects `"factored"` row norms for
  `QArray` and `FakeQuantized` bases and dense norms for float weights. The factored implementation handles small
  directions (up to 2 MiB) directly to avoid extra GPU dispatches. If the low-rank update nearly cancels a row, Meristax
  computes the norms directly in bounded tiles. The default differentiates the norm. Select `norm_gradient="detached"`
  for a stopped denominator. Dropout applies only to the low-rank input.
- **Merging and lineage:** folding adapters into a frozen `QArray` base (`merge_lora`, `merge_peft`, and model-merging
  routines in `meristax.finetune.merging`) raises `ValueError`; keep adapters unmerged on quantized bases and save
  deltas with `mxft.save_delta`. Saved deltas record `ModelLineage.quantization_fingerprint` (excluding `compute_dtype`,
  so a delta trained on NF4 reloads onto the same NF4 base after `lignax.with_compute_dtype(..., jnp.bfloat16)`).

```python
q_bf16 = lignax.with_compute_dtype(q_model, jnp.bfloat16)
qlora = mxft.apply_lora(q_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(3))
qlora_plan = mxft.prepare_finetune(qlora, trainable=mxft.TrainableSpec(mode="peft", method_name="lora"))
assert qlora_plan.report.mergeable is False
qlora_out = mxq.call_resolved(qlora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qlora_out, logits, atol=1e-5)

qdora = mxft.apply_dora(q_model, mxft.DoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(4))
assert isinstance(qdora.blocks[0].blocks[0].attn.qkv, mxft.DoRALinear)
assert qdora.blocks[0].blocks[0].attn.qkv.norm_impl == "factored"
qdora_out = mxq.call_resolved(qdora, lambda m: m(image, inference=True), checkpoint=True)
assert jnp.allclose(qdora_out, logits, atol=1e-5)

# Save and reload the QLoRA delta (even when the base compute_dtype changes to BF16):
delta_spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)
bundle = mxft.save_delta(qlora, Path("qlora_delta"), base_model=q_model, spec=delta_spec)
assert bundle.lineage.quantization_fingerprint is not None
reloaded_qlora_bf16 = mxft.load_delta(q_bf16, Path("qlora_delta"))
assert mxq.call_resolved(reloaded_qlora_bf16, lambda m: m(image, inference=True)).shape == (4,)
```

## LoftQ Initialization

`mxq.apply_loftq(model, plan, lora_config, *, num_iters=1, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None)`
jointly initializes a quantized `QArray` base and `LoRALinear` adapters by alternating quantization and truncated SVD on
the residual `W - Q`. Layers are processed one at a time on the host and streamed to `device` so peak device memory
stays bounded.

```python
loftq_model = mxq.apply_loftq(
    model,
    plan,
    mxft.LoRAConfig(rank=4, alpha=4.0),
    num_iters=3,
    compute_dtype=jnp.bfloat16,
    device=jax.devices()[0],
    key=jr.PRNGKey(5),
)
loftq_out = mxq.call_resolved(loftq_model, lambda m: m(image, inference=True))
assert jnp.all(jnp.isfinite(loftq_out))
```

### Host-RAM prerequisites for large models

Because `apply_loftq` streams weights from an in-memory host checkpoint into per-layer float32 SVD and quantization on
`device`, running LoftQ on a 7B-class model requires roughly ~14 GB (BF16) to ~27 GB (FP32) of host RAM for the loaded
float checkpoint (plus per-layer scratch buffers), while device memory stays near the final 4-bit model size plus one
layer's conversion and SVD workspace. Allow additional room for the allocator and compiler. The exact peak depends on
the largest layer, solver and backend.

### Save contracts for `T = 1` vs `T >= 2`

- **`T = 1` (`num_iters=1`):** the quantized base `Q` equals `lignax.convert(lignax.prepare(model, plan))` identically,
  so you can share one published quantized base checkpoint across multiple adapters and save only the LoRA delta with
  `mxft.save_delta(loftq_model, delta_dir, base_model=q_base, spec=spec)`.
- **`T >= 2` (`num_iters >= 2`):** alternating SVD modifies `Q` so it differs from single-pass quantization. Strip the
  adapters to extract the modified quantized base (`q_base = mxft.strip_lora(loftq_model)`), save `q_base` with
  `save_model`, and save the LoRA delta against that stripped `q_base` with `mxft.save_delta`.

```python
loftq_base = mxft.strip_lora(loftq_model)
loftq_base_dir = save_model(Path("loftq_base"), loftq_base, vit_cfg)
mxft.save_delta(loftq_model, Path("loftq_delta"), base_model=loftq_base, spec=delta_spec)

reloaded_base = from_pretrained(loftq_base_dir)
reloaded_loftq = mxft.load_delta(reloaded_base, Path("loftq_delta"))
assert jnp.allclose(
    mxq.call_resolved(reloaded_loftq, lambda m: m(image, inference=True)),
    loftq_out,
    atol=1e-5,
)
```

## Packed `safetensors` Checkpoints

`meristax.serialization.save_model` automatically detects unpacked `QArray` weights and activation quantizers
(`StaticQuantizer` and zero-leaf `DynamicQuantizer`), records symmetric optional `"weights"` and `"activations"`
manifests in `config.json["quantization"]`, packs sub-byte (`bits <= 4`) `QArray.values` into `uint8` lanes, and widens
sub-byte `zero_point` tensors (`QArray` and `StaticQuantizer`) to `int8`/`uint8` one leaf at a time on the host. Float
checkpoints omit `"quantization"` and weight-only checkpoints keep the exact same fingerprint format.

- `save_model` rejects `FakeQuantized`, unconverted `LearnedQuantizer` (call `lignax.convert(model)` first), pre-packed
  `QArray(packed=True)`, 0-D sub-byte `QArray`, and any quantized model still carrying PEFT wrappers (strip/merge or
  save deltas with `mxft.save_delta`).
- `from_pretrained`, `from_pretrained_with_state`, and `load_weights` reconstruct `ActQuantized` and `AttentionActQuant`
  containers automatically, unpack sub-byte weights into 64-byte-aligned host buffers, validate trailing padding bits
  and code bounds, check unpacked `CheckpointLimits` before reading tensor payloads, and place leaves straight onto
  `device=`.
- Passing `dtype=jnp.bfloat16` updates `QArray.compute_dtype` while keeping quantized payloads and `StaticQuantizer`
  scales/zero-points in their exact stored dtypes (`float32` / integer). Passing `ignore_mismatched_head=True` with a
  resized head (such as `num_classes=2`) keeps a fresh float head (unwrapping/skipping any mismatched quantized head
  projection) while loading the quantized backbone.

```python
q_dir = save_model(Path("q_vit"), q_model, vit_cfg)
info = inspect_checkpoint(q_dir, model=model)
assert info.quantization is not None and info.quantization["schema_version"] == 1

# Symmetric W+A checkpoint round-trip with BF16 compute casting and head resizing:
wa_dir = save_model(Path("q_vit_w4a8"), w4a8_static, vit_cfg)
wa_info = inspect_checkpoint(wa_dir)
assert wa_info.quantization is not None
assert {"weights", "activations"} <= set(wa_info.quantization)
reloaded_wa_bf16 = from_pretrained(
    wa_dir, dtype=jnp.bfloat16, num_classes=2, ignore_mismatched_head=True
)
assert reloaded_wa_bf16.blocks[0].blocks[0].attn.qkv.quantizer.scale.dtype == jnp.float32
assert reloaded_wa_bf16.blocks[0].blocks[0].attn.qkv.layer.weight.compute_dtype == "bfloat16"

# Cast compute_dtype to BF16 and resize the classifier head in one call:
resized_bf16 = from_pretrained(
    q_dir, dtype=jnp.bfloat16, num_classes=2, ignore_mismatched_head=True
)
assert resized_bf16.blocks[0].blocks[0].attn.qkv.weight.compute_dtype == "bfloat16"
assert resized_bf16.blocks[0].blocks[0].attn.qkv.weight.scale.dtype == jnp.float32
assert resized_bf16.head.weight.shape == (2, 32)
assert resized_bf16.head.weight.dtype == jnp.bfloat16

# Stateful models (such as BatchNorm) save and restore state.safetensors alongside packed QArrays:
class StatefulQuantNet(eqx.Module):
    fc: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    head: eqx.nn.Linear

    def __init__(self, key):
        k1, k2 = jr.split(key)
        self.fc = eqx.nn.Linear(32, 32, key=k1)
        self.norm = eqx.nn.BatchNorm(32, axis_name="batch", mode="batch")
        self.head = eqx.nn.Linear(32, 4, key=k2)

    def __call__(self, x, state, *, inference=True):
        h, state = self.norm(self.fc(x), state, inference=inference)
        return self.head(h), state


s_net, s_state = eqx.nn.make_with_state(StatefulQuantNet)(jr.PRNGKey(11))
q_snet = lignax.convert(lignax.prepare(s_net, mxq.weight_plan(s_net, nf4, min_in_features=16)))
s_dir = save_model(Path("q_stateful"), q_snet, {}, state=s_state)
loaded_snet, loaded_sstate = load_weights(s_net, path=s_dir, state=s_state)
assert isinstance(loaded_snet.fc.weight, lignax.QArray)
```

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
    cal_forward,
    cal_batches,
    mode="learned",
)
joint_qat = lignax.prepare(
    act_cal,
    mxq.weight_plan(
        act_cal,
        dataclasses.replace(asymmetric_w4, rounding="stochastic"),
        min_in_features=16,
    ),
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
            lr_multiplier=1.0 / math.sqrt(images.shape[0]),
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
ax_trainable, step_state, step_info = step_fn(ax_plan.trainable, step_state, ax_plan.frozen, images, labels)
assert bool(step_info.update_applied) and jnp.isfinite(step_info.value)
assert step_info.quantization_key is not None
```

## Loading Datasets Across Modalities

Meristax models expect plain JAX arrays (one unbatched example per call, batched with `jax.vmap`), so you can pair any
data loader with quantized training. Below are self-contained, zero-extra-dependency loaders matching the real dataset
formats used in the [AdamW multimodal benchmarks](finetuning/adamw_performance.md):

- **Vision:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (IDX gzip files; see also
  `benchmarks/adamw_training.py`)
- **Audio:** [UCI Spoken Arabic Digit](https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit) (whitespace MFCC
  frame blocks separated by blank lines; for raw WAV datasets such as AudioSet or Speech Commands V2, see
  [Audio preprocessing](audio_preprocessing.md))
- **Language:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (`label\tmessage`
  TSV, UTF-8 byte tokens)
- **Tabular & Time-series:**
  [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
  (engineered feature matrix `X_train.txt` / `y_train.txt` for `TabPFN`, and 3-axis inertial signals
  `body_acc_{x,y,z}_train.txt` for `T0`)

Each example below writes a tiny synthetic sample file in the exact upstream format into the current working directory
so the parser stays executable offline; point `root` at the downloaded dataset directory for real runs.

### Vision: Fashion-MNIST (IDX gzip)

```python
def load_fashion_mnist(root: Path, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Read IDX gzip files (`split='train'` or `'test'`/`'t10k'`) into uint8 images (N, 1, 28, 28) and labels (N,)."""

    prefix = "t10k" if split == "test" else split

    def _read(kind: str, offset: int) -> np.ndarray:
        with gzip.open(root / f"{prefix}-{kind}-ubyte.gz", "rb") as stream:
            return np.frombuffer(stream.read(), dtype=np.uint8, offset=offset)

    return _read("images-idx3", 16).reshape(-1, 1, 28, 28), _read("labels-idx1", 8)


def fashion_mnist_batch(images: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> tuple[jax.Array, jax.Array]:
    batch = images[indices].astype(np.float32) * (1.0 / 127.5) - 1.0
    return jnp.asarray(batch), jnp.asarray(labels[indices], dtype=jnp.int32)


# Demo with a tiny valid IDX gzip pair (replace `fmnist_dir` with your downloaded Fashion-MNIST directory):
fmnist_dir = Path("demo_fmnist")
fmnist_dir.mkdir(exist_ok=True)
rng_np = np.random.default_rng(0)
demo_imgs = rng_np.integers(0, 256, size=(8, 28, 28), dtype=np.uint8)
demo_lbls = np.arange(8, dtype=np.uint8) % 10
with gzip.open(fmnist_dir / "train-images-idx3-ubyte.gz", "wb") as fh:
    fh.write(struct.pack(">IIII", 2051, 8, 28, 28) + demo_imgs.tobytes())
with gzip.open(fmnist_dir / "train-labels-idx1-ubyte.gz", "wb") as fh:
    fh.write(struct.pack(">II", 2049, 8) + demo_lbls.tobytes())

train_imgs, train_lbls = load_fashion_mnist(fmnist_dir, "train")
bx, by = fashion_mnist_batch(train_imgs, train_lbls, np.arange(4))

fmnist_vit = mxvm.VisionTransformer(
    img_size=28, in_channels=1, dim=32, patch_size=7, num_heads=4, depths=[1], num_classes=10, key=jr.PRNGKey(20)
)
q_fmnist = lignax.convert(lignax.prepare(fmnist_vit, mxq.weight_plan(fmnist_vit, nf4, min_in_features=16)))

# Stream mini-batches from load_fashion_mnist directly into O(1)-memory static activation calibration:
fmnist_cal_batches = (
    (fashion_mnist_batch(train_imgs, train_lbls, np.arange(start, start + 4))[0],)
    for start in range(0, len(train_imgs), 4)
)
q_fmnist_w4a8, fmnist_cal_report = mxq.calibrate_activations(
    q_fmnist,
    mxq.activation_plan(q_fmnist, lignax.presets.a8_static_per_tensor, asymmetry="auto"),
    lambda m, batch_imgs: jax.vmap(lambda x: m(x, inference=True))(batch_imgs),
    fmnist_cal_batches,
    mode="static",
)
assert fmnist_cal_report.batches_processed == 2
fmnist_logits = mxq.call_resolved(
    q_fmnist_w4a8, lambda m: jax.vmap(lambda x: m(x, inference=True))(bx)
)
assert fmnist_logits.shape == (4, 10)
```

For standard RGB image folders (`JPEG`/`PNG`), use `meristax.vision.io.load_image` (see [Vision](vision.md)).

### Audio: UCI Spoken Arabic Digit (MFCC blocks)

```python
def load_spoken_arabic_digits(
    path: Path, *, max_frames: int = 32, freq_bins: int = 16, samples_per_digit: int = 660
) -> tuple[np.ndarray, np.ndarray]:
    """Parse blank-line-delimited 13-MFCC utterances into (N, max_frames, freq_bins) arrays.

    Upstream files store 10 digits (`0..9`) in contiguous equal-size blocks
    (`samples_per_digit=660` for train, `220` for test).
    """

    utterances: list[np.ndarray] = []
    current: list[list[float]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if current:
                utterances.append(np.asarray(current, dtype=np.float32))
                current = []
        else:
            current.append([float(val) for val in stripped.split()])
    if current:
        utterances.append(np.asarray(current, dtype=np.float32))
    if not utterances:
        raise ValueError(f"No MFCC utterance blocks found in {path}.")
    if len(utterances) > 10 * samples_per_digit:
        raise ValueError(
            f"Found {len(utterances)} utterances in {path}, exceeding 10 * samples_per_digit ({10 * samples_per_digit})."
        )

    specs = np.zeros((len(utterances), max_frames, freq_bins), dtype=np.float32)
    for idx, frames in enumerate(utterances):
        t = min(frames.shape[0], max_frames)
        f = min(frames.shape[1], freq_bins)
        specs[idx, :t, :f] = frames[:t, :f]
    digit_labels = (np.arange(len(utterances)) // samples_per_digit).astype(np.int32)
    return specs, digit_labels


arabic_file = Path("demo_Train_Arabic_Digit.txt")
block_lines = []
for _ in range(4):
    for row in rng_np.normal(size=(12, 13)):
        block_lines.append(" ".join(f"{v:.4f}" for v in row))
    block_lines.append("")
arabic_file.write_text("\n".join(block_lines), encoding="utf-8")

audio_x, audio_y = load_spoken_arabic_digits(arabic_file, max_frames=32, freq_bins=16, samples_per_digit=2)
ast_model = mxam.AudioSpectrogramTransformer(
    input_fdim=16,
    input_tdim=32,
    dim=32,
    patch_size=8,
    fstride=8,
    tstride=8,
    num_heads=4,
    depths=[1],
    num_classes=10,
    key=jr.PRNGKey(21),
)
q_ast = lignax.convert(lignax.prepare(ast_model, mxq.weight_plan(ast_model, nf4, min_in_features=16)))
ast_logits = jax.vmap(lambda s: mxq.call_resolved(q_ast, lambda m: m(s, inference=True)))(jnp.asarray(audio_x))
assert ast_logits.shape == (4, 10)
```

### Language: UCI SMS Spam Collection (UTF-8 byte TSV)

```python
def load_sms_spam(path: Path, *, max_len: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse tab-separated `ham`/`spam` messages into UTF-8 byte token IDs, padding masks, and binary labels."""

    rows: list[tuple[int, bytes]] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label_str, text = line.split("\t", maxsplit=1)
        if text in seen:
            continue
        seen.add(text)
        rows.append((1 if label_str == "spam" else 0, text.encode("utf-8")[:max_len]))

    tokens = np.zeros((len(rows), max_len), dtype=np.int32)
    # TextTransformerEncoder expects padding_mask == 1.0 on padded positions and 0.0 on valid tokens.
    padding_masks = np.ones((len(rows), max_len), dtype=np.float32)
    targets = np.zeros((len(rows),), dtype=np.int32)
    for idx, (lbl, payload) in enumerate(rows):
        n = len(payload)
        tokens[idx, :n] = np.frombuffer(payload, dtype=np.uint8)
        padding_masks[idx, :n] = 0.0
        targets[idx] = lbl
    return tokens, padding_masks, targets


sms_file = Path("demo_SMSSpamCollection")
sms_file.write_text(
    "ham\tSee you at noon for coffee\n"
    "spam\tURGENT claim your free prize now\n"
    "ham\tRunning five minutes late\n"
    "spam\tWIN cash reply YES today\n",
    encoding="utf-8",
)

sms_tok, sms_pad_mask, sms_y = load_sms_spam(sms_file, max_len=32)
text_enc = mxlm.TextTransformerEncoder(
    dim=32, mlp_ratio=2.0, depth=1, num_heads=4, vocab_size=256, key=jr.PRNGKey(22)
)
q_text = lignax.convert(lignax.prepare(text_enc, mxq.weight_plan(text_enc, nf4, min_in_features=16)))
q_text_w4a8, _ = mxq.calibrate_activations(
    q_text,
    mxq.activation_plan(q_text, lignax.presets.a8_static_per_tensor, asymmetry="auto"),
    lambda m, tok, pad: jax.vmap(lambda t, msk: m(t, msk, inference=True))(tok, pad),
    [(jnp.asarray(sms_tok[:2]), jnp.asarray(sms_pad_mask[:2])), (jnp.asarray(sms_tok[2:]), jnp.asarray(sms_pad_mask[2:]))],
    mode="static",
)
text_feats = mxq.call_resolved(
    q_text_w4a8,
    lambda m: jax.vmap(lambda t, msk: m(t, msk, inference=True))(
        jnp.asarray(sms_tok), jnp.asarray(sms_pad_mask)
    ),
)
assert text_feats.shape == (4, 32)
```

### Tabular and Time-Series: UCI HAR Using Smartphones

```python
def load_uci_har_tabular(root: Path, split: str = "train", *, num_features: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Load engineered UCI HAR features (N, num_features) and 0-indexed activity labels (N,)."""

    x = np.loadtxt(root / split / f"X_{split}.txt", dtype=np.float32)[:, :num_features]
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int32) - 1
    return x, y


def load_uci_har_inertial(root: Path, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Stack 3-axis body acceleration signals into (N, 3, 128) series and 0-indexed labels (N,)."""

    sig_dir = root / split / "Inertial Signals"
    channels = [
        np.loadtxt(sig_dir / f"body_acc_{axis}_{split}.txt", dtype=np.float32)
        for axis in ("x", "y", "z")
    ]
    series = np.stack(channels, axis=1)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int32) - 1
    return series, y


har_root = Path("demo_uci_har")
(har_root / "train" / "Inertial Signals").mkdir(parents=True, exist_ok=True)
np.savetxt(har_root / "train" / "X_train.txt", rng_np.normal(size=(12, 32)))
np.savetxt(har_root / "train" / "y_train.txt", (np.arange(12) % 6) + 1, fmt="%d")
for axis in ("x", "y", "z"):
    np.savetxt(
        har_root / "train" / "Inertial Signals" / f"body_acc_{axis}_train.txt",
        rng_np.normal(size=(12, 128)),
    )

# 1. TabPFN (tabular in-context episode: 8 labeled train rows + 4 query rows)
har_x, har_y = load_uci_har_tabular(har_root, "train", num_features=32)
tab_model = mxtm.TabPFN(
    num_classes=6,
    num_buckets=16,
    dim=32,
    depths=(1, 1, 1),
    num_heads=(2, 2, 2),
    mlp_ratio=2.0,
    num_inducing_points=8,
    num_cls_tokens=2,
    decoder_head_dim=16,
    decoder_num_heads=2,
    scaling_mlp_hidden_dim=16,
    key=jr.PRNGKey(23),
)
q_tab = lignax.convert(
    lignax.prepare(tab_model, mxq.weight_plan(tab_model, lignax.presets.w8_per_channel, min_in_features=16))
)
tab_logits = mxq.call_resolved(
    q_tab, lambda m: m(jnp.asarray(har_x), jnp.asarray(har_y[:8]), 8, inference=True)
)
assert tab_logits.shape == (4, 6)

# 2. T0 (time-series encoder on 3 body-acceleration channels x 128 samples)
har_ts, har_ts_y = load_uci_har_inertial(har_root, "train")
t0_model = mxtsm.T0(
    embed_dim=32,
    num_layers=1,
    num_heads=4,
    mlp_hidden_dim=64,
    patch_size=16,
    group_every_n=1,
    dropout=0.0,
    key=jr.PRNGKey(24),
)
q_t0 = lignax.convert(lignax.prepare(t0_model, mxq.weight_plan(t0_model, nf4, min_in_features=16)))
sample_ts = jnp.asarray(har_ts[0])
ts_mask = jnp.zeros_like(sample_ts, dtype=jnp.int32)  # 0 = valid, 1 = pad
ts_groups = jnp.zeros_like(sample_ts, dtype=jnp.int32)
ts_types = jnp.zeros_like(sample_ts, dtype=jnp.int32)
t0_out = mxq.call_resolved(
    q_t0, lambda m: m(sample_ts, ts_mask, ts_groups, ts_types, inference=True)
)
assert jnp.all(jnp.isfinite(t0_out))
```

### Streaming with Hugging Face `datasets`

Any iterator that yields NumPy arrays works with JAX/Equinox loops—for example, streaming a Hugging Face dataset via
`datasets.load_dataset(...).with_format("numpy")`:

```python docs-test:network docs-test:requires=datasets
from datasets import load_dataset

stream = load_dataset("zalando-datasets/fashion_mnist", split="train", streaming=True).with_format("numpy")


def stream_fmnist_calibration_batches(max_batches: int = 4, batch_size: int = 64):
    for step, batch in enumerate(stream.batch(batch_size=batch_size)):
        imgs = np.stack([np.asarray(im, dtype=np.float32) for im in batch["image"]])[:, None, :, :]
        yield (jnp.asarray(imgs * (1.0 / 127.5) - 1.0),)
        if step + 1 >= max_batches:
            break


# Stream batches straight into calibrate_activations without materializing the dataset in RAM:
cal_stream_vit, stream_report = mxq.calibrate_activations(
    q_fmnist,
    mxq.activation_plan(q_fmnist, lignax.presets.a8_static_per_tensor, asymmetry="auto"),
    eqx.filter_jit(lambda m, batch_imgs: jax.vmap(lambda x: m(x, inference=True))(batch_imgs)),
    stream_fmnist_calibration_batches(max_batches=2, batch_size=8),
    mode="static",
)
assert stream_report.batches_processed == 2
```

## Custom PEFT Wrapper Markers

Custom PEFT modules that wrap quantized linear layers participate cleanly in `call_resolved`, `save_model`, and PEFT
stacking checks by declaring two class attributes:

- `_is_peft_wrapper: ClassVar[bool] = True`: tells `save_model` (without importing `meristax.finetune`) to refuse saving
  a quantized model that still contains unstripped PEFT wrappers, and allows `PromptedModel` to detect nested adapters.
- `_reads_base_weight: ClassVar[bool] = True`: set on wrappers that read `self.base.weight` directly (like `DoRALinear`
  and `OrthogonalLinear`) rather than calling `self.base(x)`. `call_resolved` wraps the outer PEFT wrapper instead of
  its inner `base` so `self.base.weight` is materialized inside the layer's checkpoint boundary, and
  `resolve_module_targets` refuses to nest incompatible wrappers underneath it.
