# Choosing a PEFT method

`meristax.finetune` implements parameter-efficient fine-tuning (PEFT) as Equinox wrapper modules: an `apply_*` function
replaces the selected layers with wrappers, `prepare_finetune` with `TrainableSpec(mode="peft")` trains only the
wrappers' parameters (plus the head unless `train_head=False`), and `merge_peft` folds the mergeable ones back into
plain layers for deployment. This page compares the methods and gives one runnable example of each. Start with
[LoRA](lora.md) for the shared workflow, and see [concepts](../../concepts/finetuning.md) and [selectors](selectors.md)
for plans and targets.

## Comparison

"Mergeable" means `merge_peft` can fold the method into a compatible dense base, restoring the original architecture.
For frozen `QArray` weights, [keep the adapters separate](lora.md#qlora-qdora-and-loftq). `method_name` is the value to
pass to `TrainableSpec(mode="peft", ...)`.

| Method              | Trains                                                    | Mergeable | Entry point (`method_name`)                                           | Paper                                                                                                    |
| ------------------- | --------------------------------------------------------- | --------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| LoRA                | low-rank factors `B @ A` added to a linear weight         | yes       | `apply_lora`, `LoRAConfig` (`lora`)                                   | [Hu et al. 2021](https://arxiv.org/abs/2106.09685)                                                       |
| rsLoRA              | LoRA with `alpha / sqrt(rank)` scaling                    | yes       | `apply_lora`, `RsLoRAConfig` (`lora`)                                 | [Kalajdzievski 2023](https://arxiv.org/abs/2312.03732)                                                   |
| PiSSA               | LoRA initialized from the principal singular vectors      | yes       | `apply_lora`, `PiSSAConfig` (`lora`)                                  | [Meng et al. 2024](https://arxiv.org/abs/2404.02948)                                                     |
| EVA                 | LoRA with `A` from activation SVD, ranks by variance      | yes       | `apply_eva_lora`, `EVAInitializerConfig` (`lora`)                     | [Paischer et al. 2024](https://arxiv.org/abs/2410.07170)                                                 |
| DoRA                | LoRA direction plus a per-row magnitude vector            | yes       | `apply_dora`, `DoRAConfig` (`dora`)                                   | [Liu et al. 2024](https://arxiv.org/abs/2402.09353)                                                      |
| LoRA-FA             | `B` only; `A` frozen                                      | yes       | `apply_lora_fa`, `LoRAFAConfig` (`lora_fa`)                           | [Zhang et al. 2023](https://arxiv.org/abs/2308.03303)                                                    |
| VeRA                | two scale vectors over shared frozen random bases         | yes       | `apply_vera`, `VeRAConfig` (`vera`)                                   | [Kopiczko et al. 2024](https://arxiv.org/abs/2310.11454)                                                 |
| FourierFT           | sparse 1-D spectral coefficients of the weight delta      | yes       | `apply_fourierft`, `FourierFTConfig` (`fourierft`)                    | [Gao et al. 2024](https://arxiv.org/abs/2405.03003)                                                      |
| RandLoRA            | one scalar per frozen random matrix product               | yes       | `apply_randlora`, `RandLoRAConfig` (`randlora`)                       | [Albert et al. 2025](https://arxiv.org/abs/2502.00987)                                                   |
| AdaLoRA             | SVD triplets `P diag(s) Q` with a rank budget             | yes       | `apply_adalora`, `AdaLoRAConfig` (`adalora`)                          | [Zhang et al. 2023](https://arxiv.org/abs/2303.10512)                                                    |
| OFT / BOFT          | an orthogonal (block or butterfly) rotation of the weight | yes       | `apply_orthogonal_adapters`, `OrthogonalAdapterConfig` (`orthogonal`) | [Qiu et al. 2023](https://arxiv.org/abs/2306.07280), [Liu et al. 2024](https://arxiv.org/abs/2311.06243) |
| IA3                 | one scaling vector per selected output                    | yes       | `apply_ia3`, `IA3Config` (`ia3`)                                      | [Liu et al. 2022](https://arxiv.org/abs/2205.05638)                                                      |
| Scale/shift (SSF)   | a scale and shift vector per selected output              | yes       | `apply_scale_shift`, `ScaleShiftConfig` (`scale_shift`)               | [Lian et al. 2022](https://arxiv.org/abs/2210.08823)                                                     |
| BitFit              | the existing bias leaves (no wrapper)                     | n/a       | `bitfit_trainable_spec`, `BitFitConfig`                               | [Ben Zaken et al. 2022](https://arxiv.org/abs/2106.10199)                                                |
| Bottleneck adapters | small down/up MLPs after block sublayers                  | no        | `apply_adapters`, `AdapterConfig` (`adapter`)                         | [Houlsby et al. 2019](https://arxiv.org/abs/1902.00751)                                                  |
| Parallel adapters   | a bottleneck branch beside each block                     | no        | `apply_adapters`, `ParallelAdapterConfig` (`adapter`)                 | [He et al. 2022](https://arxiv.org/abs/2110.04366)                                                       |
| AdaptFormer         | a scaled bottleneck branch beside each MLP                | no        | `apply_adaptformer`, `AdaptFormerConfig` (`adapter`)                  | [Chen et al. 2022](https://arxiv.org/abs/2205.13535)                                                     |
| Prompt tuning / VPT | prompt tokens prepended to the sequence                   | no        | `apply_prompts`, `PromptConfig` and subclasses (`prompt`)             | [Jia et al. 2022](https://arxiv.org/abs/2203.12119)                                                      |
| Prefix tuning       | key/value prefixes in each attention                      | no        | `apply_prefixes`, `PrefixConfig` (`prefix`)                           | [Li and Liang 2021](https://arxiv.org/abs/2101.00190)                                                    |

See [method defaults](../../reference/method-defaults.md) for paper comparisons and
[target selection](lora.md#choosing-target-modules) for which methods support individual Q, K and V segments inside one
fused projection.

## Setup

The examples use a tiny random-init ViT that takes one unbatched `(3, 32, 32)` float image; batch it with `jax.vmap`.
`inference=True` makes every call key-free. The helper prepares a PEFT plan without the head (`train_head=False`) and
reports how many parameters the method trains, whether `merge_peft` can fold it, and whether the wrapped model still
computes the pretrained function, as identity-initialized methods do.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=key,
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))
base_logits = model(image, inference=True)


def summarize(adapted, method_name):
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name=method_name, train_head=False),
    )
    identity = bool(jnp.allclose(adapted(image, inference=True), base_logits, atol=1e-5))
    return plan.report.trainable_params, plan.report.mergeable, identity


print(mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full")).report.total_params)
```

The LoRA family, DoRA and VeRA default to the attention projections (`attention.qkv` and `attention.proj`). Use
`config.target` to choose other modules, or pass `target=` directly to `apply_eva_lora`. A target that selects no layer
raises `ValueError` unless `allow_empty=True`. Applying a method returns a new model.

When a custom selector matches both a parent and a child linear module, choose one level for each injection. A single
wrapper would hide the inner match during extraction. To adapt only Q and V of a fused projection, see
[choosing target modules](lora.md#choosing-target-modules).

## LoRA variants

### rsLoRA

`RsLoRAConfig` defaults to rank 32 and scales the update by `alpha / sqrt(rank)`. This scaling is designed to keep
updates stable at high ranks. Use `scaling="alpha_over_sqrt_r"` to select it in `LoRAConfig`.

```python
rslora = mxft.apply_lora(model, mxft.RsLoRAConfig(rank=16, alpha=16.0), key=key)
qkv = rslora.blocks[0].blocks[0].attn.qkv
assert qkv.scaling == 16.0 / 4.0  # alpha / sqrt(16)
assert jnp.allclose(rslora(image, inference=True), base_logits, atol=1e-5)
```

### PiSSA

`PiSSAConfig` uses the leading singular components of each selected dense weight. With a fused QKV target, only the
selected rows enter the SVD. The effective rank is the smallest of `rank`, the input width and the selected output
width. Both LoRA scaling modes use that effective rank.

With `residual_handling="freeze_residual"` (the default), Meristax subtracts the initial active update from the base
weight. This preserves the pretrained function at evaluation up to rounding, including when a rank mask disables some
directions. `"none"` keeps the original base and adds the principal component update on top. PiSSA needs a positive,
finite adapter scale.

The dense economy SVD and factor construction run in at least FP32, even with BF16 or FP16 weights. Both factors are
then stored in the weight dtype. `svd` and `niter` record the requested settings in metadata. No randomized iterations
run. On an explicit mesh the solve temporarily replicates the matrix on each device. Budget for the full input, singular
vectors and solver workspace per device. The factors recover the dense weight's feature partitions, and the residual
offset `base_weight_delta` has the same shape as the weight.

If the backend raises `NotImplementedError` or `LinAlgError` during the SVD, the default fallback emits a
`RuntimeWarning`, uses the layer's random key for ordinary LoRA and records `method="pissa_fallback"`. Use
`fallback_init="none"` to propagate those exceptions in a reference comparison. Meristax rejects nonfinite base weights,
factors after casting and frozen residuals even when fallback is enabled. Check the source checkpoint first. If the
factors overflow, check the scale or use a wider weight dtype. For a quantized base, see
[LoftQ and CLoQ](lora.md#qlora-qdora-and-loftq).

```python
pissa = mxft.apply_lora(model, mxft.PiSSAConfig(rank=4, fallback_init="none"), key=key)
assert all(dict(layer.metadata)["method"] == "pissa" for _, layer in mxft.iter_lora_modules(pissa))
print("PiSSA", summarize(pissa, "lora"))  # identity holds up to float32 rounding
```

### DoRA

DoRA splits each weight into a direction, updated by LoRA factors, and a per-output-row magnitude vector initialized to
the row norms of the base weight. It trains slightly more than LoRA at the same rank, and composes natively with
`ComputeLinear` bases (running the token projection natively through bias-free `ComputeLinear` while evaluating FP32
direction norms inside a per-layer rematerialization boundary on frozen `QArray` weights). The default
`norm_gradient="full"` differentiates the row norm. Choose `norm_gradient="detached"` to hold it constant in
backpropagation as in [DoRA §4.3](https://arxiv.org/html/2402.09353v3).

```python
dora = mxft.apply_dora(model, mxft.DoRAConfig(rank=4), key=key)
print("DoRA", summarize(dora, "dora"))
```

### LoRA-FA

LoRA-FA freezes `A` and trains `B`. The default `A_init="orthonormal_rows"` needs a rank no larger than the input width.
`A_init="gaussian"` draws entries with standard deviation `1 / sqrt(in_features)`.

By default the custom backward rule corrects only the gradient of `B` with the
[LoRA-FA v3 transform](https://arxiv.org/html/2308.03303v3). It uses the regularized pseudoinverse of `A @ A.T` with
`gram_ridge=1e-6` and divides by the square of the adapter scale.

Apply this correction once. In Auxinax, `adapter_method_from_plan(plan, "lora_fa")` from `auxinax.integrations.meristax`
detects whether Meristax has already applied it. When binding pairs manually, use `gradient_input="corrected"` with the
defaults. With `custom_vjp=False` or `gradient_mode="frozen_A"`, Meristax returns a raw gradient. Use
`gradient_input="raw"` to let Auxinax correct it, or use an ordinary optimizer to keep it raw.

```python
lora_fa = mxft.apply_lora_fa(model, mxft.LoRAFAConfig(rank=4), key=key)
print("LoRA-FA", summarize(lora_fa, "lora_fa"))
```

### VeRA

VeRA shares one pair of frozen random matrices across layers of the same shape (`shared=True`) and trains only two
vectors per layer: an input scale and an output scale initialized to zero. The default rank is 256; the trainable count
depends on the rank only through the input-scale vector. When the scales are FP32 and the base uses FP16 or BF16,
`merge_vera` adds the FP32 delta before rounding the combined weight to the base dtype.

```python
vera = mxft.apply_vera(model, mxft.VeRAConfig(rank=16), key=key)
print("VeRA", summarize(vera, "vera"))
```

### FourierFT

The Meristax variant applies a one-dimensional inverse FFT to a flattened spectrum, then reshapes the real update into
the weight matrix. It learns real and imaginary coefficients. The default pairs conjugate frequencies and deduplicates
equivalent selections, so fewer than `num_coefficients` frequencies may remain. The
[reference implementation](https://github.com/huggingface/peft/blob/main/src/peft/tuners/fourierft/layer.py) uses a
two-dimensional spectrum with real coefficients.

Pass `key` to control random selection. Without a key, `seed` defaults to zero. The other selection modes are
`"low_frequency"` and `"explicit"` with `frequency_indices`.

```python
fourierft = mxft.apply_fourierft(
    model,
    mxft.FourierFTConfig(num_coefficients=64, seed=0),
)
print("FourierFT", summarize(fourierft, "fourierft"))
```

### RandLoRA

This variant learns one scalar per frozen random product `B_i @ A_i`. Each scalar starts at zero. The update has rank at
most `basis_count * rank`, so the example below can reach at most rank eight. The
[publication's full-rank construction](https://arxiv.org/abs/2502.00987) uses diagonal scaling factors and enough bases
to span the smaller dimension. An explicit `seed` repeats the same random draws in layers of matching shape and dtype.

```python
randlora = mxft.apply_randlora(
    model, mxft.RandLoRAConfig(rank=2, basis_count=4, seed=0), key=key
)
print("RandLoRA", summarize(randlora, "randlora"))
```

### AdaLoRA

AdaLoRA parameterizes each update as `P diag(s) Q` with a fixed maximum rank (12 by default) and prunes singular values
during training to meet a rank budget. Meristax provides the wrappers, fixed-shape rank masks, and the orthogonality
penalty; the budget controller that scores and selects singular values lives in Auxinax (see
[Auxinax integration](with-auxinax.md)). Rank patterns are keyed by the canonical module path and hold one boolean per
rank:

```python
adalora = mxft.apply_adalora(model, mxft.AdaLoRAConfig(rank=6), key=key)
print("AdaLoRA", summarize(adalora, "adalora"))

rank_groups = mxft.lora_rank_groups(adalora)  # {"blocks.0.blocks.0.attn.qkv": 6, ...}
pattern = {name: jnp.arange(rank) < 4 for name, rank in rank_groups.items()}

# During allocation: masked singular values are zeroed, gradients stay unmasked.
adalora = mxft.apply_lora_rank_pattern(adalora, pattern)
# At the end of the schedule: install the final support mask.
adalora = mxft.apply_lora_rank_pattern(adalora, pattern, final=True)

orthogonality = mxft.adalora_orthogonality_loss(adalora)  # add to the loss
```

`apply_lora_rank_pattern` also installs a persistent `rank_mask` on `LoRALinear` wrappers, for example those built with
`StaticRankMaskedLoRAConfig`. See [regularization](../../research/regularization.md#adalora-orthogonality) for the
orthogonality loss.

### EVA initialization

EVA initializes `A` from the right singular vectors of each layer's inputs. Supply either finite activations
`(samples, in_features)` or a finalized `CalibrationArtifact` from the
[calibration collectors](calibration-collectors.md) for every target. Nonfinite observations, covariance entries or
directions can invalidate the allocation. Meristax rejects them. Use `activation_centering=True` to subtract feature
means from raw inputs. Precomputed directions must already be centered when this option is enabled.

`rank_budget` is an upper bound across layers. After reserving `per_layer_min_rank`, EVA ranks the remaining directions
by squared singular value divided by each layer's total variance. For truncated statistics, supply `total_variance` to
preserve the full denominator. Without it, only the retained spectrum contributes. A layer assigned rank zero keeps its
original projection. The default `lora_alpha=16` is fixed, so the scale is `16 / rank` in each adapted layer.

The random activations below stand in for inputs recorded at each `attn.qkv` layer. See
[collector costs](calibration-collectors.md#cost) for solver memory requirements.

```python
target = mxft.TargetSpec(tags_any=("attention.qkv",))
activations = {
    "blocks.0.blocks.0.attn.qkv": jr.normal(jr.PRNGKey(2), (64, 32)),
    "blocks.0.blocks.1.attn.qkv": jr.normal(jr.PRNGKey(3), (64, 32)),
}
eva = mxft.apply_eva_lora(
    model,
    mxft.EVAInitializerConfig(rank_budget=8),
    activation_artifacts=activations,
    key=key,
    target=target,
)
print("EVA ranks", mxft.lora_rank_groups(eva))
print("EVA", summarize(eva, "lora"))
```

## Rotations, scalings, and biases

### OFT and BOFT

Orthogonal fine-tuning multiplies each weight by a learned orthogonal matrix (Cayley parameterization), which preserves
the angles between neurons. `block_size=None` (the default) uses one dense rotation; a `block_size` makes it block
diagonal. BOFT composes `num_factors` butterfly-permuted block rotations and needs an explicit `block_size`. The default
target is the attention and MLP linears. These functions take no key: the rotations start at the identity. Because
orthogonal adaptation rotates the weight matrix directly before projection, `OrthogonalLinear` fails closed on active
`ComputeLinear` bases (call `meristax.quantize.strip_compute(model)` first). All other call-forwarding linear PEFT
wrappers (`LoRA`, `LoRA-FA`, `RandLoRA`, `FourierFT`, `AdaLoRA`, `IA3`, `VeRA`, `ScaleShift`) and `DoRA` compose with
`ComputeLinear` in either order via batched dispatch.

```python
oft = mxft.apply_orthogonal_adapters(model, mxft.OrthogonalAdapterConfig(block_size=8))
boft = mxft.apply_orthogonal_adapters(
    model,
    mxft.OrthogonalAdapterConfig(
        parameterization="butterfly_cayley", block_size=8, num_factors=2
    ),
)
print("OFT", summarize(oft, "orthogonal"))
print("BOFT", summarize(boft, "orthogonal"))
```

### IA3 and scale/shift

IA3 learns one scaling vector per selected output, initialized to 1. Its default target is the attention keys and values
(`attention.k`, `attention.v`; on a fused `qkv` layer only those rows are scaled) and the MLP hidden layer. Scale/shift
(SSF) learns a scale and a shift after each selected module (`attention`, `mlp`, and `norm` by default), initialized to
the identity. Its default `axis="feature"` fits per-token layers; convolutions and 2-D norms return channels-first maps
and need `axis="channel"` (or `ScaleShiftConfig.convnet()`, which targets convolutional models), and `apply_scale_shift`
raises `ValueError` otherwise. `ScaleShiftConfig.paper_lian2022_vit()` uses `axis="channel"` so its Conv patch embedding
is scaled per embedding channel, as in SSF. Neither IA3 nor scale/shift takes a key with its default initialization.

```python
ia3 = mxft.apply_ia3(model)
scale_shift = mxft.apply_scale_shift(model)
print("IA3", summarize(ia3, "ia3"))
print("Scale/shift", summarize(scale_shift, "scale_shift"))
```

### BitFit

BitFit trains the model's own bias leaves and adds no wrapper, so there is nothing to merge: the trained model is
already a plain model. `bitfit_trainable_spec()` returns the `TrainableSpec` (norm, linear, and conv biases, plus the
head by default):

```python
bitfit_plan = mxft.prepare_finetune(model, trainable=mxft.bitfit_trainable_spec())
print("BitFit", bitfit_plan.report.trainable_params)
```

## Adapters and prompts

### Bottleneck, parallel, and AdaptFormer adapters

Bottleneck adapters insert a small down-projection, activation, and zero-initialized up-projection after each block's
MLP (`placement="after_mlp"`, the default; `"both"` also after attention). `ParallelAdapterConfig` adds the branch
beside the block instead. AdaptFormer adds a scaled bottleneck branch beside each MLP;
`AdaptFormerConfig.paper_chen2022()` uses the paper's ReLU and fixed scale 0.1. All start as the identity and cannot be
merged. See [adapters](adapters.md) for adapter banks and AdapterFusion.

```python
serial = mxft.apply_adapters(model, mxft.AdapterConfig(bottleneck=8), key=key)
parallel = mxft.apply_adapters(model, mxft.ParallelAdapterConfig(bottleneck=8), key=key)
adaptformer = mxft.apply_adaptformer(model, mxft.AdaptFormerConfig(bottleneck=8), key=key)
print("Adapters", summarize(serial, "adapter"))
print("Parallel adapters", summarize(parallel, "adapter"))
print("AdaptFormer", summarize(adaptformer, "adapter"))
```

### Prompts and prefixes

Prompt tuning prepends trainable tokens to the sequence: `VPTShallowConfig` at the input only, `VPTDeepConfig` before
every block, `SoftPromptConfig` at the input embeddings of token models with `blocks` and a `token_embed` (the Meristax
text encoders are not supported yet). Prefix tuning adds trainable key/value prefixes to each supported attention. Both
wrap the whole model (`PromptedModel`, `PrefixTunedModel`) and change its output from the start. See
[prompts](prompts.md).

```python
prompted = mxft.apply_prompts(model, mxft.VPTDeepConfig(num_tokens=4), key=key)
prefixed = mxft.apply_prefixes(model, mxft.PrefixConfig(num_prefix_tokens=4), key=key)
print("VPT-deep", summarize(prompted, "prompt"))
print("Prefix", summarize(prefixed, "prefix"))
```

## Deploying: merge every wrapper with `merge_peft`

`mxft.merge_peft(model)` replaces every wrapper listed in `mxft.MERGEABLE_PEFT_WRAPPERS` (LoRA, LoRA-FA, RandLoRA,
FourierFT, AdaLoRA, OFT/BOFT, DoRA, IA3, VeRA, scale/shift) by its base module with the learned update folded into the
weights. Wrappers of several methods stacked on one layer are folded innermost first, and the result has the tree
structure of the model before PEFT was applied. Merged and unmerged outputs agree up to float rounding, so compare them
with a tolerance rather than for bit-identity:

```python
stacked = mxft.apply_lora(model, mxft.LoRAConfig(rank=4), key=jr.PRNGKey(4))
stacked = mxft.apply_ia3(stacked)
stacked = mxft.apply_scale_shift(
    stacked, mxft.ScaleShiftConfig(target=mxft.TargetSpec(tags_any=("mlp.fc2",)))
)
plan = mxft.prepare_finetune(
    stacked, trainable=mxft.TrainableSpec(mode="peft", train_head=False)
)
assert plan.report.mergeable

# Stand-in for training: move every trainable leaf away from its initial value.
trained = jax.tree.map(lambda leaf: leaf + 0.05, plan.trainable)
tuned = plan.combine(trained)

merged = mxft.merge_peft(tuned)
assert jax.tree.structure(merged) == jax.tree.structure(model)
assert not any(
    isinstance(node, mxft.MERGEABLE_PEFT_WRAPPERS)
    for node in jax.tree.leaves(merged, is_leaf=lambda n: isinstance(n, eqx.Module))
)
assert jnp.allclose(tuned(image, inference=True), merged(image, inference=True), atol=1e-5)
```

`merge_peft` raises `ValueError` on adapters, prompts, and prefixes, which change the computation graph rather than a
weight. Ship those with their wrappers, or save only the delta (see [serialization](serialization.md)):

```python
try:
    mxft.merge_peft(serial)
except ValueError as error:
    print(error)
```

The per-method functions (`merge_lora`, `merge_dora`, `merge_ia3`, `merge_vera`, `merge_scale_shift`,
`merge_orthogonal_adapters`, ...) fold one method at a time. `merge_lora` and `merge_orthogonal_adapters` keep the
wrappers, marked as merged, so `unmerge_lora` and `unmerge_orthogonal_adapters` can undo them; pass `unwrap=True` for
bare layers. `merge_lora` handles stacked LoRA-family wrappers from the inside out. Use `merge_peft` for stacks across
families. For a portable LoRA delta, each LoRA wrapper needs a direct linear base. `extract_lora_delta` rejects a
wrapper whose immediate base is another PEFT wrapper.

## Dropout, keys, and `disable_dropout`

LoRA, LoRA-FA and DoRA support `dropout` on the low-rank branch input. These wrappers default to `inference=None`
(training). With positive dropout, a call outside `inference=True` requires a key. Built-in models forward their key and
mode to the wrappers. A ViT uses its usual arguments.

```python
dropout_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, dropout=0.1), key=key)
train_logits = dropout_model(image, key=jr.PRNGKey(5), inference=False)  # dropout active
eval_logits = dropout_model(image, inference=True)  # no key needed
```

A host that calls its layers as `layer(x)`, such as `eqx.nn.MLP`, `eqx.nn.Sequential`, or a custom module, forwards
neither, so the wrapper raises on every call; `eqx.nn.inference_mode` does not reach it either. For evaluation, remove
the dropout with `mxft.disable_dropout` (which sets the rate of every fine-tuning dropout and `eqx.nn.Dropout` to 0) or
fold the wrappers with `merge_peft`:

```python
mlp = eqx.nn.MLP(16, 4, width_size=32, depth=2, key=key)
lora_mlp = mxft.apply_lora(
    mlp,
    mxft.LoRAConfig(rank=4, dropout=0.1, target=mxft.TargetSpec(predicate=mxft.is_linear)),
    key=key,
)
x = jnp.ones(16)
try:
    lora_mlp(x)
except ValueError as error:
    print(error)

assert jnp.allclose(mxft.disable_dropout(lora_mlp)(x), mxft.merge_peft(lora_mlp)(x), atol=1e-5)
```

In a training loop, such a host must pass `key` and `inference` to the wrapped layers itself. `mxft.set_dropout_rate`
changes the rate instead of zeroing it; a rate above 0 turns dropout on in wrappers built without it.

Full signatures: [PEFT API reference](../../reference/api/finetuning/peft.md).
