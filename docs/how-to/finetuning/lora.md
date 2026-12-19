# LoRA

LoRA (Hu et al. 2021) freezes a linear layer's weight `W` and learns a low-rank update, computing
`W x + (alpha / rank) * B A x`. `apply_lora` wraps the selected linear modules with `LoRALinear`; a `peft` plan then
trains only the factors (and the head). This page covers applying, training, merging, and saving plain LoRA. Variants
(rsLoRA, PiSSA, DoRA, AdaLoRA, LoRA-FA, rank masks) and the other PEFT methods are in [PEFT methods](peft-methods.md).

## Applying LoRA

The default `LoRAConfig` uses rank 8, alpha 16, and targets the modules tagged `attention.qkv` and `attention.proj`. `A`
is Kaiming-initialized and `B` starts at zero, so the wrapped model initially computes exactly what the base did:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=jr.PRNGKey(0),
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))
images = jr.normal(jr.PRNGKey(2), (4, 3, 32, 32))
labels = jnp.array([0, 1, 2, 3])

lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(3))
assert jnp.allclose(lora_model(image, inference=True), model(image, inference=True))

spec = mxft.TrainableSpec(mode="peft", method_name="lora")
plan = mxft.prepare_finetune(lora_model, trainable=spec)
print(plan.report.adapter_params, plan.report.head_params)  # 1536 330
print(plan.report.target_paths[:2])
# ('blocks.0.blocks.0.attn.qkv.lora_A', 'blocks.0.blocks.0.attn.qkv.lora_B')
```

`TrainableSpec(mode="peft")` trains the PEFT leaves plus the head; pass `train_head=False` to train the factors only.
The recipes `mxft.lora_transformer(model, key=..., rank=8, alpha=16.0, target=(...))` and
`mxft.lora_transformer_all_linear(model, key=...)` apply common configurations in one call.
`lora_transformer_all_linear` wraps every linear layer except those under a `head`-tagged module, which `mode="peft"`
trains in full (they stay frozen with `train_head=False`).

## Choosing target modules

`LoRAConfig.target` is a [`TargetSpec`](selectors.md). By default the unit of adaptation is a whole linear module. To
update just Q and V in a fused projection, choose `target_kind="projection_segment"` and name the rows with tags. The
fused output must contain three equal, contiguous blocks in Q, K, V order.

```python
all_linear = mxft.LoRAConfig(rank=4, target=mxft.TargetSpec(predicate=mxft.is_linear, exclude=("head.*",)))
q_and_v = mxft.LoRAConfig(
    rank=4,
    target=mxft.TargetSpec(tags_any=("attention.q", "attention.v"), target_kind="projection_segment"),
)
qv_model = mxft.apply_lora(model, q_and_v, key=jr.PRNGKey(4))
print([segment.name for segment in qv_model.blocks[0].blocks[0].attn.qkv.projection_segments])  # ['q', 'v']
```

LoRA (including PiSSA and EVA) and RandLoRA can select these rows. LoRA-FA, AdaLoRA and FourierFT reject a request for
individual rows in a matched fused layer. For these methods, target `attention.qkv` as a whole, or use separate Q, K and
V modules. If a model mixes both layouts, exclude the fused layers with `TargetSpec.exclude` to keep only the separate
projections.

## Training

Differentiate the trainable partition as for any plan. This plain-JAX SGD step trains the factors and head:

```python
def loss_fn(trainable, frozen, images, labels):
    model = eqx.combine(trainable, frozen)
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@eqx.filter_jit
def sgd_step(trainable, frozen, images, labels, learning_rate=0.05):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, frozen, images, labels)
    trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
    return trainable, loss


trainable = plan.trainable
for _ in range(5):
    trainable, loss = sgd_step(trainable, plan.frozen, images, labels)
tuned = plan.combine(trainable)
```

Labels start with the factor name (`lora_A_decay`, `lora_B_decay`), so an optimizer can give `lora_B` a larger learning
rate (LoRA+); see [Auxinax integration](with-auxinax.md) and the script
[`examples/finetuning/lora_auxinax.py`](../../../examples/finetuning/lora_auxinax.py).

## Merging for inference

`merge_lora` folds `B A` into the base weight and keeps the wrappers for `unmerge_lora`. Pass `unwrap=True` to replace
each wrapper by its base linear carrying the merged weight. `merge_peft` folds every mergeable PEFT method at once,
including wrappers of different methods stacked on one layer, and returns the structure the model had before PEFT was
applied. `strip_lora` drops the wrappers and their update:

```python
merged = mxft.merge_lora(tuned)
restored = mxft.unmerge_lora(merged)
plain = mxft.merge_peft(tuned)  # same modules as `model`, merged weights

out = tuned(image, inference=True)
assert jnp.allclose(merged(image, inference=True), out, atol=1e-5)
assert jnp.allclose(plain(image, inference=True), out, atol=1e-5)
print(type(plain.blocks[0].blocks[0].attn.qkv).__name__)  # Linear

base_again = mxft.strip_lora(tuned)  # base linears, trained head kept
```

`merge_lora`, `unmerge_lora`, and `strip_lora` also handle LoRA-family wrappers (LoRA, LoRA-FA, RandLoRA, FourierFT,
AdaLoRA) stacked on one layer, innermost first. A per-method merge over a wrapper of another method raises `ValueError`;
use `merge_peft` for such stacks. A merge adds the dense delta before casting the sum to the base dtype. Unmerging
subtracts it from the stored sum. Keep the original checkpoint if you need an exact copy of the base. Compare logits
inside `jax.default_matmul_precision("highest")` for FP32 and check task quality at deployment precision.

## Dropout and keys

`LoRAConfig(dropout=...)` drops the inputs of the low-rank branch in training. Built-in models, the fine-tuning heads,
and other PEFT wrappers on the same layer hand each wrapper its own key and their `inference` flag, so a forward pass
needs only its usual `key`:

```python
dropout_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, dropout=0.1), key=jr.PRNGKey(5))
train_logits = dropout_model(image, key=jr.PRNGKey(6), inference=False)  # dropout active
eval_logits = dropout_model(image, inference=True)  # no key needed
```

A wrapper with active dropout raises `ValueError` when called outside `inference=True` without a key. A wrapper whose
caller does not forward `key` and `inference` gets neither, so it raises on every call. Such callers are a custom model
calling the layer as `layer(x)`, `eqx.nn.Sequential`, and `eqx.nn.MLP`; `eqx.nn.inference_mode` does not reach the
wrappers either. Forward the key and mode in the host (see `meristax.core.layers._apply`), or remove the dropout or fold
the wrappers before evaluating:

```python
eval_model = mxft.disable_dropout(dropout_model)  # every fine-tuning dropout set to 0
plain_eval = mxft.merge_peft(dropout_model)  # or fold every wrapper into its base
```

`mxft.set_dropout_rate(model, rate)` sets the dropout of every fine-tuning module that has one (LoRA and DoRA wrappers,
adapters, prefix and prompt tuning, heads) along with `eqx.nn.Dropout` layers, so a rate above 0 also turns dropout on
in modules built without it.

The wrapper returns the input dtype. Float32 factors can therefore run under float16 or bfloat16 activations. LoRA,
LoRA-FA, AdaLoRA, RandLoRA and VeRA keep the rank projection and its gradient in FP32 when the input and first factor
are FP16. This also protects zero-initialized adapters from overflow in the first projection. `delta_weight()` returns
the standalone update in the adapter dtype. Merging keeps the update wide until after adding the base weight, so a large
update can cancel against the base. The final activation and merged weight still need to fit their destination dtypes.

## Saving and loading the delta

`save_delta` writes the factors to a small bundle directory, plus the head when `spec` trains it (which requires
`base_model`, so the bundle can record the trained base leaves against it; with `base_model`, a changed head that `spec`
does not select raises `ValueError` instead of being dropped); `load_delta` rebuilds the wrappers on a fresh base model:

```python
mxft.save_delta(tuned, "adapter", base_model=model, spec=spec, method="lora")
loaded = mxft.load_delta(model, "adapter")
assert jnp.allclose(loaded(image, inference=True), tuned(image, inference=True), atol=1e-6)
```

See [serialization](serialization.md) for bundle contents, lineage checks, and size limits.

## QLoRA, QDoRA, and LoftQ

To train LoRA or DoRA adapters on top of a frozen 4-bit `lignax.QArray` backbone, quantize the model with
`meristax.quantize` (`mxq`), apply `apply_lora` / `apply_dora` (or initialize adapters that cancel part of the rounding
error, with `mxq.apply_loftq` or `mxq.apply_cloq`), and run forward passes through `mxq.call_resolved`:

```python
import lignax
import meristax.quantize as mxq

q_plan = mxq.weight_plan(model, lignax.presets.make_nf4(block_size=16), min_in_features=16)
q_base = lignax.convert(lignax.prepare(model, q_plan))
qlora_model = mxft.apply_lora(q_base, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(7))
qlora_plan = mxft.prepare_finetune(
    qlora_model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
)
qlora_out = mxq.call_resolved(qlora_model, lambda m: m(image, inference=True))
assert qlora_out.shape == (10,)
```

`DoRAConfig(norm_impl="auto")` (the default) switches to factored row norms on `QArray` bases so QDoRA stays memory
efficient under `mxq.call_resolved(..., checkpoint=True)`. Merging adapters into a frozen `QArray` base raises
`ValueError`; save quantized adapters as deltas with `mxft.save_delta`.

**Native FP8 / MXFP8 / NVFP4 QLoRA and QDoRA:** Wrap frozen `QArray` or float bases with `mxq.prepare_compute` before or
after `apply_lora` / `apply_dora` (both orders produce identical `PEFT(base=ComputeLinear)` trees). Batched PEFT
dispatch passes full `(T, K)` tensors through `ComputeLinear` (with `DoRALinear` executing the dominant projection
natively through bias-free `ComputeLinear` while rematerializing exact FP32 direction norms locally), and bare
`model(x)` runs without `call_resolved`; bind stochastic compute keys with `mxq.bind_compute_keys` **outside**
`jax.vmap(model)`. See the [quantization guide](../quantization.md#low-precision-hardware-compute-fp8-mxfp8-nvfp4) for
details.
