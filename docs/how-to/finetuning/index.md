# Meristax Fine-Tuning

`meristax.finetune` adapts any Equinox model: it selects what trains, wraps layers with PEFT methods, attaches heads,
assigns optimizer groups with layer-wise learning rates, merges models, and saves small deltas. It works on Meristax
models and on your own `eqx.Module` trees alike.

It does not ship optimizers, schedules, data loaders, or training loops. A `FineTunePlan` describes the model side, and
you hand it to [Optax](with-optax.md), [Auxinax](with-auxinax.md), or your own loop:

```python
import jax.random as jr
import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=jr.key(0),
)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)
print(plan.report)
```

`plan.trainable` holds the arrays to optimize, `plan.frozen` the rest, `plan.labels` assigns each trainable leaf to an
optimizer group, and `plan.group_specs` carries each group's learning-rate multiplier and weight-decay setting.
`plan.combine(trainable)` rebuilds the full model inside a loss function.

## Getting Started

- [Tutorial](../../tutorials/lora.md): LoRA fine-tuning of a ViT end to end, from plan to training loop, delta
  checkpoint, and merged deployment model.
- [Concepts](../../concepts/finetuning.md): what a `FineTunePlan` contains and how fingerprints identify it.
- [Selectors](selectors.md): choosing parameters by tag, path, predicate, or depth.

## Choosing a Method

For a calibrated student, follow [Quantized recovery](../../research/quantized-recovery.md) to compare fixed-code scale
updates, activation training and QAT with a common teacher and a fresh evaluation split.

- [Recipes](recipes.md): ready-made plans such as head-plus-norm, full fine-tuning with LLRD, LoRA on transformers, VPT,
  partial unfreezing, and continued self-supervised adaptation.
- [Linear probe](linear-probe.md) and [spatial linear probe](dense-probe.md) on frozen features.
- [Full and partial fine-tuning](partial-full.md), [LP-FT](../../research/lpft.md), and [LLRD](llrd.md).
- [Choosing a PEFT method](peft-methods.md), with [LoRA](lora.md), [adapters](adapters.md), and [prompts](prompts.md)
  covered in depth.
- [Quantization (QAT, QLoRA, QDoRA, LoftQ, and CLoQ)](../quantization.md): weight and activation QAT, quantized PEFT,
  LoftQ and CLoQ initialization, and packed checkpoints. [Calibration data](../calibration.md) has dataset loaders for
  each modality.
- [Heads and pooling](heads.md): classification, multi-label, CTC, and projection heads, and replacing a model's head.
- [Regularization](../../research/regularization.md): L2-SP, EWC, Mixout, DELTA, feature distillation, and adapter
  norms.
- [Model merging](../../research/model-merging.md): WiSE-FT, model soups, task vectors, TIES, DARE, Fisher, and RegMean
  merges.

## Optimizers

- [AdamW on real minibatches](../../research/adamw-performance.md) reports held-out loss, batch capacity, memory through
  checkpoint restore, and one-, two- and eight-GPU throughput with Auxinax.
- [Multi-GPU and mixed-precision training](../../research/performance.md#mixed-precision-training) covers batch
  sharding, float32 master weights, buffer donation and measured costs for full, frozen-backbone and adapter training.
- [Optax integration](with-optax.md): per-group transforms from a plan with `optax.partition`.
- [Auxinax integration](with-auxinax.md): compiling a plan into grouped AdamW, 8-bit, Muon, SAM, schedule-free, and
  AdaLoRA optimizers.

## Models and Features

- [Executable feature specifications](../../concepts/feature-specs.md): declaring which features a probe or head reads.
- [EoMT segmentation](eomt.md), [plain mask transformer segmentation](pmt.md), and
  [query-segmentation training](query-training.md).
- [Classification losses and numerical stability](../../concepts/classification-losses.md).
- [Calibration collectors](calibration-collectors.md) for data-driven initialization and merging.

## Saving and Troubleshooting

- [Serialization](serialization.md): delta checkpoints and fine-tuning bundles.
- [Debugging](../../troubleshooting.md): common symptoms and how to inspect a plan.
- [Method defaults](../../reference/method-defaults.md) and [reference anchors](../../research/references.md).
- [`meristax.finetune` API reference](../../reference/api/finetuning/index.md): every public name with its signature.
