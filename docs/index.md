# Meristax 3.1.0 Documentation

Meristax implements recent vision, language, audio, multimodal, tabular, and time-series architectures in JAX and
Equinox, ships converted pretrained weights for many of them, and provides model-side training plans that work on any
Equinox model. This page maps the guides by task. Every Python example in these guides runs as part of the test suite.

## Start Here

Build a [small classifier](getting-started.md) and check the shape and numerical stability of its predictions on CPU. No
checkpoint download is required.

| Goal                     | Start here                                              | Check your result                                                                    |
| ------------------------ | ------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Train a new model        | [Start from scratch](tutorials/train-from-scratch.md)   | [Inspect the partition](concepts/training.md#trainable-and-frozen-partitions)        |
| Ship a classifier        | [Train an adapter](tutorials/lora.md)                   | [Reload the checkpoint](how-to/checkpoints.md)                                       |
| Use pretrained features  | [Select a licensed checkpoint](reference/pretrained.md) | [Inspect feature shapes](concepts/feature-specs.md)                                  |
| Compare retrieval models | [Score a gallery](tutorials/retrieval.md)               | [Test a frozen index](research/quantized-recovery.md#check-a-frozen-retrieval-index) |
| Reduce storage           | [Calibrate and quantize](how-to/quantization.md)        | [Verify the exported model](how-to/export.md)                                        |
| Adapt a method           | [Choose an experiment](research/index.md)               | [Check implementation defaults](reference/method-defaults.md)                        |

Use the [tutorials](tutorials/index.md) for a guided workflow and the [how-to guides](how-to/index.md) for individual
tasks. Consult [concepts](concepts/index.md), [reference](reference/index.md), [research](research/index.md) or
[troubleshooting](troubleshooting.md) as needed. The [example directory](../examples/README.md) contains complete
scripts.

## Models by Modality

| Guide                                   | Covers                                                                                                                                                   |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Vision](how-to/vision.md)              | ViT backbones (DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ViT-5) with opt-in NaFlex, ConvNeXt, efficient backbones, DEQ, feature endpoints, image ops |
| [Object detection](how-to/detection.md) | LibreYOLO26 detection, instance masks, human pose, rotated boxes, classification and fine-tuning                                                         |
| [Segmentation](how-to/segmentation.md)  | EoMT and PMT mask transformers, semantic and panoptic post-processing                                                                                    |
| [SAM 3.1](how-to/sam3.md)               | Concept and box-exemplar segmentation, interactive prompts, video tracking                                                                               |
| [Language](how-to/language.md)          | Text encoders, the causal text transformer, SentencePiece and CLIP tokenizers, TIPS zero-shot classification                                             |
| [Audio](how-to/audio.md)                | Audio Spectrogram Transformer and pure-NumPy checkpoint-pinned waveform preprocessing                                                                    |
| [Multimodal](how-to/multimodal.md)      | EmbeddingGemma 2 (text, NaFlex images/video, audio), selective modality loading, dataset examples, multi-tower fine-tuning                               |
| [Tabular](how-to/tabular.md)            | TabPFN-3 in-context classification and regression                                                                                                        |
| [Time series](how-to/timeseries.md)     | T0 quantile forecasting with `predict()` and the raw patch-transformer contract (experimental)                                                           |

## Training

The [training overview](how-to/training/index.md) covers parameter selection for any Equinox model.
[Train from scratch](tutorials/train-from-scratch.md) to check gradients and the update loop, or
[adapt a backbone](tutorials/lora.md) to train a small delta. Choose a method based on what you can update and store.

- [Choosing a PEFT method](how-to/training/peft-methods.md), [LoRA](how-to/training/lora.md),
  [adapters](how-to/training/adapters.md), and [prompts](how-to/training/prompts.md).
- [Linear probes](how-to/training/linear-probe.md), [spatial probes](how-to/training/dense-probe.md), and
  [heads and pooling](how-to/training/heads.md).
- [Recipes](how-to/training/recipes.md), [LP-FT](research/lpft.md), [LLRD](how-to/training/llrd.md), and
  [full and partial fine-tuning](how-to/training/partial-full.md).
- [Regularization](research/regularization.md) and [model merging](research/model-merging.md).
- Optimizers: [Optax](how-to/training/with-optax.md) and [Auxinax](how-to/training/with-auxinax.md).
- The generated [`meristax.training` API reference](reference/api/training/index.md).

## Infrastructure

- [Checkpoints](how-to/checkpoints.md): saving, inspecting, and loading models with digest verification and resource
  limits.
- [Quantization](how-to/quantization.md): post-training quantization with measured results (GPTQ, scale migration, mixed
  precision, learned rounding, `W8A8`/`W4A8` activations), QAT and fixed-code scale tuning, QLoRA, QDoRA, LoftQ, CLoQ,
  and packed quantized checkpoints.
- [Calibration data](how-to/calibration.md): which examples quantization needs, the form of batches, and loaders of
  public datasets for images, text, audio, image-text pairs, time series and tables.
- [Customization and registries](how-to/customization.md): registering custom layers and models, `BlockChunk`, and model
  variants.
- [Mixed precision](concepts/precision.md): `bfloat16` inference and training, EMA, numerically sensitive operations,
  and cuDNN attention.
- [ONNX export](how-to/export.md): profile validation, float and quantized (>2 GiB) export, and dual-pass ONNX Runtime
  verification with `meristax.onnx`.

## Project Policies

- [Stability policy](reference/stability.md): what Semantic Versioning covers and which surfaces are experimental.
- [Package and checkpoint compatibility](reference/compatibility.md) covers existing projects.
- [Changelog](../CHANGELOG.md) and [contributing guide](../CONTRIBUTING.md).
- [Pretrained-model license index](../LICENSES/pretrained/README.md).

## Citing Meristax

If you use Meristax in your research, please cite:

```bibtex
@software{meristax2026,
  author = {Clément POIRET},
  title = {Meristax: Modern Multimodal Models in JAX/Equinox},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/RhizomeResearch/meristax}
}
```

Please also cite the papers behind the models you use; the modality guides link each architecture's paper, and the
[tabular guide](how-to/tabular.md#citing-tabpfn) lists the TabPFN references.
