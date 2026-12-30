# Meristax: Modern Multimodal Models in JAX/Equinox

Meristax (formerly Equimo) is a research library of recent model architectures implemented in pure JAX and Equinox, with
converted pretrained weights for vision, language, audio, multimodal, tabular, and time-series models, and model-side
training plans that work on any Equinox model. The name comes from *meristem*, a plant's reservoir of undifferentiated
stem cells.

Implementations follow the papers and the released checkpoints, and many are verified against upstream reference
outputs. They are not guaranteed to be exact replicas; validate them for your use case before relying on them in
production.

![SAM 3.1 tracking the concept "person" through a film scene](https://rhizome-labs.com/equimo/sam31-video-tracking.gif)

*SAM 3.1 video tracking from the text prompt `"person"`, with
[the code in the guide](docs/how-to/sam3.md#tracking-a-film-clip). Excerpt from* Pulp Fiction *(1994, Miramax), which
belongs to its rights holders and is not covered by Meristax's licenses.*

## Highlights

- **Pure JAX/Equinox models.** Every model is an `eqx.Module` that processes one unbatched example; batch with
  `jax.vmap`, compile with `jax.jit`, and run most models' inference without PRNG keys.
- **Pretrained weights across modalities.** DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ConvNeXt, SAM 3.1, AST,
  TabPFN-3, and T0, downloaded on demand with pinned digests ([pretrained models](docs/reference/pretrained.md)).
- **Object detection.** [LibreYOLO26](docs/how-to/detection.md) includes all five sizes, pretrained detectors for COCO
  and Objects365, instance masks, human pose, rotated boxes and ImageNet classification. Resolve standalone image inputs
  by variant or use the [Xylax batch workflow](docs/how-to/detection.md#prepare-batches-with-xylax).
- **Segmentation.** EoMT and PMT mask transformers, query-segmentation losses, and SAM 3.1 concept segmentation,
  interactive prompts, and video tracking ([segmentation](docs/how-to/segmentation.md), [SAM 3.1](docs/how-to/sam3.md)).
- **Quantization and low-precision hardware compute (FP8, MXFP8, NVFP4, PTQ, QAT, QLoRA/QDoRA).** Native FP8, MXFP8, and
  NVFP4 Tensor Core training, frozen-`QArray` serving, and batched QLoRA/QDoRA via `ComputeLinear` and
  `meristax.quantize.prepare_compute` (`lignax.compute`), alongside one-call PTQ (`quantize_ptq` with GPTQ, scale
  migration, mixed precision, learned rounding, and host-streamed models larger than the GPU), streaming activation
  calibration, learned-scale QAT, LoftQ/CLoQ, and portable `safetensors` checkpoints
  ([quantization](docs/how-to/quantization.md), [calibration data](docs/how-to/calibration.md)).
- **Train from scratch or adapt a checkpoint.** Shared parameter selection, layer-wise learning-rate decay, LoRA, DoRA,
  adapters, prompts and other PEFT methods, heads and probes, regularizers, model merging, and delta checkpoints
  ([training plans](docs/how-to/training/index.md)).
- **Bring your own optimizer.** Plans compile to [Optax](docs/how-to/training/with-optax.md) or
  [Auxinax](docs/how-to/training/with-auxinax.md) optimizers with per-group learning rates and weight decay.
- **Composable building blocks.** String-keyed registries for attention, feed-forward, normalization, and model classes,
  plus `BlockChunk` for staged architectures ([customization](docs/how-to/customization.md)).
- **Numerically careful.** Softmax, norms, and losses compute in float32 under `bfloat16`, with opt-in cuDNN attention
  and native FP8 / MXFP8 / NVFP4 linear compute ([mixed precision](docs/concepts/precision.md)).
- **Safe, shareable checkpoints and ONNX export.** `config.json` plus named `safetensors`, streamed to any dtype and
  device, verified against pinned digests within resource limits, and pushed to or loaded from the Hugging Face Hub
  ([checkpoints](docs/how-to/checkpoints.md)); lazy `meristax.onnx` profile validation, float and quantized (>2 GiB)
  export, and dual-pass ONNX Runtime verification ([export](docs/how-to/export.md)).

## Supported Models

| Modality     | Architectures                                                                                                                                                                              | Pretrained weights                                     | Guide                                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ | --------------------------------------------------------------------------- |
| Vision       | ViT (DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ViT-5), ConvNeXt / ConvNeXt V2, FasterViT, IFormer, LowFormer, MLLA, VSSD, SHViT, ReduceFormer, PartialFormer, AttNet, MobileNetV3, DEQ | DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ConvNeXt | [Vision](docs/how-to/vision.md)                                             |
| Detection    | LibreYOLO26                                                                                                                                                                                | All 30 task and size combinations                      | [Object detection](docs/how-to/detection.md)                                |
| Segmentation | EoMT, PMT, SAM 3.1                                                                                                                                                                         | SAM 3.1                                                | [Segmentation](docs/how-to/segmentation.md), [SAM 3.1](docs/how-to/sam3.md) |
| Language     | Text transformer encoders, causal text transformer, SentencePiece and CLIP BPE tokenizers                                                                                                  | TIPS text towers, SAM 3.1 text encoder                 | [Language](docs/how-to/language.md)                                         |
| Audio        | Audio Spectrogram Transformer (AST)                                                                                                                                                        | AudioSet, Speech Commands V2                           | [Audio](docs/how-to/audio.md)                                               |
| Multimodal   | EmbeddingGemma 2 (text, image, audio, video)                                                                                                                                               | Selective text / vision / audio towers                 | [Multimodal](docs/how-to/multimodal.md)                                     |
| Tabular      | TabPFN-3 classifier and regressor                                                                                                                                                          | 8 TabPFN-3 checkpoints                                 | [Tabular](docs/how-to/tabular.md)                                           |
| Time series  | T0 quantile forecaster (experimental)                                                                                                                                                      | T0-alpha                                               | [time-series guide](docs/how-to/timeseries.md)                              |

Pretrained weights keep their upstream licenses, which vary by family. Check the
[pretrained-model license index](LICENSES/pretrained/README.md) before using them.

## Installation

Install [Meristax from PyPI](https://pypi.org/project/meristax/). The core package includes Lignax. For a prerelease,
use the [local wheel instructions](docs/dev/testing.md#isolated-sibling-builds). For batched image and audio
preprocessing on Python 3.12 or 3.13, install `xylax[vision,acoustic]>=2.1,<3` alongside Meristax 3.1.

```bash
pip install "meristax>=3,<4"
```

Meristax supports Python 3.12 to 3.14. Optional extras add features that need heavier dependencies:

| Extra        | Installs                         | Enables                                                                                                   |
| ------------ | -------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `extras`     | Pillow, scikit-learn, matplotlib | Image loading, NaFlex ViT preprocessing, and feature-map visualization                                    |
| `tokenizers` | `tokenizers>=1.0.0,<2`           | `ClipBpeTokenizer`, `SentencePieceTokenizer`, and `EmbeddingGemma2Tokenizer`                              |
| `multimodal` | `meristax[tokenizers]`, Pillow   | EmbeddingGemma 2 image/video preprocessing alongside text and audio                                       |
| `onnx`       | jax2onnx, onnx, onnx-ir          | [ONNX export and CPU verification](docs/how-to/export.md) including quantized models and files over 2 GiB |
| `torch`      | torch, timm                      | Converting PyTorch checkpoints                                                                            |

```bash
pip install "meristax[multimodal]>=3,<4"
```

## Quickstart

Models take one example at a time. Batch with `jax.vmap` and pass `inference=True` for deterministic, key-free calls:

```python
import equinox as eqx
import jax
import jax.random as jr
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=64,
    in_channels=3,
    dim=64,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=jr.key(0),
)


@eqx.filter_jit
def classify(model, images):
    return jax.vmap(lambda image: model(image, inference=True))(images)


images = jr.normal(jr.key(1), (4, 3, 64, 64))  # (batch, channels, height, width)
logits = classify(model, images)
assert logits.shape == (4, 10)
```

Pretrained weights are published under [`RhizomeResearch`](https://huggingface.co/RhizomeResearch) on the Hugging Face
Hub. Factories download and verify them on first use, then load them from the Hugging Face cache.

For DINOv2 ViT-S/14 with registers, a normalized 518-pixel image yields a 384-value class token and 1,369 patch tokens.
See the [pretrained catalog](docs/reference/pretrained.md) for available variants.

`meristax.from_pretrained` builds any checkpoint from its `config.json`: a published variant, a Hub repository, or a
local directory written by `save_model`. Loading streams tensors straight to the requested `dtype=` and `device=`, and
`verify=` (or `MERISTAX_VERIFY`) chooses whether cached files are hashed again on each load.

The [local checkpoint guide](docs/how-to/checkpoints.md) walks through saving and reconstructing a model without
downloading weights.

Post-training quantization needs a few example inputs and no training. This stores the DINOv2 weights in 4 bits, which
shrinks the model from 84 MiB to 13 MiB (see the [measured quality](docs/how-to/quantization.md#measured-results)).

Use [the CPU quantization recipe](docs/how-to/quantization.md#quick-start) to check the storage format against a small
local model. Compare a reloaded candidate on independent data before deployment.

[Getting started](docs/getting-started.md) covers these conventions in depth.

## Documentation

Use the [published guides](https://docs.rhizome-labs.com/libraries/meristax/) or the [task index](docs/index.md) to
choose between training, inference and research. See the [offline examples](examples/README.md) for complete scripts.

Run `npx skills add RhizomeResearch/skills --skill meristax` in your project, or use
`uvx library-skills --skill meristax --no-tool-skill` for the skill bundled with your installed wheel. See
[agent onboarding](https://docs.rhizome-labs.com/agent-skills) for the cross-library workflow.

| Topic          | Guides                                                                                                                                                                                                                                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Start here     | [Documentation index](docs/index.md), [Getting started](docs/getting-started.md), [Pretrained models](docs/reference/pretrained.md)                                                                                                                                                                          |
| Modalities     | [Vision](docs/how-to/vision.md), [Segmentation](docs/how-to/segmentation.md), [SAM 3.1](docs/how-to/sam3.md), [Language](docs/how-to/language.md), [Audio](docs/how-to/audio.md), [Multimodal](docs/how-to/multimodal.md), [Tabular](docs/how-to/tabular.md), [time-series guide](docs/how-to/timeseries.md) |
| Training       | [Overview](docs/how-to/training/index.md), [From scratch](docs/tutorials/train-from-scratch.md), [LoRA](docs/tutorials/lora.md), [PEFT methods](docs/how-to/training/peft-methods.md), [Optax](docs/how-to/training/with-optax.md), [Auxinax](docs/how-to/training/with-auxinax.md)                          |
| Infrastructure | [Checkpoints](docs/how-to/checkpoints.md), [Quantization](docs/how-to/quantization.md), [Calibration data](docs/how-to/calibration.md), [Customization and registries](docs/how-to/customization.md), [Mixed precision](docs/concepts/precision.md), [ONNX export](docs/how-to/export.md)                    |
| Upgrading      | [Checkpoint compatibility](docs/reference/compatibility.md), [stability policy](docs/reference/stability.md), [changelog](CHANGELOG.md)                                                                                                                                                                      |

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and verification workflow,
and open an issue before starting a major change.

## License

Meristax source and pretrained weights have separate terms. Meristax's original code is licensed under the
[MIT License](LICENSE.md). Some utilities and the T0-derived modules incorporate Apache-2.0-licensed upstream work; see
[NOTICE](NOTICE), the [Apache-2.0 license](LICENSES/Apache-2.0.txt), the
[T0 Apache-2.0 license](LICENSES/tfc-t0-APACHE-2.0.txt), and the
[T0 source-provenance audit](docs/reference/licensing/t0-source-provenance.md). The package metadata therefore reports
the combined expression `MIT AND Apache-2.0`.

Pretrained-model terms vary by family. The [pretrained-model license index](LICENSES/pretrained/README.md) contains
bundled snapshots, current upstream links, attribution notices, and last-checked dates. Those snapshots may become
outdated; check the latest upstream license before using pretrained weights.

If you use Meristax in your research, please [cite it](docs/index.md#citing-meristax).
