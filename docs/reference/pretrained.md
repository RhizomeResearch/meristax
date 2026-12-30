# Pretrained Models

Meristax publishes converted weights for vision, language, audio, multimodal, tabular, and time-series models. This page
lists every published checkpoint identifier with the factory that loads it and its license, then explains how loading
works: the Hugging Face repositories, commit and digest pinning, the cache, tokenizer files, and the experimental model
catalog. Use it to find the right factory for a checkpoint, or to load weights that have no factory.

## Licenses

Pretrained weights are not covered by Meristax's MIT/Apache-2.0 source license. Each family keeps its upstream terms,
and several are non-commercial (ConvNeXt V2, EUPE) or carry use restrictions (DINOv3, SAM, TabPFN-3). Before using any
checkpoint, review the [pretrained-model license index](../../LICENSES/pretrained/README.md). It links the current
upstream terms, attribution notices, and the date each bundled snapshot was last checked. Upstream licenses can change,
so the copies in this repository may be outdated; always check the latest upstream version, and report stale terms as an
issue or pull request.

## Load a Checkpoint

Most identifiers have a factory of the same name. EmbeddingGemma 2 uses one factory for three component checkpoints.
Pass `pretrained=True` to load the pinned weights.

For example, request `dinov2_vits14_reg` for features or `convnext_atto` for classification. Use the FCMAE variant for
the corresponding pretraining weights.

With `pretrained=True` a factory traces its model with `eqx.filter_eval_shape`, so no random weights are allocated, and
loads the checkpoint files this release pins. Keyword overrides are applied first, so overrides that keep parameter
shapes (for example `dynamic_img_size=True` on a ViT) work as is, while overrides that change shapes fail when the
checkpoint is matched against the model, unless the changed leaves are a head and you pass
`ignore_mismatched_head=True`. The SAM 3.1, `sam31_text`, T0, and EmbeddingGemma 2 factories reject every override when
`pretrained=True`. `pretrained=True` on a variant without published weights raises `ValueError` before the model is
built or anything is downloaded:

```text
ValueError: Pretrained weights for 'convnext_tiny' are not published in this release of Meristax 3.0.0. ...
```

Every pretrained factory also takes the loading options of `load_weights` ([checkpoints](../how-to/checkpoints.md)):
`dtype=` (floating leaves are cast while they stream in), `device=` (a device or a sharding), `verify=`, `revision=`,
`limits=` and, except for EmbeddingGemma 2, `ignore_mismatched_head=`. They are valid only with `pretrained=True`.

Changing a classifier to ten classes requires `num_classes=10` and `ignore_mismatched_head=True`. The new head needs
training. Set `dtype` and `device` when loading a large checkpoint to avoid an extra conversion.

Loading returns the model in inference mode (`eqx.nn.inference_mode(model, True)`); pass `inference_mode=False` to the
factory to keep training defaults for layers that read their own `inference` field. The
[getting-started guide](../getting-started.md#load-pretrained-weights) explains how this interacts with the `inference`
call argument.

The modality guides show each family in use: [vision](../how-to/vision.md), [object detection](../how-to/detection.md),
[SAM 3.1](../how-to/sam3.md), [language](../how-to/language.md), [audio](../how-to/audio.md),
[multimodal](../how-to/multimodal.md), [tabular](../how-to/tabular.md), [time series](../how-to/timeseries.md).

## Checkpoint Identifiers

### EmbeddingGemma 2

The [EmbeddingGemma 2](https://huggingface.co/RhizomeResearch/embeddinggemma-2) components share one
[Apache 2.0](../../LICENSES/pretrained/embeddinggemma2-Apache-2.0.txt) repository. Select the towers with
`meristax.multimodal.models.embeddinggemma2(pretrained=True, modalities=...)`. The text backbone is required. Video uses
the vision tower and optionally the audio tower. See [multimodal inputs and prompts](../how-to/multimodal.md).

| Identifier                     | Subfolder | Modality   |
| ------------------------------ | --------- | ---------- |
| `embeddinggemma2_text`         | `text/`   | `"text"`   |
| `embeddinggemma2_vision_tower` | `vision/` | `"vision"` |
| `embeddinggemma2_audio_tower`  | `audio/`  | `"audio"`  |

For the families below, each identifier names a factory in the namespace given above its table.

### LibreYOLO26

Vision, `meristax.vision.models` (`LibreYOLO26`). [Upstream](https://github.com/LibreYOLO/libreyolo26) ·
[Apache 2.0](../../LICENSES/pretrained/libreyolo26-Apache-2.0.txt) · [Inference and fine-tuning](../how-to/detection.md)

| Task           | N                                                                                     | S                                                                                     | M                                                                                     | L                                                                                     | XL                                                                                      |
| -------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Detection      | [`libreyolo26_n`](https://huggingface.co/RhizomeResearch/libreyolo26-n)               | [`libreyolo26_s`](https://huggingface.co/RhizomeResearch/libreyolo26-s)               | [`libreyolo26_m`](https://huggingface.co/RhizomeResearch/libreyolo26-m)               | [`libreyolo26_l`](https://huggingface.co/RhizomeResearch/libreyolo26-l)               | [`libreyolo26_xl`](https://huggingface.co/RhizomeResearch/libreyolo26-xl)               |
| Instance masks | [`libreyolo26_n_seg`](https://huggingface.co/RhizomeResearch/libreyolo26-n-seg)       | [`libreyolo26_s_seg`](https://huggingface.co/RhizomeResearch/libreyolo26-s-seg)       | [`libreyolo26_m_seg`](https://huggingface.co/RhizomeResearch/libreyolo26-m-seg)       | [`libreyolo26_l_seg`](https://huggingface.co/RhizomeResearch/libreyolo26-l-seg)       | [`libreyolo26_xl_seg`](https://huggingface.co/RhizomeResearch/libreyolo26-xl-seg)       |
| Human pose     | [`libreyolo26_n_pose`](https://huggingface.co/RhizomeResearch/libreyolo26-n-pose)     | [`libreyolo26_s_pose`](https://huggingface.co/RhizomeResearch/libreyolo26-s-pose)     | [`libreyolo26_m_pose`](https://huggingface.co/RhizomeResearch/libreyolo26-m-pose)     | [`libreyolo26_l_pose`](https://huggingface.co/RhizomeResearch/libreyolo26-l-pose)     | [`libreyolo26_xl_pose`](https://huggingface.co/RhizomeResearch/libreyolo26-xl-pose)     |
| Oriented boxes | [`libreyolo26_n_obb`](https://huggingface.co/RhizomeResearch/libreyolo26-n-obb)       | [`libreyolo26_s_obb`](https://huggingface.co/RhizomeResearch/libreyolo26-s-obb)       | [`libreyolo26_m_obb`](https://huggingface.co/RhizomeResearch/libreyolo26-m-obb)       | [`libreyolo26_l_obb`](https://huggingface.co/RhizomeResearch/libreyolo26-l-obb)       | [`libreyolo26_xl_obb`](https://huggingface.co/RhizomeResearch/libreyolo26-xl-obb)       |
| Classification | [`libreyolo26_n_cls`](https://huggingface.co/RhizomeResearch/libreyolo26-n-cls)       | [`libreyolo26_s_cls`](https://huggingface.co/RhizomeResearch/libreyolo26-s-cls)       | [`libreyolo26_m_cls`](https://huggingface.co/RhizomeResearch/libreyolo26-m-cls)       | [`libreyolo26_l_cls`](https://huggingface.co/RhizomeResearch/libreyolo26-l-cls)       | [`libreyolo26_xl_cls`](https://huggingface.co/RhizomeResearch/libreyolo26-xl-cls)       |
| Objects365     | [`libreyolo26_n_obj365`](https://huggingface.co/RhizomeResearch/libreyolo26-n-obj365) | [`libreyolo26_s_obj365`](https://huggingface.co/RhizomeResearch/libreyolo26-s-obj365) | [`libreyolo26_m_obj365`](https://huggingface.co/RhizomeResearch/libreyolo26-m-obj365) | [`libreyolo26_l_obj365`](https://huggingface.co/RhizomeResearch/libreyolo26-l-obj365) | [`libreyolo26_xl_obj365`](https://huggingface.co/RhizomeResearch/libreyolo26-xl-obj365) |

### DINOv2

Vision, `meristax.vision.models` (`VisionTransformer`), [Apache 2.0](../../LICENSES/pretrained/dinov2-Apache-2.0.txt).
[Paper](https://arxiv.org/abs/2304.07193).

| Identifier          | Description                            |
| ------------------- | -------------------------------------- |
| `dinov2_vitb14`     | DINOv2 ViT-B/14 (no register tokens)   |
| `dinov2_vitb14_reg` | DINOv2 ViT-B/14 with 4 register tokens |
| `dinov2_vitg14`     | DINOv2 ViT-g/14 (no register tokens)   |
| `dinov2_vitg14_reg` | DINOv2 ViT-g/14 with 4 register tokens |
| `dinov2_vitl14`     | DINOv2 ViT-L/14 (no register tokens)   |
| `dinov2_vitl14_reg` | DINOv2 ViT-L/14 with 4 register tokens |
| `dinov2_vits14`     | DINOv2 ViT-S/14 (no register tokens)   |
| `dinov2_vits14_reg` | DINOv2 ViT-S/14 with 4 register tokens |

### DINOv3

Vision, `meristax.vision.models` (`VisionTransformer` and `ConvNeXt`),
[DINOv3 License](../../LICENSES/pretrained/dinov3-License.md). [Paper](https://arxiv.org/abs/2508.10104).

| Identifier                                | Description                                                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------- |
| `dinov3_convnext_base_pretrain_lvd1689m`  | DINOv3 ConvNeXt-Base (LVD-1689M pretrained backbone, no classification head)  |
| `dinov3_convnext_large_pretrain_lvd1689m` | DINOv3 ConvNeXt-Large (LVD-1689M pretrained backbone, no classification head) |
| `dinov3_convnext_small_pretrain_lvd1689m` | DINOv3 ConvNeXt-Small (LVD-1689M pretrained backbone, no classification head) |
| `dinov3_convnext_tiny_pretrain_lvd1689m`  | DINOv3 ConvNeXt-Tiny (LVD-1689M pretrained backbone, no classification head)  |
| `dinov3_vit7b16_pretrain_lvd1689m`        | DINOv3 ViT-7B/16 with SwiGLU FFN (LVD-1689M)                                  |
| `dinov3_vit7b16_pretrain_sat493m`         | DINOv3 ViT-7B/16 with SwiGLU FFN (SAT-493M)                                   |
| `dinov3_vitb16_pretrain_lvd1689m`         | DINOv3 ViT-B/16 (LVD-1689M)                                                   |
| `dinov3_vith16plus_pretrain_lvd1689m`     | DINOv3 ViT-H/16+ with SwiGLU FFN (LVD-1689M)                                  |
| `dinov3_vitl16_pretrain_lvd1689m`         | DINOv3 ViT-L/16 (LVD-1689M)                                                   |
| `dinov3_vitl16_pretrain_sat493m`          | DINOv3 ViT-L/16 (SAT-493M)                                                    |
| `dinov3_vits16_pretrain_lvd1689m`         | DINOv3 ViT-S/16 (LVD-1689M)                                                   |
| `dinov3_vits16plus_pretrain_lvd1689m`     | DINOv3 ViT-S/16+ with SwiGLU FFN (LVD-1689M)                                  |

### SigLIP 2

Vision, `meristax.vision.models` (`VisionTransformer`), [Apache 2.0](../../LICENSES/pretrained/siglip2-Apache-2.0.txt).
[Paper](https://arxiv.org/abs/2502.14786). These are the image towers.

| Identifier                  | Description                        |
| --------------------------- | ---------------------------------- |
| `siglip2_vitb16_224`        | SigLIP2 ViT-B/16 at 224×224        |
| `siglip2_vitb16_256`        | SigLIP2 ViT-B/16 at 256×256        |
| `siglip2_vitb16_384`        | SigLIP2 ViT-B/16 at 384×384        |
| `siglip2_vitb16_512`        | SigLIP2 ViT-B/16 at 512×512        |
| `siglip2_vitb32_256`        | SigLIP2 ViT-B/32 at 256×256        |
| `siglip2_vitgiantopt16_256` | SigLIP2 ViT-giantopt/16 at 256×256 |
| `siglip2_vitgiantopt16_384` | SigLIP2 ViT-giantopt/16 at 384×384 |
| `siglip2_vitl16_256`        | SigLIP2 ViT-L/16 at 256×256        |
| `siglip2_vitl16_384`        | SigLIP2 ViT-L/16 at 384×384        |
| `siglip2_vitl16_512`        | SigLIP2 ViT-L/16 at 512×512        |
| `siglip2_vitso400m14_224`   | SigLIP2 ViT-SO400M/14 at 224×224   |
| `siglip2_vitso400m14_378`   | SigLIP2 ViT-SO400M/14 at 378×378   |
| `siglip2_vitso400m16_256`   | SigLIP2 ViT-SO400M/16 at 256×256   |
| `siglip2_vitso400m16_384`   | SigLIP2 ViT-SO400M/16 at 384×384   |
| `siglip2_vitso400m16_512`   | SigLIP2 ViT-SO400M/16 at 512×512   |

### TIPS

Vision image encoders in `meristax.vision.models` (`VisionTransformer`) and paired text encoders for
`meristax.language.TextTransformerEncoder`, [Apache 2.0](../../LICENSES/pretrained/tips-Apache-2.0.txt).
[Paper](https://arxiv.org/abs/2410.16512).

| Identifier            | Description                           |
| --------------------- | ------------------------------------- |
| `tips_vitb14_hr`      | TIPS ViT-B/14 high-res (448×448)      |
| `tips_vitg14_hr`      | TIPS ViT-g/14 high-res (448×448)      |
| `tips_vitg14_lr`      | TIPS ViT-g/14 low-res (224×224)       |
| `tips_vitl14_hr`      | TIPS ViT-L/14 high-res (448×448)      |
| `tips_vits14_hr`      | TIPS ViT-S/14 high-res (448×448)      |
| `tips_vitso400m14_hr` | TIPS ViT-SO400M/14 high-res (448×448) |

The paired text encoders live in `meristax.language.models` (re-exported from `meristax.language`) under the same names
as the identifiers below, and accept `pretrained=True`. All six build a `TextTransformerEncoder` with
`vocab_size=32000`, `scale_sqrt_depth=True`, and `act_layer="relu"`, and pair with the image encoder whose identifier
they extend.

| Identifier                 | `dim` | `num_heads` | `depth` | `mlp_ratio`   | `temperature`          |
| -------------------------- | ----: | ----------: | ------: | ------------- | ---------------------- |
| `tips_vits14_hr_text`      |   384 |           6 |      12 | `4.0`         | `0.005497702397406101` |
| `tips_vitb14_hr_text`      |   768 |          12 |      12 | `4.0`         | `0.00397537462413311`  |
| `tips_vitl14_hr_text`      |  1024 |          16 |      12 | `4.0`         | `0.004205586854368448` |
| `tips_vitso400m14_hr_text` |  1152 |          16 |      27 | `4304 / 1152` | `0.002699660835787654` |
| `tips_vitg14_hr_text`      |  1536 |          24 |      12 | `4.0`         | `0.003517505945637822` |
| `tips_vitg14_lr_text`      |  1536 |          24 |      12 | `4.0`         | `0.003806645981967449` |

### EUPE

Vision, `meristax.vision.models` (`VisionTransformer` and `ConvNeXt`),
[FAIR Noncommercial Research License](../../LICENSES/pretrained/eupe-FAIR-Noncommercial-Research-License.md).
[Paper](https://arxiv.org/abs/2603.22387). All six are backbones without a classification head.

| Identifier            | Description         |
| --------------------- | ------------------- |
| `eupe_convnext_base`  | EUPE ConvNeXt-Base  |
| `eupe_convnext_small` | EUPE ConvNeXt-Small |
| `eupe_convnext_tiny`  | EUPE ConvNeXt-Tiny  |
| `eupe_vitb16`         | EUPE ViT-B/16       |
| `eupe_vits16`         | EUPE ViT-S/16       |
| `eupe_vitt16`         | EUPE ViT-T/16       |

### LingBot-Vision

Vision, `meristax.vision.models` (`VisionTransformer`),
[Apache 2.0](../../LICENSES/pretrained/lingbot-vision-Apache-2.0.txt) (see also the
[LingBot-Vision notes](../../LICENSES/pretrained/README.md#lingbot-vision)). [Paper](https://arxiv.org/abs/2607.05247).

| Identifier       | Description                                                   |
| ---------------- | ------------------------------------------------------------- |
| `lingbot_vitb16` | LingBot-Vision Base backbone with 16-pixel patches            |
| `lingbot_vitg16` | LingBot-Vision Giant backbone with SwiGLU feed-forward layers |
| `lingbot_vitl16` | LingBot-Vision Large backbone with 16-pixel patches           |
| `lingbot_vits16` | LingBot-Vision Small backbone with 16-pixel patches           |

### ConvNeXt

Vision, `meristax.vision.models` (`ConvNeXt`), [Apache 2.0](../../LICENSES/pretrained/convnext-Apache-2.0.txt).
Converted from [timm](https://huggingface.co/timm) checkpoints; [paper](https://arxiv.org/abs/2201.03545).

Identifiers follow timm's checkpoint tags. A plain size identifier (`convnext_tiny`) is the default ImageNet-1k
classifier; `_ols` selects the overlapping-convolution stem; `_in12k` and `_fb_in22k` heads have 11,821 and 21,841
classes; `_ft_in1k` checkpoints are fine-tuned to ImageNet-1k (1,000 classes), and a trailing `_384` or an `_r384` tag
marks 384-pixel training. Each factory selects its checkpoint's class count, and every pretrained ConvNeXt factory uses
exact GELU. Each checkpoint records its upstream source and the measured conversion parity in the `provenance` of its
`config.json`.

| Size      | Identifiers                                                                                                                                                                                                       |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| zepto_rms | `convnext_zepto_rms`, `convnext_zepto_rms_ols`                                                                                                                                                                    |
| atto      | `convnext_atto`, `convnext_atto_ols`                                                                                                                                                                              |
| femto     | `convnext_femto`, `convnext_femto_ols`                                                                                                                                                                            |
| pico      | `convnext_pico`, `convnext_pico_ols`                                                                                                                                                                              |
| nano      | `convnext_nano`, `convnext_nano_in12k`, `convnext_nano_in12k_ft_in1k`, `convnext_nano_ols`, `convnext_nano_r384_ad_in12k`, `convnext_nano_r384_in12k`, `convnext_nano_r384_in12k_ft_in1k`                         |
| tiny      | `convnext_tiny`, `convnext_tiny_fb_in22k`, `convnext_tiny_fb_in22k_ft_in1k`, `convnext_tiny_fb_in22k_ft_in1k_384`, `convnext_tiny_in12k`, `convnext_tiny_in12k_ft_in1k`, `convnext_tiny_in12k_ft_in1k_384`        |
| small     | `convnext_small`, `convnext_small_fb_in22k`, `convnext_small_fb_in22k_ft_in1k`, `convnext_small_fb_in22k_ft_in1k_384`, `convnext_small_in12k`, `convnext_small_in12k_ft_in1k`, `convnext_small_in12k_ft_in1k_384` |
| base      | `convnext_base`, `convnext_base_fb_in22k`, `convnext_base_fb_in22k_ft_in1k`, `convnext_base_fb_in22k_ft_in1k_384`                                                                                                 |
| large     | `convnext_large`, `convnext_large_fb_in22k`, `convnext_large_fb_in22k_ft_in1k`, `convnext_large_fb_in22k_ft_in1k_384`                                                                                             |
| xlarge    | `convnext_xlarge`, `convnext_xlarge_fb_in22k`, `convnext_xlarge_fb_in22k_ft_in1k_384`                                                                                                                             |

### ConvNeXt V2

Vision, `meristax.vision.models` (`ConvNeXt` with GRN),
[CC BY-NC 4.0](../../LICENSES/pretrained/convnextv2-CC-BY-NC-4.0.txt) (non-commercial). Converted from timm checkpoints;
[paper](https://arxiv.org/abs/2301.00808).

`_fcmae` identifiers are the self-supervised FCMAE backbones without a classification head (`num_classes=0`);
`_fcmae_ft_in22k_in1k` checkpoints are ImageNet-1k classifiers, with a trailing `_384` or `_512` for the training
resolution. Plain size identifiers are the default ImageNet-1k classifiers.

| Size  | Identifiers                                                                                                                      |
| ----- | -------------------------------------------------------------------------------------------------------------------------------- |
| atto  | `convnextv2_atto`, `convnextv2_atto_fcmae`                                                                                       |
| femto | `convnextv2_femto`, `convnextv2_femto_fcmae`                                                                                     |
| pico  | `convnextv2_pico`, `convnextv2_pico_fcmae`                                                                                       |
| nano  | `convnextv2_nano`, `convnextv2_nano_fcmae`, `convnextv2_nano_fcmae_ft_in22k_in1k`, `convnextv2_nano_fcmae_ft_in22k_in1k_384`     |
| tiny  | `convnextv2_tiny`, `convnextv2_tiny_fcmae`, `convnextv2_tiny_fcmae_ft_in22k_in1k`, `convnextv2_tiny_fcmae_ft_in22k_in1k_384`     |
| base  | `convnextv2_base`, `convnextv2_base_fcmae`, `convnextv2_base_fcmae_ft_in22k_in1k`, `convnextv2_base_fcmae_ft_in22k_in1k_384`     |
| large | `convnextv2_large`, `convnextv2_large_fcmae`, `convnextv2_large_fcmae_ft_in22k_in1k`, `convnextv2_large_fcmae_ft_in22k_in1k_384` |
| huge  | `convnextv2_huge`, `convnextv2_huge_fcmae`, `convnextv2_huge_fcmae_ft_in22k_in1k_384`, `convnextv2_huge_fcmae_ft_in22k_in1k_512` |

### SAM 3.1

[SAM License](../../LICENSES/pretrained/sam-License.md). [Paper](https://arxiv.org/abs/2511.16719). See the
[SAM 3.1 guide](../how-to/sam3.md).

| Identifier        | Modality | Factory                                  | Description                                    |
| ----------------- | -------- | ---------------------------------------- | ---------------------------------------------- |
| `sam31_multiplex` | Vision   | `meristax.vision.models.sam31_multiplex` | SAM 3.1 image and video model                  |
| `sam31_text`      | Language | `meristax.language.sam31_text`           | SAM 3.1 text encoder (`CausalTextTransformer`) |

### AST

Audio, `meristax.audio.models` (`AudioSpectrogramTransformer`),
[BSD 3-Clause](../../LICENSES/pretrained/ast-BSD-3-Clause.txt). [Paper](https://arxiv.org/abs/2104.01778). See the
[audio guide](../how-to/audio.md) for the checkpoint-pinned waveform preprocessing.

| Identifier                                        | Description                                                                  |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| `ast_base_patch16_audioset_10_10_0_4593`          | AST-B/16 fine-tuned on AudioSet, 10x10 strides, weight-averaged (0.4593 mAP) |
| `ast_base_patch16_speechcommands_v2_10_10_0_9812` | AST-B/16 fine-tuned on SpeechCommands V2-35, 10x10 strides (98.12%)          |

### TabPFN-3

Tabular, `meristax.tabular.models` (`TabPFN`),
[TabPFN-3 License v1.0](../../LICENSES/pretrained/tabpfn-3-License-v1.0.txt) (also review the
[attribution notice](../../LICENSES/pretrained/README.md#tabpfn-3)). [Paper](https://arxiv.org/abs/2605.13986). The
generic factories `tabpfn(pretrained=True)` and `tabpfn_regressor(pretrained=True)` load `tabpfn_v3_classifier_default`
and `tabpfn_v3_regressor_default`.

| Identifier                        | Description                                         |
| --------------------------------- | --------------------------------------------------- |
| `tabpfn_v3_classifier_binary`     | Classifier tuned for binary tasks                   |
| `tabpfn_v3_classifier_default`    | Default classifier                                  |
| `tabpfn_v3_classifier_multiclass` | Classifier tuned for multiclass tasks               |
| `tabpfn_v3_classifier_ood`        | Classifier tuned for out-of-distribution robustness |
| `tabpfn_v3_regressor_default`     | Default regressor                                   |
| `tabpfn_v3_regressor_mediumdata`  | Regressor for medium-data tasks                     |
| `tabpfn_v3_regressor_ood`         | Regressor tuned for out-of-distribution robustness  |
| `tabpfn_v3_regressor_timeseries`  | Regressor for time-series tasks                     |

### T0

Time series (experimental), `meristax.timeseries.models` (`T0`),
[Apache 2.0](../../LICENSES/pretrained/t0-alpha-Apache-2.0.txt).
[Model card](https://huggingface.co/theforecastingcompany/t0-alpha). `t0(pretrained=True)` also loads it.

| Identifier | Description                   |
| ---------- | ----------------------------- |
| `t0_alpha` | Published T0-alpha forecaster |

## Load Weights Without a Factory

`meristax.from_pretrained(identifier)` builds any published checkpoint from the class and configuration its
`config.json` records, then loads it. The TIPS text encoders use this path.

Pass the variant identifier, for example `"tips_vits14_hr_text"`, as the source argument to `meristax.from_pretrained`.

The [language guide](../how-to/language.md) pairs it with `tips_vits14_hr` for zero-shot classification. To load a
checkpoint into a model you built yourself, pass that model to `meristax.serialization.load_weights(model, identifier)`;
[checkpoints](../how-to/checkpoints.md) covers local directories, Hub repositories, expected digests, and resource
limits.

## Hub Repositories, Pinning, and Cache

Checkpoints are published under the Hugging Face organization
[`RhizomeResearch`](https://huggingface.co/RhizomeResearch), one ungated repository per variant named after it in kebab
case (`dinov2_vits14_reg` is
[`RhizomeResearch/dinov2-vits14-reg`](https://huggingface.co/RhizomeResearch/dinov2-vits14-reg)). SAM 3.1
(`RhizomeResearch/sam3.1`) and each TIPS model (`RhizomeResearch/tips-vits14-hr`, ...) keep their components in
subfolders: `multiplex/` and `text/` for SAM 3.1, `vision/` and `text/` for TIPS. EmbeddingGemma 2 uses the three
subfolders listed above. Each repository carries the upstream `LICENSE`, a `NOTICE`, and a model card linking the
upstream model.

The installed package pins every published checkpoint in `meristax/_hub_manifest.json`: its repository, subfolder, a
40-character commit, and the SHA-256 of each file. An identifier, or its repository without `revision=`, therefore
always loads the same bytes, and a cached file that no longer matches is downloaded again. Pass `revision=` to load
another commit, verified against the SHA-256 the Hub records.

Files are cached in the Hugging Face cache (`~/.cache/huggingface/hub`, or `HF_HOME`), shared with other libraries.
`HF_HUB_OFFLINE=1` loads cached checkpoints without any network access. Each `.safetensors` file has a `.sha256` record
beside it, written once the download is verified; `verify=` and `MERISTAX_VERIFY` choose how cached files are checked
again ([checkpoints](../how-to/checkpoints.md#hub-downloads-and-verification)). The `.tar.lz4` archives that earlier
versions cached under `~/.cache/meristax/` and `~/.cache/equimo/` are no longer read and can be deleted.

## Tokenizer Files

Install `meristax[tokenizers]` for text tokenization. `ClipBpeTokenizer` uses the packaged vocabulary offline.
`SentencePieceTokenizer(identifier="sentencepiece_tips")` and `EmbeddingGemma2Tokenizer()` fetch their respective
`text/tokenizer.json` files at the revisions and SHA-256 digests pinned in the manifest.

## Experimental Model Catalog

`meristax.catalog` describes model variants without instantiating them: the input contract, checkpoint identifier,
conversion provenance, and notes. Keys use an explicit `<modality>/<variant>` namespace, and a bare variant name is
accepted when it is unambiguous. Discovery never downloads; `create_model` delegates to the variant's factory and loads
weights only when passed `pretrained=True`.

```python
from meristax.catalog import create_model, list_models, model_info

vision_models = list_models(modality="vision", pretrained=True)
info = model_info("vision/dinov2_vits14_reg")
print(info.constructor)  # meristax.vision.models.vit.dinov2_vits14_reg
print(info.inputs[0].shape, info.inputs[0].axes)  # (3, 518, 518) ('channels', 'height', 'width')
print(info.to_dict()["pretrained"])
# {'available': True, 'identifier': 'dinov2_vits14_reg', 'repo_id': 'RhizomeResearch/dinov2-vits14-reg',
#  'subfolder': None, 'license': 'apache-2.0'}

model = create_model(info.key, img_size=56, depths=[1])  # random init, with overrides
```

`list_models(*, modality=None, family=None, pretrained=None)` filters by modality, family, and checkpoint availability
and returns `ModelVariant` descriptors in key order. `model_info(key)` raises `ValueError` with suggestions for an
unknown key. Descriptors are frozen dataclasses with a JSON-serializable `to_dict()`.

The catalog API and its coverage are experimental: it includes the full LibreYOLO26 family. The
[catalog decision record](model-catalog.md) explains the design. Catalog-covered pretrained identifiers:

<!-- model-catalog:begin -->

- `ast_base_patch16_audioset_10_10_0_4593`
- `tabpfn_v3_classifier_default`
- `t0_alpha`
- `dinov2_vits14_reg`
- `libreyolo26_l`
- `libreyolo26_l_cls`
- `libreyolo26_l_obb`
- `libreyolo26_l_obj365`
- `libreyolo26_l_pose`
- `libreyolo26_l_seg`
- `libreyolo26_m`
- `libreyolo26_m_cls`
- `libreyolo26_m_obb`
- `libreyolo26_m_obj365`
- `libreyolo26_m_pose`
- `libreyolo26_m_seg`
- `libreyolo26_n`
- `libreyolo26_n_cls`
- `libreyolo26_n_obb`
- `libreyolo26_n_obj365`
- `libreyolo26_n_pose`
- `libreyolo26_n_seg`
- `libreyolo26_s`
- `libreyolo26_s_cls`
- `libreyolo26_s_obb`
- `libreyolo26_s_obj365`
- `libreyolo26_s_pose`
- `libreyolo26_s_seg`
- `libreyolo26_xl`
- `libreyolo26_xl_cls`
- `libreyolo26_xl_obb`
- `libreyolo26_xl_obj365`
- `libreyolo26_xl_pose`
- `libreyolo26_xl_seg`

<!-- model-catalog:end -->

Every other identifier on this page loads through its factory or `meristax.from_pretrained` but has no catalog
descriptor yet.
