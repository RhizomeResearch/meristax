# Vision backbones

`meristax.vision.models` holds image classifiers and feature backbones: Vision Transformers with pretrained DINOv2,
DINOv3, SigLIP2, TIPS, EUPE and LingBot-Vision weights, ConvNeXt V1/V2 with timm, DINOv3 and EUPE weights, a set of
efficient hybrid architectures without weights, and a Deep Equilibrium model. This page covers the shared input
contract, the feature endpoints, each family's factories, and the image utilities around them. For segmentation heads
see [Segmentation](segmentation.md), for SAM 3.1 see [SAM 3.1](sam3.md), and for every pretrained identifier see
[Pretrained models](pretrained.md).

## Input contract and endpoints

Every vision model processes one unbatched, channel-first float image `[C, H, W]`; batch with `jax.vmap`. Plain
`VisionTransformer` models (all eight preset families below) also accept an opt-in `NaFlexImage` patch sequence at call
time to preserve arbitrary aspect ratios inside fixed-shape JAX/XLA batches without altering checkpoints or the default
`(C, H, W)` contract (see [Variable-aspect NaFlex inputs](#variable-aspect-naflex-inputs-vision-transformers)). Pass the
Python value `inference=True` to disable dropout and drop-path; the call then needs no PRNG key. Training calls
(`inference=False`) need `key=`. Meristax does not preprocess images: resize and normalize them with the statistics of
the checkpoint you load.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import meristax.vision.models as mxvm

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

logits = model(image, inference=True)  # (10,)
train_logits = model(image, key=jr.PRNGKey(2), inference=False)

# Models are PyTrees: eqx.filter_jit traces their arrays and keeps their configuration static.
predict = eqx.filter_jit(lambda model, x: model(x, inference=True))
assert predict(model, image).shape == (10,)

batch = jr.normal(jr.PRNGKey(3), (4, 3, 32, 32))
batched_logits = eqx.filter_vmap(predict, in_axes=(None, 0))(model, batch)
assert batched_logits.shape == (4, 10)
```

`VisionTransformer` defaults to one class token and four register tokens (`reg_tokens=4`), so this 32 x 32 image with
8-pixel patches gives 1 + 4 + 16 = 21 tokens. The feature endpoints are:

| Endpoint                                                                                                 | Returns                                                                                                                                                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `__call__(x, key=None, inference=None)`                                                                  | `(num_classes,)` logits; with `num_classes=0` or `None` the head is an identity and the call returns the pooled, normalized `(dim,)` feature                                                                                                                                                                         |
| `features(x, key=None, mask=None, inference=None)`                                                       | `(tokens, dim)` tokens before the final norm, in class, register, patch order (class, patch, register for ViT-5)                                                                                                                                                                                                     |
| `forward_features(x, key=None, inference=None)`                                                          | dict with `x_norm_cls_token` (`(dim,)`, or `None` without a class token), `x_norm_reg_tokens` (`(registers, dim)`), `x_norm_patchtokens` (`(patches, dim)`), `x_norm_suffix_tokens` (`(registers after the patches, dim)`, empty except on ViT-5), all after the final norm, and `x_prenorm` (the `features` output) |
| `intermediate_features(x, key=None, inference=None, indices=None, n_last_blocks=None, apply_norm=False)` | tuple of `(tokens, dim)` block outputs, selected by block index or as the last `n` blocks                                                                                                                                                                                                                            |
| `feature_metadata(x, *, endpoint, endpoint_options)`                                                     | dict describing the token geometry of an endpoint: input size, patch size and padding, grid size, prefix and suffix tokens, layer indices, normalization and positional configuration                                                                                                                                |

```python
tokens = model.features(image, inference=True)
assert tokens.shape == (21, 32)

out = model.forward_features(image, inference=True)
assert out["x_norm_cls_token"].shape == (32,)
assert out["x_norm_reg_tokens"].shape == (4, 32)
assert out["x_norm_patchtokens"].shape == (16, 32)

last_two = model.intermediate_features(image, inference=True, n_last_blocks=2, apply_norm=True)
assert len(last_two) == 2 and last_two[-1].shape == (21, 32)

meta = model.feature_metadata(image, endpoint="forward_features", endpoint_options={})
assert meta["grid_size"] == (4, 4)
assert meta["prefix_tokens"] == ("cls", "register_0", "register_1", "register_2", "register_3")

backbone = mxvm.VisionTransformer(
    img_size=32, in_channels=3, dim=32, patch_size=8, num_heads=2, depths=[2],
    num_classes=0, key=jr.PRNGKey(0),
)
assert backbone(image, inference=True).shape == (32,)
```

The pooled output of `__call__` follows `global_pool` (default `"avg"`, the mean of the normalized patch tokens; other
values are `"token"`, `"cls_patch_mean"`, `"avgmax"`, `"max"` and `""`). For model-agnostic extraction with an explicit,
serializable contract (endpoint, layout, token selection, pooling) use `mxft.extract_features` with a `FeatureSpec`,
described in [Feature specifications](finetuning/feature_specs.md).

Other architectures expose the same `__call__`, `features` and `intermediate_features` names, but their feature shapes
follow the architecture: ConvNeXt and the other convolutional backbones return a dense `(dim, h, w)` map.

## Vision Transformer families

Each family is a set of factories over `VisionTransformer`. Factories with weights take `pretrained=False` by default;
`pretrained=True` downloads the checkpoint from its `RhizomeResearch` Hugging Face repository into the Hugging Face
cache (see [pretrained models](pretrained.md) and [checkpoints](checkpoints.md)). Any constructor argument can be
overridden through keyword arguments, and `key=` sets the initialization key (default `PRNGKey(42)`). Random weights
follow each family's reference: timm `trunc_normal_(std=0.02)` linears with zero biases for ViT, DINOv2, DINOv3, EUPE,
LingBot-Vision and ViT-5, and the Flax recipe (`weight_init="jax"`: xavier-uniform kernels, a zero head and a
`lecun_normal` patch convolution) for SigLIP2 and TIPS. Weights keep their upstream licenses; check the
[pretrained-model license index](../LICENSES/pretrained/README.md) before using them.

| Family                           | Factories                                                                                                                                                                                         | Native input                    | Prefix tokens      | Weights                        |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------ | ------------------------------ |
| DINOv2                           | `dinov2_vit{s,b,l,g}14`, `dinov2_vit{s,b,l,g}14_reg`                                                                                                                                              | 518, fixed                      | class, 0 or 4 regs | Apache 2.0                     |
| DINOv3 ViT (LVD-1689M, SAT-493M) | `dinov3_vit{s16,s16plus,b16,l16,h16plus,7b16}_pretrain_lvd1689m`, `dinov3_vit{l16,7b16}_pretrain_sat493m`                                                                                         | 224, any multiple of 16 (RoPE)  | class, 4 regs      | DINOv3 License                 |
| SigLIP2 (vision tower)           | `siglip2_vitb16_{224,256,384,512}`, `siglip2_vitb32_256`, `siglip2_vitl16_{256,384,512}`, `siglip2_vitso400m14_{224,378}`, `siglip2_vitso400m16_{256,384,512}`, `siglip2_vitgiantopt16_{256,384}` | the suffix, fixed               | none               | Apache 2.0                     |
| TIPS (vision tower)              | `tips_vit{s,b,l}14_hr`, `tips_vitso400m14_hr`, `tips_vitg14_{lr,hr}`                                                                                                                              | 448 (`hr`) or 224 (`lr`), fixed | class, 1 reg       | Apache 2.0                     |
| EUPE                             | `eupe_vit{t,s,b}16`                                                                                                                                                                               | 224, any multiple of 16 (RoPE)  | class, 4 regs      | FAIR Noncommercial Research v1 |
| LingBot-Vision                   | `lingbot_vit{s,b,l,g}16`                                                                                                                                                                          | 512, any multiple of 16 (RoPE)  | class, 4 regs      | Apache 2.0                     |
| ViT-5                            | `vit5_{small,base,large,xlarge}`                                                                                                                                                                  | 224, fixed                      | class, 4 end regs  | no weights                     |
| ViT (Dosovitskiy et al.)         | `vit_{tiny,small,base,large}_patch{16,32}_224`, `vit_huge_patch{14,16}_224`                                                                                                                       | 224, fixed                      | class              | no weights                     |

"Fixed" models have `dynamic_img_size=False` and raise when the input size differs from `img_size`. Passing
`dynamic_img_size=True` interpolates their absolute position embedding to other sizes (multiples of the patch size)
without changing the parameter layout, so pretrained weights still load. The interpolation follows each family's
reference implementation: timm's antialiased bicubic for `vit_*`, DINOv2's bicubic with `interpolate_offset=0.1`
(antialiased bicubic without an offset for the `_reg` variants), plain bicubic for SigLIP2 (as Hugging Face) and ViT-5,
and antialiased bilinear for TIPS. Override `interpolate_mode` (`"bicubic"` or `"bilinear"`), `interpolate_antialias` or
`interpolate_offset` (in `[0, 1)`) to change it; a model with a learned position embedding raises `ValueError` for other
values. All pretrained backbones are headless (`num_classes=0`); ViT-5 and the plain `vit_*` factories build a
1000-class head.

ViT-5 orders its tokens as upstream (class token, patches, then registers), and its head reads the normalized class
token.

SigLIP2 ships only the vision towers; there is no SigLIP2 text tower in Meristax. The TIPS text towers (`tips_*_text`)
are text encoders, covered in [Language](language.md).

A factory with overrides builds the same architecture at a smaller size, which is how the examples on this page stay
fast. The network-tagged block below shows the real pretrained call:

```python
dinov3_like = mxvm.dinov3_vits16_pretrain_lvd1689m(dim=32, num_heads=2, depths=[1])
# RoPE backbones accept any multiple of the patch size: 64 x 48 gives 4 x 3 patches.
tokens = eqx.filter_jit(dinov3_like.features)(jnp.zeros((3, 64, 48)), inference=True)
assert tokens.shape == (1 + 4 + 12, 32)
```

```python docs-test:network docs-test:requires=PIL
import numpy as np
import jax.numpy as jnp
import meristax.vision.models as mxvm
from meristax.vision.io import load_image
from PIL import Image

# A stand-in photo; point load_image at your own file instead, for example
# docs/assets/demo.jpg from the repository root.
pixels = np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype=np.uint8)
Image.fromarray(pixels).save("demo.png")

image = load_image(
    "demo.png",
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
    size=518,
    center_crop=True,
)  # (3, 518, 518) float32

model = mxvm.dinov2_vits14_reg(pretrained=True)
out = model.forward_features(image, inference=True)
cls_token = out["x_norm_cls_token"]  # (384,)
patch_tokens = out["x_norm_patchtokens"]  # (37 * 37, 384)
```

`load_image(path, mean=None, std=None, size=None, center_crop=False)` from `meristax.vision.io` reads an RGB file with
Pillow (the `extras` extra), scales it to `[0, 1]`, optionally center-crops to a square and resizes to `size x size`,
normalizes when both `mean` and `std` are given, and returns `[3, H, W]` float32.

### SigLIP2 patch tokens

SigLIP2 towers have no class or register token, and `__call__` returns the mean of the normalized patch tokens. For
per-patch embeddings, apply the final norm to `features` yourself:

```python
siglip_like = mxvm.siglip2_vitb16_256(img_size=64, dim=32, num_heads=[2], depths=[1])
image64 = jr.normal(jr.PRNGKey(4), (3, 64, 64))

patch_tokens = jax.vmap(siglip_like.norm)(siglip_like.features(image64, inference=True))
assert patch_tokens.shape == (16, 32)  # (64 / 16) ** 2 patches, no prefix tokens
pooled = siglip_like(image64, inference=True)  # mean of patch_tokens
```

```python docs-test:network
import jax
import jax.numpy as jnp
import meristax.vision.models as mxvm

model = mxvm.siglip2_vitb16_256(pretrained=True)
image = jnp.zeros((3, 256, 256))  # SigLIP2 expects pixels scaled to [-1, 1]
patch_tokens = jax.vmap(model.norm)(model.features(image, inference=True))  # (256, 768)
```

## Variable-aspect NaFlex inputs (Vision Transformers)

All eight plain `VisionTransformer` families—RoPE backbones (`dinov3_*`, `eupe_*`, `lingbot_*`), learned-APE backbones
(`vit_*`, `dinov2_*`, `siglip2_*`, `tips_*`), and hybrid `vit5_*`—support opt-in **NaFlex** (variable-aspect patch
sequences) at call time via `NaFlexImage(patches, coords, grid_shape)`:

- **Zero overhead on `(C, H, W)` and zero checkpoint changes:** Existing dense calls, PyTree structures, checkpoint
  signatures, and `EoMT`/`PMT` wrappers are unchanged. Even fixed-size `dynamic_img_size=False` presets (`dinov2_*`,
  `siglip2_*`, `tips_*`, `vit5_*`, `vit_*`) accept `NaFlexImage` out of the box without rebuilding the model.
- **One compiled executable across aspect ratios:** Images of any aspect ratio resize to `(grid_h * ph, grid_w * pw)`
  within a static patch budget `max_patches` (for example `256` or `576`) and tail-pad with zero patches and `(-1, -1)`
  coordinates. Because every example shares the same static shape `(max_patches, C, ph, pw)`, `eqx.filter_jit` +
  `jax.vmap` batches landscape, portrait, and square images together in a single compiled call.
- **Exact parity with dense evaluation & SigLIP 2:** `naflex_grid_size` solves the SigLIP 2 scaling criterion
  (`max(1, ceil(H * s / ph)) * max(1, ceil(W * s / pw)) <= max_patches`) in exact integer arithmetic.
  `PatchEmbedding.embed_patches` reuses the existing `proj` convolution (so PEFT and `lignax` weight-quantization
  wrappers apply unchanged), `LearnedPosEmbed.resample_for_positions` resamples in float32 using each family's
  interpolation settings without ONNX `Resize` ops, `VisionRoPE` computes per-coordinate rotary angles (preserving
  ViT-5's `[cls, patches, registers]` layout), attention masks out padded keys, padded patch outputs are zeroed, and
  `__call__` applies masked pooling (`avg`, `max`, `avgmax`, `cls_patch_mean`, `token`, `""`) in float32. Meristax's
  shipped fixed-resolution `siglip2_*` presets match Hugging Face
  `SiglipVisionModel(..., interpolate_pos_encoding=True)` (`bicubic`, `interpolate_antialias=False`); pass
  `interpolate_mode="bilinear", interpolate_antialias=True` with `resampling="bilinear"`, `mean=(0.5, 0.5, 0.5)`,
  `std=(0.5, 0.5, 0.5)` to match Hugging Face's NaFlex `Siglip2VisionModel` (`google/siglip2-*-naflex`) resampling.
- **Scope:** Convolutional, hierarchical, windowed, and 2D-decoder architectures (`ConvNeXt`, `MobileNetV3`,
  `FasterViT`, `IFormer`, `LowFormer`, `Mlla`, `Vssd`, `SHViT`, `PartialFormer`, `ReduceFormer`, `AttNet`, `DEQ`,
  `EoMT`, `PMT`, and `Sam3`) stay on dense `(C, H, W)` inputs.

Host preprocessing helpers live in `meristax.vision.naflex` and are lazily re-exported from `meristax.vision` without
importing JAX or Equinox, so host data workers stay JAX-free:

| Helper                                                                                                        | Role                                                                                                     |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `NaFlexImage(patches, coords, grid_shape)`                                                                    | `NamedTuple` PyTree with `.valid_mask` (`True = valid`) and `.astype(dtype)` (keeps `int32` coords/grid) |
| `NaFlexPreprocessingSpec(patch_size, max_patches, mean, std, resampling)`                                     | Serializable preprocessing contract with `.to_dict()`, `.from_dict()`, `.fingerprint()`, `.preprocess()` |
| `naflex_grid_size(height, width, *, patch_size=16, max_patches=256)`                                          | Aspect-ratio-preserving `(grid_h, grid_w)` grid satisfying `1 <= grid_h * grid_w <= max_patches`         |
| `patchify_array(image_chw, *, patch_size=16, max_patches=None)`                                               | Pure-NumPy `(C, H, W)` float array -> padded `NaFlexImage` (no Pillow required)                          |
| `preprocess_naflex(image, *, patch_size=16, max_patches=256, mean=None, std=None, resampling=..., dtype=...)` | Path, `PIL.Image.Image`, or `uint8 (H, W, 3)` RGB array -> normalized padded `NaFlexImage` (`extras`)    |
| `collate_naflex(examples, *, max_patches=None)`                                                               | Stack unbatched `NaFlexImage` items into one padded batch ready for `jax.vmap`                           |

### Mixed aspect ratios in one compiled batch

Pack landscape, portrait, and square images into one fixed-budget batch and run both RoPE (`dinov3`) and learned-APE
(`siglip2`) backbones in a single `eqx.filter_jit` + `jax.vmap` call, or extract masked patch means through
`mxft.FeatureSpec`:

```python
import numpy as np

import meristax.finetune as mxft
from meristax.vision import NaFlexImage, collate_naflex, patchify_array

# Three aspect ratios (2x4 landscape, 4x2 portrait, 3x3 square) at patch_size=16, packed into max_patches=12.
rng = np.random.default_rng(0)
landscape = rng.standard_normal((3, 32, 64)).astype(np.float32)
portrait = rng.standard_normal((3, 64, 32)).astype(np.float32)
square = rng.standard_normal((3, 48, 48)).astype(np.float32)

host_batch = collate_naflex(
    [
        patchify_array(landscape, patch_size=16),
        patchify_array(portrait, patch_size=16),
        patchify_array(square, patch_size=16),
    ],
    max_patches=12,
)
jax_batch = jax.tree.map(jnp.asarray, host_batch)


@eqx.filter_jit
def encode_naflex_batch(m, batch):
    return jax.vmap(lambda x: m(x, inference=True))(batch)


# Works on RoPE backbones (dinov3_*) AND fixed-size learned-APE backbones (siglip2_*).
dinov3_emb = encode_naflex_batch(dinov3_like, jax_batch)  # (3, 32)
siglip_emb = encode_naflex_batch(siglip_like, jax_batch)  # (3, 32)
assert dinov3_emb.shape == (3, 32) and siglip_emb.shape == (3, 32)

# Masked FeatureSpec extraction over valid patch tokens only:
patch_spec = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="patches",
    pooling="mean_patch",
    mask_field="x.valid_mask",
    mask_polarity="valid",
)
single_naflex = jax.tree.map(lambda a: a[0], jax_batch)
masked_mean = mxft.extract_features(dinov3_like, single_naflex, feature_spec=patch_spec, inference=True)
assert jnp.allclose(masked_mean, dinov3_emb[0], atol=1e-4)
```

### Loading local image files for NaFlex

`preprocess_naflex` accepts local paths, `PIL.Image.Image` objects, or `uint8 (H, W, 3)` RGB arrays (requiring Pillow
from `meristax[extras]`). Pass each checkpoint family's normalization statistics (for example ImageNet `mean`/`std` for
DINOv2/DINOv3/ViT/EUPE/LingBot/ViT-5, or `mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)` for SigLIP2):

```python docs-test:requires=PIL
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from meristax.vision import collate_naflex, preprocess_naflex

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    # Two local images with different aspect ratios (wide 64x128 and tall 128x64).
    wide_path = root / "wide.png"
    tall_path = root / "tall.png"
    Image.fromarray(np.full((64, 128, 3), 180, dtype=np.uint8)).save(wide_path)
    Image.fromarray(np.full((128, 64, 3), 90, dtype=np.uint8)).save(tall_path)

    examples = [
        preprocess_naflex(
            p,
            patch_size=16,
            max_patches=16,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )
        for p in (wide_path, tall_path)
    ]
    local_batch = jax.tree.map(jnp.asarray, collate_naflex(examples))
    local_features = encode_naflex_batch(dinov3_like, local_batch)
    assert local_features.shape == (2, 32)
```

### Loading datasets with Hugging Face `datasets`

Pair streaming Parquet image datasets such as `jxie/flickr8k` with `preprocess_naflex` and `collate_naflex`. Using one
fixed `max_patches` budget lets XLA reuse one executable across aspect ratios. The patch projection casts the default
`float32` patches to its compute dtype. For `bfloat16` models, casting on the host with `.astype("bfloat16")` also
halves the bytes transferred for patch values.

```python docs-test:network docs-test:requires=datasets,PIL
import equinox as eqx
import jax
import jax.numpy as jnp
from datasets import load_dataset

import meristax.vision.models as mxvm
from meristax.vision import collate_naflex, preprocess_naflex

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ds = load_dataset("jxie/flickr8k", split="train", streaming=True)
rows = list(ds.take(4))

# 1. Pretrained DINOv3 (RoPE) with ImageNet normalization and max_patches=256.
dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True, dtype=jnp.bfloat16)
dinov3_batch = collate_naflex(
    [
        preprocess_naflex(
            row["image"],
            patch_size=16,
            max_patches=256,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            dtype="bfloat16",
        )
        for row in rows
    ]
)
dinov3_jax = jax.tree.map(jnp.asarray, dinov3_batch)
dinov3_embeddings = eqx.filter_jit(lambda m, b: jax.vmap(lambda x: m(x, inference=True))(b))(
    dinov3, dinov3_jax
)

# 2. Pretrained SigLIP2 (learned APE) with [-1, 1] normalization—no dynamic_img_size rebuild needed.
# Pass interpolate_mode="bilinear", interpolate_antialias=True to match HF Siglip2VisionModel NaFlex resampling.
siglip2 = mxvm.siglip2_vitb16_256(pretrained=True, dtype=jnp.bfloat16)
siglip2_batch = collate_naflex(
    [
        preprocess_naflex(
            row["image"],
            patch_size=16,
            max_patches=256,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            resampling="bilinear",
            dtype="bfloat16",
        )
        for row in rows
    ]
)
siglip2_jax = jax.tree.map(jnp.asarray, siglip2_batch)
siglip2_embeddings = eqx.filter_jit(lambda m, b: jax.vmap(lambda x: m(x, inference=True))(b))(
    siglip2, siglip2_jax
)
print(dinov3_embeddings.shape, siglip2_embeddings.shape)
```

### Sharing a JAX-free data contract with `xylax` or Grain workers

In multi-process data loaders (`xylax` or Grain), import only `meristax.vision` (never `meristax.vision.models` or
`jax`) inside worker processes so workers never initialize a JAX runtime. Pin the exact preprocessing settings with
`NaFlexPreprocessingSpec` and verify parity at worker startup via `fingerprint()`:

```python docs-test:requires=PIL
import json

import numpy as np

from meristax.vision import NaFlexImage, NaFlexPreprocessingSpec, collate_naflex


class NaFlexHostWorker:
    """JAX-free host transform for xylax / Grain worker processes."""

    def __init__(self, expected_spec_payload: dict, *, expected_fingerprint: str, dtype: str = "float32"):
        self.spec = NaFlexPreprocessingSpec.from_dict(expected_spec_payload)
        if self.spec.fingerprint() != expected_fingerprint:
            raise ValueError("Worker NaFlexPreprocessingSpec does not match training contract.")
        self.dtype = dtype

    def collate_records(self, records: list[dict]) -> NaFlexImage:
        prepared = [self.spec.preprocess(rec["image"], dtype=self.dtype) for rec in records]
        return collate_naflex(prepared, max_patches=self.spec.max_patches)


training_spec = NaFlexPreprocessingSpec(
    patch_size=16,
    max_patches=16,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)
serialized = json.loads(json.dumps(training_spec.to_dict()))
worker = NaFlexHostWorker(serialized, expected_fingerprint=training_spec.fingerprint(), dtype="bfloat16")

worker_batch = worker.collate_records(
    [
        {"image": np.full((64, 128, 3), 120, dtype=np.uint8)},
        {"image": np.full((96, 64, 3), 200, dtype=np.uint8)},
    ]
)
assert worker_batch.patches.shape == (2, 16, 3, 16, 16)
assert worker_batch.coords.shape == (2, 16, 2)
assert worker_batch.grid_shape.shape == (2, 2)
```

## ConvNeXt

`ConvNeXt` implements ConvNeXt V1 and, with `use_grn=True`, ConvNeXt V2. Its `features` returns the dense last-stage map
`(dims[-1], H / 32, W / 32)`; `__call__` averages it in at least float32, applies the final norm and the head.
`intermediate_features` returns the selected stage outputs. Random weights follow timm and the official ConvNeXt:
`trunc_normal_(std=0.02)` convolutions and linears with zero biases, the V2 GRN starting as the identity, and the V1
layer scale at `1e-6`.

| Factories                                                                                                | Source and weights                                                                                          | License                        |
| -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------ |
| `convnext_{atto,femto,pico,nano,tiny,small,base,large,xlarge,xxlarge}`, `convnext_zepto_rms`             | timm ImageNet-1k classifiers (`convnext_xlarge`: the ImageNet-22k fine-tuned one); no weights for `xxlarge` | Apache 2.0                     |
| `convnext_{atto,femto,pico,nano,zepto_rms}_ols`                                                          | timm, overlapping two-convolution stem                                                                      | Apache 2.0                     |
| `convnext_{nano,tiny,small}_in12k`, `..._in12k_ft_in1k`, `..._in12k_ft_in1k_384`, `convnext_nano_r384_*` | timm ImageNet-12k (11821 classes) and fine-tuned ImageNet-1k heads                                          | Apache 2.0                     |
| `convnext_{tiny,small,base,large,xlarge}_fb_in22k`, `..._fb_in22k_ft_in1k`, `..._fb_in22k_ft_in1k_384`   | Meta ImageNet-22k (21841 classes) and fine-tuned heads, via timm                                            | Apache 2.0                     |
| `convnextv2_{atto,femto,pico,nano,tiny,base,large,huge}`                                                 | ConvNeXt V2, FCMAE pretrained and fine-tuned on ImageNet-1k                                                 | CC BY-NC 4.0                   |
| `convnextv2_*_fcmae`, `convnextv2_*_fcmae_ft_in22k_in1k`, `..._384`, `..._512`                           | FCMAE self-supervised (headless) and fine-tuned ConvNeXt V2                                                 | CC BY-NC 4.0                   |
| `dinov3_convnext_{tiny,small,base,large}_pretrain_lvd1689m`                                              | DINOv3 distilled ConvNeXt, headless                                                                         | DINOv3 License                 |
| `eupe_convnext_{tiny,small,base}`                                                                        | EUPE ConvNeXt, headless                                                                                     | FAIR Noncommercial Research v1 |

Short aliases (`convnext_t`, `convnext_n_ols`, `convnextv2_b`, ...) build the same variant as the full name. The exact
list of identifiers with weights is in [Pretrained models](pretrained.md). `pretrained=True` on a variant without
weights raises `ValueError` before any download, listing the supported variants:

```python
try:
    mxvm.convnext_xxlarge(pretrained=True)
except ValueError as error:
    assert "Pretrained weights for 'convnext_xxlarge' are not published" in str(error)
```

The checkpoints use exact (erf) GELU. Variants with weights select it when `pretrained=True`, and the tagged, DINOv3 and
EUPE variants always use it; pass `act_layer=` to override.

```python
convnext = mxvm.ConvNeXt(depths=[1, 1, 1, 1], dims=[8, 16, 32, 64], num_classes=10, key=jr.PRNGKey(0))
image64 = jr.normal(jr.PRNGKey(4), (3, 64, 64))

dense = eqx.filter_jit(convnext.features)(image64, inference=True)
assert dense.shape == (64, 2, 2)  # (dims[-1], 64 / 32, 64 / 32)
stages = eqx.filter_jit(convnext.intermediate_features)(image64, inference=True, indices=(0, 3))
assert [s.shape for s in stages] == [(8, 16, 16), (64, 2, 2)]
assert predict(convnext, image64).shape == (10,)
```

`checkpoint=True` (keyword-only, on `__call__`, `features` and `intermediate_features`) rematerializes each stage's
blocks in the backward pass, trading compute for activation memory during training:

```python
def loss(model, x, key):
    return jnp.mean(model(x, key=key, inference=False, checkpoint=True) ** 2)


grads = eqx.filter_jit(eqx.filter_grad(loss))(convnext, image64, jr.PRNGKey(5))
```

### DINOv3 ConvNeXt features

The DINOv3 and EUPE ConvNeXt backbones are headless, so `__call__` returns the pooled, normalized `(dim,)` feature. For
per-location tokens, flatten the dense map and apply the final norm:

```python
dinov3_cnx = mxvm.dinov3_convnext_tiny_pretrain_lvd1689m(dims=[8, 16, 32, 64], depths=[1, 1, 1, 1])
dense = eqx.filter_jit(dinov3_cnx.features)(image64, inference=True)  # (64, 2, 2)
tokens = jax.vmap(dinov3_cnx.norm)(dense.reshape(dense.shape[0], -1).T)  # (4, 64)
pooled = predict(dinov3_cnx, image64)  # (64,)
```

```python docs-test:network
import jax
import jax.numpy as jnp
import meristax.vision.models as mxvm

model = mxvm.dinov3_convnext_tiny_pretrain_lvd1689m(pretrained=True)
image = jnp.zeros((3, 224, 224))  # ImageNet-normalized pixels
dense = model.features(image, inference=True)  # (768, 7, 7)
patch_tokens = jax.vmap(model.norm)(dense.reshape(768, -1).T)  # (49, 768)
pooled = model(image, inference=True)  # (768,)
```

## Other architectures

These architectures have no pretrained weights; `pretrained=True` on their factories raises `ValueError`. They take
`num_classes`, follow the same input contract, and expose `features` and `intermediate_features`.

| Model         | Paper                                                                                                                                | Year | Class and factories                                 |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ---- | --------------------------------------------------- |
| AttNet        | [Attentive Convolution: Unifying the Expressivity of Self-Attention with Convolutional Efficiency](https://arxiv.org/abs/2510.20092) | 2025 | `AttNet`, `attnet_{xxs,xs,s,t1,t2,t3,t4}`           |
| FasterViT     | [FasterViT: Fast Vision Transformers with Hierarchical Attention](https://arxiv.org/abs/2306.06189)                                  | 2023 | `FasterViT`                                         |
| IFormer       | [iFormer: Integrating ConvNet and Transformer for Mobile Application](https://arxiv.org/abs/2501.15369)                              | 2025 | `IFormer`, `iformer_{t,s,m,m_faster,l,l_faster}`    |
| LowFormer     | [LowFormer: Hardware Efficient Design for Convolutional Transformer Backbones](https://arxiv.org/abs/2409.03460)                     | 2024 | `LowFormer`, `lowformer_backbone_{b0,b1,b15,b2,b3}` |
| MLLA          | [Demystify Mamba in Vision: A Linear Attention Perspective](https://arxiv.org/abs/2405.16605)                                        | 2024 | `Mlla`                                              |
| MobileNetV3   | [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)                                                                        | 2019 | `MobileNetv3`, `mobilenetv3_{small,large}`          |
| PartialFormer | [Efficient Vision Transformers with Partial Attention](https://eccv.ecva.net/virtual/2024/poster/1877)                               | 2024 | `PartialFormer`                                     |
| ReduceFormer  | [ReduceFormer: Attention with Tensor Reduction by Summation](https://arxiv.org/abs/2406.07488)                                       | 2024 | `ReduceFormer`, `reduceformer_backbone_{b1,b2,b3}`  |
| SHViT         | [SHViT: Single-Head Vision Transformer with Memory Efficient Macro Design](https://arxiv.org/abs/2401.16456)                         | 2024 | `SHViT`                                             |
| VSSD          | [VSSD: Vision Mamba with Non-Causal State Space Duality](https://arxiv.org/abs/2407.18559)                                           | 2024 | `Vssd`                                              |

The factories build the published sizes; the classes without factories take explicit stage configurations (widths,
depths, heads), documented in their docstrings.

Random weights follow each reference's `_init_weights`: `trunc_normal_(std=0.02)` convolutions and linears with zero
biases for IFormer, AttNet, LowFormer and ReduceFormer, which also start every residual MBConv/DSConv branch at zero
(EfficientViT's `zero_last_gamma`); `trunc_normal_(std=0.02)` linears with PyTorch-default convolutions for FasterViT,
MLLA and VSSD; torchvision's MobileNetV3 recipe for `MobileNetv3`; and the bias-free `Conv2d_BN` init for SHViT, with
zeroed norms after each block's depthwise conv, attention projection and FFN. PartialFormer has no official code and
keeps the PyTorch default. Except for SHViT and PartialFormer, these redraws also cover custom stems, modules and
attention layers passed to the constructors.

```python
reduceformer = mxvm.reduceformer_backbone_b1(num_classes=10, key=jr.PRNGKey(0))
assert predict(reduceformer, image64).shape == (10,)
stem_and_stages = eqx.filter_jit(reduceformer.intermediate_features)(image64, inference=True, n_last_blocks=2)
```

AttNet's attentive convolutions pool each stage's map to a 3 x 3 kernel with the overlapping windows of
`torch.nn.AdaptiveAvgPool1d`, as the reference implementation does, so AttNet also runs on inputs smaller than 96 x 96
pixels. Its stem follows price112/Attentive-Convolution ffbc46d, with the activation (exact GELU by default) between its
two strided convolutions, and GroupNorm stands in for BatchNorm; the `attnet_*` presets have the official parameter
counts. LowFormer follows the official layout but uses GroupNorm instead of BatchNorm and a single linear head.
`PartialFormer.features(..., return_qa=True)` also returns the final query-attention token. PartialFormer ranks tokens
by the channel mean of their LayerNorm output, as in the paper; with untrained norms that score is zero up to rounding,
so a freshly built PartialFormer's outputs depend on eager, `jit` or `vmap` execution and on the dtype until its norms
are trained.

MobileNetV3 and SHViT reproduce torchvision v0.20.1 and ysj9909/SHViT 6a729cc layer for layer, with GroupNorm in place
of BatchNorm, including their parameter counts. FasterViT follows NVlabs/FasterViT 22154cc and reaches the reference
parameter counts of `faster_vit_0_224` to `faster_vit_6_224`, again with `norm_layer` in place of BatchNorm. MLLA and
VSSD use GroupNorm instead of BatchNorm in the stem and `PatchMerging`. MLLA's tiny
(`dim=64, depths=(2, 4, 8, 4), num_heads=(2, 4, 8, 16)`), small
(`dim=64, depths=(3, 6, 21, 6), num_heads=(2, 4, 8, 16)`) and base
(`dim=96, depths=(3, 6, 21, 6), num_heads=(3, 6, 12, 24)`) configurations reach the reference parameter counts, and its
attention branch is gated by a fixed SiLU while `act_layer` (exact GELU by default) applies only to the MLPs. The
official VSSD configurations are micro (`dim=48, depths=(2, 2, 8, 4), num_heads=(2, 4, 8, 16), d_state=48`), tiny
(`dim=64, depths=(2, 4, 8, 4)`), small (`dim=64, depths=(3, 4, 21, 5)`) and base
(`dim=96, depths=(3, 4, 21, 5), num_heads=(3, 6, 12, 24)`); the SHViT S1-S4 configurations are listed in its docstring.

### Building blocks without a model class

Two papers are implemented as layers rather than full networks:

- **Castling-ViT**
  ([Compressing Self-Attention via Switching Towards Linear-Angular Attention During Vision Transformer Inference](https://arxiv.org/abs/2211.10526),
  2023): `meristax.vision.layers.LinearAngularAttention` is the linear-angular attention module on `(tokens, dim)`
  inputs. `sparse_reg=True` adds the sparse softmax term used during training.
- **FreeNet**
  ([Liberating Depth-Wise Separable Operations for Building Faster Mobile Vision Architectures](https://ojs.aaai.org/index.php/AAAI/article/view/33041),
  2025): `FreeNetBlock`, `S2Mixer`, and `ShiftNeck` in `meristax.vision.layers.convolution`, registered in the
  convolution registry as `"freenetblock"`, `"s2mixer"`, and `"shiftneck"`. Stack them into stages with
  [`BlockChunk`](customization.md#build-stages-with-blockchunk).

```python
from meristax.vision.layers import BlockChunk, LinearAngularAttention, get_layer

attention = LinearAngularAttention(dim=32, num_heads=4, key=jr.PRNGKey(5))
tokens = jr.normal(jr.PRNGKey(6), (16, 32))  # (tokens, dim)
assert attention(tokens, key=None, inference=True).shape == (16, 32)

freenet_stage = BlockChunk(
    depth=2,
    in_channels=8,
    out_channels=16,
    module="freenetblock",
    module_kwargs={"channels": 16},
    downsampler="convnormdownsampler",
    layer_resolver=get_layer,
    key=jr.PRNGKey(7),
)
feature_map = jr.normal(jr.PRNGKey(8), (8, 16, 16))  # (channels, height, width)
assert freenet_stage(feature_map, key=None, inference=True).shape == (16, 8, 8)
```

## Deep Equilibrium models

`mxvm.deq_convnext_t` is a four-stage ConvNeXt whose third stage is a fixed-point (`"fpi"`) stage: instead of stacking
blocks, it solves `z* = f(z*, x)` with a Picard solver and differentiates through the solution implicitly. `__call__`
returns `(logits, auxs)` and `features` returns `(feature_map, auxs)`, with one aux dict per fixed-point stage. The aux
holds `z_star`, `trajectory`, `depth` (solver steps), `error` (relative residual), `key`, `x_context` and `z0`. The
preset's widths can be overridden like any factory:

```python
deq = mxvm.deq_convnext_t(dims=[16, 32, 64, 128], depths=[1, 1, 2, 1], num_classes=10, key=jr.PRNGKey(0))
logits, auxs = predict(deq, image64)
assert logits.shape == (10,) and len(auxs) == 1
steps, residual = int(auxs[0]["depth"]), float(auxs[0]["error"])

# Run the remaining stages and the head from a fixed point. `readout` runs them in the mode you
# pass; in training, pass the forward's key to reproduce its logits.
assert deq.readout(auxs[0]["z_star"], inference=True).shape == (10,)
```

The preset's solver uses `fpi_injector="prenorm_add"`, `fpi_stabilizer="projected"`, `fpi_strategy="entry"`,
`fpi_tol=1e-3` and `fpi_maxsteps=50`, all overridable. The solver starts from zeros, as in the reference DEQ code;
`fpi_z0_init="mixed"` (or `"random"`, `"ones"`) selects another start state. The noisy ones apply only in training,
which needs `key=` in every mode. In training, the solver reuses one key across iterations so that dropout and drop-path
stay fixed and the map has a fixed point.

The underlying layer is `meristax.core.implicit.DEQBlock`, which wraps any stack of blocks. Its three pluggable parts
come from string registries: injectors (`get_injector`: `add`, `proj_add`, `prenorm_add`, `gated`, `film`) decide how
`x` enters the state, stabilizers (`get_stabilizer`: `identity`, `projected`, `damped`, `damped_projected`) keep the map
near-contractive, and stack strategies (`get_strategy`: `entry`, `per_block`, `scheduled`) decide where injection
happens:

```python
from meristax.core.implicit import DEQBlock, get_injector, get_stabilizer, get_strategy
from meristax.vision.layers import get_layer

k_inject, k_block, k_x = jr.split(jr.PRNGKey(0), 3)
deq_block = DEQBlock(
    channels=16,
    depth=2,
    module=get_layer("convnextblock"),
    module_kwargs={"channels": 16},
    injector=get_injector("prenorm_add")(in_channels=16, out_channels=16, key=k_inject),
    stabilizer=get_stabilizer("damped")(dim=16, init_alpha=0.5),
    strategy=get_strategy("entry")(),
    tol=1e-3,
    max_steps=30,
    key=k_block,
)
x = jr.normal(k_x, (16, 8, 8))
z_star, aux = deq_block(x, inference=True)
assert z_star.shape == x.shape
```

Like other layers, `DEQBlock.__call__` runs without a key under `inference=True` and requires `key=` in training,
whatever `z0_init` is. `DEQBlock(z0_init=...)` selects the solver start (`"zeros"` by default).

## Visualizing features

`meristax.utils.PCAVisualizer` fits a PCA on features of shape `[..., F]` and maps them to `n_components` values in
`[0, 1]`; with three components the result is an RGB image. `plot_image_and_feature_map(image, feature_map, save_path)`
saves the image and the map side by side. Both need the `extras` extra (scikit-learn and Matplotlib).

```python docs-test:requires=matplotlib,sklearn
import numpy as np
from meristax.utils import PCAVisualizer, plot_image_and_feature_map

sample = jr.normal(jr.PRNGKey(7), (3, 32, 32))
patch_tokens = backbone.forward_features(sample, inference=True)["x_norm_patchtokens"]  # (16, 32)
grid = np.asarray(patch_tokens).reshape(4, 4, -1)  # (h, w, dim), from feature_metadata's grid_size

rgb = PCAVisualizer(grid, n_samples=1000, n_components=3)(grid)  # (4, 4, 3) in [0, 1]
display = np.clip(np.asarray(sample).transpose(1, 2, 0) * 0.25 + 0.5, 0.0, 1.0)  # (H, W, 3)
plot_image_and_feature_map(display, rgb, "pca.png", map_title="PCA of patch tokens")
```

## Sampling operations

`meristax.vision.ops` holds single-image sampling operations that match their PyTorch counterparts. All compute
coordinates and weights in float32.

| Function                                                                                       | Matches                                                                             |
| ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `roi_align(features, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False)` | `torchvision.ops.roi_align` for one image; `(x1, y1, x2, y2)` boxes                 |
| `grid_sample(features, points)`                                                                | `F.grid_sample`, bilinear, `align_corners=False`, zero padding; points in `[-1, 1]` |
| `resize_bilinear(x, size)`                                                                     | `F.interpolate(mode="bilinear", align_corners=False)`                               |
| `resize_bilinear_antialias(x, size)`                                                           | the same with `antialias=True`                                                      |

```python
from meristax.vision.ops import grid_sample, resize_bilinear, resize_bilinear_antialias, roi_align

feature_map = jr.normal(jr.PRNGKey(6), (8, 16, 16))
boxes = jnp.array([[0.0, 0.0, 8.0, 8.0], [4.0, 2.0, 15.0, 12.0]])
pooled = roi_align(feature_map, boxes, (2, 2), aligned=True)
assert pooled.shape == (2, 8, 2, 2)

points = jnp.array([[0.0, 0.0], [-0.5, 0.5]])  # (x, y)
assert grid_sample(feature_map, points).shape == (2, 8)

assert resize_bilinear(feature_map, (32, 32)).shape == (8, 32, 32)
assert resize_bilinear_antialias(feature_map, (4, 4)).shape == (8, 4, 4)
```

## Next steps

- [Segmentation](segmentation.md): EoMT and PMT heads on these backbones, and mask post-processing.
- [Fine-tuning](finetuning/index.md): linear probes, LoRA and full fine-tuning of these backbones.
- [Export](export.md): ONNX export of feature extraction.
- [Pretrained models](pretrained.md): every identifier, its license and its checksum.
