# vision qualification

These supplemental checks use the setup in the [guide](../../how-to/vision.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Vision Transformer families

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

## SigLIP2 patch tokens

```python docs-test:network
import jax
import jax.numpy as jnp
import meristax.vision.models as mxvm

model = mxvm.siglip2_vitb16_256(pretrained=True)
image = jnp.zeros((3, 256, 256))  # SigLIP2 expects pixels scaled to [-1, 1]
patch_tokens = jax.vmap(model.norm)(model.features(image, inference=True))  # (256, 768)
```

## Loading datasets with Hugging Face `datasets`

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

## DINOv3 ConvNeXt features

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
