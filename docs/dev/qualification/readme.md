# README qualification

These supplemental checks use the setup in the [guide](../../../README.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Quickstart

```python docs-test:network
import jax.random as jr
import meristax.vision.models as mxvm

dinov2 = mxvm.dinov2_vits14_reg(pretrained=True)
image = jr.normal(jr.key(0), (3, 518, 518))  # use a normalized RGB image
features = dinov2.forward_features(image, inference=True)
cls_token = features["x_norm_cls_token"]  # (384,)
patch_tokens = features["x_norm_patchtokens"]  # (1369, 384)
```

## Quickstart

```python docs-test:network
import jax.numpy as jnp
import meristax

backbone = meristax.from_pretrained("dinov3_vits16_pretrain_lvd1689m", dtype=jnp.bfloat16)
text_encoder = meristax.from_pretrained("RhizomeResearch/tips-vits14-hr", subfolder="text")
```

## Quickstart

```python docs-test:network
import equinox as eqx
import lignax
import meristax.quantize as mxq

forward = eqx.filter_jit(lambda m, images: jax.vmap(lambda x: m(x, inference=True))(images))
images = jr.normal(jr.key(0), (32, 3, 518, 518))  # use about 128 real images
batches = [(images[i : i + 8],) for i in range(0, 32, 8)]
w4_model, report = mxq.quantize_ptq(dinov2, forward, batches, weights=lignax.presets.w4_per_channel)
print(report.summary())


@eqx.filter_jit
def embed(model, images):
    return mxq.call_resolved(model, lambda m: forward(m, images))


embeddings = embed(w4_model, images[:4])
```
