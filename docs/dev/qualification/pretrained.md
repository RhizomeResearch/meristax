# pretrained qualification

These supplemental checks use the setup in the [guide](../../reference/pretrained.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Load a Checkpoint

```python docs-test:network
import meristax.vision.models as mxvm

backbone = mxvm.dinov2_vits14_reg(pretrained=True)
classifier = mxvm.convnext_atto(pretrained=True)

# Tagged ConvNeXt factories select their checkpoint's architecture and class count.
fcmae_backbone = mxvm.convnextv2_atto_fcmae(pretrained=True)
```

## Load a Checkpoint

```python docs-test:network
import jax
import jax.numpy as jnp

import meristax.vision.models as mxvm

# A 10-class head on the ImageNet backbone; the head keeps its fresh initialization.
classifier = mxvm.convnext_tiny(pretrained=True, num_classes=10, ignore_mismatched_head=True)

# Load straight to bfloat16 on the first device, never holding float32 weights there.
large = mxvm.dinov2_vitl14_reg(pretrained=True, dtype=jnp.bfloat16, device=jax.devices()[0])
```

## Load Weights Without a Factory

```python docs-test:network
import meristax

text_encoder = meristax.from_pretrained("tips_vits14_hr_text")
```
