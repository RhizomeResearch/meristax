# lora qualification

These supplemental checks use the setup in the [guide](../../tutorials/lora.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## 1. Build a backbone and attach a head

```python docs-test:network
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

# DINOv2 is trained at 518 px; dynamic_img_size=True accepts other multiples of the patch size (14).
backbone = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
pretrained_model = mxft.replace_head(backbone, mxft.LinearHead(384, 10, key=jr.PRNGKey(0)))
logits = pretrained_model(jr.normal(jr.PRNGKey(1), (3, 224, 224)), inference=True)  # (10,)
```
