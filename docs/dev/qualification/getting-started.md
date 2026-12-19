# getting-started qualification

These supplemental checks use the setup in the [guide](../../getting-started.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Load Pretrained Weights

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

# DINOv2 is trained at 518 px; dynamic_img_size=True accepts other multiples of the patch size.
model = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
image = jr.normal(jr.PRNGKey(0), (3, 224, 224))  # replace with a normalized image
tokens = model.features(image, inference=True)  # (1 + 4 + 256, 384)
```
