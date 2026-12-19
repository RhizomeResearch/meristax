# eomt qualification

These supplemental checks use the setup in the [guide](../../how-to/finetuning/eomt.md). Run live examples with the
opt-in test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require
separate qualification.

## Build a model

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
eomt = mxvm.EoMT(dinov3, num_classes=19, num_queries=100, num_blocks=4, key=jr.PRNGKey(1))
photo = jr.normal(jr.PRNGKey(2), (3, 512, 512))  # use a normalized image
eomt_prediction = eomt(photo, key=jr.PRNGKey(3)).final
```
