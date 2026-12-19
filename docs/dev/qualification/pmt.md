# pmt qualification

These supplemental checks use the setup in the [guide](../../how-to/finetuning/pmt.md). Run live examples with the
opt-in test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require
separate qualification.

## Build a model

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
pmt = mxvm.PMT(dinov3, 19, key=jr.PRNGKey(1), backbone_id="dinov3_vits16_pretrain_lvd1689m")
photo = jr.normal(jr.PRNGKey(2), (3, 512, 512))  # use a preprocessed image
pmt_output = pmt(photo, key=jr.PRNGKey(3))
```
