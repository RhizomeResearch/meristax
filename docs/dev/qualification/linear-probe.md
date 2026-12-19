# linear-probe qualification

These supplemental checks use the setup in the [guide](../../how-to/finetuning/linear-probe.md). Run live examples with
the opt-in test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require
separate qualification.

## Pretrained backbones

```python docs-test:network
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

backbone = mxvm.dinov2_vits14_reg(pretrained=True)
probe = mxft.make_linear_probe(
    backbone,
    in_features=backbone.dim,
    out_features=10,
    key=jr.PRNGKey(0),
    feature_spec=mxft.FeatureSpec("forward_features", "BNC", "cls", None),
)
logits = probe(jr.normal(jr.PRNGKey(1), (3, 518, 518)))  # normalized RGB image
plan = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))
```
