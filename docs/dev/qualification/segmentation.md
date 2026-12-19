# segmentation qualification

These supplemental checks use the setup in the [guide](../../how-to/segmentation.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## EoMT

```python docs-test:network
import jax.numpy as jnp
import jax.random as jr
import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
eomt = mxvm.EoMT(dinov3, num_classes=19, num_queries=100, num_blocks=4, key=jr.PRNGKey(1))
photo = jnp.zeros((3, 512, 512))  # ImageNet-normalized pixels
eomt_prediction = eomt(photo, key=jr.PRNGKey(2)).final  # masks: (100, 128, 128)
```

## PMT

```python docs-test:network
import equinox as eqx
import jax.random as jr
import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
pmt_dinov3, pmt_state = eqx.nn.make_with_state(mxvm.PMT)(
    dinov3, 19, key=jr.PRNGKey(1), backbone_id="dinov3_vits16_pretrain_lvd1689m"
)
```
