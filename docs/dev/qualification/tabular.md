# tabular qualification

These supplemental checks use the setup in the [guide](../../how-to/tabular.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Pretrained checkpoints

```python docs-test:network
import jax
import jax.numpy as jnp

import meristax.tabular.models as mxtm

model = mxtm.tabpfn_v3_classifier_default(pretrained=True)

x = jax.random.normal(jax.random.PRNGKey(0), (12, 5))  # (rows, columns)
y = jnp.array([0, 1, 0, 1, 0, 1, 0, 1])  # labels of the 8 training rows
n_train = 8

predict = jax.jit(
    lambda x, y, n_train: model(x, y, n_train, inference=True),
    static_argnums=2,
)
log_probs = predict(x, y, n_train)  # (4, 160)
probs = jax.nn.softmax(log_probs[:, :2], axis=-1)

regressor = mxtm.tabpfn_v3_regressor_default(pretrained=True)
bucket_logits = regressor(x, jnp.linspace(-1.0, 1.0, n_train), n_train, inference=True)  # standardize real targets
print(bucket_logits.shape)  # (4, 5000)
```
