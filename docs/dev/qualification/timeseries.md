# timeseries qualification

These supplemental checks use the setup in the [guide](../../how-to/timeseries.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Forecast with `predict()`

```python docs-test:network
import jax.numpy as jnp

import meristax.timeseries.models as mxtsm

model = mxtsm.t0_alpha(pretrained=True)

history = 10 + jnp.sin(jnp.arange(256, dtype=jnp.float32) * 2 * jnp.pi / 24)
forecast = model.predict(history, horizon=48, quantiles=(0.1, 0.5, 0.9))
print(forecast.quantiles.shape)  # (1, 48, 3)
lower, median, upper = forecast.quantiles[0].T
```
