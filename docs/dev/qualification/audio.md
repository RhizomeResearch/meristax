# audio qualification

These supplemental checks use the setup in the [guide](../../how-to/audio.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Classify a clip end to end

```python docs-test:network
import jax
import numpy as np

import meristax.audio.models as mxam
from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform

variant = "ast_base_patch16_audioset_10_10_0_4593"
spec = get_ast_preprocessing_spec(variant)
rate = 48_000
waveform = (0.3 * np.sin(2 * np.pi * 440.0 * np.arange(rate) / rate)).astype(np.float32)
x = preprocess_ast_waveform(waveform, rate, spec=spec)  # (1024, 128)

model = mxam.ast_base_patch16_audioset_10_10_0_4593(pretrained=True)
logits = model(x, inference=True)  # (527,)
top5 = jax.numpy.argsort(logits)[::-1][:5]
print(top5.tolist())  # AudioSet class indices; see upstream id2label
```

## Classify a clip end to end

```python docs-test:network
import jax.numpy as jnp

import meristax.audio.models as mxam

model = mxam.ast_base_patch16_speechcommands_v2_10_10_0_9812(pretrained=True)
x = jnp.zeros((128, 128))  # (time, frequency), already normalized

logits = model(x, inference=True)  # (35,)
features = model.forward_features(x, inference=True)
print(features["x_norm_cls_token"].shape)  # (768,)
```
