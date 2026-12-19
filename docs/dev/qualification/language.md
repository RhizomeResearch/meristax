# language qualification

These supplemental checks use the setup in the [guide](../../how-to/language.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## `ClipBpeTokenizer` (SAM 3.1)

```python docs-test:network docs-test:requires=tokenizers
import jax

from meristax.language import ClipBpeTokenizer, sam31_text

text_model = sam31_text(pretrained=True)
ids, padding = ClipBpeTokenizer().encode(["a red car", "person"])

features = jax.vmap(text_model)(ids, padding)
print(features.shape)  # (2, 32, 256)
```

## `SentencePieceTokenizer` (TIPS)

```python docs-test:network docs-test:requires=tokenizers
from meristax.language import SentencePieceTokenizer

tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")
ids, padding = tokenizer.encode(["A baby discovering happiness", "A computer"])
print(ids.shape, padding.shape)  # (2, 64) (2, 64)
```

## TIPS text encoders

```python docs-test:network
from meristax.language import tips_vitb14_hr_text

text_encoder = tips_vitb14_hr_text(pretrained=True)
```

## Zero-shot image classification with TIPS

```python docs-test:network docs-test:requires=tokenizers,PIL,matplotlib,sklearn
import jax
import jax.numpy as jnp

import meristax.vision.models as mxvm
from meristax.language import SentencePieceTokenizer, tips_vits14_hr_text
from meristax.utils import PCAVisualizer, normalize, plot_image_and_feature_map
from meristax.vision.io import load_image

image_path = "docs/assets/demo.jpg"
image = load_image(image_path, size=448)
captions = ["A baby discovering happiness", "A computer"]

image_encoder = mxvm.tips_vits14_hr(pretrained=True)
text_encoder = tips_vits14_hr_text(pretrained=True)

tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")
ids, padding = tokenizer.encode(captions, max_length=64)
text_embedding = normalize(
    jax.vmap(lambda i, m: text_encoder(i, m, inference=True))(ids, padding)
)

out = image_encoder.forward_features(image, inference=True)
cls_token = normalize(out["x_norm_cls_token"])
patches = out["x_norm_patchtokens"].reshape(448 // 14, 448 // 14, -1)

probs = jax.nn.softmax((cls_token @ text_embedding.T) / text_encoder.temperature)
best = int(jnp.argmax(probs))
print(f"{captions[best]}: {float(probs[best]):.2%}")

pca = PCAVisualizer(patches)
plot_image_and_feature_map(
    image.transpose(1, 2, 0),
    pca(patches),
    "zero_shot.png",
    "Input Image",
    f"{captions[best]}, prob: {float(probs[best]) * 100:.2f}%",
)
```
