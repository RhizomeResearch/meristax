# Score an embedding gallery

When an image has several valid captions, a diagonal label matrix penalizes some correct matches. Keep an item ID
alongside each embedding and match by ID after filtering padding. The fixture below stands in for the projections of a
[vision model](../how-to/vision.md) and a [text encoder](../how-to/language.md) trained in the same space.

## Normalize both towers

Use a shared width supported by your encoder. The tiny fixture defines a two-dimensional prefix. In a trained model use
the dimensions published for that checkpoint. The last row represents padding.

```python
import jax.numpy as jnp
from meristax.multimodal.models.embeddinggemma2 import truncate_embeddings


def normalize(rows):
    return truncate_embeddings(jnp.array(rows, dtype=jnp.float32), 2, allowed_dims=(2,))


images = normalize([[0, 3], [4, 0]])
image_ids = jnp.array([41, 52])
captions = normalize([[2, 0], [0, 1], [1, 3], [0, 0]])
caption_ids = jnp.array([52, 41, 41, -1])
scores = images @ captions.T
assert jnp.isfinite(scores).all()
```

## Count hits in both directions

Exclude invalid candidates before ranking. Exclude invalid queries from the denominator. The first caption describes the
second image. Both the second and third captions describe the first image.

```python
def recall_at_one(matrix, query_ids, gallery_ids):
    best = jnp.argmax(jnp.where(gallery_ids >= 0, matrix, -jnp.inf), axis=1)
    valid = query_ids >= 0
    return ((query_ids == gallery_ids[best]) & valid).sum() / valid.sum()


assert recall_at_one(scores, image_ids, caption_ids) == 1
assert recall_at_one(scores.T, caption_ids, image_ids) == 1
assert recall_at_one(scores, image_ids[::-1], caption_ids) == 0
```

A successful fixture validates the metric. A trained model also needs held-out queries. When quantizing only the query
encoder, keep the gallery unchanged and record its checkpoint revision, preprocessing and normalization. Compare against
a second run with a rebuilt gallery to distinguish encoder drift from lost retrieval quality.

See the [quantized retrieval experiment](../research/quantized-recovery.md#check-a-frozen-retrieval-index) for teacher
targets, repeated identities and low-precision tables.
