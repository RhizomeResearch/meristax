# sam3 qualification

These supplemental checks use the setup in the [guide](../../how-to/sam3.md). Run live examples with the opt-in test
documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## GPU checks

With the [reference cache](../testing.md) populated, run the full-weight image and video suite, the small reference
model and the attention checks separately. The attention tests exercise both cuDNN and XLA.

```bash
export JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export MERISTAX_REQUIRE_REFERENCE_CACHE=1
python -m pytest -o addopts="" -q tests/vision/test_sam3_reference.py
python -m pytest -o addopts="" -q tests/vision/test_sam3_tiny_reference.py
python -m pytest -o addopts="" -q tests/core/test_attention.py tests/vision/test_sam3.py \
  tests/vision/test_sam3_tracker.py -k 'cudnn or packed_cross_attention'
```

On an H100 80 GB with JAX 0.11.2 and CUDA 13, all seven full-weight checks, 25 small reference checks and 11 attention
checks passed. The full-weight checks include FP32 and bfloat16 detections plus checks on video tracking decisions and
masks.

## Finding every instance of a concept

```python docs-test:network docs-test:requires=PIL,tokenizers
import equinox as eqx
import jax.numpy as jnp
from meristax.language import ClipBpeTokenizer, sam31_text
from meristax.vision.models.sam3 import decode_concepts, encode_concept, sam31_multiplex

vision = sam31_multiplex(pretrained=True, dtype=jnp.bfloat16)
text = sam31_text(pretrained=True, dtype=jnp.bfloat16)
image = image.astype(jnp.bfloat16)
tokenizer = ClipBpeTokenizer()

prompt = encode_concept(text, tokenizer, "yellow school bus")
features = eqx.filter_jit(vision.encode_image)(image)
output = eqx.filter_jit(vision.detect)(features, prompt)
detections = decode_concepts(output, output_size=output_size, threshold=0.5)

for index in range(int(detections.keep.sum())):
    mask = detections.masks[index]  # boolean, at output_size
    box = detections.boxes[index]  # pixels, x1 y1 x2 y2
    score = detections.scores[index]
```

## Box exemplars

```python docs-test:network docs-test:requires=PIL,tokenizers
prompt = encode_concept(
    text,
    tokenizer,
    boxes=jnp.array([[120.0, 80.0, 320.0, 260.0]], jnp.float32),
    source_size=output_size,
)
output = eqx.filter_jit(vision.detect)(features, prompt)
```

## Clicking on an object

```python docs-test:network docs-test:requires=PIL,tokenizers
from meristax.vision.models.sam3 import InteractivePrompt
from meristax.vision.ops import resize_bilinear

features = eqx.filter_jit(vision.encode_image)(image)
prompt = InteractivePrompt.create(
    points=jnp.array([[320.0, 180.0]], jnp.float32),
    source_size=output_size,
)
output = eqx.filter_jit(vision.predict_interactive)(features, prompt)

logits = output.mask_logits[output.selected]  # 288 x 288
mask = resize_bilinear(logits, output_size) > 0.0
```

## Video

```python docs-test:skip
from meristax.core.layers.attention import with_attention_implementation
from meristax.vision.models.sam3.video import Sam3VideoTracker

vision = with_attention_implementation(vision, "cudnn")

# `frames` are [3, 1008, 1008] arrays, preprocessed as above.
num_frames = len(frames)
tracker = Sam3VideoTracker(
    vision, num_frames=num_frames, source_size=output_size, max_objects=16
)
tracker.set_prompt(encode_concept(text, tokenizer, "yellow school bus"))

predictions = []
for frame in frames:
    predictions += tracker.push_frame(frame)
predictions += tracker.finish()

for prediction in predictions:
    prediction.frame_index, prediction.object_ids, prediction.masks, prediction.boxes
```

## Video

```python docs-test:skip
tracker.remove_object(object_id=3)
```

## Video

```python docs-test:skip
track = tracker.add_object(
    frame_index=40,
    frame=frames[40],
    points=jnp.array([[504.0, 504.0], [200.0, 200.0]], jnp.float32),
    labels=jnp.array([1, 0], jnp.int32),
)
track.first_prediction  # the object on frame 40
next_prediction = track.push(frames[41])  # the object on the next frame
```

## Tracking a film clip

```python docs-test:skip
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from meristax.core.layers.attention import with_attention_implementation
from meristax.language import ClipBpeTokenizer, sam31_text
from meristax.vision.models.sam3 import encode_concept, sam31_multiplex
from meristax.vision.models.sam3.video import Sam3VideoTracker
from PIL import Image

vision = sam31_multiplex(pretrained=True, dtype=jnp.bfloat16)
vision = with_attention_implementation(vision, "cudnn")
text = sam31_text(pretrained=True, dtype=jnp.bfloat16)

images = [Image.open(p).convert("RGB") for p in sorted(Path("frames").glob("*.png"))]
tracker = Sam3VideoTracker(
    vision,
    num_frames=len(images),
    source_size=(images[0].height, images[0].width),
)
tracker.set_prompt(encode_concept(text, ClipBpeTokenizer(), "person"))

predictions = []
for image in images:
    pixels = jnp.asarray(image.resize((1008, 1008)), jnp.float32) / 255.0
    frame = jnp.moveaxis((pixels - 0.5) / 0.5, -1, 0).astype(jnp.bfloat16)
    predictions += tracker.push_frame(frame)
predictions += tracker.finish()

Path("overlays").mkdir(exist_ok=True)
colors = np.array([[255, 64, 96], [64, 200, 255], [255, 200, 64], [120, 255, 120]])
for prediction, image in zip(predictions, images, strict=True):
    canvas = np.array(image)
    for object_id, mask in zip(prediction.object_ids, prediction.masks, strict=True):
        canvas[mask] = 0.45 * canvas[mask] + 0.55 * colors[object_id % len(colors)]
    Image.fromarray(canvas).save(f"overlays/{prediction.frame_index:04d}.png")
```
