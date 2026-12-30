# Object detection with LibreYOLO26

Use the factory for the task and size you need. For example, `mxvm.libreyolo26_n(pretrained=True)` loads the smallest
COCO detector. All [30 checkpoints](../reference/pretrained.md#libreyolo26) have a standard Meristax factory. Replace
`n` with `s`, `m`, `l` or `xl` for the larger versions.

| Factory                | Training labels | Input size | Output of `predict`                                 |
| ---------------------- | --------------- | ---------- | --------------------------------------------------- |
| `libreyolo26_n`        | COCO            | 640        | Pixel boxes in xyxy order                           |
| `libreyolo26_n_obj365` | Objects365      | 640        | Pixel boxes in xyxy order                           |
| `libreyolo26_n_seg`    | COCO instances  | 640        | Boxes, mask coefficients and shared prototypes      |
| `libreyolo26_n_pose`   | COCO people     | 640        | Boxes and 17 (x, y, visibility probability) joints  |
| `libreyolo26_n_obb`    | DOTA            | 1024       | Center x, center y, width, height, angle in radians |
| `libreyolo26_n_cls`    | ImageNet        | 224        | Class probabilities                                 |

## Run on your own image

Install `meristax[extras]` for Pillow. From a checkout, the [prediction example](../../examples/libreyolo26.py)
downloads the pinned checkpoint, verifies the files, prints labels and scores, and maps coordinates back to your image.
Pass `--model` with any factory name. Run `python examples/libreyolo26.py` without an image to list the variants
offline.

```bash
python examples/libreyolo26.py photo.jpg
python examples/libreyolo26.py photo.jpg --model libreyolo26_s_seg --masks masks.npy
python examples/libreyolo26.py person.jpg --model libreyolo26_m_pose
python examples/libreyolo26.py aerial.png --model libreyolo26_l_obb --confidence 0.4
python examples/libreyolo26.py photo.jpg --model libreyolo26_xl_cls
```

This example traces the prediction shapes offline with a fresh model. It letterboxes a rectangular image to 64 × 64. For
real inputs, use the same variant name for the pretrained factory and `mxv.get_image_preprocessing_spec(variant)`. The
resolver works in a host worker without loading weights.

```python
from dataclasses import replace

import equinox as eqx
import jax
import numpy as np
import meristax.vision as mxv
import meristax.vision.models as mxvm
from meristax.vision.detection import restore_predictions

rgb = np.zeros((40, 64, 3), dtype=np.uint8)
spec = mxv.get_image_preprocessing_spec("libreyolo26_n_pose")
pixels, transform = replace(spec, size=64).preprocess(rgb)


@eqx.filter_jit
def predict(model, pixels):
    return model.predict(pixels, max_detections=8)


def run(model, pixels, transform):
    predictions = predict(model, pixels)
    return restore_predictions(predictions, transform)


result = eqx.filter_eval_shape(
    lambda: run(mxvm.libreyolo26_n_pose(key=jax.random.key(42)), pixels, transform)
)
assert result.boxes.shape == (8, 4)
assert result.keypoints.shape == (8, 17, 3)
```

Preprocessing accepts an HWC RGB uint8 array or RGB Pillow image. It returns CHW float pixels and the original size,
scale and padding. For dense models, `transform.original_size` is `(height, width)` and `transform.padding` is
`(left, top)`. Letterboxing resizes proportionally, pads with 114 and divides by 255. Classification uses Pillow for
bicubic resize and center crop, then applies ImageNet normalization. The host preprocessing module imports no JAX. Input
dimensions for the model must be multiples of 32. Use `jax.vmap` for batching.

For dense predictions, `result.valid` selects the real rows. Keep this mask inside compiled code. Outside JIT,
`result.compact()` drops padding. Look up `model.class_names[class_id]` only for valid rows. For segmentation, pass
`predictions.compact()` and `transform` to `meristax.vision.detection.instance_masks` **before** restoring boxes. This
materializes the retained masks at the original resolution. The optional `chunk_size` bounds intermediate storage.
Restoring boxes can invalidate rows that lie entirely in the padding. Use the restored `valid` mask to filter both boxes
and masks.

## Prepare batches with Xylax

On Python 3.12 or 3.13, install the matching Xylax checkout with its `vision` extra for a batched pipeline. The
[inference example](../../examples/libreyolo26.py) and [training example](../../examples/training/libreyolo26.py) both
accept `--xylax` for all six configurations.

```bash
python examples/libreyolo26.py photo.jpg --model libreyolo26_n_seg --xylax
python examples/training/libreyolo26.py --task pose --pretrained --update-stats --xylax
```

Pass `spec.to_dict()` to `xylax.vision.from_image_preprocessing_spec`. It returns an ordinary Xylax pipeline
specification. Keep the loader alive across batches. Feed `batch["image"]` directly to a vmapped model. For inference,
set `labeled=False`. Use `ImageTransform.from_geometry` on each dense evaluation record before restoring predictions.
Classification returns probabilities directly.

For training, supply decoded RGB with an integer `label` for classification or an `instances` mapping for dense tasks.
Use original image pixels for boxes and joints, full-resolution overlapping masks and radians for rotated boxes. Provide
`class_values` in checkpoint order for sparse dataset IDs. Set `max_instances` to fit the dataset. Xylax applies a
shared transform and returns a fixed capacity batch. Pass `DetectionTargets.from_instances(batch["instances"])` to the
training step. This uses contiguous class indices and the instance validity mask. Account for the loader's separate
`padding_mask` when retaining a partial batch.

## Choose a forward endpoint

- `model(x)` returns raw multi-scale heads or classification logits. Use it when training.
- `model.decode(raw)` returns unsuppressed candidates in input pixels, or class probabilities.
- `model.postprocess(candidates)` runs class-aware non-maximum suppression (NMS) for dense tasks. It applies the
  checkpoint's quality correction before NMS for rotated boxes and after NMS for masks and poses. For the latter two
  tasks `box_scores` holds the scores used by NMS.
- `model.predict(x)` combines these calls for a stateless model. Dense tasks default to `confidence=0.25`,
  `iou_threshold=0.7` and `max_detections=300`. Oriented boxes use `iou_threshold=0.45` and `max_detections=1000`. Keep
  `max_detections` static. Pass thresholds as scalar arrays to change them without recompiling.
- `model.features(x)` returns the stride-32 map. `model.intermediate_features(x)` returns the four HGNetV2 maps at
  strides 4, 8, 16 and 32. Pass `checkpoint=True` to recompute backbone stages during backpropagation.

### Reuse the feature pyramid

`CSPPAFPN` fuses three CHW maps, each half the previous resolution, and returns a tuple in the same order. You can take
the maps from a custom backbone. For a backbone that emits a single feature map, `FeaturePyramid` produces the three
scales at 4×, 2× and 1× the input resolution.

```python
from meristax.vision.layers import CSPPAFPN, FeaturePyramid


def build_pyramid(x, key):
    pyramid_key, neck_key = jax.random.split(key)
    pyramid = FeaturePyramid(in_channels=64, out_channels=32, key=pyramid_key)
    neck = CSPPAFPN(
        in_channels=(32, 32, 32),
        out_channels=(32, 64, 128),
        depth=1,
        pan_attention=True,
        key=neck_key,
    )
    return neck(pyramid(x))


levels = eqx.filter_eval_shape(build_pyramid, np.zeros((64, 8, 12), np.float32), jax.random.key(42))
assert [level.shape for level in levels] == [(32, 32, 48), (64, 16, 24), (128, 8, 12)]
```

You can also use `CSPStage`, `SPPF`, `SeparableConv`, `PartialAttention` and `SkeletonAttention` independently. For
stateful training, create one `BatchNormCall(state, inference=False)` inside your forward function, pass it to the
BatchNorm blocks and return its updated `state` with the outputs.

<a id="libreyolo26-training"></a>

## Fine-tune a task head

The [training example](../../examples/training/libreyolo26.py) uses a two-image synthetic batch, a Meristax head
training plan and an Auxinax AdamW update. Install Auxinax 3 alongside Meristax. Omit `--pretrained` for random
initialization. The `obj365` task uses the detection objective.

```bash
python examples/training/libreyolo26.py --pretrained --task det
python examples/training/libreyolo26.py --pretrained --task obj365
python examples/training/libreyolo26.py --pretrained --task seg --update-stats
python examples/training/libreyolo26.py --pretrained --task pose
python examples/training/libreyolo26.py --pretrained --task obb
python examples/training/libreyolo26.py --pretrained --task cls
```

To change the class count, pass `num_classes=3, ignore_mismatched_head=True` to a pretrained factory. Only mismatched
head tensors are initialized afresh. `model.class_names` returns `None` when the count differs from the preset. Supply
your own ordered labels whenever the classes change, even if the count stays the same. For full fine-tuning, change the
example's `TrainableSpec` to `mode="full"`.

### Prepare targets

Pass a scalar integer class ID for classification. For the other tasks, build one
`meristax.vision.detection_training.DetectionTargets` per example. Use the same letterbox transform for images and
targets. Pad to a fixed number of instances M with at least one slot. Set `valid=False` for padding, including every
slot in a background-only image.

| Field                | Shape            | Meaning                                                                               |
| -------------------- | ---------------- | ------------------------------------------------------------------------------------- |
| `boxes`              | (M, 4) or (M, 5) | Input pixels in the task's box format                                                 |
| `class_ids`, `valid` | (M,)             | Zero-based integer labels, boolean validity                                           |
| `masks`              | (M, H/4, W/4)    | Segmentation masks in [0, 1]                                                          |
| `roi_masks`          | (M, 64, 64)      | Optional full-detail masks over a 1.125× expanded box, sampled from `masks` if absent |
| `keypoints`          | (M, 17, 3)       | COCO pose joints with positive visibility for annotated points                        |
| `areas`              | (M,)             | Optional pose areas in squared input pixels, defaulting to box area                   |

### Compute the loss

Import `detection_loss` and `reduce_detection_losses` from `meristax.vision.detection_training`. Inside the gradient
function, call `raw = model(x, inference=False, key=key)` to include the training-only auxiliary predictions, then
`loss = detection_loss(model, raw, target)`. Inspect `loss.terms` for individual components. For a batch, map the
forward pass and loss together, then use `reduce_detection_losses(losses).total` to normalize each term over the entire
batch. Passing `axis_name` also sums the numerators and denominators across replicas.

Every task includes `classification`. For `cls`, this is cross-entropy with `label_smoothing=0.1` by default. Dense
tasks use binary cross-entropy and include the following additional terms.

| Task            | Additional keys in `loss.terms`                                                       |
| --------------- | ------------------------------------------------------------------------------------- |
| `det`, `obj365` | `box`, `distance`                                                                     |
| `seg`           | `box`, `distance`, `mask`, `mask_roi`, `mask_iou`, `semantic`, `semantic_dice`        |
| `pose`          | `box`, `distance`, `proxy`, `keypoints`, `likelihood`, `visibility`, `oks`, `heatmap` |
| `obb`           | `box`, `rotated_iou`                                                                  |

### Update BatchNorm statistics

Factories store BatchNorm running statistics as buffers. This works for inference and for fine-tuning with fixed
statistics. To update them, use the helpers in `meristax.vision.layers` as in the training example.

1. Call `model, state = with_batch_norm_state(model)` before building the plan. Use `model_state=state` and
   `state_policy=mxt.StatePolicy(training="external")` with `meristax.training` imported as `mxt`.
1. Inside `jax.vmap` with `axis_name="batch"`, pass the same state to each example. Call
   `raw, updated = model(x, state, inference=False, key=key)` followed by
   `loss, updated = detection_loss(model, raw, target, state=updated)`. The pose decoder updates its own statistics
   during the loss. Return `(loss, updated)` with `out_axes=(0, None)` and carry that state to the next step.
1. Call `model = freeze_batch_norm(model, state)` before `predict` or saving in the factory's checkpoint layout. For
   deployment, `fuse_batch_norm(model)` optionally folds the frozen convolution blocks. Keep the unfused model for later
   training.
