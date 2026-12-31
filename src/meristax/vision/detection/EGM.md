# meristax.vision.detection

## Overview

Dense candidate geometry, greedy class-aware selection and inverse image transforms. No model or optimizer dependency.

## Interface

- `cell_centers` and the signed distance transforms in `boxes.py` use row-major cells and continuous image edges.
  Strides broadcast as (N, 1). Rotated boxes use center x, center y, width, height and angle in radians.
- `flatten_levels` concatenates CHW predictions in row-major anchor order and returns float32 rows. `Candidates` carries
  dense class probabilities. `non_max_suppression` returns a padded `Detections` PyTree with source anchor indices for
  auxiliary predictions. The same anchor can survive for several classes.
- `restore_predictions` accepts a single model-space prediction and an `ImageTransform`. `instance_masks` takes
  model-space boxes and shared stride-4 prototypes. Use `Detections.compact()` outside transforms before materializing
  variable-length original-resolution masks. It filters all instance fields together and preserves the shared
  prototypes.

## Invariants

NMS capacity is static. Thresholds can be traced. The initial candidate limits are 10,000 axis-aligned or 5,000 rotated
class-anchor pairs. Use `valid` before indexing. Rotated IoU clips intersections in a local coordinate frame.
`masked_rotated_iou` processes active pairs in groups of 32 for matching and selection.

## Verification

- `devenv shell -- uv run pytest tests/vision/test_detection.py tests/vision/test_libreyolo26.py -n 0 -q`
