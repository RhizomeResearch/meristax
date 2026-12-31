# meristax.vision.detection_training

## Overview

Native losses and sparse task-aligned matching for dense vision heads.

## Interface

- `DetectionTargets` uses input pixel boxes, integer labels, a boolean validity mask and optional instance annotations.
  `DetectionTargets.from_instances` consumes Xylax arrays directly, using `class_indices` and `valid_mask`. Keep at
  least one padded slot even for empty images. `assign_targets` returns sparse positive indices and weights.
- `detection_loss(model, raw, targets)` returns a `DetectionLoss`. Classification accepts a scalar class ID. Supplying
  `state` returns the loss and updated state. Box losses apply to all dense tasks. Pose decoding and instance mask
  sampling run only at matched anchor positions.
- `DetectionLoss.terms` holds each weighted `LossTerm(numerator, denominator)`. `reduce_detection_losses` sums both
  fields over the mapped batch and optionally across replicas via `lax.psum`. Each term divides its numerator by
  `max(1, denominator)`. `DetectionLoss.total` sums the normalized values.

## Invariants

Treat assignment as a stopped-gradient decision. Bound storage by target count times top-k and one dense image.
Accumulate objectives in float32. Never create an anchor-by-class one-hot target tensor. Use training-mode outputs to
retain mask and pose auxiliary branches. Map forward and loss together for stateful training.

## Verification

- `devenv shell -- uv run pytest tests/vision/test_libreyolo26.py tests/test_examples.py -k libreyolo26 -n 0 -q`
