"""JIT-compatible multi-label detection and original-image restoration."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from meristax.vision.ops import grid_sample

from .boxes import box_iou, masked_rotated_iou


def flatten_levels(levels):
    """Concatenate CHW outputs in row-major anchor order as float32."""
    return jnp.concatenate([x.reshape(x.shape[0], -1).T for x in levels]).astype(
        jnp.float32
    )


class Candidates(NamedTuple):
    boxes: jax.Array
    scores: jax.Array
    centers: jax.Array
    strides: jax.Array
    extras: jax.Array | None = None
    quality: jax.Array | None = None
    prototypes: jax.Array | None = None
    visibility: jax.Array | None = None


class Detections(NamedTuple):
    """Padded predictions. Only rows with valid=True describe instances."""

    boxes: jax.Array
    scores: jax.Array
    class_ids: jax.Array
    indices: jax.Array
    valid: jax.Array
    keypoints: jax.Array | None = None
    coefficients: jax.Array | None = None
    prototypes: jax.Array | None = None
    box_scores: jax.Array | None = None

    def compact(self) -> "Detections":
        """Drop padding outside JIT. Shared mask prototypes remain unindexed."""

        instances = self._replace(prototypes=None)
        compact = jax.tree.map(lambda rows: rows[self.valid], instances)
        return compact._replace(prototypes=self.prototypes)


def non_max_suppression(
    boxes, scores, *, confidence=0.25, iou_threshold=0.7, max_detections=300
):
    """Greedy per-class NMS, retaining anchor IDs for auxiliary branches."""
    if max_detections < 1:
        raise ValueError("max_detections must be positive.")
    if (
        boxes.ndim != 2
        or boxes.shape[-1] not in (4, 5)
        or scores.ndim != 2
        or len(scores) != len(boxes)
    ):
        raise ValueError("Expected (N, 4) or (N, 5) boxes and (N, classes) scores.")
    rotated = boxes.shape[-1] == 5
    valid_box = jnp.all(jnp.isfinite(boxes), axis=-1)
    valid_box &= (boxes[:, 2:4] > (1e-3 if rotated else boxes[:, :2])).all(-1)
    keep = (scores > confidence) & jnp.isfinite(scores) & valid_box[:, None]
    k = min(5000 if rotated else 10000, scores.size)
    if k == 0:
        raise ValueError("Expected at least one candidate and class.")
    values, indices = jax.lax.top_k(jnp.where(keep, scores, -jnp.inf).reshape(-1), k)
    anchors, labels = indices // scores.shape[1], indices % scores.shape[1]
    candidates = boxes[anchors]

    def more(state):
        count, active, _ = state
        return (count < max_detections) & active.any()

    def step(state):
        count, active, chosen = state
        i = jnp.argmax(active)
        eligible = active & (labels == labels[i])
        overlaps = (
            masked_rotated_iou(candidates[i], candidates, eligible)
            if rotated
            else box_iou(candidates[i], candidates)
        )
        suppressed = eligible & (overlaps > iou_threshold)
        return (
            count + 1,
            (active & ~suppressed).at[i].set(False),
            chosen.at[count].set(i),
        )

    count, _, chosen = jax.lax.while_loop(
        more, step, (0, jnp.isfinite(values), jnp.zeros(max_detections, jnp.int32))
    )
    valid = jnp.arange(max_detections) < count
    return Detections(
        jnp.where(valid[:, None], candidates[chosen], 0),
        jnp.where(valid, values[chosen], 0),
        jnp.where(valid, labels[chosen], -1),
        jnp.where(valid, anchors[chosen], -1),
        valid,
    )


def restore_predictions(predictions, transform):
    """Map pixel coordinates through inverse letterboxing. Mask data stays compact."""
    boxes = predictions.boxes
    offset = jnp.asarray(transform.padding)
    scale = transform.scale
    bounds = jnp.asarray(transform.original_size)[::-1]
    valid = predictions.valid
    if boxes.shape[-1] == 5:
        boxes = jnp.concatenate(
            ((boxes[:, :2] - offset) / scale, boxes[:, 2:4] / scale, boxes[:, 4:]),
            axis=-1,
        )
    else:
        boxes = jnp.clip((boxes - jnp.tile(offset, 2)) / scale, 0, jnp.tile(bounds, 2))
        valid = valid & (boxes[:, 2:] > boxes[:, :2]).all(-1)
    keypoints = predictions.keypoints
    if keypoints is not None:
        keypoints = keypoints.at[..., :2].set((keypoints[..., :2] - offset) / scale)
    return predictions._replace(boxes=boxes, keypoints=keypoints, valid=valid)


def instance_masks(predictions, transform, *, chunk_size=8):
    """Materialize original-resolution boolean masks from model-space detections."""
    proto, coeff = predictions.prototypes, predictions.coefficients
    if proto is None or coeff is None:
        raise ValueError("Expected instance segmentation predictions.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    h, w = transform.original_size
    if len(coeff) == 0:
        return jnp.zeros((0, h, w), dtype=bool)
    y, x = jnp.indices((h, w), dtype=jnp.float32) + 0.5
    grid = jnp.stack((x, y), -1) * transform.scale + jnp.asarray(transform.padding)
    grid = grid * 2 / jnp.array([proto.shape[2] * 4, proto.shape[1] * 4]) - 1
    restored = restore_predictions(predictions, transform)

    def mask(inputs):
        row, box, valid = inputs
        logits = jnp.einsum("c,chw->hw", row, proto, preferred_element_type=jnp.float32)
        values = grid_sample(logits[None], grid.reshape(-1, 2)).reshape(h, w)
        return (
            valid
            & (values > 0)
            & (x >= box[0])
            & (x <= box[2])
            & (y >= box[1])
            & (y <= box[3])
        )

    return jax.lax.map(
        mask, (coeff, restored.boxes, restored.valid), batch_size=chunk_size
    )
