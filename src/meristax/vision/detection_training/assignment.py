"""Sparse, stop-gradient task-aligned matching."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from meristax.vision.detection.boxes import box_area, box_iou, masked_rotated_iou


class DetectionTargets(NamedTuple):
    """Padded instances in input pixels, with optional masks and COCO joints."""

    boxes: jax.Array
    class_ids: jax.Array
    valid: jax.Array
    masks: jax.Array | None = None
    keypoints: jax.Array | None = None
    areas: jax.Array | None = None
    roi_masks: jax.Array | None = None

    @classmethod
    def from_instances(cls, instances):
        """View a packed Xylax instance mapping as targets, preserving batch axes."""
        return cls(
            boxes=instances["boxes"],
            class_ids=instances["class_indices"],
            valid=instances["valid_mask"],
            masks=instances.get("masks"),
            keypoints=instances.get("keypoints"),
            areas=instances.get("areas"),
            roi_masks=instances.get("roi_masks"),
        )


class Assignment(NamedTuple):
    indices: jax.Array
    targets: jax.Array
    valid: jax.Array
    scores: jax.Array
    weights: jax.Array


def probabilistic_iou(a, b):
    """Differentiable Hellinger similarity of Gaussian rectangle models."""

    def covariance(box):
        w, h = jnp.moveaxis(jnp.maximum(box[..., 2:4], 0.001), -1, 0)
        u, v = w * w / 12, h * h / 12
        c, s = jnp.cos(box[..., 4]), jnp.sin(box[..., 4])
        return u * c * c + v * s * s, v * c * c + u * s * s, (u - v) * c * s, u, v

    x, y, z, u, v = covariance(a)
    i, j, k, p, q = covariance(b)
    angle = a[..., 4] - b[..., 4]
    det = jnp.maximum(
        u * v
        + p * q
        + (u * q + v * p) * jnp.cos(angle) ** 2
        + (u * p + v * q) * jnp.sin(angle) ** 2,
        1e-7,
    )
    dx, dy = jnp.moveaxis(a[..., :2] - b[..., :2], -1, 0)
    distance = ((y + j) * dx**2 + (x + i) * dy**2 - 2 * (z + k) * dx * dy) * 0.25 / det
    ratio = det * 0.25 / jnp.maximum(jnp.sqrt(u * v * p * q), 1e-7)
    divergence = distance + 0.5 * jnp.log(jnp.maximum(ratio, 1))
    return 1 - jnp.sqrt(jnp.maximum(1 - jnp.exp(-jnp.clip(divergence, 0, 100)), 1e-7))


def oks(xy, points, area):
    """COCO object keypoint similarity of visible joints."""
    sigma = (
        jnp.array(
            [26, 25, 25, 35, 35, 79, 79, 72, 72, 62, 62, 107, 107, 87, 87, 89, 89]
        )
        / 1000
    )
    visible = points[..., 2] > 0
    dist = ((xy - points[..., :2]) ** 2).sum(-1)
    values = jnp.exp(-dist / (8 * sigma**2 * jnp.maximum(1, area)[..., None]))
    return (values * visible).sum(-1) / jnp.maximum(1, visible.sum(-1))


def assign_targets(
    candidates, targets, *, top_k=10, proxy=None, small_p3_conflict=True
):
    """Retain at most top_k anchors per target and resolve shared anchors once."""
    candidates, targets, proxy = jax.lax.stop_gradient((candidates, targets, proxy))
    boxes, classes = candidates.boxes, candidates.scores
    count = len(targets.boxes)
    if count == 0 or top_k <= 0:
        raise ValueError("Provide at least one padded target slot and positive top_k.")
    n = len(boxes)
    anchors = candidates.centers * candidates.strides
    rotated = boxes.shape[-1] == 5
    fine = candidates.strides[:, 0] == candidates.strides.min()

    def match(i):
        target = targets.boxes[i]
        cls = classes[:, targets.class_ids[i].clip(0, classes.shape[1] - 1)]
        if rotated:
            wh = target[2:4]
            dx, dy = (anchors - target[:2]).T
            c, s = jnp.cos(target[4]), jnp.sin(target[4])
            delta = jnp.stack((c * dx + s * dy, c * dy - s * dx), axis=1)
        else:
            wh = target[2:] - target[:2]
            delta = anchors - (target[:2] + target[2:]) * 0.5

        tiny = (wh < 8).any()
        inside = (jnp.abs(delta) < wh * 0.5).all(-1) & (~tiny | fine)
        expanded = (
            (jnp.abs(delta) < jnp.where(wh < 8, 8, wh * 0.5)).all(-1) & fine & tiny
        )
        eligible = inside | expanded
        nearest = jnp.argmin(jnp.where(fine, (delta**2).sum(-1), jnp.inf))
        eligible = eligible.at[nearest].set(eligible[nearest] | ~eligible.any())
        rescue = (eligible & ~inside).any()
        if rotated:
            exact = masked_rotated_iou(target, boxes, eligible & targets.valid[i])
            prob = probabilistic_iou(boxes, target)
            rank = (exact + prob) * 0.5
            iou = 0.75 * exact + 0.25 * prob
        else:
            rank = iou = box_iou(boxes, target)
        rank = jnp.where(rescue, jnp.maximum(rank, 0.05), rank)
        cls = jnp.where(rescue, jnp.maximum(cls, 0.001), cls)
        metric = jnp.where(eligible & targets.valid[i], jnp.sqrt(cls) * rank**6, 0)
        if targets.masks is not None:
            mask = targets.masks[i]
            x, y = (anchors / 4).astype(jnp.int32).T
            metric *= jnp.where(mask.max() > 0.05, 0.85 + 0.15 * mask[y, x], 1.0)
        if proxy is not None and targets.keypoints is not None:
            points = targets.keypoints[i]
            area = box_area(target) if targets.areas is None else targets.areas[i]
            ids = jax.lax.top_k(metric, min(n, 3 * top_k))[1]
            similarity = oks(proxy[ids], points, area)
            adjusted = (
                jnp.maximum(similarity, 1e-4) / jnp.maximum(rank[ids], 1e-4)
            ) ** 3
            metric = jnp.where(
                (points[:, 2] > 0).any(),
                jnp.zeros_like(metric)
                .at[ids]
                .set(metric[ids] * jnp.clip(adjusted, 1e-4, 16)),
                metric,
            )
        values, ids = jax.lax.top_k(metric, min(n, top_k))
        priority = iou[ids]
        if small_p3_conflict and not rotated:
            priority += jnp.where(
                candidates.strides[ids, 0] == 8, 1e6 / jnp.maximum(1, wh.prod()), 0
            )
        return ids, values, iou[ids], priority, rescue

    ids, values, iou, priority, rescued = jax.lax.map(match, jnp.arange(count))
    priority = jnp.where(values > 0, priority, -1)
    best = jnp.full(n, -1.0).at[ids].max(priority)
    winners = (values > 0) & (priority == best[ids])
    target_ids = jnp.broadcast_to(jnp.arange(count)[:, None], ids.shape)
    owner = jnp.full(n, count).at[ids].min(jnp.where(winners, target_ids, count))
    valid = winners & (owner[ids] == target_ids)
    alignment = jnp.where(valid, values, 0)
    scale = alignment.max(-1, keepdims=True)
    quality = jnp.where(valid, iou, 0).max(-1, keepdims=True)
    scores = alignment / jnp.where(scale > 0, scale, 1) * quality
    weights = jnp.where(valid & rescued[:, None], jnp.maximum(0.05, scores), scores)
    return Assignment(
        *(x.reshape(-1) for x in (ids, target_ids, valid, scores, weights))
    )
