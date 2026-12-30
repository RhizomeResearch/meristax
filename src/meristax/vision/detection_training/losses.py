"""Losses over one image. Reduce sufficient statistics before normalizing."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.vision.detection import flatten_levels
from meristax.vision.detection.boxes import box_area, distances_from_boxes, rotated_iou
from meristax.vision.layers.batch_norm import BatchNormCall
from meristax.vision.ops import grid_sample

from .assignment import assign_targets, oks, probabilistic_iou


class LossTerm(NamedTuple):
    numerator: jax.Array
    denominator: jax.Array

    @property
    def value(self):
        return self.numerator / jnp.maximum(1, self.denominator)


class DetectionLoss(NamedTuple):
    """Weighted components, with independent normalization per term."""

    terms: dict[str, LossTerm]

    @property
    def total(self):
        return sum(t.value for t in self.terms.values())


def reduce_detection_losses(result, *, axis=0, axis_name=None):
    """Sum a vmapped result locally and optionally across named replica axes."""

    def reduce(x):
        if axis is not None:
            x = x.sum(axis)
        return x if axis_name is None else jax.lax.psum(x, axis_name)

    return jax.tree.map(reduce, result)


def _bce(logits, target):
    return jax.nn.softplus(logits) - logits * target


def _weighted(values, weights, gain=1.0):
    return LossTerm(gain * (values * weights).sum(), weights.sum())


def complete_iou(a, b):
    """Complete IoU for aligned xyxy boxes with detached aspect penalty weight."""
    eps = 1e-7
    u = jnp.maximum(a[..., 2:] - a[..., :2], eps)
    v = jnp.maximum(b[..., 2:] - b[..., :2], eps)
    wh = jnp.minimum(a[..., 2:], b[..., 2:]) - jnp.maximum(a[..., :2], b[..., :2])
    inter = jnp.maximum(wh, 0).prod(-1)
    iou = inter / (u.prod(-1) + v.prod(-1) - inter + eps)
    span = jnp.maximum(a[..., 2:], b[..., 2:]) - jnp.minimum(a[..., :2], b[..., :2])
    delta = (a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) * 0.5
    distance = (delta**2).sum(-1) / ((span**2).sum(-1) + eps)
    aspect = (
        2
        / jnp.pi
        * (jnp.arctan(u[..., 0] / u[..., 1]) - jnp.arctan(v[..., 0] / v[..., 1]))
    ) ** 2
    return (
        iou
        - distance
        - aspect * jax.lax.stop_gradient(aspect / (1 - iou + aspect + eps))
    )


def _box_losses(raw, candidates, targets, match, *, rotated):
    ids = match.indices
    a, b = candidates.boxes[ids], targets.boxes[match.targets]
    if rotated:
        aspect = jnp.log(jnp.maximum(b[:, 2], 0.001) / jnp.maximum(b[:, 3], 0.001))
        angle = jnp.sin(2 * (a[:, 4] - b[:, 4])) ** 2 * jnp.exp(-(aspect**2) / 9)
        uv = candidates.extras[ids]
        length = jnp.sqrt((uv**2).sum(-1) + 1e-8)
        penalty = 0.15 * angle + 0.005 * (length - 1) ** 2
        box = _weighted(1 - probabilistic_iou(a, b) + penalty, match.weights, 7.5)
        quality = jax.lax.stop_gradient(rotated_iou(a, b))
        iou = _weighted(
            _bce(flatten_levels(raw.quality)[ids, 0], quality), match.weights
        )
        return {"box": box, "rotated_iou": iou}

    stride = candidates.strides[ids]
    box = _weighted(1 - complete_iou(a / stride, b / stride), match.weights, 7.5)
    reg = distances_from_boxes(b, candidates.centers[ids], stride)
    distance = _weighted(
        jnp.abs(flatten_levels(raw.distances)[ids] - reg).mean(-1),
        match.weights,
        0.75,
    )
    return {"box": box, "distance": distance}


def _instance_dice(mask, prob):
    return 1 - (2 * (mask * prob).sum() + 1) / (mask.sum() + prob.sum() + 1)


def _roi_points(box, shape):
    """Sample a 64 by 64 grid over the expanded box in stride-4 mask coordinates."""
    l, t, r, b = box
    h, w = shape
    gy, gx = (jnp.indices((64, 64)) + 0.5) / 64 - 0.5
    grid = jnp.stack(
        (
            (r + l) * 0.5 + gx * jnp.maximum(1.0, (r - l) * 1.125),
            (t + b) * 0.5 + gy * jnp.maximum(1.0, (b - t) * 1.125),
        ),
        -1,
    )
    return grid.reshape(-1, 2) / jnp.array([2 * w, 2 * h]) - 1


def _boundary_loss(roi, label):
    high = jax.lax.reduce_window(label, -jnp.inf, jax.lax.max, (3, 3), (1, 1), "SAME")
    low = jax.lax.reduce_window(label, jnp.inf, jax.lax.min, (3, 3), (1, 1), "SAME")
    weight = 1 + 1.5 * (high - low)
    dice = _instance_dice(label, jax.nn.sigmoid(roi))
    return (_bce(roi, label) * weight).sum() / weight.sum() + 0.5 * dice


def _mask_losses(raw, targets, assignment):
    if targets.masks is None or raw.auxiliary is None:
        raise ValueError(
            "Segmentation needs stride-4 masks and training-mode predictions."
        )
    proto = raw.prototypes.astype(jnp.float32)
    h, w = proto.shape[-2:]
    if targets.masks.shape[1:] != (h, w):
        raise ValueError("Masks must be stride-4 arrays.")
    if targets.roi_masks is not None and targets.roi_masks.shape != (
        len(targets.boxes),
        64,
        64,
    ):
        raise ValueError("Expected (instances, 64, 64) region masks.")
    y, x = jnp.indices((h, w)) + 0.5
    coeff = flatten_levels(raw.extras)
    q = flatten_levels(raw.quality)

    def instance(pair):
        a, i = pair
        gt = targets.masks[i]
        pred = jnp.einsum("c,chw->hw", coeff[a], proto)
        l, t, r, b = targets.boxes[i]
        inside = (
            (x >= jnp.floor(l / 4))
            & (x <= jnp.ceil(r / 4))
            & (y >= jnp.floor(t / 4))
            & (y <= jnp.ceil(b / 4))
        )
        prob = jax.nn.sigmoid(pred) * inside
        mask = gt * inside
        dice = _instance_dice(mask, prob)
        bce = (_bce(pred, gt) * inside).sum() / jnp.maximum(inside.sum(), 1)
        loss = bce + 0.5 * dice
        binary = (pred > 0) & inside
        truth = mask > 0.5
        iou = (binary & truth).sum() / jnp.maximum((binary | truth).sum(), 1)
        points = _roi_points((l, t, r, b), pred.shape)
        roi = grid_sample(pred[None], points).reshape(64, 64)
        if targets.roi_masks is None:
            label = grid_sample(gt[None].astype(jnp.float32), points).reshape(64, 64)
        else:
            label = targets.roi_masks[i].astype(jnp.float32)
        label = jax.lax.stop_gradient(label)
        roi_loss = _boundary_loss(roi, label)
        return loss, roi_loss, _bce(q[a, 0], iou), mask.sum() > 0.01, label.sum() > 0.25

    loss, roi_loss, quality, valid, valid_roi = jax.lax.map(
        jax.checkpoint(instance),
        (assignment.indices, assignment.targets),
        batch_size=min(8, len(assignment.indices)),
    )
    weights = assignment.weights * valid
    aux = raw.auxiliary.astype(jnp.float32)
    masks = targets.masks.reshape(-1, h // 2, 2, w // 2, 2).max((2, 4))
    sem = (
        jnp.zeros_like(aux)
        .at[targets.class_ids]
        .max(masks * targets.valid[:, None, None])
    )
    probs = jax.nn.sigmoid(aux)
    dice = 1 - (2 * (sem * probs).sum((1, 2)) + 1) / ((sem + probs).sum((1, 2)) + 1)
    present = sem.sum((1, 2)) > 0.5
    return {
        "mask": _weighted(loss, weights, 7.5),
        "mask_roi": _weighted(roi_loss, assignment.weights * valid_roi, 7.5 * 0.8),
        "mask_iou": _weighted(quality, weights),
        "semantic": LossTerm(0.25 * _bce(aux, sem).mean(), jnp.array(1.0)),
        "semantic_dice": _weighted(dice, present, 0.25),
    }


def _heatmap(logits, points, valid, areas):
    joints, h, w = logits.shape
    visible = (points[..., 2] > 0) & valid[:, None]
    px, py = jnp.moveaxis(points[..., :2] / 8 - 0.5, -1, 0)
    ix = jnp.clip(jnp.rint(px), 0, w - 1).astype(int)
    iy = jnp.clip(jnp.rint(py), 0, h - 1).astype(int)
    oy, ox = jnp.indices((15, 15)) - 7
    x = ix[..., None, None] + ox
    y = iy[..., None, None] + oy
    sigma = jnp.clip(0.03 * jnp.sqrt(jnp.maximum(areas, 1)) / 8, 1, 3.5)
    gaussian = jnp.exp(-(ox**2 + oy**2) / (2 * sigma[:, None, None, None] ** 2))
    peak = gaussian * visible[..., None, None]
    target = (
        jnp.zeros_like(logits)
        .at[
            jnp.arange(joints)[None, :, None, None],
            jnp.where(y < 0, h, y),
            jnp.where(x < 0, w, x),
        ]
        .max(peak, mode="drop")
    )
    p = jax.nn.sigmoid(logits)
    focal = jnp.where(
        target == 1,
        jax.nn.softplus(-logits) * (1 - p) ** 2,
        jax.nn.softplus(logits) * p**2 * (1 - target) ** 4,
    )
    count = (target == 1).sum()
    return LossTerm(2 * focal.sum(), jnp.where(count > 0, count, joints))


def _pose_losses(model, raw, candidates, targets, assignment, proxy, call):
    if targets.keypoints is None or raw.auxiliary is None:
        raise ValueError("Pose needs COCO keypoints and training-mode predictions.")
    ids, gt = assignment.indices, assignment.targets
    points = targets.keypoints[gt]
    visible = points[..., 2] > 0
    areas = box_area(targets.boxes) if targets.areas is None else targets.areas
    weights = assignment.weights * visible.any(-1)
    grids = candidates.centers[ids] * candidates.strides[ids]
    xy, px, py, bx, by, sigma = model.head.dcc(
        candidates.extras[ids],
        jax.lax.stop_gradient(candidates.boxes[ids]),
        grids,
        call,
        training=True,
        valid=assignment.valid & visible.any(-1),
    )
    quality = oks(xy, points, areas[gt])

    def likelihood(p, b, i):
        distance = jnp.abs(points[..., i, None] - b[:, None])
        d = distance / (
            jnp.sqrt(jnp.maximum(64, areas[gt]))[:, None, None] * sigma[..., None]
        )
        return (p * jnp.exp(-0.5 * jnp.minimum(d, 80)) / sigma[..., None]).sum(-1)

    mle = -jnp.log(likelihood(px, bx, 0) * likelihood(py, by, 1) + 1e-4)
    mle = (mle * visible).sum(-1) / jnp.maximum(1, visible.sum(-1))
    vis = _bce(flatten_levels(raw.visibility)[ids], visible).mean(-1)
    calibration = _bce(
        flatten_levels(raw.quality)[ids, 0], jax.lax.stop_gradient(quality)
    )
    return {
        "proxy": _weighted(1 - oks(proxy[ids], points, areas[gt]), weights, 16),
        "keypoints": _weighted(1 - quality, weights, 8),
        "likelihood": _weighted(mle, weights, 5),
        "visibility": _weighted(vis, weights, 2),
        "oks": _weighted(calibration, weights, 1.5),
        "heatmap": _heatmap(raw.auxiliary, targets.keypoints, targets.valid, areas),
    }


def _prepare_targets(model, targets):
    count = len(targets.boxes)
    if targets.boxes.shape != (count, 5 if model.task == "obb" else 4):
        raise ValueError(
            "Expected one box per target in the model's coordinate format."
        )
    if (
        targets.class_ids.shape != (count,)
        or targets.valid.shape != (count,)
        or targets.valid.dtype != jnp.bool_
        or not jnp.issubdtype(targets.class_ids.dtype, jnp.integer)
    ):
        raise ValueError(
            "Expected integer class_ids and boolean valid of shape (instances,)."
        )
    if targets.keypoints is not None and targets.keypoints.shape != (count, 17, 3):
        raise ValueError("Expected (instances, 17, 3) COCO keypoints.")
    if targets.areas is not None and targets.areas.shape != (count,):
        raise ValueError("Expected areas of shape (instances,).")
    if targets.masks is not None and (
        targets.masks.ndim != 3 or len(targets.masks) != count
    ):
        raise ValueError("Expected masks of shape (instances, height, width).")
    # Make arbitrary padding values inert before box and mask arithmetic.
    return jax.tree.map(
        lambda x: jnp.where(
            targets.valid.reshape((count,) + (1,) * (x.ndim - 1)),
            x,
            jnp.zeros((), x.dtype),
        ),
        targets,
    )


def detection_loss(model, raw, targets, *, state=None, label_smoothing=0.1):
    """Compute one image's losses from training-mode predictions and padded targets.

    Pass the state returned by the forward pass for stateful models. Pose decoding
    uses the head parameters, so pass the same model inside the gradient function.
    """
    call = BatchNormCall(state, False)
    if model.task == "cls":
        logits = raw.astype(jnp.float32)
        ce = softmax_cross_entropy_with_integer_labels(logits, targets)
        smooth = jax.nn.logsumexp(logits) - logits.mean()
        terms = {
            "classification": LossTerm(
                (1 - label_smoothing) * ce + label_smoothing * smooth, jnp.array(1.0)
            )
        }
    else:
        targets = _prepare_targets(model, targets)
        candidates = model.decode(raw)
        proxy = None
        if model.task == "pose":
            if not raw.proxy:
                raise ValueError("Use inference=False to compute pose losses.")
            proxy = (
                2 * flatten_levels(raw.proxy).reshape(-1, 17, 2)
                + candidates.centers[:, None]
            ) * candidates.strides[:, None]
        match = assign_targets(
            candidates,
            targets,
            proxy=proxy,
            small_p3_conflict=model.task in ("seg", "pose"),
        )
        ids, gt = match.indices, match.targets
        logits = flatten_levels(raw.classes)
        selected = logits[ids, targets.class_ids[gt].clip(0, model.num_classes - 1)]
        classification = jax.nn.softplus(logits).sum() - (match.scores * selected).sum()
        terms = {"classification": LossTerm(0.5 * classification, match.scores.sum())}
        terms.update(
            _box_losses(raw, candidates, targets, match, rotated=model.task == "obb")
        )
        if model.task == "seg":
            terms.update(_mask_losses(raw, targets, match))
        if model.task == "pose":
            terms.update(
                _pose_losses(model, raw, candidates, targets, match, proxy, call)
            )
    result = DetectionLoss(terms)
    return result if state is None else (result, call.state)
