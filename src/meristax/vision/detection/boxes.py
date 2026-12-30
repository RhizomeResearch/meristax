"""Pixel geometry. Box coordinates use continuous image edges."""

import jax
import jax.numpy as jnp


def cell_centers(shapes, strides):
    """Return row-major grid centers in cell units and one pixel stride per cell."""
    centers = []
    scales = []
    for (h, w), s in zip(shapes, strides, strict=True):
        y, x = jnp.indices((h, w), dtype=jnp.float32)
        centers.append(jnp.stack((x, y), axis=-1).reshape(-1, 2) + 0.5)
        scales.append(jnp.full((h * w, 1), s, jnp.float32))
    return jnp.concatenate(centers), jnp.concatenate(scales)


def boxes_from_distances(distances, centers, strides):
    """Decode signed left, top, right, bottom distances to pixel xyxy boxes."""
    return (
        jnp.concatenate(
            (centers - distances[..., :2], centers + distances[..., 2:]), axis=-1
        )
        * strides
    )


def distances_from_boxes(boxes, centers, strides):
    scaled = boxes / strides
    return jnp.concatenate(
        (centers - scaled[..., :2], scaled[..., 2:] - centers), axis=-1
    )


def box_area(boxes):
    return jnp.maximum(boxes[..., 2:] - boxes[..., :2], 0).prod(-1)


def box_iou(a, b):
    """Broadcast IoU over leading axes, returning zero for empty boxes."""
    lo = jnp.maximum(a[..., :2], b[..., :2])
    hi = jnp.minimum(a[..., 2:], b[..., 2:])
    intersection = jnp.maximum(hi - lo, 0).prod(-1)
    return intersection / jnp.maximum(box_area(a) + box_area(b) - intersection, 1e-7)


def rotated_boxes_from_distances(distances, directions, centers, strides):
    """Decode side distances in a local frame to (cx, cy, w, h, radians)."""
    uv = directions * jax.lax.rsqrt((directions**2).sum(-1, keepdims=True) + 1e-4)
    c, s = uv[..., 0], uv[..., 1]
    shift = (distances[..., 2:] - distances[..., :2]) * 0.5
    x, y = shift[..., 0], shift[..., 1]
    xy = centers + jnp.stack((c * x - s * y, c * y + s * x), axis=-1)
    wh = jnp.maximum(distances[..., 2:] + distances[..., :2], 0.001)
    angle = jnp.arctan(
        s / jnp.where(c >= 0, jnp.maximum(c, 1e-4), jnp.minimum(c, -1e-4))
    )
    return jnp.concatenate((xy * strides, wh * strides, angle[..., None]), axis=-1)


def _rotate(points, theta):
    c, s = jnp.cos(theta)[..., None], jnp.sin(theta)[..., None]
    x, y = points[..., 0], points[..., 1]
    return jnp.stack((c * x - s * y, s * x + c * y), axis=-1)


def rotated_corners(boxes):
    signs = jnp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return boxes[..., None, :2] + _rotate(
        0.5 * boxes[..., None, 2:4] * signs, boxes[..., 4]
    )


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def rotated_iou(a, b):
    """Exact rectangle IoU from contained corners and edge intersections."""
    a, b = jnp.broadcast_arrays(a, b)
    # Work in A's local frame to avoid cancellation with large image coordinates.
    offset = _rotate((b[..., :2] - a[..., :2])[..., None, :], -a[..., 4])
    angle = b[..., 4] - a[..., 4]
    corners = jnp.asarray([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    p = a[..., None, 2:4] * corners
    q = offset + _rotate(b[..., None, 2:4] * corners, angle)
    pin = jnp.all(
        jnp.abs(_rotate(p - offset, -angle)) <= b[..., None, 2:4] * 0.5 + 1e-6, axis=-1
    )
    qin = jnp.all(jnp.abs(q) <= a[..., None, 2:4] * 0.5 + 1e-6, axis=-1)
    u = (jnp.roll(p, -1, axis=-2) - p)[..., :, None, :]
    v = (jnp.roll(q, -1, axis=-2) - q)[..., None, :, :]
    d = q[..., None, :, :] - p[..., :, None, :]
    den = _cross(u, v)
    nonparallel = jnp.abs(den) > 1e-8
    safe = jnp.where(nonparallel, den, 1)
    t, r = _cross(d, v) / safe, _cross(d, u) / safe
    inside = nonparallel & (t >= 0) & (t <= 1) & (r >= 0) & (r <= 1)
    points = p[..., :, None, :] + t[..., None] * u
    points = jnp.concatenate((p, q, points.reshape(*p.shape[:-2], 16, 2)), axis=-2)
    valid = jnp.concatenate((pin, qin, inside.reshape(*pin.shape[:-1], 16)), axis=-1)
    center = jnp.where(valid[..., None], points, 0).sum(-2) / jnp.maximum(
        1, valid.sum(-1, keepdims=True)
    )
    rel = points - center[..., None, :]
    angles = jnp.where(valid, jnp.arctan2(rel[..., 1], rel[..., 0]), jnp.inf)
    order = jnp.argsort(angles, axis=-1)
    polygon = jnp.take_along_axis(
        jnp.where(valid[..., None], rel, 0), order[..., None], axis=-2
    )
    pairs = _cross(polygon[..., :-1, :], polygon[..., 1:, :]).sum(-1)
    last = jnp.take_along_axis(
        polygon, jnp.maximum(0, valid.sum(-1) - 1)[..., None, None], axis=-2
    )[..., 0, :]
    intersection = jnp.abs(pairs + _cross(last, polygon[..., 0, :])) * 0.5
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - intersection
    return jnp.clip(intersection / jnp.maximum(union, 1e-7), 0, 1)


def masked_rotated_iou(box, boxes, valid):
    """Intersect one box with a subset, bounding live polygon storage to 32 pairs."""
    count = valid.sum()
    indices = jnp.nonzero(valid, size=len(boxes), fill_value=0)[0]

    def tile(index, overlaps):
        pos = index * 32 + jnp.arange(32)
        ids = indices[pos]
        iou = rotated_iou(box, boxes[ids])
        return overlaps.at[ids].max(jnp.where(pos < count, iou, 0))

    return jax.lax.fori_loop(
        0,
        (count + 31) // 32,
        tile,
        jnp.zeros(len(boxes), jnp.result_type(box, boxes, jnp.float32)),
    )
