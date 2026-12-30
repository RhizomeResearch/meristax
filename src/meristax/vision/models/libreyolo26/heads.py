"""Decoupled multi-scale predictions and task-specific feature towers."""

from __future__ import annotations

import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.random import split

from meristax.vision.layers.batch_norm import ConvBatchNorm, make_conv3x3
from meristax.vision.layers.segmentation import AuxiliaryHead, PrototypeHead
from meristax.vision.ops import upsample_nearest

from .pose import CoordinateClassifier


class RawPredictions(NamedTuple):
    """Unbatched, channel-first logits in order of increasing feature stride."""

    distances: tuple[jax.Array, ...]
    classes: tuple[jax.Array, ...]
    extras: tuple[jax.Array, ...] = ()
    quality: tuple[jax.Array, ...] = ()
    prototypes: jax.Array | None = None
    visibility: tuple[jax.Array, ...] = ()
    auxiliary: jax.Array | None = None
    proxy: tuple[jax.Array, ...] = ()


def _tower(in_channels, width, depth, separable, key):
    return tuple(
        make_conv3x3(
            in_channels if i == 0 else width, width, separable=separable, key=k
        )
        for i, k in enumerate(split(key, depth))
    )


def _project(layers, features):
    return tuple(layer(x) for layer, x in zip(layers, features, strict=True))


def _run(layers, x, call):
    for layer in layers:
        x = layer(x, call)
    return x


class TaskTower(eqx.Module):
    stems: tuple
    taps: tuple
    coarse: eqx.nn.Conv2d | None
    fine: eqx.nn.Conv2d | None
    preds: tuple
    quality: tuple
    visibility: tuple
    proxy: tuple

    def __init__(self, task, channels, box_widths, width, out, *, key):
        keys = iter(split(key, 6))
        self.stems = tuple(
            _tower(i, width, 3 if task == "pose" else 2, task == "seg" and j == 0, k)
            for j, (i, k) in enumerate(zip(channels, split(next(keys), len(channels))))
        )
        self.taps = tuple(
            eqx.nn.Conv2d(i, width, 1, key=k)
            for i, k in zip(box_widths, split(next(keys), len(channels)))
        )
        a, b = split(next(keys))
        self.coarse = eqx.nn.Conv2d(width, width, 1, key=a) if task != "seg" else None
        self.fine = eqx.nn.Conv2d(width, width, 1, key=b) if task != "pose" else None

        def projections(n, k):
            return tuple(
                eqx.nn.Conv2d(width, n, 1, key=x) for x in split(k, len(channels))
            )

        self.preds = projections(out, next(keys))
        self.quality = projections(1, next(keys))
        a, b = split(next(keys))
        self.visibility = projections(17, a) if task == "pose" else ()
        self.proxy = projections(34, b) if task == "pose" else ()

    def __call__(self, features, box_features, call):
        xs = [
            _run(stem, x, call) + tap(jax.lax.stop_gradient(box))
            for stem, x, tap, box in zip(
                self.stems, features, self.taps, box_features, strict=True
            )
        ]
        if self.coarse is not None:
            xs[-2] = xs[-2] + upsample_nearest(self.coarse(xs[-1]))
        if self.fine is not None:
            xs[0] = xs[0] + upsample_nearest(self.fine(xs[1]))
        return xs


def _prediction(in_channels, out_channels, bias, key):
    layer = eqx.nn.Conv2d(in_channels, out_channels, 1, key=key)
    return eqx.tree_at(lambda m: m.bias, layer, jnp.full((out_channels, 1, 1), bias))


def _class_prior(num_classes: int, stride: int) -> float:
    # Initialize replacement classifiers with the reference five-object prior.
    prior = max(1e-5, min(0.01, 5 / (num_classes * (640 / stride) ** 2)))
    return math.log(prior / (1 - prior))


class DetectionHead(eqx.Module):
    box_towers: tuple
    cls_stems: tuple
    cls_preds: tuple
    ctx_s16_to_s8: eqx.nn.Conv2d | None
    p2_to_box: eqx.nn.Conv2d | None
    branch: TaskTower | None
    proto: PrototypeHead | None
    dcc: CoordinateClassifier | None
    kpt_hm_aux: AuxiliaryHead | None

    def __init__(self, spec, task, p2, num_classes, *, key):
        keys = iter(split(key, 9))
        pose = task == "pose"
        offset = int(pose)
        channels = spec.channels[offset:]
        widths = spec.box[offset:]
        cls = spec.cls[offset:]

        def box(i, h, k):
            a, b, c = split(k, 3)
            return (
                ConvBatchNorm(i, h, 3, key=a),
                ConvBatchNorm(h, h, 3, key=b),
                _prediction(h, 4, 2.0, c),
            )

        self.box_towers = tuple(
            box(i, h, k)
            for i, h, k in zip(channels, widths, split(next(keys), len(channels)))
        )
        self.cls_stems = tuple(
            _tower(i, h, 2, True, k)
            for i, h, k in zip(channels, cls, split(next(keys), len(channels)))
        )
        self.cls_preds = tuple(
            _prediction(h, num_classes, _class_prior(num_classes, stride), k)
            for h, stride, k in zip(
                cls, (8, 16, 32)[offset:], split(next(keys), len(channels)), strict=True
            )
        )
        self.ctx_s16_to_s8 = (
            None if pose else eqx.nn.Conv2d(cls[1], cls[0], 1, key=next(keys))
        )
        self.p2_to_box = (
            eqx.nn.Conv2d(p2, widths[0], 2, stride=2, key=next(keys))
            if spec.bridge and not pose
            else None
        )
        self.proto = (
            PrototypeHead(
                (p2, *channels),
                spec.proto,
                spec.masks,
                num_classes,
                separable=spec.proto == 48,
                key=next(keys),
            )
            if task == "seg"
            else None
        )
        self.dcc = (
            CoordinateClassifier(spec.pose, spec.dim, spec.bins, key=next(keys))
            if pose
            else None
        )
        self.kpt_hm_aux = (
            AuxiliaryHead(spec.channels[0], 128, 17, separable=False, key=next(keys))
            if pose
            else None
        )
        extra = {
            "seg": (spec.mask_width, spec.masks),
            "pose": (spec.pose, spec.pose),
            "obb": (spec.angle, 2),
        }
        self.branch = (
            TaskTower(task, channels, widths, *extra[task], key=next(keys))
            if task in extra
            else None
        )

    def __call__(self, p2, features, call):
        levels = features[1:] if self.dcc is not None else features
        boxes = []
        classes = []
        for i, (x, (a, b, _), stem) in enumerate(
            zip(levels, self.box_towers, self.cls_stems, strict=True)
        ):
            y = a(x, call)
            if i == 0 and self.p2_to_box is not None:
                y = y + self.p2_to_box(p2)
            boxes.append(b(y, call))
            classes.append(_run(stem, x, call))
        if self.ctx_s16_to_s8 is not None:
            classes[0] = classes[0] + upsample_nearest(self.ctx_s16_to_s8(classes[1]))
        distances = _project([t[2] for t in self.box_towers], boxes)
        logits = _project(self.cls_preds, classes)
        if self.branch is None:
            return RawPredictions(distances, logits)
        branch = self.branch
        xs = branch(levels, boxes, call)
        prototypes = aux = None
        if self.proto is not None:
            prototypes, aux = self.proto(p2, features, call)
        if self.kpt_hm_aux is not None and not call.inference:
            aux = self.kpt_hm_aux(features[0], call)
        return RawPredictions(
            distances,
            logits,
            extras=_project(branch.preds, xs),
            quality=_project(branch.quality, xs),
            prototypes=prototypes,
            visibility=_project(branch.visibility, xs) if branch.visibility else (),
            auxiliary=aux,
            proxy=_project(branch.proxy, xs)
            if branch.proxy and not call.inference
            else (),
        )
