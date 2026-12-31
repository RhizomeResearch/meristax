"""LibreYOLO26 unbatched image models."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.layers._apply import _apply_linear
from meristax.core.ops import softmax
from meristax.registry import register_model
from meristax.vision._libreyolo26 import INPUTS
from meristax.vision.detection import Candidates, flatten_levels, non_max_suppression
from meristax.vision.detection.boxes import (
    boxes_from_distances,
    cell_centers,
    rotated_boxes_from_distances,
)
from meristax.vision.layers.batch_norm import BatchNormCall
from meristax.vision.layers.pyramid import CSPPAFPN
from meristax.vision.models.hgnetv2 import HGNetV2, with_annealed_bias

from .heads import DetectionHead
from .presets import DROP_PATH_RATES, SIZES


@register_model("libreyolo26", modality="vision")
class LibreYOLO26(eqx.Module):
    """One task per checkpoint. Raw heads are differentiable and omit NMS."""

    backbone: HGNetV2
    neck: CSPPAFPN | None
    head: DetectionHead | eqx.nn.Linear
    size: str = eqx.field(static=True)
    task: str = eqx.field(static=True)
    num_classes: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        size: str = "n",
        task: str = "det",
        num_classes: int | None = None,
        *,
        key: PRNGKeyArray,
    ):
        if size not in SIZES or task not in INPUTS:
            raise ValueError("Unknown LibreYOLO26 size or task.")
        self.size = size
        self.task = task
        self.num_classes = (
            INPUTS[task].num_classes if num_classes is None else num_classes
        )
        if self.num_classes < 1:
            raise ValueError("num_classes must be positive.")
        self.inference = True
        spec = SIZES[size]
        a, b, c = jax.random.split(key, 3)
        backbone = "b1" if size == "s" and task == "cls" else spec.backbone
        net = HGNetV2(
            backbone,
            fast_stem=size == "n",
            drop_path_rate=DROP_PATH_RATES.get(size, {}).get(task, 0.0),
            key=a,
        )
        self.backbone = (
            with_annealed_bias(net) if task == "obj365" and not spec.bridge else net
        )
        channels = self.backbone.channels
        if task == "cls":
            self.neck = None
            self.head = eqx.nn.Linear(channels[-1], self.num_classes, key=c)
        else:
            p2, p3, p4, p5 = channels
            self.neck = CSPPAFPN(
                (p3, p4, p5),
                spec.channels,
                spec.depth,
                pan_attention=size != "n",
                key=b,
            )
            self.head = DetectionHead(spec, task, p2, self.num_classes, key=c)

    @property
    def class_names(self):
        from .labels import LABELS

        return (
            LABELS[self.task]
            if self.num_classes == INPUTS[self.task].num_classes
            else None
        )

    def features(
        self,
        x: jax.Array,
        state: eqx.nn.State | None = None,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        checkpoint: bool = False,
    ):
        """Return the final stride-32 CHW feature map."""
        return self.backbone.features(
            x,
            state,
            key=key,
            inference=self.inference if inference is None else inference,
            checkpoint=checkpoint,
        )

    def intermediate_features(
        self,
        x,
        state=None,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices=None,
        n_last_blocks=None,
        checkpoint=False,
    ):
        return self.backbone.intermediate_features(
            x,
            state,
            key=key,
            inference=self.inference if inference is None else inference,
            indices=indices,
            n_last_blocks=n_last_blocks,
            checkpoint=checkpoint,
        )

    def __call__(
        self,
        x: jax.Array,
        state: eqx.nn.State | None = None,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        checkpoint: bool = False,
    ):
        """Return raw task outputs and, if supplied, updated normalization state."""
        if (
            x.ndim != 3
            or x.shape[0] != 3
            or min(x.shape[1:]) < 32
            or any(n % 32 for n in x.shape[1:])
        ):
            raise ValueError(
                "Expected a CHW RGB image with dimensions divisible by 32."
            )
        inference = self.inference if inference is None else inference
        backbone_key, head_key = split_for_mode(key, inference=inference)
        result = self.intermediate_features(
            x, state, key=backbone_key, inference=inference, checkpoint=checkpoint
        )
        features, updated = (result, None) if state is None else result
        call = BatchNormCall(updated, inference)
        if self.task == "cls":
            output = _apply_linear(
                self.head,
                features[-1]
                .mean((1, 2), dtype=jnp.result_type(x, jnp.float32))
                .astype(x.dtype),
                key=head_key,
                inference=inference,
            )
        else:
            assert self.neck is not None and isinstance(self.head, DetectionHead)
            output = self.head(features[0], self.neck(features[1:], call), call)
        return output if state is None else (output, call.state)

    def decode(self, raw):
        """Decode raw heads into dense pixel-space candidates, or class probabilities."""
        if self.task == "cls":
            return softmax(raw.astype(jnp.float32))

        centers, strides = cell_centers(
            [x.shape[1:] for x in raw.distances],
            (16, 32) if self.task == "pose" else (8, 16, 32),
        )
        reg = flatten_levels(raw.distances)
        scores = jax.nn.sigmoid(flatten_levels(raw.classes))
        extras = flatten_levels(raw.extras) if raw.extras else None
        quality = jax.nn.sigmoid(flatten_levels(raw.quality)) if raw.quality else None
        visibility = (
            jax.nn.sigmoid(flatten_levels(raw.visibility)) if raw.visibility else None
        )
        boxes = (
            rotated_boxes_from_distances(reg, extras, centers, strides)
            if self.task == "obb"
            else boxes_from_distances(reg, centers, strides)
        )
        return Candidates(
            boxes,
            scores,
            centers,
            strides,
            extras=extras,
            quality=quality,
            prototypes=raw.prototypes,
            visibility=visibility,
        )

    def predict(
        self,
        x: jax.Array,
        *,
        key: PRNGKeyArray | None = None,
        confidence=0.25,
        iou_threshold=None,
        max_detections=None,
    ):
        """Run stateless inference. Capacities are static under JIT, thresholds may vary."""
        candidates = self.decode(self(x, key=key, inference=True))
        if self.task == "cls":
            return candidates
        return self.postprocess(
            candidates,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )

    def postprocess(
        self, candidates, *, confidence=0.25, iou_threshold=None, max_detections=None
    ):
        """Select instances, decoding pose only at retained anchor positions."""
        rotated = self.task == "obb"
        if iou_threshold is None:
            iou_threshold = 0.45 if rotated else 0.7
        if max_detections is None:
            max_detections = 1000 if rotated else 300
        scores = candidates.scores

        def combine(p, q, alpha):
            return jnp.maximum(p, 1e-7) ** (1 - alpha) * jnp.maximum(q, 1e-7) ** alpha

        if rotated:
            scores = jnp.where(
                scores > jnp.minimum(confidence, 0.01),
                combine(scores, candidates.quality, 0.8),
                0,
            )
        result = non_max_suppression(
            candidates.boxes,
            scores,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        if self.task not in ("pose", "seg"):
            return result
        ids = jnp.maximum(result.indices, 0)
        if self.task == "seg":
            alpha = 0.75 if self.size == "m" else 0.65
        else:
            alpha = 0.8 if self.size == "n" else 0.85
        quality = combine(result.scores, candidates.quality[ids, 0], alpha)
        result = result._replace(
            box_scores=result.scores, scores=jnp.where(result.valid, quality, 0)
        )
        if self.task == "seg":
            return result._replace(
                coefficients=candidates.extras[ids], prototypes=candidates.prototypes
            )
        assert isinstance(self.head, DetectionHead) and self.head.dcc is not None
        grids = candidates.centers[ids] * candidates.strides[ids]
        xy = self.head.dcc.decode_selected(
            candidates.extras[ids], result.boxes, grids, result.valid
        )
        points = jnp.concatenate((xy, candidates.visibility[ids, ..., None]), axis=-1)
        return result._replace(
            keypoints=jnp.where(result.valid[:, None, None], points, 0)
        )
