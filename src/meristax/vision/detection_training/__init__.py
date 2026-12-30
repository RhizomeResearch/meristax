"""Optimizer-independent dense detection objectives."""

from .assignment import (
    Assignment,
    DetectionTargets,
    assign_targets,
    oks,
    probabilistic_iou,
)
from .losses import (
    DetectionLoss,
    LossTerm,
    complete_iou,
    detection_loss,
    reduce_detection_losses,
)

__all__ = [
    "Assignment",
    "DetectionLoss",
    "DetectionTargets",
    "LossTerm",
    "assign_targets",
    "complete_iou",
    "detection_loss",
    "oks",
    "probabilistic_iou",
    "reduce_detection_losses",
]
