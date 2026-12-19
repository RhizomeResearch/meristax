"""Public types must resolve from a clean wheel, outside the source tree."""

from pathlib import Path
from typing import assert_type

import equinox as eqx

import meristax
import meristax.training as mxt


def prepare(path: Path) -> mxt.TrainingPlan:
    model = assert_type(meristax.from_pretrained(path), eqx.Module)
    return assert_type(
        mxt.prepare_training(model, trainable=mxt.TrainableSpec(mode="full")),
        mxt.TrainingPlan,
    )
