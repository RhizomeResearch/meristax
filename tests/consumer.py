"""Public types must resolve from a clean wheel, outside the source tree."""

from pathlib import Path
from typing import assert_type

import equinox as eqx

import meristax
import meristax.finetune as mxft


def prepare(path: Path) -> mxft.FineTunePlan:
    model = assert_type(meristax.from_pretrained(path), eqx.Module)
    return assert_type(
        mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full")),
        mxft.FineTunePlan,
    )
