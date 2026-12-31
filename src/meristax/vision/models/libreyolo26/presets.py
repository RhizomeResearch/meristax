"""The architecture differences in released LibreYOLO26 checkpoints."""

from typing import NamedTuple


class Preset(NamedTuple):
    backbone: str
    channels: tuple[int, int, int]
    depth: int
    box: tuple[int, int, int]
    cls: tuple[int, int, int]
    proto: int
    masks: int
    mask_width: int
    pose: int
    dim: int
    bins: tuple[int, int]
    angle: int
    bridge: bool


SIZES = {
    "n": Preset(
        backbone="b0",
        channels=(64, 128, 192),
        depth=1,
        box=(48, 64, 64),
        cls=(64, 96, 128),
        proto=48,
        masks=32,
        mask_width=48,
        pose=112,
        dim=96,
        bins=(160, 224),
        angle=32,
        bridge=False,
    ),
    "s": Preset(
        backbone="b2",
        channels=(128, 192, 256),
        depth=1,
        box=(64, 64, 64),
        cls=(128, 128, 128),
        proto=96,
        masks=64,
        mask_width=64,
        pose=192,
        dim=112,
        bins=(160, 224),
        angle=48,
        bridge=False,
    ),
    "m": Preset(
        backbone="b2",
        channels=(192, 256, 320),
        depth=2,
        box=(64, 64, 64),
        cls=(192, 192, 192),
        proto=128,
        masks=64,
        mask_width=96,
        pose=256,
        dim=128,
        bins=(192, 256),
        angle=48,
        bridge=False,
    ),
    "l": Preset(
        backbone="b4",
        channels=(256, 384, 512),
        depth=3,
        box=(64, 96, 128),
        cls=(256, 320, 384),
        proto=160,
        masks=64,
        mask_width=112,
        pose=256,
        dim=128,
        bins=(192, 256),
        angle=64,
        bridge=True,
    ),
    "xl": Preset(
        backbone="b5",
        channels=(304, 432, 544),
        depth=3,
        box=(96, 128, 160),
        cls=(304, 368, 432),
        proto=192,
        masks=80,
        mask_width=128,
        pose=256,
        dim=128,
        bins=(192, 256),
        angle=64,
        bridge=True,
    ),
}
# Only these checkpoints use stochastic depth in the backbone.
DROP_PATH_RATES = {
    "m": {"obb": 0.05},
    "l": {"det": 0.12, "obj365": 0.05, "seg": 0.1, "pose": 0.1, "obb": 0.1},
    "xl": {"det": 0.2, "obj365": 0.08, "seg": 0.15, "pose": 0.15, "obb": 0.15},
}
