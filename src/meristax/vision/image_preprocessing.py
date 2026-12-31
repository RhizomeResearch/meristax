"""Host-side RGB preprocessing for square image models."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal, NamedTuple, Self, get_args

import numpy as np

from meristax._preprocessing import fingerprint

from .naflex import _validate_float_dtype, _validate_positive_int


class ImageTransform(NamedTuple):
    original_size: tuple[int, int]
    scale: float
    padding: tuple[int, int]

    @classmethod
    def from_geometry(cls, record: Mapping[str, Any]) -> Self:
        """Restore one Xylax letterbox evaluation transform on the host."""
        if (
            int(record["alignment"]) != 2
            or bool(record["is_training"])
            or bool(record["horizontal_flip"])
        ):
            raise ValueError("Expected an unflipped letterbox evaluation record.")
        h, w = map(int, record["original_size"])
        height, width = map(int, record["model_input_size"])
        top, _, left, _ = map(int, record["post_padding"])
        return cls((h, w), min(height / h, width / w), (left, top))


class PreparedImage(NamedTuple):
    pixels: np.ndarray
    transform: ImageTransform


def _linear(image, height, width):
    if image.shape[:2] == (height, width):
        return image

    # INTER_LINEAR uses 11-bit coefficients and truncates horizontal sums
    # before the vertical pass on uint8 images.
    def axis(n, m):
        pos = ((np.arange(m) + 0.5) * (n / m) - 0.5).astype(np.float32)
        start = np.floor(pos).astype(np.int32)
        frac = pos - start
        return (
            start.clip(0, n - 1),
            (start + 1).clip(0, n - 1),
            np.rint(frac * 2048).astype(np.int32),
        )

    l, r, x = axis(image.shape[1], width)
    t, b, y = axis(image.shape[0], height)
    a = image[:, l] * (2048 - x[:, None]) + image[:, r] * x[:, None]
    y = y[:, None, None]
    return (
        ((((a[t] >> 4) * (2048 - y)) >> 16) + (((a[b] >> 4) * y) >> 16) + 2) >> 2
    ).astype(np.uint8)


ImageTask = Literal[
    "detection", "segmentation", "pose", "oriented_detection", "classification"
]


@dataclass(frozen=True)
class ImagePreprocessingSpec:
    """Square RGB input contract. Each recipe fixes interpolation and normalization."""

    size: int
    task: ImageTask
    num_classes: int

    def __post_init__(self):
        _validate_positive_int(self.size, name="size")
        _validate_positive_int(self.num_classes, name="num_classes")
        if self.task not in get_args(ImageTask):
            raise ValueError(f"Unknown image task {self.task!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "rgb-v1", **asdict(self)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        fields = dict(payload)
        if fields.pop("schema", None) != "rgb-v1":
            raise ValueError("Expected rgb-v1 preprocessing specification.")
        return cls(**fields)

    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())

    def preprocess(self, image, *, dtype=np.float32) -> PreparedImage:
        """Prepare one RGB uint8 array or PIL image, returning CHW and geometry."""
        data = np.asarray(image)
        if (
            data.dtype != np.uint8
            or data.ndim != 3
            or data.shape[2] != 3
            or not data.size
        ):
            raise ValueError("Expected a nonempty HWC uint8 RGB image.")
        dtype = _validate_float_dtype(dtype)
        h, w = data.shape[:2]
        s = self.size
        if self.task == "classification":
            try:
                from PIL import Image
            except ImportError as e:
                raise ImportError(
                    "ImageNet preprocessing requires meristax[extras]."
                ) from e
            # Integer arithmetic keeps the shorter edge exact even when
            # multiplying a rounded scale would lose one pixel.
            short = int(s / 0.875)
            scale = short / min(h, w)
            nh, nw = h * short // min(h, w), w * short // min(h, w)
            x, y = round((nw - s) / 2), round((nh - s) / 2)
            pil = Image.fromarray(data).resize((nw, nh), Image.Resampling.BICUBIC)
            pixels = np.asarray(pil.crop((x, y, x + s, y + s))).astype(np.float32) / 255
            pixels = (pixels - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
                [0.229, 0.224, 0.225], np.float32
            )
            x, y = -x, -y
        else:
            scale = s / max(h, w)
            nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
            x, y = (s - nw) // 2, (s - nh) // 2
            pixels = np.full((s, s, 3), 114, np.uint8)
            pixels[y : y + nh, x : x + nw] = _linear(data, nh, nw)
            pixels = pixels.astype(np.float32) / 255
        return PreparedImage(
            np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=dtype),
            ImageTransform((h, w), scale, (x, y)),
        )


def get_image_preprocessing_spec(variant: str) -> ImagePreprocessingSpec:
    """Resolve the input contract without importing a model or loading weights."""
    from ._libreyolo26 import INPUTS, VARIANTS

    if variant not in VARIANTS:
        raise ValueError(f"Unknown image preprocessing variant {variant!r}.")
    return INPUTS[VARIANTS[variant][1]["task"]]
