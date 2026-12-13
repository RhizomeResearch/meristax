"""JAX-free host NaFlex image preprocessing and batch collation for Vision Transformers.

Importing this module never imports JAX, Equinox, or ``meristax.vision.models``
so host data-loading workers (for example Grain or ``xylax``) can prepare
variable-aspect patch sequences without initialising an accelerator runtime.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import ml_dtypes
import numpy as np
import numpy.typing as npt

__all__ = [
    "NaFlexImage",
    "NaFlexPreprocessingSpec",
    "collate_naflex",
    "naflex_grid_size",
    "patchify_array",
    "preprocess_naflex",
]

_BFLOAT16 = np.dtype(ml_dtypes.bfloat16)
_RESAMPLING_MODES = ("bicubic", "bilinear")


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _normalize_patch_size(patch_size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(patch_size, (int, bool)):
        p = _validate_positive_int(patch_size, name="patch_size")
        return (p, p)
    if isinstance(patch_size, Sequence) and len(patch_size) == 2:
        ph = _validate_positive_int(patch_size[0], name="patch_size[0]")
        pw = _validate_positive_int(patch_size[1], name="patch_size[1]")
        return (ph, pw)
    raise ValueError(
        "patch_size must be a positive integer or a 2-tuple of positive integers, "
        f"got {patch_size!r}."
    )


def _validate_float_dtype(dtype: npt.DTypeLike, *, label: str = "dtype") -> np.dtype:
    target = np.dtype(dtype)
    if not (np.issubdtype(target, np.floating) or target == _BFLOAT16):
        raise ValueError(
            f"{label} must be a floating-point dtype (e.g. float32 or bfloat16), "
            f"got {target}."
        )
    return target


def _validate_mean_std(
    mean: Sequence[float] | None,
    std: Sequence[float] | None,
    *,
    num_channels: int | None = None,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if (mean is None) != (std is None):
        raise ValueError("Normalization needs both mean and std, or neither.")
    if mean is None or std is None:
        return None, None
    mean_tuple = tuple(float(v) for v in mean)
    std_tuple = tuple(float(v) for v in std)
    if not mean_tuple or len(mean_tuple) != len(std_tuple):
        raise ValueError(
            f"mean and std must be non-empty sequences of equal length; got "
            f"{len(mean_tuple)} and {len(std_tuple)}."
        )
    if num_channels is not None and len(mean_tuple) != num_channels:
        raise ValueError(
            f"mean and std length ({len(mean_tuple)}) must match channel count "
            f"({num_channels})."
        )
    if any(not math.isfinite(v) for v in mean_tuple):
        raise ValueError("mean values must be finite.")
    if any(not math.isfinite(v) or v <= 0.0 for v in std_tuple):
        raise ValueError("std values must be finite and strictly positive.")
    return mean_tuple, std_tuple


def _require_pillow() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to preprocess images for NaFlex. Install Meristax "
            "with the 'extras' extra (for example, "
            'pip install "meristax[extras]").'
        ) from exc
    return Image


class NaFlexImage(NamedTuple):
    """Unbatched (or vmapped/collated batched) NaFlex patch-sequence image PyTree.

    Attributes:
        patches: Floating patch tensor of shape ``(..., N, C, patch_h, patch_w)``
            with valid patches packed first and tail-padded with zeros.
        coords: ``int32`` patch grid coordinates of shape ``(..., N, 2)`` in
            ``(row, col)`` order; ``(-1, -1)`` marks padded slots.
        grid_shape: ``int32`` valid patch grid size of shape ``(..., 2)`` in
            ``(grid_h, grid_w)`` order.
    """

    patches: Any
    coords: Any
    grid_shape: Any

    @property
    def valid_mask(self) -> Any:
        """Boolean mask of valid patch slots (``True = valid``, ``False = padding``)."""
        return (
            (self.coords[..., 0] >= 0)
            & (self.coords[..., 1] >= 0)
            & (self.coords[..., 0] < self.grid_shape[..., None, 0])
            & (self.coords[..., 1] < self.grid_shape[..., None, 1])
        )

    def astype(self, dtype: npt.DTypeLike) -> NaFlexImage:
        """Cast ``patches`` to floating *dtype*, preserving ``coords`` and ``grid_shape``."""
        target = _validate_float_dtype(dtype)
        return self._replace(patches=self.patches.astype(target))


@dataclasses.dataclass(frozen=True)
class NaFlexPreprocessingSpec:
    """Host preprocessing contract for NaFlex Vision Transformer pipelines.

    External data loaders such as ``xylax`` or Grain worker pools can serialize
    this spec via :meth:`to_dict` and verify exact preprocessing parity against
    :meth:`fingerprint`.
    """

    patch_size: tuple[int, int] = (16, 16)
    max_patches: int = 256
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    resampling: Literal["bicubic", "bilinear"] = "bicubic"

    def __post_init__(self) -> None:
        object.__setattr__(self, "patch_size", _normalize_patch_size(self.patch_size))
        object.__setattr__(
            self,
            "max_patches",
            _validate_positive_int(self.max_patches, name="max_patches"),
        )
        mean, std = _validate_mean_std(self.mean, self.std)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        if self.resampling not in _RESAMPLING_MODES:
            raise ValueError(
                f"resampling must be one of {_RESAMPLING_MODES}, got {self.resampling!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_size": list(self.patch_size),
            "max_patches": self.max_patches,
            "mean": None if self.mean is None else list(self.mean),
            "std": None if self.std is None else list(self.std),
            "resampling": self.resampling,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NaFlexPreprocessingSpec:
        allowed = {"patch_size", "max_patches", "mean", "std", "resampling"}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(
                f"Unknown NaFlexPreprocessingSpec fields: {sorted(unknown)}."
            )
        missing = {"patch_size", "max_patches"} - set(payload)
        if missing:
            raise ValueError(
                f"Missing required NaFlexPreprocessingSpec fields: {sorted(missing)}."
            )
        return cls(
            patch_size=payload["patch_size"],
            max_patches=payload["max_patches"],
            mean=payload.get("mean"),
            std=payload.get("std"),
            resampling=payload.get("resampling", "bicubic"),
        )

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    def preprocess(
        self,
        image: Any,
        *,
        dtype: npt.DTypeLike = np.float32,
    ) -> NaFlexImage:
        """Preprocess *image* using this specification."""
        return preprocess_naflex(
            image,
            patch_size=self.patch_size,
            max_patches=self.max_patches,
            mean=self.mean,
            std=self.std,
            resampling=self.resampling,
            dtype=dtype,
        )


def _max_grid_along_axis(primary: int, other: int, max_patches: int) -> int:
    """Return the largest ``g`` in ``[0, max_patches]`` with ``g * ceil(other * g / primary) <= max_patches``."""
    lo, hi = 0, max_patches
    while lo < hi:
        mid = (lo + hi + 1) // 2
        other_grid = (other * mid + primary - 1) // primary
        if mid * other_grid <= max_patches:
            lo = mid
        else:
            hi = mid - 1
    return lo


def naflex_grid_size(
    height: int,
    width: int,
    *,
    patch_size: int | Sequence[int] = 16,
    max_patches: int = 256,
) -> tuple[int, int]:
    """Compute an aspect-ratio-preserving ``(grid_h, grid_w)`` patch grid.

    Solves the SigLIP 2 NaFlex scaling criterion — the largest uniform scale
    ``s > 0`` satisfying
    ``max(1, ceil(height * s / ph)) * max(1, ceil(width * s / pw)) <= max_patches``
    — in exact integer arithmetic, always returning positive integers with
    ``1 <= grid_h * grid_w <= max_patches``.
    """
    _validate_positive_int(height, name="height")
    _validate_positive_int(width, name="width")
    ph, pw = _normalize_patch_size(patch_size)
    _validate_positive_int(max_patches, name="max_patches")

    # Substituting t = s / (ph * pw) gives H*s/ph = a*t and W*s/pw = b*t.
    # Because ceil is left-continuous, the optimal scale lies at gh/a or gw/b.
    a = height * pw
    b = width * ph
    gh1 = _max_grid_along_axis(a, b, max_patches)
    gw2 = _max_grid_along_axis(b, a, max_patches)

    if gh1 * b >= gw2 * a:
        return (gh1, (b * gh1 + a - 1) // a)
    return ((a * gw2 + b - 1) // b, gw2)


def patchify_array(
    image: np.ndarray,
    *,
    patch_size: int | Sequence[int] = 16,
    max_patches: int | None = None,
) -> NaFlexImage:
    """Pack a channel-first floating ``(C, H, W)`` NumPy array into a :class:`NaFlexImage`.

    ``H`` and ``W`` must be positive multiples of ``patch_size``. When
    ``max_patches`` is given and exceeds ``(H // ph) * (W // pw)``, the sequence
    is tail-padded with zero patches and ``(-1, -1)`` coordinates.
    """
    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(
            f"patchify_array expects a channel-first (C, H, W) array, got shape {arr.shape}."
        )
    target_dtype = _validate_float_dtype(arr.dtype, label="image.dtype")
    ph, pw = _normalize_patch_size(patch_size)
    channels, height, width = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    if channels <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got shape {arr.shape}.")
    if height % ph != 0 or width % pw != 0:
        raise ValueError(
            f"Image spatial size ({height}, {width}) must be divisible by "
            f"patch_size ({ph}, {pw})."
        )

    grid_h = height // ph
    grid_w = width // pw
    num_valid = grid_h * grid_w
    capacity = (
        num_valid
        if max_patches is None
        else _validate_positive_int(max_patches, name="max_patches")
    )
    if num_valid > capacity:
        raise ValueError(
            f"Image produces {num_valid} patches ({grid_h}x{grid_w}), which exceeds "
            f"max_patches={capacity}."
        )

    patches = (
        arr.reshape(channels, grid_h, ph, grid_w, pw)
        .transpose(1, 3, 0, 2, 4)
        .reshape(num_valid, channels, ph, pw)
    )
    grid_row, grid_col = np.meshgrid(
        np.arange(grid_h, dtype=np.int32),
        np.arange(grid_w, dtype=np.int32),
        indexing="ij",
    )
    coords = np.stack((grid_row, grid_col), axis=-1).reshape(num_valid, 2)

    pad_len = capacity - num_valid
    if pad_len > 0:
        patches = np.pad(
            patches,
            ((0, pad_len), (0, 0), (0, 0), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        coords = np.pad(
            coords,
            ((0, pad_len), (0, 0)),
            mode="constant",
            constant_values=-1,
        )
    else:
        patches = np.ascontiguousarray(patches)
        coords = np.ascontiguousarray(coords)

    return NaFlexImage(
        patches=patches.astype(target_dtype, copy=False),
        coords=coords.astype(np.int32, copy=False),
        grid_shape=np.array([grid_h, grid_w], dtype=np.int32),
    )


def preprocess_naflex(
    image: Any,
    *,
    patch_size: int | Sequence[int] = 16,
    max_patches: int = 256,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    resampling: Literal["bicubic", "bilinear"] = "bicubic",
    dtype: npt.DTypeLike = np.float32,
) -> NaFlexImage:
    """Aspect-ratio-preserving NaFlex preprocessing for Vision Transformers.

    Accepts a file path (``str | os.PathLike``), a ``PIL.Image.Image``, or a
    ``uint8`` ``(H, W, 3)`` RGB NumPy array. Resizes to an aspect-ratio-preserving
    grid of at most ``max_patches`` patches, scales pixels to ``[0, 1]``,
    optionally applies per-channel ``(x - mean) / std`` normalization in float32,
    and returns a padded :class:`NaFlexImage` in *dtype*.
    """
    ph, pw = _normalize_patch_size(patch_size)
    _validate_positive_int(max_patches, name="max_patches")
    mean_tuple, std_tuple = _validate_mean_std(mean, std, num_channels=3)
    if resampling not in _RESAMPLING_MODES:
        raise ValueError(
            f"resampling must be one of {_RESAMPLING_MODES}, got {resampling!r}."
        )
    target_dtype = _validate_float_dtype(dtype)

    Image = _require_pillow()

    if isinstance(image, (str, os.PathLike)):
        with Image.open(Path(image)) as opened:
            pil_img = opened.convert("RGB")
        width, height = pil_img.size
        array_hwc: np.ndarray | None = None
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB") if image.mode != "RGB" else image
        width, height = pil_img.size
        array_hwc = None
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise ValueError(
                "preprocess_naflex expects a path, PIL.Image.Image, or uint8 "
                f"(H, W, 3) RGB NumPy array; got dtype={image.dtype}. Use "
                "patchify_array for already-normalized floating (C, H, W) arrays."
            )
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "preprocess_naflex expects an HWC RGB array of shape (H, W, 3), "
                f"not CHW or grayscale; got shape {image.shape}."
            )
        height, width = int(image.shape[0]), int(image.shape[1])
        array_hwc = np.ascontiguousarray(image)
        pil_img = None
    else:
        raise TypeError(
            "preprocess_naflex expects a path, PIL.Image.Image, or uint8 "
            f"(H, W, 3) NumPy array; got {type(image).__name__}."
        )

    if height <= 0 or width <= 0:
        raise ValueError(f"Image must have positive dimensions, got {height}x{width}.")

    grid_h, grid_w = naflex_grid_size(
        height, width, patch_size=(ph, pw), max_patches=max_patches
    )
    target_h = grid_h * ph
    target_w = grid_w * pw

    if (target_h, target_w) != (height, width):
        if pil_img is None:
            pil_img = Image.fromarray(array_hwc, mode="RGB")
        resample_filter = (
            Image.Resampling.BICUBIC
            if resampling == "bicubic"
            else Image.Resampling.BILINEAR
        )
        pil_img = pil_img.resize((target_w, target_h), resample=resample_filter)
        rgb = np.asarray(pil_img, dtype=np.uint8)
    elif array_hwc is not None:
        rgb = array_hwc
    else:
        rgb = np.asarray(pil_img, dtype=np.uint8)

    chw = rgb.transpose(2, 0, 1).astype(np.float32) * np.float32(1.0 / 255.0)
    if mean_tuple is not None and std_tuple is not None:
        mean_arr = np.asarray(mean_tuple, dtype=np.float32)[:, None, None]
        std_arr = np.asarray(std_tuple, dtype=np.float32)[:, None, None]
        chw = (chw - mean_arr) / std_arr

    return patchify_array(
        chw.astype(target_dtype, copy=False),
        patch_size=(ph, pw),
        max_patches=max_patches,
    )


def collate_naflex(
    examples: Sequence[NaFlexImage],
    *,
    max_patches: int | None = None,
) -> NaFlexImage:
    """Collate unbatched :class:`NaFlexImage` items into one padded batch.

    Shorter items are tail-padded with zero patches and ``(-1, -1)`` coordinates
    to ``max_patches`` (or the longest item in *examples* when ``None``).
    """
    if not examples:
        raise ValueError("collate_naflex requires a non-empty sequence of NaFlexImage.")
    if max_patches is not None:
        _validate_positive_int(max_patches, name="max_patches")

    patch_arrays: list[np.ndarray] = []
    coord_arrays: list[np.ndarray] = []
    grid_arrays: list[np.ndarray] = []
    ref_patch_tail: tuple[int, int, int] | None = None
    ref_dtype: np.dtype | None = None

    for idx, item in enumerate(examples):
        if not isinstance(item, NaFlexImage):
            raise TypeError(
                f"examples[{idx}] must be a NaFlexImage, got {type(item).__name__}."
            )
        patches = np.asarray(item.patches)
        coords = np.asarray(item.coords)
        grid_shape = np.asarray(item.grid_shape)

        if patches.ndim != 4:
            raise ValueError(
                f"examples[{idx}].patches must have shape (N, C, ph, pw), "
                f"got {patches.shape}."
            )
        _validate_float_dtype(patches.dtype, label=f"examples[{idx}].patches.dtype")
        n_patches = int(patches.shape[0])
        if n_patches <= 0:
            raise ValueError(
                f"examples[{idx}].patches must have at least one slot, got {patches.shape}."
            )
        if coords.shape != (n_patches, 2) or not np.issubdtype(
            coords.dtype, np.integer
        ):
            raise ValueError(
                f"examples[{idx}].coords must be an integer array of shape "
                f"({n_patches}, 2), got shape={coords.shape}, dtype={coords.dtype}."
            )
        if grid_shape.shape != (2,) or not np.issubdtype(grid_shape.dtype, np.integer):
            raise ValueError(
                f"examples[{idx}].grid_shape must be an integer array of shape (2,), "
                f"got shape={grid_shape.shape}, dtype={grid_shape.dtype}."
            )

        tail = (int(patches.shape[1]), int(patches.shape[2]), int(patches.shape[3]))
        if ref_patch_tail is None:
            ref_patch_tail = tail
            ref_dtype = patches.dtype
        else:
            if tail != ref_patch_tail:
                raise ValueError(
                    f"Mismatched patch shape in examples[{idx}]: expected "
                    f"(N, {ref_patch_tail[0]}, {ref_patch_tail[1]}, {ref_patch_tail[2]}), "
                    f"got {patches.shape}."
                )
            if patches.dtype != ref_dtype:
                raise ValueError(
                    f"Mismatched patch dtype in examples[{idx}]: expected "
                    f"{ref_dtype}, got {patches.dtype}."
                )

        patch_arrays.append(patches)
        coord_arrays.append(coords.astype(np.int32, copy=False))
        grid_arrays.append(grid_shape.astype(np.int32, copy=False))

    max_len = max(p.shape[0] for p in patch_arrays)
    target_len = max_len if max_patches is None else max_patches
    if target_len < max_len:
        raise ValueError(
            f"max_patches ({target_len}) is smaller than the longest example ({max_len})."
        )

    assert ref_patch_tail is not None and ref_dtype is not None
    batch_size = len(examples)
    out_patches = np.zeros((batch_size, target_len, *ref_patch_tail), dtype=ref_dtype)
    out_coords = np.full((batch_size, target_len, 2), -1, dtype=np.int32)
    out_grids = np.stack(grid_arrays, axis=0)

    for i, (patches, coords) in enumerate(zip(patch_arrays, coord_arrays, strict=True)):
        n = patches.shape[0]
        out_patches[i, :n] = patches
        out_coords[i, :n] = coords

    return NaFlexImage(
        patches=out_patches,
        coords=out_coords,
        grid_shape=out_grids,
    )
