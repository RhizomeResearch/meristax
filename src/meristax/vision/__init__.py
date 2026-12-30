"""Vision models, layers, IO utilities, and JAX-free NaFlex preprocessing.

Importing ``meristax.vision`` or its NaFlex host helpers stays free of JAX and
Equinox so data-loading workers can prepare patch sequences without initialising
a device runtime. Pure-JAX vision models live under :mod:`meristax.vision.models`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .image_preprocessing import (
        ImagePreprocessingSpec,
        ImageTransform,
        PreparedImage,
        get_image_preprocessing_spec,
    )
    from .naflex import (
        NaFlexImage,
        NaFlexPreprocessingSpec,
        collate_naflex,
        naflex_grid_size,
        patchify_array,
        preprocess_naflex,
    )

__all__ = [
    "ImagePreprocessingSpec",
    "ImageTransform",
    "NaFlexImage",
    "NaFlexPreprocessingSpec",
    "PreparedImage",
    "collate_naflex",
    "get_image_preprocessing_spec",
    "naflex_grid_size",
    "patchify_array",
    "preprocess_naflex",
]


def __getattr__(name: str):
    if name in (
        "ImagePreprocessingSpec",
        "ImageTransform",
        "PreparedImage",
        "get_image_preprocessing_spec",
    ):
        return getattr(
            importlib.import_module(".image_preprocessing", package=__name__), name
        )
    if name in __all__:
        module = importlib.import_module(".naflex", package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
