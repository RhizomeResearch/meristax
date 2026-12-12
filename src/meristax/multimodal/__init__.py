"""Multimodal host preprocessing, tokenizers, and fused model inputs.

Importing ``meristax.multimodal`` or its host helpers stays free of JAX and
Equinox so data-loading workers can prepare inputs without initialising a
device runtime. Pure-JAX multimodal models live under
:mod:`meristax.multimodal.models`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .preprocessing import (
        TASK_PROMPTS,
        EmbeddingGemma2Input,
        EmbeddingGemma2PreprocessingSpec,
        EmbeddingGemma2Tokenizer,
        PreprocessedVideo,
        collate_inputs,
        format_document,
        format_query,
        load_audio_wav,
        prepare_input,
        preprocess_audio,
        preprocess_image,
        preprocess_video,
    )

__all__ = [
    "TASK_PROMPTS",
    "EmbeddingGemma2Input",
    "EmbeddingGemma2PreprocessingSpec",
    "EmbeddingGemma2Tokenizer",
    "PreprocessedVideo",
    "collate_inputs",
    "format_document",
    "format_query",
    "load_audio_wav",
    "prepare_input",
    "preprocess_audio",
    "preprocess_image",
    "preprocess_video",
]


def __getattr__(name: str):
    if name in __all__:
        module = importlib.import_module(".preprocessing", package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
