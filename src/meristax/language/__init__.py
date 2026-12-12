"""Language encoders and JAX-free host tokenizers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import (
        CausalTextTransformer,
        TextTransformerEncoder,
        TransformerEncoderStack,
        global_avg_pooling,
        sam31_text,
        tips_vitb14_hr_text,
        tips_vitg14_hr_text,
        tips_vitg14_lr_text,
        tips_vitl14_hr_text,
        tips_vits14_hr_text,
        tips_vitso400m14_hr_text,
    )
    from .tokenizers import (
        ClipBpeTokenizer,
        SentencePieceTokenizer,
        load_tokenizer_json,
    )

_TOKENIZER_EXPORTS = frozenset(
    {"ClipBpeTokenizer", "SentencePieceTokenizer", "load_tokenizer_json"}
)
_MODEL_EXPORTS = frozenset(
    {
        "CausalTextTransformer",
        "TextTransformerEncoder",
        "TransformerEncoderStack",
        "global_avg_pooling",
        "sam31_text",
        "tips_vitb14_hr_text",
        "tips_vitg14_hr_text",
        "tips_vitg14_lr_text",
        "tips_vitl14_hr_text",
        "tips_vits14_hr_text",
        "tips_vitso400m14_hr_text",
    }
)

__all__ = [
    "CausalTextTransformer",
    "ClipBpeTokenizer",
    "SentencePieceTokenizer",
    "TextTransformerEncoder",
    "TransformerEncoderStack",
    "global_avg_pooling",
    "load_tokenizer_json",
    "sam31_text",
    "tips_vitb14_hr_text",
    "tips_vitg14_hr_text",
    "tips_vitg14_lr_text",
    "tips_vitl14_hr_text",
    "tips_vits14_hr_text",
    "tips_vitso400m14_hr_text",
]


def __getattr__(name: str) -> object:
    if name in _TOKENIZER_EXPORTS:
        from . import tokenizers

        return getattr(tokenizers, name)
    if name in _MODEL_EXPORTS:
        from . import models

        return getattr(models, name)
    raise AttributeError(f"module 'meristax.language' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
