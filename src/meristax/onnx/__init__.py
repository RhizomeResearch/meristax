"""Lazy ONNX validation, export, and verification facade for Meristax models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._export import export_onnx
    from ._profiles import (
        OnnxProfileIssue,
        OnnxProfileName,
        OnnxProfileReport,
        validate_onnx_profile,
    )
    from ._verify import OnnxVerificationReport, OutputDiffStats, verify_onnx

__all__ = (
    "OnnxProfileIssue",
    "OnnxProfileName",
    "OnnxProfileReport",
    "OnnxVerificationReport",
    "OutputDiffStats",
    "export_onnx",
    "validate_onnx_profile",
    "verify_onnx",
)

_EXPORTS: dict[str, tuple[str, str]] = {
    "OnnxProfileIssue": ("meristax.onnx._profiles", "OnnxProfileIssue"),
    "OnnxProfileName": ("meristax.onnx._profiles", "OnnxProfileName"),
    "OnnxProfileReport": ("meristax.onnx._profiles", "OnnxProfileReport"),
    "validate_onnx_profile": ("meristax.onnx._profiles", "validate_onnx_profile"),
    "export_onnx": ("meristax.onnx._export", "export_onnx"),
    "OnnxVerificationReport": ("meristax.onnx._verify", "OnnxVerificationReport"),
    "OutputDiffStats": ("meristax.onnx._verify", "OutputDiffStats"),
    "verify_onnx": ("meristax.onnx._verify", "verify_onnx"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
