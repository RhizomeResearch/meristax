import builtins
from types import SimpleNamespace

import pytest

from meristax.conversion.utils import convert_params_from_torch
from meristax.language.tokenizers import _require_tokenizers
from meristax.multimodal.preprocessing import preprocess_image
from meristax.onnx import export_onnx, verify_onnx
from meristax.utils import PCAVisualizer, plot_image_and_feature_map
from meristax.vision.io import load_image
from meristax.vision.naflex import preprocess_naflex


def _make_import_fail(monkeypatch, missing_package, substitutes=None):
    original_import = builtins.__import__
    missing_error = ImportError(f"No module named {missing_package!r}")
    substitutes = substitutes or {}

    def import_with_missing_package(name, *args, **kwargs):
        if name == missing_package or name.startswith(f"{missing_package}."):
            raise missing_error
        if name in substitutes:
            return substitutes[name]
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_missing_package)
    return missing_error


def _assert_recovery_message(exc_info, cause, extra):
    assert exc_info.value.__cause__ is cause
    message = str(exc_info.value)
    assert f"'{extra}' extra" in message
    assert f'pip install "meristax[{extra}]"' in message


def test_pca_visualizer_missing_sklearn_names_extras_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "sklearn")

    with pytest.raises(ImportError) as exc_info:
        PCAVisualizer(object())

    _assert_recovery_message(exc_info, cause, "extras")


def test_plot_missing_matplotlib_names_extras_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "matplotlib")

    with pytest.raises(ImportError) as exc_info:
        plot_image_and_feature_map(object(), object(), "unused.png")

    _assert_recovery_message(exc_info, cause, "extras")


def test_load_image_missing_pillow_names_extras_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "PIL")

    with pytest.raises(ImportError) as exc_info:
        load_image("unused.png")

    _assert_recovery_message(exc_info, cause, "extras")


def test_conversion_missing_torch_names_torch_extra(monkeypatch):
    cause = _make_import_fail(
        monkeypatch, "torch", substitutes={"timm": SimpleNamespace()}
    )

    with pytest.raises(ImportError) as exc_info:
        convert_params_from_torch(None, {}, {}, {}, [], [])

    _assert_recovery_message(exc_info, cause, "torch")


def test_tokenizer_missing_dependency_names_tokenizers_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "tokenizers")

    with pytest.raises(ImportError) as exc_info:
        _require_tokenizers()

    _assert_recovery_message(exc_info, cause, "tokenizers")


def test_multimodal_preprocess_image_missing_pillow_names_multimodal_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "PIL")

    with pytest.raises(ImportError) as exc_info:
        preprocess_image(object())

    _assert_recovery_message(exc_info, cause, "multimodal")


def test_vision_preprocess_naflex_missing_pillow_names_extras_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "PIL")

    with pytest.raises(ImportError) as exc_info:
        preprocess_naflex(object())

    _assert_recovery_message(exc_info, cause, "extras")


@pytest.mark.parametrize("missing_package", ("jax2onnx", "onnx", "onnx_ir"))
def test_export_onnx_missing_dependency_names_onnx_extra(monkeypatch, missing_package):
    substitutes = {
        pkg: SimpleNamespace()
        for pkg in ("jax2onnx", "onnx", "onnx_ir")
        if pkg != missing_package
    }
    cause = _make_import_fail(monkeypatch, missing_package, substitutes=substitutes)

    with pytest.raises(ImportError) as exc_info:
        export_onnx(object(), lambda m, x: x, inputs=[(1,)])  # type: ignore[arg-type]

    _assert_recovery_message(exc_info, cause, "onnx")
    assert missing_package in str(exc_info.value)


def test_verify_onnx_missing_onnx_names_onnx_extra(monkeypatch):
    cause = _make_import_fail(monkeypatch, "onnx")

    with pytest.raises(ImportError) as exc_info:
        verify_onnx(object(), object(), lambda m, x: x, [(object(),)])  # type: ignore[arg-type]

    _assert_recovery_message(exc_info, cause, "onnx")


def test_verify_onnx_missing_onnxruntime_names_runtime_packages(monkeypatch):
    cause = _make_import_fail(
        monkeypatch, "onnxruntime", substitutes={"onnx": SimpleNamespace()}
    )

    with pytest.raises(ImportError) as exc_info:
        verify_onnx(object(), object(), lambda m, x: x, [(object(),)])  # type: ignore[arg-type]

    assert exc_info.value.__cause__ is cause
    message = str(exc_info.value)
    assert "onnxruntime" in message
    assert "onnxruntime-gpu" in message
    assert "meristax[onnx]" not in message
