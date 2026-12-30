"""Import firewall tests for meristax.multimodal and lazy host helpers."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "meristax"


def _run_fresh_python(snippet: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import meristax.multimodal",
        "from meristax.multimodal import prepare_input, EmbeddingGemma2PreprocessingSpec, TASK_PROMPTS",
        "import meristax.multimodal.preprocessing",
        "import meristax.language",
        "from meristax.language import SentencePieceTokenizer, ClipBpeTokenizer, load_tokenizer_json",
        "import meristax.audio",
        "from meristax.audio.io import decode_pcm16_wav, mono_float32, resample_sinc_interp_hann",
        "import meristax.vision",
        "from meristax.vision import NaFlexImage, NaFlexPreprocessingSpec, collate_naflex, naflex_grid_size, patchify_array, preprocess_naflex",
        "import meristax.vision.naflex",
        "from meristax.vision import ImagePreprocessingSpec, ImageTransform, PreparedImage, get_image_preprocessing_spec; get_image_preprocessing_spec('libreyolo26_n')",
    ],
)
def test_host_helpers_never_import_jax_or_hub_or_lignax(import_stmt: str):
    snippet = f"""
import sys
{import_stmt}
for forbidden in ("jax", "equinox", "huggingface_hub", "lignax", "torch", "tensorflow"):
    assert forbidden not in sys.modules, f"{{forbidden}} was eagerly imported by: {import_stmt}"
assert "meristax.multimodal.models" not in sys.modules
assert "meristax.language.models" not in sys.modules
assert "meristax.vision.models" not in sys.modules
"""
    _run_fresh_python(snippet)


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _iter_module_level_stmts(stmts: list[ast.stmt]):
    for node in stmts:
        # Skip function/class bodies (deferred imports) and TYPE_CHECKING guards.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        if isinstance(node, ast.If):
            if not _is_type_checking_guard(node.test):
                yield from _iter_module_level_stmts(node.body)
            yield from _iter_module_level_stmts(node.orelse)
        elif isinstance(node, (ast.Try, ast.TryStar)):
            yield from _iter_module_level_stmts(node.body)
            for handler in node.handlers:
                yield from _iter_module_level_stmts(handler.body)
            yield from _iter_module_level_stmts(node.orelse)
            yield from _iter_module_level_stmts(node.finalbody)
        elif isinstance(
            node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)
        ):
            yield from _iter_module_level_stmts(node.body)
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                yield from _iter_module_level_stmts(node.orelse)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                yield from _iter_module_level_stmts(case.body)


def _top_level_imported_modules_from_source(
    source: str, *, pkg_parts: tuple[str, ...], filename: str = "<string>"
) -> list[str]:
    tree = ast.parse(source, filename=filename)
    imported: list[str] = []
    for node in _iter_module_level_stmts(tree.body):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
                base = ".".join(base_parts)
                full_module = f"{base}.{node.module}" if node.module else base
            else:
                full_module = node.module or ""
            if full_module:
                imported.append(full_module)
                imported.extend(
                    f"{full_module}.{alias.name}"
                    for alias in node.names
                    if alias.name != "*"
                )
    return imported


def _top_level_imported_modules(py_file: Path) -> list[str]:
    pkg_parts = py_file.relative_to(SRC_ROOT.parent).with_suffix("").parts[:-1]
    return _top_level_imported_modules_from_source(
        py_file.read_text(encoding="utf-8"),
        pkg_parts=pkg_parts,
        filename=str(py_file),
    )


def _assert_no_top_level_imports(package_dir: Path, forbidden_roots: set[str]) -> None:
    for py_file in sorted(package_dir.rglob("*.py")):
        for target in _top_level_imported_modules(py_file):
            for root in forbidden_roots:
                assert not (target == root or target.startswith(f"{root}.")), (
                    f"{py_file} top-level imports forbidden {target}"
                )


def test_import_scanner_catches_control_flow_and_skips_type_checking():
    source = """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import meristax.quantize
else:
    import meristax.vision
try:
    from ..multimodal import preprocessing
except ImportError:
    pass
def deferred():
    import meristax.training
"""
    found = _top_level_imported_modules_from_source(
        source, pkg_parts=("meristax", "audio")
    )
    assert "meristax.quantize" not in found
    assert "meristax.vision" in found
    assert "meristax.multimodal.preprocessing" in found
    assert "meristax.training" not in found


def test_multimodal_package_never_imports_forbidden_top_level_packages():
    forbidden_roots = {
        "meristax.training",
        "meristax.quantize",
        "meristax.vision",
        "meristax.tabular",
        "meristax.timeseries",
        "meristax.conversion",
        "jax2onnx",
        "lignax",
        "torch",
        "tensorflow",
    }
    _assert_no_top_level_imports(SRC_ROOT / "multimodal", forbidden_roots)


@pytest.mark.parametrize(
    "package_name",
    ["core", "vision", "language", "audio", "tabular", "timeseries"],
)
def test_lower_and_peer_packages_never_import_multimodal(package_name: str):
    _assert_no_top_level_imports(SRC_ROOT / package_name, {"meristax.multimodal"})


def test_registry_resolves_multimodal_models_from_cold_process():
    snippet = """
from meristax.registry import get_model_cls
cls = get_model_cls("embeddinggemma2", modality="multimodal")
assert cls.__name__ == "EmbeddingGemma2"
vcls = get_model_cls("embeddinggemma2_vision_tower", modality="multimodal")
assert vcls.__name__ == "EmbeddingGemma2VisionTower"
acls = get_model_cls("embeddinggemma2_audio_tower", modality="multimodal")
assert acls.__name__ == "EmbeddingGemma2AudioTower"
"""
    _run_fresh_python(snippet)
