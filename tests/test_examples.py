"""Run each script offline from an empty output directory."""

import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
EXTRAS = {
    "training/libreyolo26.py": "auxinax",
    "training/quantized_recovery.py": "auxinax",
    "training/quantized_classifier.py": "auxinax",
    "training/quantized_retrieval.py": "auxinax",
    "training/lora_auxinax.py": "auxinax",
    "training/full_ft_llrd_optax.py": "optax",
}


@pytest.mark.parametrize(
    "relative",
    [p.relative_to(EXAMPLES).as_posix() for p in sorted(EXAMPLES.rglob("*.py"))],
)
def test_example_runs(relative, tmp_path, monkeypatch, offline_example):
    assert f"]({relative})" in (EXAMPLES / "README.md").read_text()
    dependency = EXTRAS.get(relative)
    if dependency and importlib.util.find_spec(dependency) is None:
        if os.environ.get("MERISTAX_DOCS_STRICT") == "1":
            pytest.fail(f"{relative} requires {dependency}")
        pytest.skip(f"requires {dependency}")

    script = EXAMPLES / relative
    output = tmp_path / "candidates"
    args = [str(script)]
    if relative == "training/quantized_classifier.py":
        args.append(str(output))
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script), run_name="__main__")
    if len(args) == 2:
        report = json.loads((output / "comparison.json").read_text())
        assert report["selected"] is not None
