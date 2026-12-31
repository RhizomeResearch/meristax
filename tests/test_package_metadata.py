import importlib.metadata
import tomllib
from pathlib import Path

from packaging.specifiers import SpecifierSet

import meristax

PYTHON_CLASSIFIER_PREFIX = "Programming Language :: Python :: "
SUPPORTED_PYTHON_VERSIONS = {"3.12", "3.13", "3.14"}


def _python_versions(classifiers):
    return {
        classifier.removeprefix(PYTHON_CLASSIFIER_PREFIX)
        for classifier in classifiers
        if classifier.startswith(PYTHON_CLASSIFIER_PREFIX)
    }


def test_python_support_metadata_matches_project_configuration():
    pyproject = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text()
    )["project"]
    package_metadata = importlib.metadata.metadata("meristax")

    assert pyproject["requires-python"] == ">=3.12,<3.15"
    assert SpecifierSet(package_metadata["Requires-Python"]) == SpecifierSet(
        pyproject["requires-python"]
    )
    assert _python_versions(pyproject["classifiers"]) == SUPPORTED_PYTHON_VERSIONS
    assert (
        _python_versions(package_metadata.get_all("Classifier"))
        == SUPPORTED_PYTHON_VERSIONS
    )


def test_stable_release_metadata_and_documents_are_present():
    root = Path(__file__).parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    package_metadata = importlib.metadata.metadata("meristax")

    assert pyproject["version"] == package_metadata["Version"] == meristax.__version__
    assert package_metadata["License-Expression"] == "MIT AND Apache-2.0"
    assert "Development Status :: 5 - Production/Stable" in pyproject["classifiers"]
    assert "Development Status :: 5 - Production/Stable" in package_metadata.get_all(
        "Classifier"
    )
    for relative_path in (
        "CHANGELOG.md",
        "docs/reference/licensing/sam3-provenance.md",
        "docs/reference/licensing/t0-source-provenance.md",
        "docs/reference/compatibility.md",
        "docs/reference/stability.md",
        "docs/how-to/timeseries.md",
        "LICENSE.md",
        "LICENSES/Apache-2.0.txt",
        "LICENSES/pretrained/README.md",
        "LICENSES/pretrained/ast-BSD-3-Clause.txt",
        "LICENSES/pretrained/dinov2-Apache-2.0.txt",
        "LICENSES/pretrained/dinov3-License.md",
        "LICENSES/pretrained/eupe-FAIR-Noncommercial-Research-License.md",
        "LICENSES/pretrained/libreyolo26-Apache-2.0.txt",
        "LICENSES/pretrained/sam-License.md",
        "LICENSES/pretrained/siglip2-Apache-2.0.txt",
        "LICENSES/pretrained/t0-alpha-Apache-2.0.txt",
        "LICENSES/pretrained/tabpfn-3-License-v1.0.txt",
        "LICENSES/pretrained/tips-Apache-2.0.txt",
        "LICENSES/tfc-t0-APACHE-2.0.txt",
        "models/huggingface/NOTICE",
        "models/huggingface/README.md",
        "models/huggingface/repositories.toml",
        "NOTICE",
    ):
        assert (root / relative_path).is_file()

    readme = (root / "README.md").read_text()
    assert "[Checkpoint compatibility](docs/reference/compatibility.md)" in readme
    changelog = (root / "CHANGELOG.md").read_text()
    assert f"## [{meristax.__version__}]" in changelog
    index = (root / "docs/index.md").read_text()
    assert index.startswith(f"# Meristax {meristax.__version__} Documentation")
    assert "### Equimo 2 compatibility" in changelog
    assert "[Meristax compatibility](docs/reference/compatibility.md)" in changelog
    assert "[stability policy](docs/reference/stability.md)" in readme
    assert "[time-series guide](docs/how-to/timeseries.md)" in readme
    assert "[MIT License](LICENSE.md)" in readme
    assert "[NOTICE](NOTICE)" in readme
    assert "[pretrained-model license index](LICENSES/pretrained/README.md)" in readme
    assert "[T0 Apache-2.0 license](LICENSES/tfc-t0-APACHE-2.0.txt)" in readme
