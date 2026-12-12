"""Import gate shared by tests of optional Meristax extras."""

import importlib
import os
from types import ModuleType

import pytest


def require_extra(module: str, extra: str | tuple[str, ...]) -> ModuleType:
    """Import *module*, failing in a CI job for *extra* and skipping elsewhere."""
    active = os.environ.get("MERISTAX_TEST_OPTIONAL_EXTRA")
    required = active in extra if isinstance(extra, tuple) else active == extra
    if required:
        return importlib.import_module(module)
    return pytest.importorskip(module)
