"""Checks of quantized models, and conversion of reports to finite JSON values."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import jax
import lignax
import numpy as np


def to_finite_json(obj: Any) -> Any:
    """Convert dataclasses, mappings, sequences, and array scalars to plain JSON values.

    Raises:
        ValueError: If a number is NaN or infinite.
        TypeError: If a value has no JSON counterpart.
    """
    return _to_finite_json(obj, "report")


class Report:
    """Base class of the report dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this report."""
        return to_finite_json(self)


def _to_finite_json(obj: Any, where: str) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"{where} is {obj}, but reports hold finite numbers only.")
        return obj
    if isinstance(obj, (jax.Array, np.ndarray, np.generic)):
        return _to_finite_json(np.asarray(obj).tolist(), where)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            field.name: _to_finite_json(
                getattr(obj, field.name), f"{where}.{field.name}"
            )
            for field in dataclasses.fields(obj)
        }
    if isinstance(obj, Mapping):
        for key in obj:
            if not isinstance(key, str):
                raise TypeError(f"{where} has the non-string key {key!r}.")
        return {
            key: _to_finite_json(value, f"{where}[{key!r}]")
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [
            _to_finite_json(item, f"{where}[{index}]") for index, item in enumerate(obj)
        ]
    raise TypeError(f"{where} has type {type(obj).__name__}, which JSON cannot hold.")


def _health(leaves: list[Any]) -> dict[str, Any]:
    return lignax.quantizer_health(leaves, include_qarray=True)


_jitted_health = jax.jit(_health)


def audit_health(model: Any) -> dict[str, Any]:
    """Return ``lignax`` quantizer health of *model*, weights included, as Python scalars.

    Raises:
        ValueError: If a scale is not finite, or a quantized leaf is inconsistent.
    """
    leaves = {
        path: leaf
        for _, path, leaf, _ in lignax.paths.iter_tree_leaves(model)
        if lignax.paths.is_atomic_node(leaf)
    }
    for path, leaf in leaves.items():
        lignax.validate_node_integrity(leaf, path=path)
    # On CUDA, a program that reads 2-bit codes and reduces them can miscount.
    has_2_bit_codes = any(
        isinstance(leaf, lignax.QArray) and leaf.encoding.format.bits == 2
        for leaf in leaves.values()
    )
    measure = _health if has_2_bit_codes else _jitted_health
    health = jax.device_get(measure(list(leaves.values())))
    paths = list(leaves)
    health["per_leaf"] = {
        paths[int(index)]: entry for index, entry in health["per_leaf"].items()
    }
    if health["nonfinite_scale_count"]:
        broken = [
            path
            for path, entry in health["per_leaf"].items()
            if entry["nonfinite_scale_count"]
        ]
        raise ValueError(
            f"The quantization scales of {', '.join(broken)} are not finite, as when the "
            "values they were made from are not."
        )

    return jax.tree.map(lambda value: value.item(), health)


__all__ = [
    "Report",
    "audit_health",
    "to_finite_json",
]
