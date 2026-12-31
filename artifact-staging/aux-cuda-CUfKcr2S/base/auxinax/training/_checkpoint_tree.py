"""Describe checkpoint trees without serializing Python object constructors."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import numpy as np

from auxinax.optim.codecs import EncodedStateLeaf, _is_encoded_state_leaf

from ._fingerprint import encode_path

# Describe step-state dataclasses by field name so checkpoints validate field names explicitly.
_FIELD_SCHEMA_DATACLASSES = frozenset(
    {
        "auxinax.training.config.RNGStreams",
        "auxinax.training.config.StepCounters",
    }
)

# Optional checkpoint components whose presence the manifest records.
OPTIONAL_COMPONENTS = (
    "master_params",
    "accumulation",
    "model_state",
    "loss_scale",
    "rng",
    "counters",
    "adalora_state",
)


def checkpoint_parts(checkpoint: Any) -> dict[str, Any]:
    """Return the mutable components stored by an optimizer checkpoint."""
    return {name: getattr(checkpoint, name) for name in ("state", *OPTIONAL_COMPONENTS)}


def _registered_children(node: Any):
    # Visit one level at a time. Recursive flattening would discard nested
    # mapping keys and codec metadata before the schema could validate them.
    return jax.tree_util.tree_flatten_with_path(
        node, is_leaf=lambda path, _: bool(path), is_leaf_takes_path=True
    )


def describe_tree(value: Any) -> tuple[dict[str, Any], list[Any]]:
    """Describe supported containers and array leaves in deterministic order."""
    leaves: list[Any] = []

    def visit(node: Any, depth: int) -> dict[str, Any]:
        if depth > 64:
            raise ValueError("checkpoint tree exceeds maximum depth (64).")
        # Shape-only leaves describe restore targets without allocating them.
        if isinstance(node, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
            dtype = node.dtype
            if (
                not jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key)
                and np.dtype(dtype).hasobject
            ):
                raise TypeError(
                    "object arrays cannot be saved in optimizer checkpoints."
                )
            index = len(leaves)
            leaves.append(node)
            return {
                "kind": "array",
                "index": index,
                "shape": list(node.shape),
                "dtype": str(dtype),
                "scope": _array_scope(node),
            }
        if node is None:
            return {"kind": "none"}
        if type(node) in (bool, int, float, str):
            if isinstance(node, float) and not math.isfinite(node):
                raise ValueError("nonfinite Python checkpoint scalar is unsupported.")
            return {"kind": "scalar", "type": type(node).__name__, "value": node}
        if type(node) is dict:
            keys = sorted(node, key=lambda key: (type(key).__name__, str(key)))
            if any(type(key) not in (str, int) for key in keys):
                raise TypeError(
                    "checkpoint dictionaries require string or integer keys."
                )
            return {
                "kind": "dict",
                "keys": keys,
                "children": [visit(node[key], depth + 1) for key in keys],
            }
        if isinstance(node, tuple) and hasattr(node, "_fields"):
            return {
                "kind": "namedtuple",
                "type": _type_name(node),
                "fields": list(node._fields),
                "children": [visit(child, depth + 1) for child in node],
            }
        if type(node) in (tuple, list):
            return {
                "kind": type(node).__name__,
                "children": [visit(child, depth + 1) for child in node],
            }
        if _is_encoded_state_leaf(node):
            return {
                "kind": "encoded_state_leaf",
                "type": _type_name(node),
                "codec_id": node.codec_id,
                "role": node.role,
                "logical_shape": list(node.logical_shape),
                "metadata": node.metadata(),
                "children": [visit(buf, depth + 1) for buf in node.buffers],
            }
        if callable(getattr(node, "tree_flatten", None)):
            children, _ = node.tree_flatten()
            return {
                "kind": "pytree",
                "type": _type_name(node),
                "children": [visit(child, depth + 1) for child in children],
            }
        if (
            not isinstance(node, type)
            and _type_name(node) not in _FIELD_SCHEMA_DATACLASSES
        ):
            children, definition = _registered_children(node)
            if definition.node_data() is not None:
                schema = {
                    "kind": "registered_pytree",
                    "type": _type_name(node),
                    "children": [visit(child, depth + 1) for _, child in children],
                }
                if children:
                    schema["keys"] = [encode_path(path) for path, _ in children]
                return schema
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            fields = [field.name for field in dataclasses.fields(node)]
            return {
                "kind": "dataclass",
                "type": _type_name(node),
                "fields": fields,
                "children": [visit(getattr(node, name), depth + 1) for name in fields],
            }
        raise TypeError(f"unsupported checkpoint node: {_type_name(node)}.")

    return visit(value, 0), leaves


def match_tree_schema(actual: Any, expected: Any, *, path: str = "checkpoint") -> None:
    """Validate an encoded tree against a trusted local tree descriptor."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        raise TypeError(f"{path} has malformed state schema.")
    if actual.keys() != expected.keys():
        raise ValueError(f"{path} state schema fields mismatch.")
    # Scalar values come from the checkpoint and array placement from the restore
    # template; children are matched recursively.
    if any(
        not _strict_json_equal(actual[key], expected[key])
        for key in expected.keys() - {"value", "scope", "children"}
    ):
        raise ValueError(f"{path} state schema mismatch.")
    if "children" in expected:
        actual_children = actual.get("children")
        expected_children = expected["children"]
        if not isinstance(actual_children, list) or len(actual_children) != len(
            expected_children
        ):
            raise ValueError(f"{path} state schema child count mismatch.")
        for index, (actual_child, expected_child) in enumerate(
            zip(actual_children, expected_children, strict=True)
        ):
            match_tree_schema(actual_child, expected_child, path=f"{path}/{index}")


def restore_tree(template: Any, schema: dict[str, Any], arrays: list[Any]) -> Any:
    """Rebuild using only types and static fields from a trusted template."""
    kind = schema["kind"]
    if kind == "array":
        return arrays[schema["index"]]
    if kind == "none":
        return None
    if kind == "scalar":
        return schema["value"]
    children = schema["children"]
    if kind == "dict":
        return {
            key: restore_tree(template[key], child, arrays)
            for key, child in zip(schema["keys"], children, strict=True)
        }
    if kind in ("list", "tuple", "namedtuple"):
        values = [
            restore_tree(item, child, arrays)
            for item, child in zip(template, children, strict=True)
        ]
        if kind == "list":
            return values
        if kind == "namedtuple":
            return type(template)(*values)
        return tuple(values)
    if kind == "dataclass":
        return dataclasses.replace(
            template,
            **{
                name: restore_tree(getattr(template, name), child, arrays)
                for name, child in zip(schema["fields"], children, strict=True)
            },
        )
    if kind == "encoded_state_leaf":
        if not _is_encoded_state_leaf(template):
            raise ValueError(
                "checkpoint node kind 'encoded_state_leaf' does not match "
                f"template {_type_name(template)!r}."
            )
        restored_buffers = tuple(
            restore_tree(item, child, arrays)
            for item, child in zip(template.buffers, children, strict=True)
        )
        return EncodedStateLeaf(
            buffers=restored_buffers,
            codec_id=template.codec_id,
            role=template.role,
            logical_shape=template.logical_shape,
            metadata_items=template.metadata_items,
        )
    if kind == "pytree":
        template_children, auxiliary = template.tree_flatten()
        values = [
            restore_tree(item, child, arrays)
            for item, child in zip(template_children, children, strict=True)
        ]
        return type(template).tree_unflatten(auxiliary, values)
    if kind == "registered_pytree":
        template_children, definition = _registered_children(template)
        if definition.node_data() is None:
            raise ValueError(
                "checkpoint node kind 'registered_pytree' does not match "
                f"non-registered template {_type_name(template)!r}."
            )
        values = [
            restore_tree(item, child, arrays)
            for (_, item), child in zip(template_children, children, strict=True)
        ]
        return definition.unflatten(values)
    raise ValueError(f"unknown checkpoint node kind: {kind!r}.")


def _strict_json_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_json_equal(lhs, rhs) for lhs, rhs in zip(left, right, strict=True)
        )
    return bool(left == right)


def _type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _array_scope(value: Any) -> str:
    # Host arrays and unsharded shape-only leaves hold one per-process value.
    sharding = getattr(value, "sharding", None)
    if sharding is None:
        return "local"
    devices = sharding.device_set
    return (
        "global"
        if len(devices) > 1
        or any(device.process_index != jax.process_index() for device in devices)
        else "local"
    )
