"""Shared lazy quantization inspection, ownership, counting, and hashing helpers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
import sys
from collections.abc import Collection, Iterator, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from .tags import Path, Tagger, canonical_tags_for_path

REMAT_SAVE_NAME = "meristax.remat_save"
QARRAY_CHILD_FIELDS: tuple[str, ...] = (
    "values",
    "scale",
    "zero_point",
    "global_scale",
)

_MISSING = object()


def _is_lignax_instance(node: Any) -> bool:
    return "lignax" in sys.modules and type(node).__module__.startswith("lignax.")


def is_qarray(node: Any) -> bool:
    """Return whether *node* is a ``lignax.QArray`` without importing ``lignax``."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, lignax.QArray)


def is_fake_quantized(node: Any) -> bool:
    """Return whether *node* is a ``lignax.FakeQuantized`` without importing ``lignax``."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, lignax.FakeQuantized)


def is_quantized_weight(node: Any) -> bool:
    """Return whether *node* is a ``QArray`` or ``FakeQuantized`` weight container."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, (lignax.QArray, lignax.FakeQuantized))


def is_fixed_code_weight(node: Any) -> bool:
    """Identify a trainable dequantizer without importing the quantize package."""
    return bool(getattr(type(node), "_is_fixed_code_weight", False))


def is_resolution_wrapper(node: Any) -> bool:
    """Return whether *node* is an ephemeral per-layer quantization resolution wrapper."""

    return bool(getattr(node, "_is_resolution_wrapper", False))


def is_peft_wrapper(node: Any) -> bool:
    """Return whether *node* declares the ``_is_peft_wrapper`` class marker."""

    return bool(getattr(node, "_is_peft_wrapper", False))


def has_peft_wrappers(tree: Any) -> bool:
    """Return whether *tree* contains any module marked with ``_is_peft_wrapper``."""

    return any(
        is_peft_wrapper(leaf) for leaf in jtu.tree_leaves(tree, is_leaf=is_peft_wrapper)
    )


def has_quantized_nodes(tree: Any) -> bool:
    """Return whether *tree* contains any ``QArray`` or ``FakeQuantized`` weight node."""

    if "lignax" not in sys.modules:
        return False
    return any(
        is_quantized_weight(leaf)
        for leaf in jtu.tree_leaves(tree, is_leaf=is_quantized_weight)
    )


def iter_qarray_children(qarray: Any) -> Iterator[tuple[str, Any]]:
    """Yield ``(field_name, value)`` for each non-``None`` array slot on a ``QArray``."""

    for field_name in QARRAY_CHILD_FIELDS:
        value = getattr(qarray, field_name, None)
        if value is not None:
            yield field_name, value


def _is_wrapper_or_quantized(node: Any) -> bool:
    return (
        is_resolution_wrapper(node)
        or is_quantized_weight(node)
        or is_fixed_code_weight(node)
    )


def has_unwrapped_quantized_nodes(tree: Any) -> bool:
    """Return whether *tree* holds any quantized weight outside a resolution wrapper."""

    if "lignax" not in sys.modules:
        return False
    return any(
        is_quantized_weight(leaf) or is_fixed_code_weight(leaf)
        for leaf in jtu.tree_leaves(tree, is_leaf=_is_wrapper_or_quantized)
    )


class _StashedWrapperSlot:
    """Internal sentinel holding the index of a stashed resolution wrapper during resolve."""

    __slots__ = ("index",)

    def __init__(self, index: int) -> None:
        self.index = index


def resolve_unwrapped[T](
    tree: T,
    *,
    key: Any = None,
    partition_axes: Any = None,
    prefix: str = "",
) -> T:
    """Resolve unwrapped quantized weights via ``lignax.resolve`` while preserving wrappers."""

    if "lignax" not in sys.modules:
        return tree

    has_unwrapped = False
    needs_rewrite = False
    for leaf in jtu.tree_leaves(tree, is_leaf=_is_wrapper_or_quantized):
        if is_fixed_code_weight(leaf):
            has_unwrapped = needs_rewrite = True
        elif is_quantized_weight(leaf):
            has_unwrapped = True
        elif is_resolution_wrapper(leaf):
            needs_rewrite = True
        if has_unwrapped and needs_rewrite:
            break
    if not has_unwrapped:
        return tree

    import lignax

    if not needs_rewrite:
        return lignax.resolve(
            tree,
            key=key,
            partition_axes=partition_axes,
            prefix=prefix,
        )

    wrappers: list[Any] = []

    def _stash(node: Any) -> Any:
        if is_fixed_code_weight(node):
            return node.dequantize()
        if is_resolution_wrapper(node):
            idx = len(wrappers)
            wrappers.append(node)
            return _StashedWrapperSlot(idx)
        return node

    stashed = jtu.tree_map(_stash, tree, is_leaf=_is_wrapper_or_quantized)
    resolved_stashed = lignax.resolve(
        stashed,
        key=key,
        partition_axes=partition_axes,
        prefix=prefix,
    )
    return jtu.tree_map(
        lambda leaf: (
            wrappers[leaf.index] if isinstance(leaf, _StashedWrapperSlot) else leaf
        ),
        resolved_stashed,
        is_leaf=lambda x: isinstance(x, _StashedWrapperSlot),
    )


def require_unpacked_qarray(tree: Any) -> None:
    """Raise ``ValueError`` if *tree* holds any already-packed ``QArray(packed=True)``."""

    if "lignax" not in sys.modules:
        return
    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=is_qarray):
        if is_qarray(leaf) and leaf.packed:
            loc = f" at {jtu.keystr(key_path)}" if key_path else ""
            raise ValueError(
                f"Packed QArray{loc} is not supported; call lignax.unpack_tree(model) "
                "first to unpack sub-byte weights."
            )


def logical_weight_shape(weight: Any) -> tuple[int, ...]:
    """Return the logical dense shape of a float array, ``QArray``, or ``FakeQuantized``."""

    if is_qarray(weight):
        require_unpacked_qarray(weight)
        return tuple(int(dim) for dim in weight.logical_shape)
    if is_fake_quantized(weight):
        weight._check_integrity()
        return tuple(int(dim) for dim in weight.weight.shape)
    if isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        return tuple(int(dim) for dim in weight.shape)
    raise TypeError(
        "Expected a JAX array, QArray, or FakeQuantized weight; "
        f"got {type(weight).__name__}."
    )


def logical_weight_dtype(weight: Any) -> jnp.dtype:
    """Return the logical compute dtype of a float array, ``QArray``, ``FakeQuantized``, or fixed-code weight."""

    if is_fixed_code_weight(weight):
        return logical_weight_dtype(weight.base)
    if is_qarray(weight):
        require_unpacked_qarray(weight)
        return jnp.dtype(weight.compute_dtype)
    if is_fake_quantized(weight):
        if weight.compute_dtype:
            return jnp.dtype(weight.compute_dtype)
        weight._check_integrity()
        return jnp.dtype(weight.weight.dtype)
    if isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        return jnp.dtype(weight.dtype)
    raise TypeError(
        "Expected a JAX array, QArray, or FakeQuantized weight; "
        f"got {type(weight).__name__}."
    )


def _try_get_path(root: Any, path: Path) -> Any:
    node: Any = root
    for part in path:
        if isinstance(node, Mapping):
            if part not in node:
                return _MISSING
            node = node[part]
        elif isinstance(part, int):
            getitem = getattr(node, "__getitem__", None)
            if getitem is None:
                return _MISSING
            try:
                node = getitem(part)
            except (IndexError, KeyError, TypeError):
                return _MISSING
        else:
            found = getattr(node, part, _MISSING)
            if found is _MISSING:
                return _MISSING
            node = found
    return node


def logical_owner_slot(
    root: Any,
    leaf_path: Path,
    *,
    fields: Collection[str] | None = ("weight", "bias", "scale"),
) -> tuple[Path, str] | None:
    """Map a physical leaf inside ``QArray``/``FakeQuantized`` back to ``(owner_path, field)``."""

    if "lignax" not in sys.modules:
        return None
    length = len(leaf_path)
    if length >= 2:
        attr = leaf_path[-2]
        if isinstance(attr, str) and (fields is None or attr in fields):
            container = _try_get_path(root, leaf_path[:-1])
            if is_quantized_weight(container):
                return (leaf_path[:-2], attr)
    if length >= 3 and leaf_path[-2] == "quantizer":
        attr = leaf_path[-3]
        if isinstance(attr, str) and (fields is None or attr in fields):
            container = _try_get_path(root, leaf_path[:-2])
            if is_fake_quantized(container):
                return (leaf_path[:-3], attr)
    return None


def _logical_proxy_for_container(container: Any) -> jax.ShapeDtypeStruct | None:
    if is_qarray(container):
        require_unpacked_qarray(container)
        if container.values is None:
            return None
        return jax.ShapeDtypeStruct(
            tuple(int(dim) for dim in container.values.shape),
            jnp.dtype(container.compute_dtype),
        )
    if is_fake_quantized(container):
        if container.weight is None:
            return None
        dtype = (
            jnp.dtype(container.compute_dtype)
            if container.compute_dtype
            else jnp.dtype(container.weight.dtype)
        )
        return jax.ShapeDtypeStruct(
            tuple(int(dim) for dim in container.weight.shape),
            dtype,
        )
    return None


def evaluate_tagger(
    root: Any,
    path: Path,
    leaf: Any,
    tagger: Tagger,
) -> frozenset[str]:
    """Evaluate *tagger* on a logical owner slot when *path* lies inside a quantized node."""

    owner_slot = logical_owner_slot(root, path, fields=None)
    if owner_slot is None:
        return frozenset(tagger(path, leaf))
    owner_path, field_name = owner_slot
    logical_path = (*owner_path, field_name)
    container = _try_get_path(root, logical_path)
    logical_proxy = _logical_proxy_for_container(container)
    if tagger is canonical_tags_for_path:
        return frozenset(canonical_tags_for_path(logical_path, logical_proxy))
    proxy = leaf if logical_proxy is None else logical_proxy
    return frozenset(tagger(logical_path, proxy)) | frozenset(tagger(path, leaf))


def materialize_weight_deterministic(
    weight: Any,
    *,
    out_dtype: jnp.dtype | None = None,
) -> jax.Array:
    """Materialize a dense, ``QArray``, or ``FakeQuantized`` weight deterministically."""

    if is_qarray(weight):
        require_unpacked_qarray(weight)
        return weight.dequantize(out_dtype)
    if is_fake_quantized(weight):
        import lignax

        fq = weight
        quantizer = fq.quantizer
        spec = getattr(quantizer, "spec", None)
        if spec is not None and getattr(spec, "rounding", None) == "stochastic":
            quantizer = dataclasses.replace(
                quantizer,
                spec=dataclasses.replace(spec, rounding="nearest"),
            )
            fq = dataclasses.replace(fq, quantizer=quantizer)
        if out_dtype is not None:
            fq = lignax.with_compute_dtype(fq, out_dtype)
        return lignax.resolve(fq)
    if isinstance(weight, jax.Array):
        return weight if out_dtype is None else weight.astype(out_dtype)
    raise TypeError(
        "Expected a JAX array, QArray, or FakeQuantized weight; "
        f"got {type(weight).__name__}."
    )


def logical_param_count(tree: Any, *, inexact_only: bool = False) -> int:
    """Count logical parameters across float, ``QArray``, and ``FakeQuantized`` trees."""

    leaf_pred = eqx.is_inexact_array if inexact_only else eqx.is_array
    if "lignax" not in sys.modules:
        return sum(int(leaf.size) for leaf in jtu.tree_leaves(tree) if leaf_pred(leaf))

    import lignax

    total = 0
    for leaf in jtu.tree_leaves(tree, is_leaf=is_quantized_weight):
        if is_qarray(leaf):
            require_unpacked_qarray(leaf)
            if leaf.values is not None:
                total += math.prod(leaf.values.shape)
        elif is_fake_quantized(leaf):
            if leaf.weight is not None and leaf_pred(leaf.weight):
                total += int(leaf.weight.size)
            quantizer = leaf.quantizer
            if isinstance(quantizer, lignax.LearnedQuantizer):
                if quantizer.raw_scale is not None and leaf_pred(quantizer.raw_scale):
                    total += int(quantizer.raw_scale.size)
                if quantizer.raw_zero_point is not None and leaf_pred(
                    quantizer.raw_zero_point
                ):
                    total += int(quantizer.raw_zero_point.size)
        elif leaf_pred(leaf):
            total += int(leaf.size)
    return total


def _canonical_array_bytes(arr: Any) -> bytes:
    from meristax._safetensors import _host_array

    host = _host_array(arr)
    dt_name = host.dtype.name
    if dt_name in ("int2", "uint2"):
        masked = host.view(np.uint8) & np.uint8(0x03)
        return np.ascontiguousarray(masked).tobytes()
    if dt_name in ("int4", "uint4", "float4_e2m1fn"):
        masked = host.view(np.uint8) & np.uint8(0x0F)
        return np.ascontiguousarray(masked).tobytes()
    if host.dtype.byteorder == ">":
        host = np.ascontiguousarray(host.astype(host.dtype.newbyteorder("<")))
    return host.tobytes()


def canonical_quantized_bytes(node: Any, *, include_values: bool) -> bytes:
    """Encode a ``QArray`` or ``FakeQuantized`` node into canonical length-framed bytes."""

    import lignax.errors

    arrays: list[Any] = []
    if is_qarray(node):
        require_unpacked_qarray(node)
        node._check_integrity()
        header: dict[str, Any] = {
            "kind": "qarray",
            "encoding": node.encoding.to_dict(),
            "logical_shape": [int(dim) for dim in node.logical_shape],
        }
        if include_values:
            arrays = [leaf for _, leaf in jtu.tree_leaves_with_path(node)]
    elif is_fake_quantized(node):
        node._check_integrity()
        spec_dict = node.quantizer.spec.to_dict()
        quantizer_leaves = jtu.tree_leaves_with_path(node.quantizer)
        header = {
            "kind": "fake_quantized",
            "quantizer": type(node.quantizer).__name__,
            "spec": spec_dict,
            "weight": [
                [int(dim) for dim in node.weight.shape],
                str(jnp.dtype(node.weight.dtype)),
            ],
            "leaves": [
                [
                    lignax.errors.format_key_path(kp),
                    [int(dim) for dim in leaf.shape],
                    str(jnp.dtype(leaf.dtype)),
                ]
                for kp, leaf in quantizer_leaves
            ],
        }
        if include_values:
            arrays = [node.weight, *(leaf for _, leaf in quantizer_leaves)]
    else:
        raise TypeError(
            f"Expected a QArray or FakeQuantized node; got {type(node).__name__}."
        )

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    parts = [struct.pack("<Q", len(header_bytes)), header_bytes]
    if include_values:
        for arr in arrays:
            chunk = _canonical_array_bytes(arr)
            parts.append(struct.pack("<Q", len(chunk)))
            parts.append(chunk)
    return b"".join(parts)


def extract_quantization_fingerprint(
    model: Any,
    *,
    include_compute_dtype: bool = False,
) -> str | None:
    """Return a canonical ``sha256:`` quantization fingerprint, or ``None`` for float models."""

    if "lignax" not in sys.modules:
        return None
    quantized_nodes = [
        (key_path, leaf)
        for key_path, leaf in jtu.tree_leaves_with_path(
            model, is_leaf=is_quantized_weight
        )
        if is_quantized_weight(leaf)
    ]
    if not quantized_nodes:
        return None

    import lignax.errors

    entries: list[dict[str, Any]] = []
    for key_path, leaf in quantized_nodes:
        path_str = lignax.errors.format_key_path(key_path)
        if is_qarray(leaf):
            require_unpacked_qarray(leaf)
            leaf._check_integrity(path=path_str)
            entry: dict[str, Any] = {
                "path": path_str,
                "kind": "qarray",
                "encoding": leaf.encoding.to_dict(),
                "logical_shape": [int(dim) for dim in leaf.logical_shape],
            }
            if include_compute_dtype:
                entry["compute_dtype"] = str(leaf.compute_dtype)
            entries.append(entry)
        else:
            leaf._check_integrity(path=path_str)
            entry = {
                "path": path_str,
                "kind": "fake_quantized",
                "quantizer": type(leaf.quantizer).__name__,
                "spec": leaf.quantizer.spec.to_dict(),
                "weight_shape": [int(dim) for dim in leaf.weight.shape],
                "weight_dtype": str(jnp.dtype(leaf.weight.dtype)),
            }
            if include_compute_dtype:
                entry["compute_dtype"] = str(leaf.compute_dtype)
            entries.append(entry)

    entries.sort(key=lambda item: item["path"])
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


__all__ = (
    "QARRAY_CHILD_FIELDS",
    "REMAT_SAVE_NAME",
    "canonical_quantized_bytes",
    "evaluate_tagger",
    "extract_quantization_fingerprint",
    "has_peft_wrappers",
    "has_quantized_nodes",
    "has_unwrapped_quantized_nodes",
    "is_fake_quantized",
    "is_fixed_code_weight",
    "is_peft_wrapper",
    "is_qarray",
    "is_quantized_weight",
    "is_resolution_wrapper",
    "iter_qarray_children",
    "logical_owner_slot",
    "logical_param_count",
    "logical_weight_dtype",
    "logical_weight_shape",
    "materialize_weight_deterministic",
    "require_unpacked_qarray",
    "resolve_unwrapped",
)
