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
from jax.typing import DTypeLike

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


def is_act_quant_wrapper(node: Any) -> bool:
    """Return whether *node* is an ``ActQuantized`` projection activation wrapper."""

    return bool(getattr(node, "_is_act_quant_wrapper", False))


def is_attention_act_quant(node: Any) -> bool:
    """Return whether *node* is an ``AttentionActQuant`` container."""

    return bool(getattr(node, "_is_attention_act_quant", False))


def is_static_quantizer(node: Any) -> bool:
    """Return whether *node* is a ``lignax.StaticQuantizer`` without importing ``lignax``."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, lignax.StaticQuantizer)


def is_learned_quantizer(node: Any) -> bool:
    """Return whether *node* is a ``lignax.LearnedQuantizer`` without importing ``lignax``."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, lignax.LearnedQuantizer)


def is_dynamic_quantizer(node: Any) -> bool:
    """Return whether *node* is a ``lignax.DynamicQuantizer`` without importing ``lignax``."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(node, lignax.DynamicQuantizer)


def is_activation_quantizer(node: Any) -> bool:
    """Return whether *node* is a standalone ``lignax`` quantizer node."""

    if not _is_lignax_instance(node):
        return False
    import lignax

    return isinstance(
        node,
        (lignax.StaticQuantizer, lignax.LearnedQuantizer, lignax.DynamicQuantizer),
    )


def is_compute_layer(node: Any) -> bool:
    """Return whether *node* is an active low-precision compute layer."""

    return not isinstance(node, type) and bool(
        getattr(node, "_is_compute_layer", False)
    )


def is_compute_linear(node: Any) -> bool:
    """Return whether *node* is a ``ComputeLinear`` layer."""

    return not isinstance(node, type) and bool(
        getattr(node, "_is_compute_linear", False)
    )


def has_compute_layers(tree: Any) -> bool:
    """Return whether *tree* contains any active low-precision compute layer."""

    return any(
        is_compute_layer(leaf)
        for leaf in jtu.tree_leaves(tree, is_leaf=is_compute_layer)
    )


def is_linear_module(node: Any) -> bool:
    """Return whether *node* is an ``eqx.nn.Linear`` or ``ComputeLinear``."""

    return isinstance(node, eqx.nn.Linear) or is_compute_linear(node)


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


def _is_weight_quant_leaf(node: Any) -> bool:
    return is_quantized_weight(node) or is_fixed_code_weight(node)


def has_quantized_weights(tree: Any) -> bool:
    """Return whether *tree* contains any ``QArray``, ``FakeQuantized``, or fixed-code weight."""

    if "lignax" not in sys.modules:
        return False
    return any(
        _is_weight_quant_leaf(leaf)
        for leaf in jtu.tree_leaves(tree, is_leaf=_is_weight_quant_leaf)
    )


def _is_act_quant_stop(node: Any) -> bool:
    return (
        _is_weight_quant_leaf(node)
        or is_act_quant_wrapper(node)
        or is_attention_act_quant(node)
        or is_activation_quantizer(node)
    )


def has_quantized_activations(tree: Any) -> bool:
    """Return whether *tree* contains any activation quantization wrapper or standalone quantizer."""

    return any(
        is_act_quant_wrapper(leaf)
        or is_attention_act_quant(leaf)
        or is_activation_quantizer(leaf)
        for leaf in jtu.tree_leaves(tree, is_leaf=_is_act_quant_stop)
    )


def has_quantized_nodes(tree: Any) -> bool:
    """Return whether *tree* contains any quantized weight, activation, or compute node."""

    def is_quantized(node: Any) -> bool:
        return _is_act_quant_stop(node) or is_compute_layer(node)

    return any(
        is_quantized(leaf) for leaf in jtu.tree_leaves(tree, is_leaf=is_quantized)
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
        or is_compute_layer(node)
        or is_quantized_weight(node)
        or is_fixed_code_weight(node)
    )


def has_unwrapped_quantized_weights(tree: Any) -> bool:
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
        elif is_resolution_wrapper(leaf) or is_compute_layer(leaf):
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
        if is_resolution_wrapper(node) or is_compute_layer(node):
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


def is_lookup_embedding(owner: Any, encoding: Any, shape: tuple[int, ...]) -> bool:
    """Only ordinary frozen tables can bypass dense resolution."""
    return (
        type(owner) is eqx.nn.Embedding
        and shape == (owner.num_embeddings, owner.embedding_size)
        and min(shape) > 0
        and encoding.row_ndim == 1
        and encoding.format.bits <= 4
    )


def require_lookup_dtype(dtype: DTypeLike, path: str) -> None:
    """Match the invalid-token fill contract of ``lignax.gather``."""
    import lignax.spec

    name = lignax.spec.normalize_float_dtype_name(dtype)
    if name == "float4_e2m1fn":
        raise ValueError(
            f"Packed embedding {path!r} requires a compute dtype that can represent "
            f"NaN for invalid token IDs, got {name}."
        )


def require_unpacked_qarray(tree: Any, *, allow_embeddings: bool = False) -> bool:
    """Check packing, returning whether any permitted table needs indexed resolution."""

    if "lignax" not in sys.modules:
        return False
    tables = set()
    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=is_qarray):
        if is_qarray(leaf) and leaf.packed:
            if (
                allow_embeddings
                and key_path
                and getattr(key_path[-1], "name", None) == "weight"
            ):
                from .paths import get_at_path, key_path_to_path, tensor_name

                path = key_path_to_path(key_path[:-1])
                owner = get_at_path(tree, path)
                if is_lookup_embedding(owner, leaf.encoding, leaf.logical_shape):
                    import lignax

                    if id(leaf.values) in tables or any(
                        isinstance(get_at_path(tree, path[:i]), eqx.nn.Shared)
                        for i in range(len(path))
                    ):
                        raise ValueError(
                            f"Cannot resolve a shared packed embedding at {path!r}."
                        )
                    require_lookup_dtype(leaf.compute_dtype, tensor_name(key_path))
                    tables.add(id(leaf.values))
                    lignax.validate_node_integrity(leaf)
                    continue
            loc = f" at {jtu.keystr(key_path)}" if key_path else ""
            raise ValueError(
                f"Packed QArray{loc} is not supported; call lignax.unpack_tree(model) "
                "first to unpack sub-byte weights."
            )
    return bool(tables)


def require_no_compute_layers(tree: Any, api_name: str) -> None:
    """Raise ``ValueError`` if *tree* contains any active low-precision compute layer."""

    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=is_compute_layer):
        if is_compute_layer(leaf):
            loc = f" at {jtu.keystr(key_path)}" if key_path else ""
            raise ValueError(
                f"{api_name} does not support active compute layer "
                f"{type(leaf).__name__}{loc}; call meristax.quantize.strip_compute(model) "
                "first."
            )


def clear_compute_keys[T](tree: T) -> T:
    """Reset any bound ephemeral ``quant_key`` buffers on compute layers to ``None``."""

    if not has_compute_layers(tree):
        return tree

    def _clear(node: Any) -> Any:
        if is_compute_layer(node) and getattr(node, "quant_key", None) is not None:
            return eqx.tree_at(
                lambda n: n.quant_key,
                node,
                None,
                is_leaf=lambda x: x is None,
            )
        return node

    return jtu.tree_map(_clear, tree, is_leaf=is_compute_layer)


def bind_compute_keys[M](model: M, key: Any) -> M:
    """Bind per-layer PRNG keys from live PyTree paths onto stochastic compute layers."""

    if key is None:
        raise ValueError(
            "bind_compute_keys requires a non-None PRNG key; pass a JAX PRNG key "
            "outside jax.vmap."
        )
    if not has_compute_layers(model):
        return model

    import lignax.paths

    def _bind(key_path: tuple[Any, ...], node: Any) -> Any:
        if not is_compute_layer(node):
            return node
        if getattr(node.policy, "requires_key", False):
            canonical_path = lignax.paths.key_path_to_str(key_path)
            subkey = jax.lax.stop_gradient(
                lignax.paths.derive_leaf_key(
                    key,
                    canonical_path,
                    partition_axes=None,
                )
            )
        else:
            subkey = None
        return eqx.tree_at(
            lambda n: n.quant_key,
            node,
            subkey,
            is_leaf=lambda x: x is None,
        )

    return jtu.tree_map_with_path(_bind, model, is_leaf=is_compute_layer)


def _canonical_custom_repr(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (tuple, list)):
        return [_canonical_custom_repr(item) for item in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "__type__": f"{type(obj).__module__}.{type(obj).__qualname__}",
            "fields": {
                field.name: _canonical_custom_repr(getattr(obj, field.name))
                for field in dataclasses.fields(obj)
            },
        }
    return f"{type(obj).__module__}.{type(obj).__qualname__}:{obj!r}"


def canonical_compute_descriptor(node: Any) -> dict[str, Any]:
    """Return a deterministic JSON-encodable descriptor for a compute layer."""

    if not is_compute_layer(node):
        raise TypeError(f"Expected a compute layer, got {type(node).__name__}.")
    policy = node.policy
    try:
        policy_id: Any = policy.fingerprint()
    except TypeError:
        policy_id = _canonical_custom_repr(policy)
    return {
        "kind": "linear" if is_compute_linear(node) else type(node).__name__,
        "backend": str(node.backend),
        "require_hardware": bool(node.require_hardware),
        "vmap_axes": str(node.vmap_axes),
        "policy": policy_id,
    }


def logical_weight_shape(weight: Any) -> tuple[int, ...]:
    """Return the logical dense shape of a float array, ``QArray``, or ``FakeQuantized``."""

    if is_qarray(weight):
        return tuple(int(dim) for dim in weight.logical_shape)
    if is_fake_quantized(weight):
        import lignax

        lignax.validate_node_integrity(weight)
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
        return jnp.dtype(weight.compute_dtype)
    if is_fake_quantized(weight):
        if weight.compute_dtype:
            return jnp.dtype(weight.compute_dtype)
        import lignax

        lignax.validate_node_integrity(weight)
        return jnp.dtype(weight.weight.dtype)
    if isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        return jnp.dtype(weight.dtype)
    raise TypeError(
        "Expected a JAX array, QArray, or FakeQuantized weight; "
        f"got {type(weight).__name__}."
    )


def _step_path(node: Any, part: str | int) -> Any:
    if isinstance(node, Mapping):
        if part not in node:
            return _MISSING
        return node[part]
    if isinstance(part, int):
        getitem = getattr(node, "__getitem__", None)
        if getitem is None:
            return _MISSING
        try:
            return getitem(part)
        except (IndexError, KeyError, TypeError):
            return _MISSING
    return getattr(node, part, _MISSING)


def _try_get_path(root: Any, path: Path) -> Any:
    node: Any = root
    for part in path:
        node = _step_path(node, part)
        if node is _MISSING:
            return _MISSING
    return node


def strip_act_quant_layer_path(root: Any, path: Path) -> Path:
    """Remove ``'layer'`` segments beneath ``ActQuantized`` and resolution wrappers."""
    if "layer" not in path:
        return path
    node: Any = root
    stripped: list[str | int] = []
    for part in path:
        if part == "layer" and (
            is_act_quant_wrapper(node) or is_resolution_wrapper(node)
        ):
            node = _step_path(node, part)
            continue
        stripped.append(part)
        if node is not _MISSING:
            node = _step_path(node, part)
    return tuple(stripped)


def is_inside_activation_quantizer(root: Any, path: Path) -> bool:
    """Return whether *path* refers to a leaf inside a standalone activation quantizer."""
    if "lignax" not in sys.modules or not path:
        return False
    node: Any = root
    for part in path[:-1]:
        node = _step_path(node, part)
        if node is _MISSING or is_fake_quantized(node) or is_qarray(node):
            return False
        if is_activation_quantizer(node):
            return True
    return False


_ACT_QUANT_STRIPPED_EXACT_TAGS = frozenset({"weight", "bias"})
_ACT_QUANT_STRIPPED_PREFIXES = (
    "attention.",
    "block.attention.",
    "mlp.",
    "block.mlp.",
)


def _filter_activation_quantizer_tags(tags: frozenset[str]) -> frozenset[str]:
    return frozenset(
        tag
        for tag in tags
        if tag not in _ACT_QUANT_STRIPPED_EXACT_TAGS
        and not tag.startswith(_ACT_QUANT_STRIPPED_PREFIXES)
    )


def logical_owner_slot(
    root: Any,
    leaf_path: Path,
    *,
    fields: Collection[str] | None = ("weight", "bias", "scale"),
) -> tuple[Path, str] | None:
    """Map a quantized weight's physical leaf back to ``(owner_path, field)``."""

    if "lignax" not in sys.modules:
        return None
    length = len(leaf_path)
    # A fixed-code base is itself a QArray, but its owner is still the original weight.
    if length >= 3 and leaf_path[-2] in ("quantizer", "base"):
        attr = leaf_path[-3]
        if isinstance(attr, str) and (fields is None or attr in fields):
            container = _try_get_path(root, leaf_path[:-2])
            if (leaf_path[-2] == "quantizer" and is_fake_quantized(container)) or (
                leaf_path[-2] == "base" and is_fixed_code_weight(container)
            ):
                return (leaf_path[:-3], attr)
    if length >= 2:
        attr = leaf_path[-2]
        if isinstance(attr, str) and (fields is None or attr in fields):
            container = _try_get_path(root, leaf_path[:-1])
            if _is_weight_quant_leaf(container):
                return (leaf_path[:-2], attr)
    return None


def _logical_proxy_for_container(container: Any) -> jax.ShapeDtypeStruct | None:
    if is_fixed_code_weight(container):
        container = container.base
    if is_qarray(container):
        if container.values is None:
            return None
        return jax.ShapeDtypeStruct(
            tuple(int(dim) for dim in container.logical_shape),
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

    stripped_path = strip_act_quant_layer_path(root, path)
    owner_slot = logical_owner_slot(root, path, fields=None)
    if owner_slot is None:
        tags = frozenset(tagger(stripped_path, leaf))
        if is_inside_activation_quantizer(root, path):
            return _filter_activation_quantizer_tags(tags)
        return tags
    owner_path, field_name = owner_slot
    physical_logical_path = (*owner_path, field_name)
    container = _try_get_path(root, physical_logical_path)
    logical_proxy = _logical_proxy_for_container(container)
    tagged_path = strip_act_quant_layer_path(root, physical_logical_path)
    if tagger is canonical_tags_for_path:
        return frozenset(canonical_tags_for_path(tagged_path, logical_proxy))
    proxy = leaf if logical_proxy is None else logical_proxy
    return frozenset(tagger(tagged_path, proxy)) | frozenset(
        tagger(stripped_path, leaf)
    )


def preserve_narrow_cast(value: jax.Array) -> jax.Array:
    """Preserve FP16 or BF16 rounding across a fused widening conversion."""
    # XLA can cancel a narrow cast immediately followed by widening. The
    # FP32 precision limit is exact on either narrow dtype and fusible.
    if value.dtype in (jnp.bfloat16, jnp.float16):
        return jax.lax.reduce_precision(value, 8, 23)
    return value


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


def is_quantized_leaf(node: Any) -> bool:
    """Identify a weight or activation quantizer with a canonical value hash."""
    return is_quantized_weight(node) or is_activation_quantizer(node)


def _is_accounting_leaf(node: Any) -> bool:
    return is_compute_layer(node) or is_quantized_leaf(node)


def logical_param_count(tree: Any, *, inexact_only: bool = False) -> int:
    """Count logical parameters across float, compute, ``QArray``, ``FakeQuantized``, and quantizer trees."""

    leaf_pred = eqx.is_inexact_array if inexact_only else eqx.is_array
    if "lignax" not in sys.modules and not has_compute_layers(tree):
        return sum(int(leaf.size) for leaf in jtu.tree_leaves(tree) if leaf_pred(leaf))

    total = 0
    for leaf in jtu.tree_leaves(tree, is_leaf=_is_accounting_leaf):
        if is_compute_layer(leaf):
            weight = leaf.weight
            if is_quantized_weight(weight):
                total += math.prod(logical_weight_shape(weight))
            elif weight is not None and leaf_pred(weight):
                total += int(weight.size)
            bias = leaf.bias
            if bias is not None and leaf_pred(bias):
                total += int(bias.size)
        elif is_qarray(leaf):
            if leaf.values is not None:
                total += math.prod(leaf.logical_shape)
        elif is_fake_quantized(leaf) or is_activation_quantizer(leaf):
            quantizer = leaf
            if is_fake_quantized(leaf):
                if leaf.weight is not None and leaf_pred(leaf.weight):
                    total += int(leaf.weight.size)
                quantizer = leaf.quantizer
            if is_learned_quantizer(quantizer):
                for param in (quantizer.raw_scale, quantizer.raw_zero_point):
                    if param is not None and leaf_pred(param):
                        total += int(param.size)
        elif leaf_pred(leaf):
            total += int(leaf.size)
    return total


def _logical_bytes(arr: Any, *, packed: Any | None) -> Iterator[bytes | memoryview]:
    """Frame the entire array once, then stream its rows in canonical order."""
    from meristax._safetensors import _host_chunks

    nbytes = (
        math.prod(packed.logical_shape)
        if packed is not None
        else arr.size * np.dtype(arr.dtype).itemsize
    )
    yield struct.pack("<Q", nbytes)
    for host in _host_chunks(arr, nbytes):
        if packed is not None:
            import lignax

            host = lignax.packing.unpack_values_host(
                host, packed.encoding.format, packed.pad_last
            )
        elif host.dtype.name in ("int2", "uint2"):
            host = host.view(np.uint8) & np.uint8(0x03)
        elif host.dtype.name in ("int4", "uint4", "float4_e2m1fn"):
            host = host.view(np.uint8) & np.uint8(0x0F)
        elif host.dtype.byteorder == ">":
            host = host.astype(host.dtype.newbyteorder("<"))
        yield memoryview(host.reshape(-1).view(np.uint8))


def iter_quantized_bytes(
    node: Any, *, include_values: bool
) -> Iterator[bytes | memoryview]:
    """Stream logical codes in the legacy digest order, independent of residency."""

    import lignax

    if not is_quantized_leaf(node):
        raise TypeError(
            "Expected a QArray, FakeQuantized, or standalone quantizer node; "
            f"got {type(node).__name__}."
        )
    lignax.validate_node_integrity(node)
    arrays: list[Any] = []
    if is_qarray(node):
        header: dict[str, Any] = {
            "kind": "qarray",
            "encoding": node.encoding.to_dict(),
            "logical_shape": [int(dim) for dim in node.logical_shape],
        }
        if include_values:
            arrays = jtu.tree_leaves(node)
    else:
        fake = is_fake_quantized(node)
        quantizer = node.quantizer if fake else node
        leaves = jtu.tree_leaves_with_path(quantizer)
        header = {
            "kind": "fake_quantized" if fake else "activation_quantizer",
            "quantizer": type(quantizer).__name__,
            "spec": quantizer.spec.to_dict(),
            "leaves": [
                [
                    lignax.paths.key_path_to_str(kp),
                    [int(dim) for dim in leaf.shape],
                    str(jnp.dtype(leaf.dtype)),
                ]
                for kp, leaf in leaves
            ],
        }
        if fake:
            header["weight"] = [
                [int(dim) for dim in node.weight.shape],
                str(jnp.dtype(node.weight.dtype)),
            ]
            if include_values:
                arrays.append(node.weight)
        if include_values:
            arrays.extend(leaf for _, leaf in leaves)

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    yield struct.pack("<Q", len(header_bytes))
    yield header_bytes
    for arr in arrays:
        packed = (
            node if is_qarray(node) and node.packed and arr is node.values else None
        )
        yield from _logical_bytes(arr, packed=packed)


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
            model, is_leaf=is_quantized_leaf
        )
        if is_quantized_leaf(leaf)
    ]
    require_unpacked_qarray(model, allow_embeddings=True)
    if not quantized_nodes:
        return None

    import lignax

    entries: list[dict[str, Any]] = []
    for key_path, leaf in quantized_nodes:
        path_str = lignax.paths.key_path_to_str(key_path)
        if is_qarray(leaf):
            lignax.validate_node_integrity(leaf, path=path_str)
            entry: dict[str, Any] = {
                "path": path_str,
                "kind": "qarray",
                "encoding": leaf.encoding.to_dict(),
                "logical_shape": [int(dim) for dim in leaf.logical_shape],
            }
            if include_compute_dtype:
                entry["compute_dtype"] = str(leaf.compute_dtype)
            entries.append(entry)
        elif is_fake_quantized(leaf):
            lignax.validate_node_integrity(leaf, path=path_str)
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
        else:
            lignax.validate_node_integrity(leaf, path=path_str)
            quantizer_leaves = jtu.tree_leaves_with_path(leaf)
            entry = {
                "path": path_str,
                "kind": "activation_quantizer",
                "quantizer": type(leaf).__name__,
                "spec": leaf.spec.to_dict(),
                "leaves": [
                    [
                        lignax.paths.key_path_to_str(kp),
                        [int(dim) for dim in arr.shape],
                        str(jnp.dtype(arr.dtype)),
                    ]
                    for kp, arr in quantizer_leaves
                ],
            }
            entries.append(entry)

    entries.sort(key=lambda item: item["path"])
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


__all__ = (
    "QARRAY_CHILD_FIELDS",
    "REMAT_SAVE_NAME",
    "bind_compute_keys",
    "canonical_compute_descriptor",
    "clear_compute_keys",
    "evaluate_tagger",
    "extract_quantization_fingerprint",
    "has_compute_layers",
    "has_peft_wrappers",
    "has_quantized_activations",
    "has_quantized_nodes",
    "has_quantized_weights",
    "has_unwrapped_quantized_weights",
    "is_act_quant_wrapper",
    "is_activation_quantizer",
    "is_attention_act_quant",
    "is_compute_layer",
    "is_compute_linear",
    "is_dynamic_quantizer",
    "is_fake_quantized",
    "is_fixed_code_weight",
    "is_inside_activation_quantizer",
    "is_learned_quantizer",
    "is_linear_module",
    "is_lookup_embedding",
    "is_peft_wrapper",
    "is_qarray",
    "is_quantized_leaf",
    "is_quantized_weight",
    "is_resolution_wrapper",
    "is_static_quantizer",
    "iter_qarray_children",
    "iter_quantized_bytes",
    "logical_owner_slot",
    "logical_param_count",
    "logical_weight_dtype",
    "logical_weight_shape",
    "materialize_weight_deterministic",
    "preserve_narrow_cast",
    "require_lookup_dtype",
    "require_no_compute_layers",
    "require_unpacked_qarray",
    "resolve_unwrapped",
    "strip_act_quant_layer_path",
)
