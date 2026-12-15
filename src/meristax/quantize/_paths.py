"""Paths of weights, plan matching, detached activation quantizers, and model value digests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
import numpy as np

from meristax.core._quantize import (
    is_act_quant_wrapper,
    is_attention_act_quant,
    is_quantized_weight,
    logical_weight_shape,
    strip_act_quant_layer_path,
)
from meristax.core.layers._quantize import ActQuantized
from meristax.core.paths import (
    KeyPath,
    get_at_path,
    path_to_str,
    str_to_path,
    tensor_name,
)
from meristax.core.tags import Path, key_path_to_path

from ._placement import Placement, place_like, place_tree
from ._plan import exact_path_plan, is_float_weight_leaf

_GOLDEN_GAMMA = np.uint32(0x9E3779B9)


def node_at(tree: Any, path: str) -> Any:
    """Return the node of *tree* at a path written by ``path_to_str``."""
    return get_at_path(tree, str_to_path(path))


def with_leaves[T](tree: T, leaves: Mapping[str, Any]) -> T:
    """Replace nodes of *tree* by path, and leave the new values where they are."""
    if not leaves:
        return tree
    return eqx.tree_at(
        lambda tree: [node_at(tree, path) for path in leaves],
        tree,
        list(leaves.values()),
    )


def with_placed_leaves[T](tree: T, leaves: Mapping[str, Any]) -> T:
    """Replace arrays of *tree* by path, and move the new values to where the old ones are."""
    return with_leaves(
        tree,
        {path: place_like(new, node_at(tree, path)) for path, new in leaves.items()},
    )


def is_inside(path: str, parents: Collection[str]) -> bool:
    """Return whether *path* is one of *parents*, or below one of them."""
    return any(
        not parent or path == parent or path.startswith(f"{parent}.")
        for parent in parents
    )


def relative_path(path: str, parent: str) -> str:
    """Return what *path*, which is inside of *parent*, is called in *parent* alone."""
    return path_to_str(str_to_path(path)[len(str_to_path(parent)) :])


def logical_path(root: Any, key_path: KeyPath) -> str:
    """Name the leaf of *root* at *key_path* as if no activation wrapper were installed."""
    return path_to_str(strip_act_quant_layer_path(root, key_path_to_path(key_path)))


def physical_paths(model: Any) -> dict[str, str]:
    """Map the logical path of each array leaf to its path in *model*, where they differ."""
    renamed: dict[str, str] = {}
    for key_path, leaf in jtu.tree_leaves_with_path(model):
        if not eqx.is_array(leaf):
            continue
        logical, physical = logical_path(model, key_path), tensor_name(key_path)
        if logical != physical:
            renamed[logical] = physical
    return renamed


@dataclass(frozen=True)
class StashedActQuant:
    """Activation quantizers that were detached from the module or slot at *path*.

    They belong to an ``ActQuantized`` around the module, or are the ``act_quant``
    container *attention* of an attention module.
    """

    path: Path
    quantizer: Any = None
    output_quantizer: Any = None
    attention: Any = None


def detach_act_quant[M](model: M) -> tuple[M, tuple[StashedActQuant, ...]]:
    """Remove every activation quantizer of *model*, so that it computes the float function.

    Each ``ActQuantized`` is replaced by the module it wraps, and the ``act_quant``
    container of each attention module by ``None``. Returns *model* itself when it holds
    neither.
    """
    stashed: list[StashedActQuant] = []

    def _is_act_quant(node: Any) -> bool:
        return is_act_quant_wrapper(node) or is_attention_act_quant(node)

    def _detach(key_path: KeyPath, node: Any) -> Any:
        path = key_path_to_path(key_path)
        if is_attention_act_quant(node):
            stashed.append(StashedActQuant(path, attention=node))
            return None
        if is_act_quant_wrapper(node):
            stashed.append(StashedActQuant(path, node.quantizer, node.output_quantizer))
            return node.layer
        return node

    stripped = jtu.tree_map_with_path(_detach, model, is_leaf=_is_act_quant)
    return (stripped, tuple(stashed)) if stashed else (model, ())


def reattach_act_quant[M](stripped_model: M, stashed: tuple[StashedActQuant, ...]) -> M:
    """Put the quantizers *stashed* from a model back where they were."""
    if not stashed:
        return stripped_model

    def _restore(entry: StashedActQuant) -> Any:
        if entry.attention is not None:
            return entry.attention
        layer = get_at_path(stripped_model, entry.path)
        return ActQuantized(layer, entry.quantizer, entry.output_quantizer)

    return eqx.tree_at(
        lambda tree: [get_at_path(tree, entry.path) for entry in stashed],
        stripped_model,
        [_restore(entry) for entry in stashed],
        is_leaf=lambda node: node is None,
    )


def lignax_paths(model: Any) -> dict[str, str]:
    """Map the logical path of each weight to the one that ``lignax`` rules match.

    They differ for integer dictionary keys.
    """
    return {
        logical_path(model, key_path): path
        for key_path, path, leaf, _ in lignax.paths.iter_tree_leaves(model)
        if is_float_weight_leaf(leaf) or is_quantized_weight(leaf)
    }


def _first_matching_rules(model: Any, plan: lignax.QuantPlan) -> dict[str, int | None]:
    """Find the index of the first rule matching each weight, by logical path."""
    matches: dict[str, int | None] = {}
    for key_path, path, leaf, ancestors in lignax.paths.iter_tree_leaves(model):
        if not (is_float_weight_leaf(leaf) or is_quantized_weight(leaf)):
            continue
        shape = logical_weight_shape(leaf)
        rule = next(
            (
                index
                for index, rule in enumerate(plan.rules)
                if rule.matches(path, leaf, shape, ancestors)
            ),
            None,
        )
        matches[logical_path(model, key_path)] = rule
    return matches


def planned_specs(
    model: Any, stripped_model: Any, plan: lignax.QuantPlan
) -> dict[str, lignax.QSpec]:
    """Return the spec of each weight that *plan* selects, by logical path.

    *plan* may have been built before or after ``prepare_activations``, so its
    rules are matched against both spellings of each path: the one in *model*
    and the one in *stripped_model* from :func:`detach_act_quant`.

    Raises:
        ValueError: If the two spellings of one weight select different specs, a rule
            without ``allow_empty=True`` matches no weight, or a selected weight is
            already quantized or cannot be quantized as its spec says.
    """
    if not isinstance(plan, lignax.QuantPlan):
        raise TypeError(f"plan must be a lignax.QuantPlan, got {type(plan).__name__}.")
    stripped_matches = _first_matching_rules(stripped_model, plan)
    wrapped_matches = (
        stripped_matches
        if stripped_model is model
        else _first_matching_rules(model, plan)
    )

    used_rules: set[int] = set()
    selected: dict[str, lignax.QSpec] = {}
    for path, stripped_rule in stripped_matches.items():
        wrapped_rule = wrapped_matches[path]
        indices = {
            index for index in (stripped_rule, wrapped_rule) if index is not None
        }
        used_rules |= indices
        # A rule with skip=True has no spec, so it stands for "leave this weight alone".
        specs = [plan.rules[index].spec for index in indices] or [plan.default]
        if any(spec != specs[0] for spec in specs):
            raise ValueError(
                f"QuantPlan rules {sorted(indices)} select different specs for "
                f"{path!r}, depending on whether its ActQuantized '.layer' segment is "
                "written. Build the plan with weight_plan(model, ...) on this model."
            )
        if specs[0] is not None:
            selected[path] = specs[0]

    unused = [
        index
        for index, rule in enumerate(plan.rules)
        if index not in used_rules and not rule.allow_empty
    ]
    if unused:
        raise ValueError(
            f"QuantPlan rules {unused} match no weight of the model; "
            "set allow_empty=True on rules that may match nothing."
        )
    for path, spec in selected.items():
        weight = node_at(stripped_model, path)
        if not eqx.is_array(weight):
            raise ValueError(
                f"{path!r} is already quantized ({type(weight).__name__}). Leave it out "
                "of the plan."
            )
        if spec.rounding == "stochastic":
            raise ValueError(
                f"The plan asks for stochastic rounding of {path!r}. Weights can only be "
                "rounded with 'nearest' or 'floor'."
            )
        spec.encoding.layout(weight.shape, str(weight.dtype), path=path)
    return selected


def plan_from_specs(model: Any, specs: Mapping[str, lignax.QSpec]) -> lignax.QuantPlan:
    """Return the plan for which :func:`planned_specs` gives *specs* on *model*."""
    stripped_model, _ = detach_act_quant(model)
    return exact_path_plan(
        (lignax_path, specs[path])
        for path, lignax_path in lignax_paths(stripped_model).items()
        if path in specs
    )


def to_raw(array: Any) -> Any:
    """Return the integers behind a typed PRNG key, and other arrays as they are."""
    is_key = jnp.issubdtype(array.dtype, jax.dtypes.prng_key)
    return jax.random.key_data(array) if is_key else array


def _canonical_words(x: jax.Array) -> jax.Array:
    """View each element as ``uint32`` words on a new last axis.

    Both zeros share one bit pattern, and so do all NaNs. The comparison uses
    bits, because some backends flush subnormal floats to zero.
    """
    if x.dtype == jnp.bool_:
        return x.astype(jnp.uint32)[..., None]
    is_float = jnp.issubdtype(x.dtype, jnp.floating)
    bits = (jnp.finfo if is_float else jnp.iinfo)(x.dtype).bits

    def _words(values: jax.Array) -> jax.Array:
        if bits == 64:
            return jax.lax.bitcast_convert_type(values, jnp.uint32)
        unsigned = jax.lax.bitcast_convert_type(values, jnp.dtype(f"uint{bits}"))
        return unsigned.astype(jnp.uint32)[..., None]

    def _constant(value: float) -> jax.Array:
        return _words(jax.lax.full_like(x, value, shape=()))

    words = _words(x)
    if is_float:
        is_negative_zero = jnp.all(words == _constant(-0.0), axis=-1, keepdims=True)
        words = jnp.where(is_negative_zero, _constant(0.0), words)
        words = jnp.where(jnp.isnan(x)[..., None], _constant(jnp.nan), words)
    return words


def _mix(x: jax.Array) -> jax.Array:
    """Scramble ``uint32`` words with the SplitMix32 finalizer."""
    x = (x ^ (x >> 16)) * np.uint32(0x85EBCA6B)
    x = (x ^ (x >> 13)) * np.uint32(0xC2B2AE35)
    return x ^ (x >> 16)


@jax.jit
def _widen_2_bit(x: jax.Array) -> jax.Array:
    """Store 2-bit integers in whole bytes, with the same words as before.

    On CUDA, a program that reads such codes and reduces them can return a wrong sum.
    """
    return jax.lax.bitcast_convert_type(x, jnp.uint2).astype(jnp.uint8)


@jax.jit
def _array_digest(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Reduce *x* to two wrapping sums of its position-dependent scrambled words.

    Sums, unlike an XOR, have an all-reduce on every backend, so sharded and
    single-device arrays reduce to the same bits.
    """
    words = _canonical_words(x)
    index = jnp.uint32(0)
    for axis, size in enumerate(words.shape):
        index = index * jnp.uint32(size) + jax.lax.broadcasted_iota(
            jnp.uint32, words.shape, axis
        )
    first = _mix(words + index * _GOLDEN_GAMMA)
    second = _mix(first + _GOLDEN_GAMMA)
    return jnp.sum(first, dtype=jnp.uint32), jnp.sum(second, dtype=jnp.uint32)


def _leaf_digest(leaf: jax.Array, device: Placement | None) -> tuple[Any, Any]:
    array = place_tree(to_raw(leaf), device)
    if array.dtype in (jnp.int2, jnp.uint2):
        array = _widen_2_bit(array)
    return jax.device_get(_array_digest(array))


def compute_model_value_digest(model: Any, *, device: Placement | None = None) -> str:
    """Return a ``sha256:`` digest of the path, shape, dtype, and value of every array.

    Arrays are staged on *device* one at a time, or reduce where they are, and only eight
    bytes per leaf reach the host. Paths are logical, and the result does not depend on
    sharding or backend.
    """
    leaves: list[tuple[str, jax.Array]] = [
        (logical_path(model, key_path), leaf)
        for key_path, leaf in jtu.tree_leaves_with_path(model)
        if eqx.is_array(leaf)
    ]
    # Reading each result before the next transfer keeps one array at a time on *device*.
    sums = [_leaf_digest(leaf, device) for _, leaf in leaves]
    records = sorted(
        (path, leaf.shape, str(leaf.dtype), int(first), int(second))
        for (path, leaf), (first, second) in zip(leaves, sums, strict=True)
    )
    payload = json.dumps(records, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


__all__ = [
    "StashedActQuant",
    "compute_model_value_digest",
    "detach_act_quant",
    "is_inside",
    "lignax_paths",
    "logical_path",
    "node_at",
    "physical_paths",
    "plan_from_specs",
    "planned_specs",
    "reattach_act_quant",
    "relative_path",
    "to_raw",
    "with_leaves",
    "with_placed_leaves",
]
