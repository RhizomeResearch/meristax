"""Modality-agnostic ``lignax.QuantPlan`` construction for Equinox models."""

from __future__ import annotations

import dataclasses
import glob
from collections import Counter
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
import lignax.errors
import lignax.paths

from meristax.core._quantize import (
    evaluate_tagger,
    has_quantized_weights,
    is_peft_wrapper,
)
from meristax.core.layers.ffn import WeightNormLinear
from meristax.core.parameters import _module_tags
from meristax.core.tags import (
    Tagger,
    canonical_tags_for_path,
    key_path_to_path,
    resolve_tagger,
)

if TYPE_CHECKING:
    from meristax.finetune.config import TargetSpec

_ALWAYS_EXCLUDED_TAGS: frozenset[str] = frozenset(
    {
        "norm",
        "bias",
        "ssm",
        "block.layer_scale",
        "buffer",
        "quant.frozen",
        "peft",
        "peft.metadata",
        "lora",
        "lora_fa",
        "randlora",
        "fourierft",
        "adalora",
        "dora",
        "orthogonal",
        "adapter",
        "adapter_fusion",
        "prompt",
        "prefix",
        "ia3",
        "vera",
        "scale_shift",
    }
)
_EXCLUDED_TAG_PREFIXES: tuple[str, ...] = (
    "peft.",
    "lora.",
    "lora_fa.",
    "randlora.",
    "adalora.",
    "dora.",
)


def _is_excluded_by_tags(
    tags: frozenset[str],
    *,
    include_head: bool,
    include_embeddings: bool,
) -> str | None:
    if not tags.isdisjoint(_ALWAYS_EXCLUDED_TAGS) or any(
        tag.startswith(_EXCLUDED_TAG_PREFIXES) for tag in tags
    ):
        return "excluded_tag"
    if not include_head and (
        "head" in tags or any(tag.startswith("head.") for tag in tags)
    ):
        return "head"
    if not include_embeddings and (
        "embedding" in tags or any(tag.startswith("embedding.") for tag in tags)
    ):
        return "embedding"
    return None


def _adapt_conv_spec(spec: lignax.QSpec, ndim: int) -> lignax.QSpec | None:
    """Adapt linear per-channel granularity for ``ndim > 2`` Conv weights, or return ``None`` to skip."""

    for level in spec.encoding.scales:
        gran = level.granularity
        if isinstance(gran, lignax.Block2D):
            if any(ndim + axis >= 2 for axis in gran.axes):
                return None
        elif isinstance(gran, lignax.Block) and (
            ndim + gran.axis >= 2 or any(ndim + axis >= 2 for axis in gran.reduce_axes)
        ):
            return None

    first_level = spec.encoding.scales[0]
    if isinstance(
        first_level.granularity, lignax.Channel
    ) and first_level.granularity.reduce_axes == (-1,):
        conv_channel = lignax.Channel(tuple(range(-(ndim - 1), 0)))
        new_first = dataclasses.replace(first_level, granularity=conv_channel)
        new_scales = (new_first, *spec.encoding.scales[1:])
        return dataclasses.replace(
            spec,
            encoding=dataclasses.replace(spec.encoding, scales=new_scales),
        )
    return spec


def _escape_lignax_path(canonical_path: str) -> str:
    segments = lignax.paths.split_unescaped_dots(canonical_path)
    return ".".join(glob.escape(segment) for segment in segments)


def _is_float_weight_leaf(leaf: Any) -> bool:
    if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)):
        return False
    return bool(jnp.issubdtype(leaf.dtype, jnp.floating))


def _resolve_target_owners(
    model: eqx.Module,
    target: TargetSpec,
    resolved_tagger: Tagger | None,
) -> frozenset[tuple[str | int, ...]]:
    from meristax.finetune.peft._common import resolve_module_targets

    resolved_targets = resolve_module_targets(
        model,
        target,
        tagger=resolved_tagger,
        rewrites=("weight",),
        owners=("weight",),
        allow_empty=True,
    )
    return frozenset(resolved_targets.paths)


def weight_plan(
    model: eqx.Module,
    spec: lignax.QSpec,
    *,
    target: TargetSpec | None = None,
    min_in_features: int = 64,
    allow_conv: bool = False,
    include_head: bool = False,
    include_embeddings: bool = False,
    tagger: Tagger | None = None,
) -> lignax.QuantPlan:
    """Build a modality-agnostic ``lignax.QuantPlan`` selecting safe projection weights.

    Matches ``eqx.nn.Linear.weight`` (plus ``groups == 1`` ``eqx.nn.Conv.weight`` when
    ``allow_conv=True``), excluding norms, biases, SSM dynamics, layer scales, buffers,
    PEFT adapters, ``ConvTranspose``, ``WeightNormLinear``, and (by default) heads and
    embeddings. Paths are grouped by adapted ``QSpec`` into compact JSON-serializable rules.

    Raises:
        ValueError: If *min_in_features* is not a positive integer, *model* already holds
            quantized nodes, or zero weights survive filtering.
    """

    if type(min_in_features) is not int or min_in_features < 1:
        raise ValueError(
            f"min_in_features must be an int >= 1, got {min_in_features!r}."
        )
    if has_quantized_weights(model):
        raise ValueError(
            "weight_plan expects an unquantized float model, but the model already "
            "holds QArray or FakeQuantized leaves. For multi-rule mixed precision, "
            "build separate plans on the unquantized model and compose "
            "lignax.QuantPlan(rules=(*plan_a.rules, *plan_b.rules))."
        )

    resolved_tagger = resolve_tagger(model, tagger)
    effective_tagger = resolved_tagger or canonical_tags_for_path
    target_owners: frozenset[tuple[str | int, ...]] | None = (
        _resolve_target_owners(model, target, resolved_tagger)
        if target is not None
        else None
    )

    reasons: Counter[str] = Counter()
    grouped: list[tuple[lignax.QSpec, list[str]]] = []

    def _add_path(rule_spec: lignax.QSpec, escaped_path: str) -> None:
        for existing_spec, paths in grouped:
            if existing_spec == rule_spec:
                paths.append(escaped_path)
                return
        grouped.append((rule_spec, [escaped_path]))

    for key_path, canonical_path, leaf, ancestors in lignax.paths.iter_tree_leaves(
        model
    ):
        if not _is_float_weight_leaf(leaf):
            continue
        if (
            not key_path
            or not isinstance(key_path[-1], jtu.GetAttrKey)
            or key_path[-1].name != "weight"
            or not ancestors
        ):
            continue
        if any(is_peft_wrapper(ancestor) for ancestor in ancestors):
            reasons["peft_wrapper"] += 1
            continue

        owner = ancestors[-1]
        if isinstance(owner, (eqx.nn.ConvTranspose, WeightNormLinear)):
            reasons["unsupported_module"] += 1
            continue

        if isinstance(owner, eqx.nn.Linear):
            in_features = int(owner.in_features)
            is_conv = False
        elif isinstance(owner, eqx.nn.Conv):
            if not allow_conv:
                reasons["conv_disabled"] += 1
                continue
            if int(owner.groups) != 1:
                reasons["grouped_conv"] += 1
                continue
            in_features = int(owner.in_channels)
            is_conv = True
        else:
            reasons["non_projection"] += 1
            continue

        tags = _module_tags(model, key_path) | evaluate_tagger(
            model, key_path_to_path(key_path), leaf, effective_tagger
        )
        excluded_reason = _is_excluded_by_tags(
            tags,
            include_head=include_head,
            include_embeddings=include_embeddings,
        )
        if excluded_reason is not None:
            reasons[excluded_reason] += 1
            continue

        if target_owners is not None:
            owner_path = key_path_to_path(key_path[:-1])
            if owner_path not in target_owners:
                reasons["target_mismatch"] += 1
                continue

        if in_features < min_in_features:
            reasons["min_in_features"] += 1
            continue

        adapted_spec: lignax.QSpec | None = spec
        if is_conv and len(leaf.shape) > 2:
            adapted_spec = _adapt_conv_spec(spec, len(leaf.shape))
            if adapted_spec is None:
                reasons["conv_spatial_block"] += 1
                continue

        try:
            adapted_spec.encoding.layout(tuple(leaf.shape), leaf.dtype)
        except (TypeError, ValueError):
            reasons["incompatible_layout"] += 1
            continue

        escaped = _escape_lignax_path(
            canonical_path or lignax.errors.format_key_path(key_path)
        )
        _add_path(adapted_spec, escaped)

    if not grouped:
        summary = (
            ", ".join(f"{name}={count}" for name, count in sorted(reasons.items()))
            or "no projection weights found"
        )
        raise ValueError(f"weight_plan matched 0 weights ({summary}).")

    rules = tuple(
        lignax.Rule(
            predicate=(
                lignax.Pattern(paths[0])
                if len(paths) == 1
                else lignax.Or(tuple(lignax.Pattern(path) for path in paths))
            ),
            spec=rule_spec,
        )
        for rule_spec, paths in grouped
    )
    return lignax.QuantPlan(rules=rules)


__all__ = ["weight_plan"]
