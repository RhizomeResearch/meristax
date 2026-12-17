"""Modality-agnostic ``lignax.QuantPlan`` construction for Equinox models, and plain rounding."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lignax
from jax.typing import DTypeLike

from meristax.core._quantize import (
    evaluate_tagger,
    has_quantized_weights,
    is_peft_wrapper,
    is_qarray,
    preserve_narrow_cast,
    require_no_compute_layers,
)
from meristax.core.parameters import _module_tags
from meristax.core.tags import (
    Tagger,
    canonical_tags_for_path,
    key_path_to_path,
    resolve_tagger,
)

if TYPE_CHECKING:
    from meristax.finetune.config import TargetSpec

# Both store their kernel as ``(out, in / groups, *spatial)`` and read channels-first inputs.
CONV_TYPES = (eqx.nn.Conv, eqx.nn.ConvTranspose)
PROJECTION_TYPES = (eqx.nn.Linear, *CONV_TYPES)

# One scale per tensor fits any shape, so a plan for this spec depends on its filters alone.
ANY_SHAPE_SPEC = lignax.presets.a8_per_tensor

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


def is_excluded_by_tags(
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


def filter_fan_in(conv: eqx.nn.Conv | eqx.nn.ConvTranspose) -> int:
    """Input coordinates of a single kernel, excluding leading stack axes."""
    return conv.in_channels // conv.groups * math.prod(conv.kernel_size)


def adapt_conv_spec(
    spec: lignax.QSpec, conv: eqx.nn.Conv | eqx.nn.ConvTranspose
) -> lignax.QSpec | None:
    """Adapt a linear spec to (..., out, in, spatial...) or return None to skip."""
    spatial = conv.num_spatial_dims
    for level in spec.encoding.scales:
        gran = level.granularity
        if isinstance(gran, lignax.Block2D):
            if any(axis >= -spatial for axis in gran.axes):
                return None
        elif isinstance(gran, lignax.Block) and (
            gran.axis >= -spatial or any(axis >= -spatial for axis in gran.reduce_axes)
        ):
            return None

    first_level = spec.encoding.scales[0]
    if isinstance(
        first_level.granularity, lignax.Channel
    ) and first_level.granularity.reduce_axes == (-1,):
        conv_channel = lignax.Channel(tuple(range(-spatial - 1, 0)))
        new_first = dataclasses.replace(first_level, granularity=conv_channel)
        new_scales = (new_first, *spec.encoding.scales[1:])
        return dataclasses.replace(
            spec,
            encoding=dataclasses.replace(spec.encoding, scales=new_scales),
        )
    return spec


@functools.partial(jax.jit, static_argnames=("spec", "compute_dtype"))
def round_to_nearest(
    weight: jax.Array, spec: lignax.QSpec, *, compute_dtype: DTypeLike | None = None
) -> lignax.QArray:
    """Quantize *weight* on its own, also if *spec* has a learned or fixed range.

    ``lignax.quantize`` rejects those. Here they start from the range of the weight.
    Callers must check input validity separately from the stored codes.
    """
    params = lignax.calibrate.estimate_scales(weight, spec)
    return params.quantize(weight, spec, compute_dtype=compute_dtype)


@jax.jit
def _finite_rounding(
    weight: jax.Array, rounded: lignax.QArray
) -> tuple[jax.Array, jax.Array]:
    # Saturating grids can hide a nonfinite input. A narrow compute dtype can overflow
    # on the way back. Keep reductions out of the program writing 2-bit codes.
    return jnp.all(jnp.isfinite(weight.astype(jnp.float32))), jnp.all(
        jnp.isfinite(rounded.dequantize())
    )


def require_finite_rounding(
    path: str, weight: jax.Array, rounded: lignax.QArray
) -> None:
    """Check a weight that has no calibration error to verify its rounding."""
    source_ok, decoded_ok = jax.device_get(_finite_rounding(weight, rounded))
    if not source_ok:
        raise ValueError(f"The weight {path!r} is not finite in float32.")
    if not decoded_ok:
        raise ValueError(
            f"The quantized weight {path!r} is not finite when decoded in {rounded.compute_dtype}."
        )


@functools.partial(jax.jit, static_argnums=1)
def dequantize(weights: Any, dtype: DTypeLike | None = None) -> Any:
    """Return the weights of a PyTree in *dtype*, by default the one a model computes in.

    This is a program of its own, because XLA may skip the rounding to bfloat16 in one that
    converts back to float32, and because reading 2-bit codes in a program that reduces them
    can give wrong results on CUDA.
    """
    return jax.tree.map(lambda q: q.dequantize(dtype), weights, is_leaf=is_qarray)


def decoded_weight_f32(quantized: lignax.QArray) -> jax.Array:
    """Widen the deployed weight, preserving its rounding inside a fused kernel."""
    return preserve_narrow_cast(quantized.dequantize()).astype(jnp.float32)


@jax.jit
def weight_error(weight: jax.Array, quantized: lignax.QArray) -> jax.Array:
    """Decode and subtract before allocating any SVD workspace."""
    return weight.astype(jnp.float32) - decoded_weight_f32(quantized)


def as_rows(weight: jax.Array) -> jax.Array:
    """Return one float32 row per output, like the input vectors that it multiplies."""
    return weight.reshape(weight.shape[0], -1).astype(jnp.float32)


def exact_path_plan(
    selected: Iterable[tuple[str, lignax.QSpec]],
) -> lignax.QuantPlan:
    """Build a plan matching exactly the *selected* leaf paths, with one rule per spec."""
    grouped: list[tuple[lignax.QSpec, list[lignax.Pattern]]] = []
    for path, spec in selected:
        pattern = lignax.Pattern(lignax.paths.escape_glob_path(path))
        for existing_spec, patterns in grouped:
            if existing_spec == spec:
                patterns.append(pattern)
                break
        else:
            grouped.append((spec, [pattern]))

    return lignax.QuantPlan(
        rules=tuple(
            lignax.Rule(
                predicate=patterns[0]
                if len(patterns) == 1
                else lignax.Or(tuple(patterns)),
                spec=spec,
            )
            for spec, patterns in grouped
        )
    )


def is_float_weight_leaf(leaf: Any) -> bool:
    if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)):
        return False
    return bool(jnp.issubdtype(leaf.dtype, jnp.floating))


def resolve_target_owners(
    model: eqx.Module,
    target: TargetSpec,
    resolved_tagger: Tagger | None,
    *,
    check_base_free: bool = True,
) -> frozenset[tuple[str | int, ...]]:
    from meristax.finetune.peft._common import resolve_module_targets

    resolved_targets = resolve_module_targets(
        model,
        target,
        tagger=resolved_tagger,
        rewrites=("weight",),
        owners=("weight",),
        allow_empty=True,
        check_base_free=check_base_free,
    )
    return frozenset(resolved_targets.paths)


def count_reasons(reasons: Iterable[str]) -> str:
    """Summarize *reasons*, which may be counted already, as ``name=count`` pairs."""
    counts = sorted(Counter(reasons).items())
    return ", ".join(f"{name}={count}" for name, count in counts)


def describe_unselected(reasons: Mapping[str, str]) -> list[str]:
    """Return the line of a summary about weights that no plan selects, if there are any."""
    if not reasons:
        return []
    counts = count_reasons(reasons.values())
    return [f"weights left in float by the settings: {len(reasons)} ({counts})"]


def weight_leaves(
    model: Any,
) -> Iterator[tuple[jtu.KeyPath, str, jax.Array, tuple[Any, ...]]]:
    """Yield each float ``weight`` of a module of *model*, as ``iter_tree_leaves`` does.

    Vectors, such as the scales of a norm, are no candidates for quantization.
    """
    for key_path, path, leaf, ancestors in lignax.paths.iter_tree_leaves(model):
        if (
            ancestors
            and is_float_weight_leaf(leaf)
            and leaf.ndim > 1
            and isinstance(key_path[-1], jtu.GetAttrKey)
            and key_path[-1].name == "weight"
        ):
            yield key_path, path, leaf, ancestors


def weight_plan(
    model: eqx.Module,
    spec: lignax.QSpec,
    *,
    target: TargetSpec | None = None,
    min_in_features: int = 64,
    min_filter_fan_in: int | None = None,
    allow_conv: bool = False,
    include_head: bool = False,
    include_embeddings: bool = False,
    tagger: Tagger | None = None,
) -> lignax.QuantPlan:
    """Build a modality-agnostic ``lignax.QuantPlan`` selecting safe projection weights.

    Matches ``eqx.nn.Linear.weight`` (plus ``eqx.nn.Conv.weight`` and
    ``eqx.nn.ConvTranspose.weight``, grouped or not, when ``allow_conv=True``), excluding
    norms, biases, SSM dynamics, layer scales, buffers, PEFT adapters, ``WeightNormLinear``,
    and (by default) heads and embeddings. Paths are grouped by adapted ``QSpec`` into
    compact JSON-serializable rules. On convolutions, ``min_filter_fan_in`` replaces
    the channel threshold with a minimum kernel width per output and group.
    Linear layers always use ``min_in_features``.

    Raises:
        ValueError: If *min_in_features* is not a positive integer, *model* already holds
            quantized nodes, or zero weights survive filtering.
    """
    plan, _ = select_weights(
        model,
        spec,
        target=target,
        min_in_features=min_in_features,
        min_filter_fan_in=min_filter_fan_in,
        allow_conv=allow_conv,
        include_head=include_head,
        include_embeddings=include_embeddings,
        tagger=tagger,
    )
    return plan


def select_weights(
    model: eqx.Module,
    spec: lignax.QSpec,
    *,
    target: TargetSpec | None,
    min_in_features: int,
    min_filter_fan_in: int | None,
    allow_conv: bool,
    include_head: bool,
    include_embeddings: bool,
    tagger: Tagger | None,
) -> tuple[lignax.QuantPlan, dict[str, str]]:
    """Return :func:`weight_plan`, and why each of the other :func:`weight_leaves` is out."""
    require_no_compute_layers(model, "weight_plan")
    if type(min_in_features) is not int or min_in_features < 1:
        raise ValueError(
            f"min_in_features must be an int >= 1, got {min_in_features!r}."
        )
    if min_filter_fan_in is not None and (
        type(min_filter_fan_in) is not int or min_filter_fan_in < 1
    ):
        raise ValueError(
            f"min_filter_fan_in must be an int >= 1, got {min_filter_fan_in!r}."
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
        resolve_target_owners(model, target, resolved_tagger)
        if target is not None
        else None
    )

    reasons: dict[str, str] = {}
    selected: list[tuple[str, lignax.QSpec]] = []
    layout_error = ""

    for key_path, path, leaf, ancestors in weight_leaves(model):
        if any(is_peft_wrapper(ancestor) for ancestor in ancestors):
            reasons[path] = "peft_wrapper"
            continue

        owner = ancestors[-1]
        if isinstance(owner, eqx.nn.Linear):
            # Equinox stores a width-one matrix even for in_features="scalar".
            in_features = leaf.shape[-1]
            is_conv = False
        elif isinstance(owner, CONV_TYPES):
            if not allow_conv:
                reasons[path] = "conv_disabled"
                continue
            in_features = int(owner.in_channels)
            is_conv = True
        else:
            reasons[path] = "non_projection"
            continue

        tags = _module_tags(model, key_path) | evaluate_tagger(
            model, key_path_to_path(key_path), leaf, effective_tagger
        )
        excluded_reason = is_excluded_by_tags(
            tags,
            include_head=include_head,
            include_embeddings=include_embeddings,
        )
        if excluded_reason is not None:
            reasons[path] = excluded_reason
            continue

        if target_owners is not None:
            owner_path = key_path_to_path(key_path[:-1])
            if owner_path not in target_owners:
                reasons[path] = "target_mismatch"
                continue

        if is_conv and min_filter_fan_in is not None:
            if filter_fan_in(owner) < min_filter_fan_in:
                reasons[path] = "min_filter_fan_in"
                continue
        elif in_features < min_in_features:
            reasons[path] = "min_in_features"
            continue

        adapted_spec: lignax.QSpec | None = spec
        if is_conv:
            adapted_spec = adapt_conv_spec(spec, owner)
            if adapted_spec is None:
                reasons[path] = "conv_spatial_block"
                continue

        try:
            adapted_spec.encoding.layout(tuple(leaf.shape), leaf.dtype)
        except (TypeError, ValueError) as exc:
            if not layout_error:
                layout_error = (
                    f" Cannot lay out {path!r} with shape {leaf.shape}: {exc}"
                )
            reasons[path] = "incompatible_layout"
            continue

        selected.append((path, adapted_spec))

    if not selected:
        summary = count_reasons(reasons.values()) or "no projection weights found"
        raise ValueError(f"weight_plan matched 0 weights ({summary}).{layout_error}")

    return exact_path_plan(selected), reasons


__all__ = [
    "ANY_SHAPE_SPEC",
    "CONV_TYPES",
    "PROJECTION_TYPES",
    "adapt_conv_spec",
    "as_rows",
    "count_reasons",
    "dequantize",
    "describe_unselected",
    "exact_path_plan",
    "is_excluded_by_tags",
    "is_float_weight_leaf",
    "require_finite_rounding",
    "resolve_target_owners",
    "round_to_nearest",
    "select_weights",
    "weight_leaves",
    "weight_plan",
]
