"""Modality-agnostic activation quantization planning, preparation, and stripping."""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import equinox as eqx
import jax
import jax.tree_util as jtu
import lignax

from meristax.core._quantize import (
    evaluate_tagger,
    has_quantized_activations,
    is_act_quant_wrapper,
    is_activation_quantizer,
    is_attention_act_quant,
    is_fixed_code_weight,
    is_peft_wrapper,
    is_quantized_weight,
    is_resolution_wrapper,
    logical_weight_dtype,
    logical_weight_shape,
    require_no_compute_layers,
)
from meristax.core.layers._apply import _unwrap_layer
from meristax.core.layers._quantize import ActQuantized, AttentionActQuant
from meristax.core.layers.ffn import WeightNormLinear
from meristax.core.parameters import _module_tags
from meristax.core.paths import (
    get_at_path,
    is_path_prefix,
    path_to_str,
    str_to_path,
)
from meristax.core.tags import (
    Path,
    Tagger,
    canonical_tags_for_path,
    key_path_to_path,
    resolve_tagger,
)

from ._paths import is_inside, relative_path
from ._plan import (
    CONV_TYPES,
    PROJECTION_TYPES,
    count_reasons,
    is_excluded_by_tags,
    resolve_target_owners,
)

if TYPE_CHECKING:
    from meristax.finetune.config import TargetSpec

type ActivationSiteKind = Literal["input", "output", "q", "k", "v", "probs"]
type AsymmetryPolicy = Literal["auto", "from_spec", "symmetric_only"]

_ATTENTION_SITES: tuple[ActivationSiteKind, ...] = ("q", "k", "v", "probs")
# Site kind -> ``ActQuantized`` field holding its quantizer.
PROJECTION_SLOTS: dict[ActivationSiteKind, str] = {
    "input": "quantizer",
    "output": "output_quantizer",
}
_LEAF_TREEDEF = jtu.tree_structure(0)


@dataclass(frozen=True)
class ActivationSite:
    """Single activation quantization site selected by :func:`activation_plan`."""

    path: str
    kind: ActivationSiteKind
    spec: lignax.QSpec
    asymmetry_reason: str


def sites_in_block(
    sites: Iterable[ActivationSite], block_path: str
) -> dict[ActivationSite, ActivationSite]:
    """Map each of *sites* inside of a block to the same site as named in the block alone."""
    return {
        site: dataclasses.replace(site, path=relative_path(site.path, block_path))
        for site in sites
        if is_inside(site.path, (block_path,))
    }


@dataclass(frozen=True)
class ActivationPlan:
    """Declarative plan mapping activation sites to adapted ``lignax.QSpec`` values."""

    sites: tuple[ActivationSite, ...]
    asymmetry: AsymmetryPolicy


@dataclass(frozen=True)
class ActivationPlanReport:
    """Dry-run inspection report comparing an :class:`ActivationPlan` against a model."""

    matched: tuple[ActivationSite, ...]
    skipped: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Candidate:
    key_path: tuple[Any, ...]
    module_path: Path
    site_path: str
    kind: ActivationSiteKind
    node: Any
    inner: Any
    is_conv: bool
    conv_ndim: int | None
    in_features: int | None
    one_sided: bool
    pre_skip_reason: str | None = None
    # Result site of a projection that its parent multiplies with another activation.
    product_operand: bool = False


def _has_act_quant_field(node: Any) -> bool:
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return False
    return any(field.name == "act_quant" for field in dataclasses.fields(node))


def _is_attention_named(node: Any) -> bool:
    return isinstance(node, eqx.Module) and "attention" in type(node).__name__.lower()


def _contains_attention_module(node: Any) -> bool:
    children = jtu.tree_leaves(
        node, is_leaf=lambda x: x is not node and isinstance(x, eqx.Module)
    )
    return any(
        _is_attention_named(child) or _contains_attention_module(child)
        for child in children
        if isinstance(child, eqx.Module)
    )


def _is_non_consolidated_attention(node: Any) -> bool:
    # A block that only holds attention layers computes no product of its own.
    return (
        _is_attention_named(node)
        and not is_peft_wrapper(node)
        and not _has_act_quant_field(node)
        and not _contains_attention_module(node)
    )


def _site_path_for(module_path: Path, kind: ActivationSiteKind) -> str:
    if kind in PROJECTION_SLOTS:
        return path_to_str((*module_path, PROJECTION_SLOTS[kind]))
    return path_to_str((*module_path, "act_quant", kind))


def _projection_candidates(
    key_path: tuple[Any, ...],
    node: Any,
    inner: eqx.nn.Linear | eqx.nn.Conv | eqx.nn.ConvTranspose,
    *,
    one_sided: bool,
    product_operand: bool,
    pre_skip_reason: str | None,
) -> tuple[_Candidate, ...]:
    """Return the input site of a projection, plus its output site.

    A convolution has an output site, and so does a projection whose result is
    an operand of a product in its parent.
    """
    module_path = key_path_to_path(key_path)
    is_conv = isinstance(inner, CONV_TYPES)
    input_site = _Candidate(
        key_path=key_path,
        module_path=module_path,
        site_path=_site_path_for(module_path, "input"),
        kind="input",
        node=node,
        inner=inner,
        is_conv=is_conv,
        conv_ndim=(int(inner.num_spatial_dims) + 1) if is_conv else None,
        in_features=int(inner.in_channels) if is_conv else int(inner.in_features),
        one_sided=one_sided,
        pre_skip_reason=pre_skip_reason,
    )
    if not (is_conv or product_operand):
        return (input_site,)
    # The result is two-sided whatever activation produced the input.
    output_site = dataclasses.replace(
        input_site,
        site_path=_site_path_for(module_path, "output"),
        kind="output",
        one_sided=False,
        product_operand=product_operand,
    )
    return (input_site, output_site)


def _collect_candidates(model: eqx.Module) -> tuple[_Candidate, ...]:
    candidates: list[_Candidate] = []

    def _walk(
        node: Any,
        key_path: tuple[Any, ...],
        *,
        one_sided: bool,
        product_operand: bool,
        inside_peft_internal: bool,
    ) -> None:
        if (
            node is None
            or eqx.is_array(node)
            or isinstance(node, jax.ShapeDtypeStruct)
            or is_quantized_weight(node)
            or is_fixed_code_weight(node)
            or is_activation_quantizer(node)
            or is_resolution_wrapper(node)
        ):
            return

        if is_act_quant_wrapper(node):
            module_path = key_path_to_path(key_path)
            inner = _unwrap_layer(node)
            is_conv = isinstance(inner, CONV_TYPES)
            has_output_site = is_conv or product_operand
            for kind in ("input", "output") if has_output_site else ("input",):
                candidates.append(
                    _Candidate(
                        key_path=key_path,
                        module_path=module_path,
                        site_path=_site_path_for(module_path, kind),
                        kind=kind,
                        node=node,
                        inner=inner,
                        is_conv=is_conv,
                        conv_ndim=None,
                        in_features=None,
                        one_sided=one_sided and kind == "input",
                        product_operand=product_operand and kind == "output",
                        pre_skip_reason=(
                            "already_wrapped"
                            if getattr(node, PROJECTION_SLOTS[kind]) is not None
                            else None
                        ),
                    )
                )
            return

        target_attr = getattr(type(node), "_act_quant_target_attr", None)
        if isinstance(target_attr, str) and hasattr(node, target_attr):
            _walk(
                getattr(node, target_attr),
                (*key_path, jtu.GetAttrKey(target_attr)),
                one_sided=one_sided,
                product_operand=product_operand,
                inside_peft_internal=inside_peft_internal,
            )
            return

        if is_peft_wrapper(node):
            inner = _unwrap_layer(node)
            if isinstance(inner, PROJECTION_TYPES):
                candidates.extend(
                    _projection_candidates(
                        key_path,
                        node,
                        inner,
                        one_sided=one_sided,
                        product_operand=product_operand,
                        pre_skip_reason=(
                            "peft_internal" if inside_peft_internal else None
                        ),
                    )
                )
                return

            children_with_path, treedef = jtu.tree_flatten_with_path(
                node, is_leaf=lambda x: x is not node
            )
            if treedef == _LEAF_TREEDEF:
                return
            for sub_kp, child in children_with_path:
                is_base = (
                    len(sub_kp) == 1
                    and isinstance(sub_kp[0], jtu.GetAttrKey)
                    and sub_kp[0].name == "base"
                )
                _walk(
                    child,
                    (*key_path, *sub_kp),
                    one_sided=one_sided if is_base else False,
                    product_operand=product_operand if is_base else False,
                    inside_peft_internal=inside_peft_internal or not is_base,
                )
            return

        if isinstance(node, WeightNormLinear):
            module_path = key_path_to_path(key_path)
            candidates.append(
                _Candidate(
                    key_path=key_path,
                    module_path=module_path,
                    site_path=_site_path_for(module_path, "input"),
                    kind="input",
                    node=node,
                    inner=node,
                    is_conv=False,
                    conv_ndim=None,
                    in_features=None,
                    one_sided=one_sided,
                    pre_skip_reason="unsupported_module",
                )
            )
            return

        if isinstance(node, PROJECTION_TYPES):
            candidates.extend(
                _projection_candidates(
                    key_path,
                    node,
                    node,
                    one_sided=one_sided,
                    product_operand=product_operand,
                    pre_skip_reason="peft_internal" if inside_peft_internal else None,
                )
            )
            return

        if _has_act_quant_field(node):
            module_path = key_path_to_path(key_path)
            existing_aq = getattr(node, "act_quant", None)
            for site_kind in _ATTENTION_SITES:
                existing_site = (
                    getattr(existing_aq, site_kind, None)
                    if is_attention_act_quant(existing_aq)
                    else None
                )
                pre_reason: str | None = None
                if inside_peft_internal:
                    pre_reason = "peft_internal"
                elif existing_site is not None:
                    pre_reason = "already_wrapped"
                candidates.append(
                    _Candidate(
                        key_path=key_path,
                        module_path=module_path,
                        site_path=_site_path_for(module_path, site_kind),
                        kind=site_kind,
                        node=node,
                        inner=node,
                        is_conv=False,
                        conv_ndim=None,
                        in_features=None,
                        one_sided=(site_kind == "probs"),
                        pre_skip_reason=pre_reason,
                    )
                )
        elif _is_non_consolidated_attention(node):
            module_path = key_path_to_path(key_path)
            candidates.append(
                _Candidate(
                    key_path=key_path,
                    module_path=module_path,
                    site_path=_site_path_for(module_path, "probs"),
                    kind="probs",
                    node=node,
                    inner=node,
                    is_conv=False,
                    conv_ndim=None,
                    in_features=None,
                    one_sided=True,
                    pre_skip_reason="unsupported_attention",
                )
            )

        declared: dict[str, frozenset[str]] = {}
        for hook_name in ("_one_sided_input_children", "_product_operand_children"):
            hook = getattr(node, hook_name, None)
            declared[hook_name] = frozenset(hook()) if callable(hook) else frozenset()

        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return
        for sub_kp, child in children_with_path:
            if (
                len(sub_kp) == 1
                and isinstance(sub_kp[0], jtu.GetAttrKey)
                and sub_kp[0].name == "act_quant"
            ):
                continue
            child_name = (
                sub_kp[0].name
                if len(sub_kp) == 1 and isinstance(sub_kp[0], jtu.GetAttrKey)
                else None
            )
            _walk(
                child,
                (*key_path, *sub_kp),
                one_sided=child_name in declared["_one_sided_input_children"],
                product_operand=child_name in declared["_product_operand_children"],
                inside_peft_internal=inside_peft_internal,
            )

    _walk(model, (), one_sided=False, product_operand=False, inside_peft_internal=False)
    return tuple(candidates)


def _rewrite_range_for_symmetry(range_est: Any, *, target_symmetric: bool) -> Any:
    if isinstance(range_est, lignax.Fixed):
        return range_est
    if isinstance(range_est, lignax.AbsMax):
        return range_est if target_symmetric else lignax.MinMax()
    if isinstance(range_est, lignax.MinMax):
        return lignax.AbsMax() if target_symmetric else range_est
    if isinstance(range_est, lignax.Learned):
        if target_symmetric and range_est.init in (None, "minmax"):
            return dataclasses.replace(range_est, init="absmax")
        if not target_symmetric and range_est.init in (None, "absmax"):
            return dataclasses.replace(range_est, init="minmax")
        return range_est
    raise ValueError(
        f"Cannot automatically flip symmetry on custom range estimator "
        f"{type(range_est).__name__}; pass asymmetry='from_spec' instead."
    )


def _apply_asymmetry(
    spec: lignax.QSpec,
    *,
    kind: ActivationSiteKind,
    one_sided: bool,
    asymmetry: AsymmetryPolicy,
) -> tuple[lignax.QSpec, str]:
    if asymmetry == "from_spec":
        return spec, "from_spec"

    fmt = spec.encoding.format
    if not isinstance(fmt, lignax.IntFormat):
        return spec, "non_integer_format"

    first_scale = spec.encoding.scales[0]

    if asymmetry == "symmetric_only":
        if first_scale.symmetric and fmt.signed:
            return spec, "symmetric_only"
        new_fmt = dataclasses.replace(fmt, signed=True)
        new_scale0 = dataclasses.replace(first_scale, symmetric=True)
        new_enc = dataclasses.replace(
            spec.encoding,
            format=new_fmt,
            scales=(new_scale0, *spec.encoding.scales[1:]),
        )
        new_range = (
            spec.range
            if first_scale.symmetric
            else _rewrite_range_for_symmetry(spec.range, target_symmetric=True)
        )
        return (
            dataclasses.replace(spec, encoding=new_enc, range=new_range),
            "symmetric_only",
        )

    # asymmetry == "auto"
    if kind == "probs" or one_sided:
        reason = "attention_probs" if kind == "probs" else "one_sided_activation"
        if not first_scale.symmetric and not fmt.signed and not fmt.narrow:
            return spec, reason
        new_fmt = dataclasses.replace(fmt, signed=False, narrow=False)
        new_scale0 = dataclasses.replace(first_scale, symmetric=False)
        new_enc = dataclasses.replace(
            spec.encoding,
            format=new_fmt,
            scales=(new_scale0, *spec.encoding.scales[1:]),
        )
        new_range = (
            spec.range
            if not first_scale.symmetric
            else _rewrite_range_for_symmetry(spec.range, target_symmetric=False)
        )
        return (
            dataclasses.replace(spec, encoding=new_enc, range=new_range),
            reason,
        )

    return spec, "two_sided"


def _adapt_conv_activation_spec(
    spec: lignax.QSpec, conv_ndim: int
) -> lignax.QSpec | None:
    """Adapt an activation ``QSpec`` for channels-first ``(C, *spatial)`` Conv inputs."""
    if len(spec.encoding.scales) != 1:
        return None
    level = spec.encoding.scales[0]
    gran = level.granularity
    if isinstance(gran, lignax.Tensor):
        return spec
    if isinstance(gran, (lignax.Block, lignax.Block2D)):
        return None
    if isinstance(gran, lignax.Channel):
        spatial_axes = tuple(range(-(conv_ndim - 1), 0))
        is_static_or_learned = isinstance(spec.range, (lignax.Fixed, lignax.Learned))
        if is_static_or_learned and gran.reduce_axes == spatial_axes:
            return spec
        if not is_static_or_learned and gran.reduce_axes == (-1,):
            new_gran = lignax.Channel(reduce_axes=(-conv_ndim,))
            new_level = dataclasses.replace(level, granularity=new_gran)
            new_enc = dataclasses.replace(spec.encoding, scales=(new_level,))
            return dataclasses.replace(spec, encoding=new_enc)
        if not is_static_or_learned and gran.reduce_axes == (-conv_ndim,):
            return spec
        return None
    return None


def _candidate_tags(
    model: eqx.Module,
    cand: _Candidate,
    effective_tagger: Tagger,
) -> frozenset[str]:
    tags = _module_tags(model, cand.key_path)
    if cand.kind in PROJECTION_SLOTS:
        weight = getattr(cand.inner, "weight", None)
        weight_proxy: Any = None
        if weight is not None:
            if is_quantized_weight(weight):
                weight_proxy = jax.ShapeDtypeStruct(
                    logical_weight_shape(weight), logical_weight_dtype(weight)
                )
            elif eqx.is_array(weight) or isinstance(weight, jax.ShapeDtypeStruct):
                weight_proxy = weight
            if hasattr(cand.node, "weight"):
                tags = tags | _module_tags(
                    model, (*cand.key_path, jtu.GetAttrKey("weight"))
                )
        tags = tags | evaluate_tagger(
            model, (*cand.module_path, "weight"), weight_proxy, effective_tagger
        )
    else:
        tags = tags | evaluate_tagger(
            model, (*cand.module_path, cand.kind), None, effective_tagger
        )
    return tags


def _inner_peft_path(cand: _Candidate) -> Path:
    path = cand.module_path
    cur = cand.node
    seen: set[int] = set()
    while id(cur) not in seen and is_peft_wrapper(cur) and hasattr(cur, "base"):
        seen.add(id(cur))
        path = (*path, "base")
        cur = cur.base
    return path


def _matches_target(
    cand: _Candidate,
    target_owners: frozenset[Path],
) -> bool:
    if cand.kind in PROJECTION_SLOTS:
        return (
            cand.module_path in target_owners or _inner_peft_path(cand) in target_owners
        )
    return any(is_path_prefix(cand.module_path, owner) for owner in target_owners)


def activation_plan(
    model: eqx.Module,
    spec: lignax.QSpec,
    *,
    target: TargetSpec | None = None,
    allow_conv: bool = True,
    include_head: bool = False,
    include_embeddings: bool = False,
    include_attention_probs: bool = True,
    include_qkv_inputs: bool = False,
    include_conv_outputs: bool = False,
    asymmetry: AsymmetryPolicy = "auto",
    min_in_features: int = 1,
    tagger: Tagger | None = None,
) -> ActivationPlan:
    """Build a modality-agnostic :class:`ActivationPlan` for an Equinox model.

    ``include_conv_outputs=True`` also quantizes the result of every convolution
    whose input is selected. ONNX Runtime runs a convolution on its integer
    kernel only when both sides are quantized. ``include_qkv_inputs=True``
    quantizes the operands of attention products: the ``q``, ``k`` and ``v``
    slots, and the result of a projection that its parent names in
    ``_product_operand_children()``, such as a relative position table.
    """
    require_no_compute_layers(model, "activation_plan")
    if not isinstance(spec, lignax.QSpec):
        raise TypeError(f"spec must be a lignax.QSpec, got {type(spec).__name__}.")
    if spec.rounding == "stochastic":
        raise ValueError(
            "Stochastic activation rounding is not supported; use deterministic "
            "rounding ('nearest' or 'floor')."
        )
    if asymmetry not in ("auto", "from_spec", "symmetric_only"):
        raise ValueError(
            f"asymmetry must be 'auto', 'from_spec', or 'symmetric_only', got {asymmetry!r}."
        )
    if type(min_in_features) is not int or min_in_features < 1:
        raise ValueError(
            f"min_in_features must be an int >= 1, got {min_in_features!r}."
        )
    if has_quantized_activations(model):
        raise ValueError(
            "activation_plan expects a model without active activation quantizers; "
            "call meristax.quantize.strip_activations(model) first."
        )

    resolved_tagger = resolve_tagger(model, tagger)
    effective_tagger = resolved_tagger or canonical_tags_for_path
    target_owners: frozenset[Path] | None = (
        resolve_target_owners(model, target, resolved_tagger)
        if target is not None
        else None
    )

    reasons: Counter[str] = Counter()
    sites: list[ActivationSite] = []

    for cand in _collect_candidates(model):
        if cand.pre_skip_reason is not None:
            reasons[cand.pre_skip_reason] += 1
            continue

        if cand.kind == "probs" and not include_attention_probs:
            reasons["attention_probs_disabled"] += 1
            continue
        if cand.kind in ("q", "k", "v") and not include_qkv_inputs:
            reasons["qkv_inputs_disabled"] += 1
            continue
        if cand.kind == "output" and cand.product_operand:
            if not include_qkv_inputs:
                reasons["qkv_inputs_disabled"] += 1
                continue
        elif cand.kind == "output" and not include_conv_outputs:
            reasons["conv_outputs_disabled"] += 1
            continue

        is_projection = cand.kind in PROJECTION_SLOTS
        if is_projection and cand.is_conv and not allow_conv:
            reasons["conv_disabled"] += 1
            continue

        tags = _candidate_tags(model, cand, effective_tagger)
        excluded_reason = is_excluded_by_tags(
            tags,
            include_head=include_head,
            include_embeddings=include_embeddings,
        )
        if excluded_reason is not None:
            reasons[excluded_reason] += 1
            continue

        if target_owners is not None and not _matches_target(cand, target_owners):
            reasons["target_mismatch"] += 1
            continue

        if (
            is_projection
            and cand.in_features is not None
            and cand.in_features < min_in_features
        ):
            reasons["min_in_features"] += 1
            continue

        site_spec: lignax.QSpec | None = spec
        if is_projection and cand.is_conv and cand.conv_ndim is not None:
            site_spec = _adapt_conv_activation_spec(spec, cand.conv_ndim)
            if site_spec is None:
                reasons["incompatible_conv_granularity"] += 1
                continue

        adapted_spec, asym_reason = _apply_asymmetry(
            site_spec,
            kind=cand.kind,
            one_sided=cand.one_sided,
            asymmetry=asymmetry,
        )
        sites.append(
            ActivationSite(
                path=cand.site_path,
                kind=cand.kind,
                spec=adapted_spec,
                asymmetry_reason=asym_reason,
            )
        )

    if not sites:
        summary = count_reasons(reasons) or "no activation sites found"
        raise ValueError(f"activation_plan matched 0 sites ({summary}).")

    return ActivationPlan(sites=tuple(sites), asymmetry=asymmetry)


def explain_activations(
    model: eqx.Module,
    plan: ActivationPlan,
    *,
    tagger: Tagger | None = None,
) -> ActivationPlanReport:
    """Return matched sites and skipped candidates for *plan* on *model*."""
    require_no_compute_layers(model, "explain_activations")
    if not isinstance(plan, ActivationPlan):
        raise TypeError(f"plan must be an ActivationPlan, got {type(plan).__name__}.")
    resolved_tagger = resolve_tagger(model, tagger)
    effective_tagger = resolved_tagger or canonical_tags_for_path
    plan_by_path = {site.path: site for site in plan.sites}
    matched: list[ActivationSite] = []
    skipped: list[tuple[str, str]] = []
    seen_plan_paths: set[str] = set()

    for cand in _collect_candidates(model):
        if cand.site_path in plan_by_path:
            matched.append(plan_by_path[cand.site_path])
            seen_plan_paths.add(cand.site_path)
            continue

        if cand.pre_skip_reason is not None:
            reason = cand.pre_skip_reason
        elif cand.kind == "probs":
            reason = "attention_probs_excluded"
        elif cand.kind in ("q", "k", "v") or cand.product_operand:
            reason = "qkv_inputs_excluded"
        elif cand.kind == "output":
            reason = "conv_outputs_excluded"
        else:
            tags = _candidate_tags(model, cand, effective_tagger)
            excluded = is_excluded_by_tags(
                tags, include_head=False, include_embeddings=False
            )
            if excluded is not None:
                reason = excluded
            elif cand.is_conv:
                reason = "conv_excluded"
            else:
                reason = "filtered_out"
        skipped.append((cand.site_path, reason))

    missing = [site.path for site in plan.sites if site.path not in seen_plan_paths]
    if missing:
        raise ValueError(
            "ActivationPlan references site(s) not present in model: "
            + ", ".join(missing[:8])
        )

    return ActivationPlanReport(matched=tuple(matched), skipped=tuple(skipped))


def _module_path(site: ActivationSite) -> Path:
    parts = str_to_path(site.path)
    if site.kind in PROJECTION_SLOTS:
        slot = PROJECTION_SLOTS[site.kind]
        if not parts or parts[-1] != slot:
            raise ValueError(
                f"Invalid {site.kind} ActivationSite path {site.path!r}; "
                f"expected trailing '.{slot}'."
            )
        return parts[:-1]
    if len(parts) < 2 or parts[-2] != "act_quant" or parts[-1] != site.kind:
        raise ValueError(
            f"Invalid attention ActivationSite path {site.path!r}; "
            f"expected trailing '.act_quant.{site.kind}'."
        )
    return parts[:-2]


def locate_site(model: Any, site: ActivationSite) -> tuple[Path, Any]:
    """Return the projection or attention module that *site* is part of, after its path.

    Raises:
        ValueError: If *model* has no such module, or the path does not suit the kind.
    """
    path = _module_path(site)
    try:
        return path, get_at_path(model, path)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Activation site path {site.path!r} does not exist in model."
        ) from exc


def install_activation_quantizers[M: eqx.Module](
    model: M,
    site_quantizers: tuple[tuple[ActivationSite, Any], ...],
) -> M:
    """Install quantizers or probes at all sites in *site_quantizers*."""
    updated: Any = model
    projection_groups: dict[Path, dict[str, Any]] = {}
    attention_groups: dict[Path, dict[str, Any]] = {}

    for site, quantizer in site_quantizers:
        path, module = locate_site(model, site)
        if site.kind in PROJECTION_SLOTS:
            slots = projection_groups.setdefault(path, {})
            slots[PROJECTION_SLOTS[site.kind]] = quantizer
        elif _has_act_quant_field(module):
            attention_groups.setdefault(path, {})[site.kind] = quantizer
        else:
            raise ValueError(
                f"Module at {path_to_str(path)!r} ({type(module).__name__}) does not "
                "declare an act_quant slot."
            )

    def _wrap(path: Path) -> ActQuantized:
        slots = projection_groups[path]
        return ActQuantized(
            get_at_path(model, path),
            slots.get("quantizer"),
            slots.get("output_quantizer"),
        )

    if () in projection_groups:
        updated = _wrap(())
    elif projection_groups:
        wrapped_paths = list(projection_groups)
        updated = eqx.tree_at(
            lambda tree: [get_at_path(tree, p) for p in wrapped_paths],
            updated,
            [_wrap(path) for path in wrapped_paths],
        )

    if attention_groups:
        updated = eqx.tree_at(
            lambda tree: [get_at_path(tree, p).act_quant for p in attention_groups],
            updated,
            [
                AttentionActQuant(
                    q=slots.get("q"),
                    k=slots.get("k"),
                    v=slots.get("v"),
                    probs=slots.get("probs"),
                )
                for slots in attention_groups.values()
            ],
            is_leaf=lambda x: x is None,
        )

    return cast(M, updated)


def prepare_activations[M: eqx.Module](model: M, plan: ActivationPlan) -> M:
    """Wrap *model* with dynamic activation quantizers according to *plan*.

    Static (``lignax.Fixed``) and learned (``lignax.Learned``) plans require
    observed activation ranges and must be installed via
    :func:`meristax.quantize.calibrate_activations`.
    """
    require_no_compute_layers(model, "prepare_activations")
    if not isinstance(plan, ActivationPlan):
        raise TypeError(f"plan must be an ActivationPlan, got {type(plan).__name__}.")
    if not plan.sites:
        raise ValueError("ActivationPlan has no sites.")
    if has_quantized_activations(model):
        raise ValueError(
            "prepare_activations expects a model without active activation quantizers; "
            "call meristax.quantize.strip_activations(model) first."
        )

    site_quantizers: list[tuple[ActivationSite, Any]] = []
    for site in plan.sites:
        if site.spec.rounding == "stochastic":
            raise ValueError(
                f"Stochastic activation rounding is not supported at {site.path!r}."
            )
        if isinstance(site.spec.range, (lignax.Fixed, lignax.Learned)):
            raise ValueError(
                f"prepare_activations installs dynamic quantizers only, but site "
                f"{site.path!r} uses range={type(site.spec.range).__name__}; "
                "use meristax.quantize.calibrate_activations(model, plan, fn, batches, ...) instead."
            )
        site_quantizers.append((site, lignax.DynamicQuantizer(spec=site.spec)))

    return install_activation_quantizers(model, tuple(site_quantizers))


def strip_activations[M: eqx.Module](model: M) -> M:
    """Remove all ``ActQuantized`` wrappers and reset ``act_quant = None``."""

    def _strip(node: Any) -> Any:
        if is_act_quant_wrapper(node):
            return _strip(node.layer)
        if (
            node is None
            or eqx.is_array(node)
            or isinstance(node, jax.ShapeDtypeStruct)
            or is_quantized_weight(node)
            or is_fixed_code_weight(node)
            or is_activation_quantizer(node)
        ):
            return node
        if _has_act_quant_field(node) and is_attention_act_quant(
            getattr(node, "act_quant", None)
        ):
            node = eqx.tree_at(
                lambda m: m.act_quant,
                node,
                None,
                is_leaf=lambda x: x is None or is_attention_act_quant(x),
            )
        children, treedef = jtu.tree_flatten(node, is_leaf=lambda x: x is not node)
        if treedef == _LEAF_TREEDEF:
            return node
        new_children = [_strip(child) for child in children]
        return jtu.tree_unflatten(treedef, new_children)

    return _strip(model)


__all__ = [
    "PROJECTION_SLOTS",
    "ActivationPlan",
    "ActivationPlanReport",
    "ActivationSite",
    "AsymmetryPolicy",
    "activation_plan",
    "explain_activations",
    "install_activation_quantizers",
    "locate_site",
    "prepare_activations",
    "sites_in_block",
    "strip_activations",
]
