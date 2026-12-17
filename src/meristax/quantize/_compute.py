"""Modality-agnostic low-precision hardware compute planning, inspection, and lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import equinox as eqx
import jax
import jax.tree_util as jtu
import lignax

from meristax.core._quantize import (
    _canonical_custom_repr,
    bind_compute_keys,
    evaluate_tagger,
    has_compute_layers,
    is_act_quant_wrapper,
    is_activation_quantizer,
    is_compute_layer,
    is_compute_linear,
    is_fake_quantized,
    is_fixed_code_weight,
    is_peft_wrapper,
    is_qarray,
    is_quantized_weight,
    logical_weight_dtype,
    logical_weight_shape,
)
from meristax.core.layers._compute import (
    ALLOWED_COMPUTE_DTYPES,
    ComputeBackend,
    ComputeLinear,
    OutFeatureAxis,
    VmapAxesMode,
    _linear_conversion_error,
    _validate_runtime_options,
)
from meristax.core.parameters import _module_tags
from meristax.core.paths import get_at_path, path_to_str, replace_at_paths, str_to_path
from meristax.core.tags import (
    Path,
    Tagger,
    canonical_tags_for_path,
    key_path_to_path,
    resolve_tagger,
)

from ._plan import (
    count_reasons,
    is_excluded_by_tags,
    resolve_target_owners,
)
from ._report import Report, to_finite_json

if TYPE_CHECKING:
    from lignax.compute import PolicyExplanation

    from meristax.finetune.config import TargetSpec

type ComputeSiteKind = Literal["linear"]
type WeightStorageKind = Literal["float", "qarray"]
type MergeConflictPolicy = Literal["error", "override"]

_LEAF_TREEDEF = jtu.tree_structure(0)
_DEFAULT_SAMPLE_TOKENS = 128
_UNSET: Any = object()


@dataclass(frozen=True)
class ComputeSite:
    """Frozen descriptor for one planned low-precision hardware compute layer."""

    path: str
    kind: ComputeSiteKind
    policy: Any
    weight_storage: WeightStorageKind
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if type(self.path) is not str:
            raise TypeError(
                f"ComputeSite.path must be a str, got {type(self.path).__name__}."
            )
        if self.kind != "linear":
            raise ValueError(f"ComputeSite.kind must be 'linear', got {self.kind!r}.")
        if self.weight_storage not in ("float", "qarray"):
            raise ValueError(
                "ComputeSite.weight_storage must be 'float' or 'qarray', "
                f"got {self.weight_storage!r}."
            )
        if type(self.in_features) is not int or self.in_features < 1:
            raise ValueError(
                f"ComputeSite.in_features must be an int >= 1, got {self.in_features!r}."
            )
        if type(self.out_features) is not int or self.out_features < 1:
            raise ValueError(
                f"ComputeSite.out_features must be an int >= 1, got {self.out_features!r}."
            )


@dataclass(frozen=True)
class ComputePlan:
    """Immutable low-precision compute plan sorted canonically by dotted path."""

    sites: tuple[ComputeSite, ...]

    def __post_init__(self) -> None:
        items = tuple(self.sites)
        for site in items:
            if not isinstance(site, ComputeSite):
                raise TypeError(
                    f"ComputePlan.sites elements must be ComputeSite, got {type(site).__name__}."
                )
        sorted_sites = tuple(sorted(items, key=lambda s: s.path))
        seen: set[str] = set()
        for site in sorted_sites:
            if site.path in seen:
                raise ValueError(
                    f"Duplicate ComputeSite path {site.path!r} in ComputePlan."
                )
            seen.add(site.path)
        object.__setattr__(self, "sites", sorted_sites)

    @classmethod
    def merge(
        cls,
        *plans: ComputePlan,
        conflict: MergeConflictPolicy = "error",
    ) -> ComputePlan:
        """Merge two or more ``ComputePlan``s into one canonical plan.

        Identical overlapping sites are deduplicated. Unequal policies at the same
        path raise ``ValueError`` under ``conflict="error"`` or take right-hand
        precedence under ``conflict="override"``. Mismatched layer kind, weight
        storage, or shape at the same path always raises ``ValueError``.
        """
        if not plans:
            raise ValueError("ComputePlan.merge requires at least one ComputePlan.")
        if conflict not in ("error", "override"):
            raise ValueError(
                f"conflict must be 'error' or 'override', got {conflict!r}."
            )
        for plan in plans:
            if not isinstance(plan, ComputePlan):
                raise TypeError(
                    f"ComputePlan.merge arguments must be ComputePlan, got {type(plan).__name__}."
                )

        merged: dict[str, ComputeSite] = {}
        for plan in plans:
            for site in plan.sites:
                prev = merged.get(site.path)
                if prev is None:
                    merged[site.path] = site
                    continue
                if (
                    prev.kind,
                    prev.weight_storage,
                    prev.in_features,
                    prev.out_features,
                ) != (
                    site.kind,
                    site.weight_storage,
                    site.in_features,
                    site.out_features,
                ):
                    raise ValueError(
                        f"ComputePlan.merge mismatch at {site.path!r}: "
                        f"existing ({prev.kind}, {prev.weight_storage}, "
                        f"{prev.in_features}->{prev.out_features}) differs from "
                        f"({site.kind}, {site.weight_storage}, "
                        f"{site.in_features}->{site.out_features})."
                    )
                if prev.policy == site.policy:
                    continue
                if conflict == "error":
                    raise ValueError(
                        f"Conflicting compute policies at {site.path!r}; pass "
                        "conflict='override' to let later plans take precedence."
                    )
                merged[site.path] = site

        return cls(sites=tuple(merged.values()))


@dataclass(frozen=True)
class ComputePlanReport(Report):
    """Dry-run report produced by :func:`explain_compute`."""

    matched: tuple[ComputeSite, ...]
    skipped: Mapping[str, str]
    explanations: Mapping[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        matched_entries: list[dict[str, Any]] = []
        for site in self.matched:
            try:
                policy_payload: Any = site.policy.to_dict()
            except TypeError:
                policy_payload = _canonical_custom_repr(site.policy)
            matched_entries.append(
                {
                    "path": site.path,
                    "kind": site.kind,
                    "policy": policy_payload,
                    "weight_storage": site.weight_storage,
                    "in_features": site.in_features,
                    "out_features": site.out_features,
                }
            )
        return to_finite_json(
            {
                "matched": matched_entries,
                "skipped": dict(self.skipped),
                "explanations": dict(self.explanations),
            }
        )

    def summary(self) -> str:
        lines = [
            f"ComputePlanReport: matched={len(self.matched)}, skipped={len(self.skipped)}"
        ]
        if self.skipped:
            lines.append(f"  skipped reasons: {count_reasons(self.skipped.values())}")
        for site in self.matched:
            line = (
                f"  {site.path or '<root>'}: {site.weight_storage} "
                f"({site.in_features}->{site.out_features})"
            )
            exp = self.explanations.get(site.path)
            if exp is not None:
                products = [
                    exp.get(role, {}) for role in ("fprop", "grad_lhs", "grad_rhs")
                ]
                lowerings = "/".join(p.get("lowering", "?") for p in products)
                line += f" [{lowerings}]"
                pads = tuple(p.get("contracting_pad", 0) for p in products)
                if any(pads):
                    line += f", pad_k={pads}"
                if errors := exp.get("errors"):
                    line += f", incompatible ({' | '.join(errors)})"
            lines.append(line)
        return "\n".join(lines)


def _require_policy(policy: Any, *, api_name: str) -> Any:
    from lignax.compute import Policy

    if isinstance(policy, Policy):
        return policy
    if isinstance(policy, lignax.QSpec):
        raise TypeError(
            f"{api_name} expects a lignax.compute.Policy (for example from "
            "lignax.compute.presets), not a lignax.QSpec."
        )
    raise TypeError(
        f"{api_name} expects a lignax.compute.Policy, got {type(policy).__name__}."
    )


def _validate_backend(backend: Any) -> ComputeBackend:
    if type(backend) is not str or backend not in ("native", "emulated"):
        raise ValueError(f"backend must be 'native' or 'emulated', got {backend!r}.")
    return backend  # type: ignore[return-value]


def _is_unsupported_reads_base_weight(node: Any) -> bool:
    return bool(getattr(node, "_reads_base_weight", False)) and not bool(
        getattr(node, "_supports_compute_base", False)
    )


def _logical_weight_proxy(weight: Any) -> Any:
    if is_qarray(weight):
        if weight.packed:
            return None
        return jax.ShapeDtypeStruct(
            logical_weight_shape(weight),
            logical_weight_dtype(weight),
        )
    if is_fake_quantized(weight):
        if weight.weight is None:
            return None
        return jax.ShapeDtypeStruct(
            logical_weight_shape(weight),
            logical_weight_dtype(weight),
        )
    if is_fixed_code_weight(weight):
        return _logical_weight_proxy(weight.base)
    if isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        return weight
    return None


def _has_matrix_weight(node: Any) -> bool:
    if not isinstance(node, eqx.Module):
        return False
    weight = getattr(node, "weight", None)
    if weight is None:
        return False
    if is_qarray(weight):
        return len(weight.logical_shape) > 1
    if is_fake_quantized(weight):
        return weight.weight is not None and len(weight.weight.shape) > 1
    if is_fixed_code_weight(weight):
        return len(weight.base.logical_shape) > 1
    if isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        return len(weight.shape) > 1
    return False


def _map_explain_incompatibility(
    explanation: PolicyExplanation,
    *,
    is_qarray_weight: bool,
) -> str:
    passes = (explanation.fprop, explanation.grad_lhs, explanation.grad_rhs)
    if any(p.lowering == "unsupported" for p in passes):
        return (
            "incompatible_qarray_encoding"
            if is_qarray_weight
            else "unsupported_native_policy"
        )

    # Each product sees a different permutation of tokens, input and output.
    # A tiled dgrad RHS constrains the original input even after K padding.
    incoming = "in_features_not_divisible"
    outgoing = "out_features_not_divisible_for_dgrad"
    tokens = "sample_tokens_not_divisible"
    for product, contracting, lhs_free, rhs_free in (
        (explanation.fprop, incoming, tokens, outgoing),
        (explanation.grad_lhs, outgoing, tokens, incoming),
        (explanation.grad_rhs, tokens, outgoing, incoming),
    ):
        if not product.error:
            continue
        if explanation.backend == "native" and product.hardware_native is False:
            break
        if "contracting" in product.misaligned_axes:
            return contracting
        if "lhs_free" in product.misaligned_axes:
            return lhs_free
        if "rhs_free" in product.misaligned_axes:
            return rhs_free
        break
    return "unsupported_native_policy"


@dataclass(frozen=True)
class _Candidate:
    key_path: tuple[Any, ...]
    path: Path
    path_str: str
    node: Any
    in_peft_adapter: bool
    inside_act_quant: bool
    inside_unsupported_reads_base: bool
    is_linear: bool
    is_compute: bool


def _walk_candidates(model: Any) -> list[_Candidate]:
    candidates: list[_Candidate] = []

    def _record(
        node: Any,
        key_path: tuple[Any, ...],
        *,
        in_peft_adapter: bool,
        inside_act_quant: bool,
        inside_unsupported_reads_base: bool,
        is_linear: bool = False,
        is_compute: bool = False,
    ) -> None:
        path = key_path_to_path(key_path)
        candidates.append(
            _Candidate(
                key_path=key_path,
                path=path,
                path_str=path_to_str(path),
                node=node,
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=inside_act_quant,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
                is_linear=is_linear,
                is_compute=is_compute,
            )
        )

    def _visit(
        node: Any,
        key_path: tuple[Any, ...],
        *,
        in_peft_adapter: bool,
        inside_act_quant: bool,
        inside_unsupported_reads_base: bool,
    ) -> None:
        if (
            node is None
            or isinstance(node, (jax.Array, jax.ShapeDtypeStruct))
            or is_quantized_weight(node)
            or is_fixed_code_weight(node)
            or is_activation_quantizer(node)
        ):
            return

        if is_compute_layer(node):
            _record(
                node,
                key_path,
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=inside_act_quant,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
                is_compute=True,
            )
            return

        if isinstance(node, eqx.nn.Linear):
            _record(
                node,
                key_path,
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=inside_act_quant,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
                is_linear=True,
            )
            return

        if is_act_quant_wrapper(node):
            _visit(
                node.layer,
                (*key_path, jtu.GetAttrKey("layer")),
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=True,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
            )
            return

        if is_peft_wrapper(node):
            next_unsupported = (
                inside_unsupported_reads_base or _is_unsupported_reads_base_weight(node)
            )
            children_with_path, treedef = jtu.tree_flatten_with_path(
                node, is_leaf=lambda x: x is not node
            )
            if treedef == _LEAF_TREEDEF:
                return
            for sub_kp, child in children_with_path:
                is_base_child = (
                    len(sub_kp) == 1
                    and isinstance(sub_kp[0], jtu.GetAttrKey)
                    and sub_kp[0].name == "base"
                )
                _visit(
                    child,
                    (*key_path, *sub_kp),
                    in_peft_adapter=in_peft_adapter or (not is_base_child),
                    inside_act_quant=inside_act_quant,
                    inside_unsupported_reads_base=(
                        next_unsupported
                        if is_base_child
                        else inside_unsupported_reads_base
                    ),
                )
            return

        if _has_matrix_weight(node):
            _record(
                node,
                key_path,
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=inside_act_quant,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
            )
            return

        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return
        for sub_kp, child in children_with_path:
            _visit(
                child,
                (*key_path, *sub_kp),
                in_peft_adapter=in_peft_adapter,
                inside_act_quant=inside_act_quant,
                inside_unsupported_reads_base=inside_unsupported_reads_base,
            )

    _visit(
        model,
        (),
        in_peft_adapter=False,
        inside_act_quant=False,
        inside_unsupported_reads_base=False,
    )
    return candidates


def _evaluate_compute_plan(
    model: eqx.Module,
    policy: Any,
    *,
    target: TargetSpec | None,
    min_in_features: int,
    min_out_features: int,
    include_head: bool,
    include_embeddings: bool,
    backend: ComputeBackend,
    tagger: Tagger | None,
    sample_tokens: int,
    capabilities: Any,
    include_explanations: bool = True,
) -> tuple[list[ComputeSite], dict[str, str], dict[str, dict[str, Any]]]:
    import lignax.compute as lc

    resolved_tagger = resolve_tagger(model, tagger)
    effective_tagger = resolved_tagger or canonical_tags_for_path
    target_owners: frozenset[Path] | None = (
        resolve_target_owners(model, target, resolved_tagger, check_base_free=False)
        if target is not None
        else None
    )

    matched: list[ComputeSite] = []
    skipped: dict[str, str] = {}
    explanations: dict[str, dict[str, Any]] = {}

    by_shape: dict[tuple[int, int, Any], lc.PolicyExplanation] = {}
    for cand in _walk_candidates(model):
        # 1. Non-.base PEFT wrapper parameter (evaluated before tag filtering).
        if cand.in_peft_adapter:
            skipped[cand.path_str] = "peft_adapter"
            continue

        # 2. Target / tag / projection exclusions.
        weight_kp = (*cand.key_path, jtu.GetAttrKey("weight"))
        weight_path = (*cand.path, "weight")
        weight_leaf = getattr(cand.node, "weight", None)
        weight_proxy = _logical_weight_proxy(weight_leaf)
        tags = _module_tags(model, weight_kp) | evaluate_tagger(
            model, weight_path, weight_proxy, effective_tagger
        )
        excluded_reason = is_excluded_by_tags(
            tags,
            include_head=include_head,
            include_embeddings=include_embeddings,
        )
        if excluded_reason is not None:
            skipped[cand.path_str] = excluded_reason
            continue

        if target_owners is not None and cand.path not in target_owners:
            skipped[cand.path_str] = "target_mismatch"
            continue

        if not cand.is_linear and not cand.is_compute:
            skipped[cand.path_str] = "non_projection"
            continue

        # 3. Existing / conflicting wrapper state.
        if cand.is_compute:
            skipped[cand.path_str] = "already_compute"
            continue
        if cand.inside_act_quant:
            skipped[cand.path_str] = "act_quant_conflict"
            continue
        if cand.inside_unsupported_reads_base:
            skipped[cand.path_str] = "reads_base_weight_unsupported"
            continue
        if _linear_conversion_error(cand.node):
            skipped[cand.path_str] = "unsupported_linear"
            continue

        # 4. Unsupported weight container.
        if is_fake_quantized(weight_leaf):
            skipped[cand.path_str] = "fake_quantized_weight"
            continue
        if is_fixed_code_weight(weight_leaf):
            skipped[cand.path_str] = "fixed_code_weight"
            continue
        if is_qarray(weight_leaf) and getattr(weight_leaf, "packed", False):
            skipped[cand.path_str] = "packed_qarray_weight"
            continue

        weight_is_qarray = is_qarray(weight_leaf)
        try:
            w_shape = logical_weight_shape(weight_leaf)
            w_dtype = logical_weight_dtype(weight_leaf)
        except (TypeError, ValueError):
            skipped[cand.path_str] = (
                "incompatible_qarray_encoding"
                if weight_is_qarray
                else "unsupported_native_policy"
            )
            continue

        if len(w_shape) != 2 or w_dtype not in ALLOWED_COMPUTE_DTYPES:
            skipped[cand.path_str] = (
                "incompatible_qarray_encoding"
                if weight_is_qarray
                else "unsupported_native_policy"
            )
            continue
        out_features, in_features = w_shape

        # 5. Dimension thresholds.
        if in_features < min_in_features:
            skipped[cand.path_str] = "below_min_in_features"
            continue
        if out_features < min_out_features:
            skipped[cand.path_str] = "below_min_out_features"
            continue

        # Repeated transformer blocks have identical floating-point signatures.
        # Frozen weights carry their own encodings and must be checked individually.
        signature = (in_features, out_features, w_dtype)
        explanation = None if weight_is_qarray else by_shape.get(signature)
        if explanation is None:
            lhs_sds = jax.ShapeDtypeStruct((sample_tokens, in_features), w_dtype)
            explanation = lc.explain_policy(
                policy,
                lhs_sds,
                weight_leaf,
                backend=backend,
                capabilities=capabilities,
            )
            if not weight_is_qarray:
                by_shape[signature] = explanation
        if include_explanations:
            explanations[cand.path_str] = explanation.to_dict()
        if not explanation.compatible:
            skipped[cand.path_str] = _map_explain_incompatibility(
                explanation, is_qarray_weight=weight_is_qarray
            )
            continue

        matched.append(
            ComputeSite(
                path=cand.path_str,
                kind="linear",
                policy=policy,
                weight_storage="qarray" if weight_is_qarray else "float",
                in_features=in_features,
                out_features=out_features,
            )
        )

    if include_explanations:
        matched.sort(key=lambda s: s.path)
    return matched, skipped, explanations


def compute_plan(
    model: eqx.Module,
    policy: Any,
    *,
    target: TargetSpec | None = None,
    min_in_features: int = 256,
    min_out_features: int = 256,
    include_head: bool = False,
    include_embeddings: bool = False,
    backend: ComputeBackend = "native",
    tagger: Tagger | None = None,
) -> ComputePlan:
    """Build a validated :class:`ComputePlan` selecting eligible linear projections.

    Descends into ``.base`` on PEFT wrappers (except ``OrthogonalLinear``),
    supports both floating-point and unpacked frozen ``QArray`` weights, and
    statically checks ``in_features``, ``out_features`` (``dgrad``), and
    ``QArray`` encoding compatibility via ``lignax.compute.explain_policy``
    with zero GPU probes.
    """
    _require_policy(policy, api_name="compute_plan")
    valid_backend = _validate_backend(backend)
    if type(min_in_features) is not int or min_in_features < 1:
        raise ValueError(
            f"min_in_features must be an int >= 1, got {min_in_features!r}."
        )
    if type(min_out_features) is not int or min_out_features < 1:
        raise ValueError(
            f"min_out_features must be an int >= 1, got {min_out_features!r}."
        )

    matched, skipped, _ = _evaluate_compute_plan(
        model,
        policy,
        target=target,
        min_in_features=min_in_features,
        min_out_features=min_out_features,
        include_head=include_head,
        include_embeddings=include_embeddings,
        backend=valid_backend,
        tagger=tagger,
        sample_tokens=_DEFAULT_SAMPLE_TOKENS,
        capabilities=None,
        include_explanations=False,
    )
    if not matched:
        summary = count_reasons(skipped.values()) or "no eligible linear layers found"
        raise ValueError(f"compute_plan matched 0 layers ({summary}).")
    return ComputePlan(sites=tuple(matched))


def _resolve_site_linear(model: Any, site: ComputeSite) -> eqx.nn.Linear:
    path_tuple = str_to_path(site.path)
    node: Any = model
    for depth, part in enumerate(path_tuple):
        if is_act_quant_wrapper(node):
            raise ValueError(
                f"ComputeSite {site.path!r} lies inside an ActQuantized wrapper at "
                f"{path_to_str(path_tuple[:depth])!r}; strip activation quantizers first."
            )
        if _is_unsupported_reads_base_weight(node):
            raise ValueError(
                f"ComputeSite {site.path!r} lies inside {type(node).__name__} at "
                f"{path_to_str(path_tuple[:depth])!r}, which reads its base weight directly."
            )
        try:
            node = get_at_path(node, (part,))
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(
                f"ComputeSite path {site.path!r} does not exist in model."
            ) from exc

    if is_compute_layer(node):
        raise ValueError(
            f"Layer at {site.path!r} is already a compute layer ({type(node).__name__})."
        )
    if not isinstance(node, eqx.nn.Linear):
        raise ValueError(
            f"Layer at {site.path!r} must be eqx.nn.Linear, got {type(node).__name__}."
        )
    if error := _linear_conversion_error(node):
        raise ValueError(f"Layer at {site.path!r}: {error}")

    weight = node.weight
    if is_fake_quantized(weight) or is_fixed_code_weight(weight):
        raise ValueError(
            f"Layer at {site.path!r} has unsupported weight container "
            f"{type(weight).__name__}."
        )
    if is_qarray(weight):
        if weight.packed:
            raise ValueError(
                f"Layer at {site.path!r} has a packed QArray; call lignax.unpack_tree(model) first."
            )
        actual_storage: WeightStorageKind = "qarray"
    elif isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)):
        actual_storage = "float"
    else:
        raise ValueError(
            f"Layer at {site.path!r} has unsupported weight type {type(weight).__name__}."
        )

    if actual_storage != site.weight_storage:
        raise ValueError(
            f"Layer at {site.path!r} has weight_storage={actual_storage!r}, "
            f"expected {site.weight_storage!r}."
        )
    actual_shape = logical_weight_shape(weight)
    expected_shape = (site.out_features, site.in_features)
    if actual_shape != expected_shape:
        raise ValueError(
            f"Layer at {site.path!r} has weight shape {actual_shape}, "
            f"expected {expected_shape}."
        )
    return node


def explain_compute(
    model: eqx.Module,
    policy_or_plan: Any,
    *,
    sample_tokens: int | None = None,
    backend: ComputeBackend = "native",
    capabilities: Any = None,
) -> ComputePlanReport:
    """Pure-Python dry-run inspector of compute eligibility, lowerings, and padding.

    Executes zero JIT compilations or GPU capability probes when
    ``capabilities=None``.
    """
    import lignax.compute as lc

    valid_backend = _validate_backend(backend)
    if sample_tokens is not None and (
        type(sample_tokens) is not int or sample_tokens < 1
    ):
        raise ValueError(
            f"sample_tokens must be an int >= 1 or None, got {sample_tokens!r}."
        )
    if capabilities is not None and not isinstance(capabilities, lc.Capabilities):
        raise TypeError(
            "capabilities must be a lignax.compute.Capabilities or None, "
            f"got {type(capabilities).__name__}."
        )
    tokens = _DEFAULT_SAMPLE_TOKENS if sample_tokens is None else sample_tokens

    if isinstance(policy_or_plan, ComputePlan):
        explanations: dict[str, dict[str, Any]] = {}
        for site in policy_or_plan.sites:
            layer = _resolve_site_linear(model, site)
            w_dtype = logical_weight_dtype(layer.weight)
            lhs_sds = jax.ShapeDtypeStruct((tokens, site.in_features), w_dtype)
            exp = lc.explain_policy(
                site.policy,
                lhs_sds,
                layer.weight,
                backend=valid_backend,
                capabilities=capabilities,
            )
            explanations[site.path] = exp.to_dict()
        return ComputePlanReport(
            matched=policy_or_plan.sites,
            skipped={},
            explanations=explanations,
        )

    _require_policy(policy_or_plan, api_name="explain_compute")
    matched, skipped, explanations = _evaluate_compute_plan(
        model,
        policy_or_plan,
        target=None,
        min_in_features=256,
        min_out_features=256,
        include_head=False,
        include_embeddings=False,
        backend=valid_backend,
        tagger=None,
        sample_tokens=tokens,
        capabilities=capabilities,
    )
    return ComputePlanReport(
        matched=tuple(matched),
        skipped=skipped,
        explanations=explanations,
    )


def _resolve_site_option(option: Any, current: Any, path_str: str, node: Any) -> Any:
    if option is _UNSET:
        return current
    return option(path_str, node) if callable(option) else option


def prepare_compute[M: eqx.Module](
    model: M,
    policy_or_plan: Any,
    *,
    backend: ComputeBackend = "native",
    require_hardware: bool = False,
    shard_axes: Any | Callable[[str, eqx.nn.Linear], Any] = None,
    out_feature_axis: OutFeatureAxis
    | Callable[[str, eqx.nn.Linear], OutFeatureAxis] = None,
    vmap_axes: VmapAxesMode = "coalesce",
) -> M:
    """Install :class:`ComputeLinear` layers according to a ``Policy`` or ``ComputePlan``."""
    valid_backend = _validate_backend(backend)
    if not callable(shard_axes) and not callable(out_feature_axis):
        _validate_runtime_options(
            backend=valid_backend,
            require_hardware=require_hardware,
            shard_axes=shard_axes,
            out_feature_axis=out_feature_axis,
            vmap_axes=vmap_axes,
        )

    if isinstance(policy_or_plan, ComputePlan):
        plan = policy_or_plan
    else:
        _require_policy(policy_or_plan, api_name="prepare_compute")
        plan = compute_plan(model, policy_or_plan, backend=valid_backend)

    if not plan.sites:
        raise ValueError("ComputePlan has no sites.")

    replacements: dict[Path, ComputeLinear] = {}
    for site in plan.sites:
        layer = _resolve_site_linear(model, site)
        site_shard_axes = _resolve_site_option(shard_axes, None, site.path, layer)
        site_out_axis: OutFeatureAxis = cast(
            OutFeatureAxis,
            _resolve_site_option(out_feature_axis, None, site.path, layer),
        )
        comp = ComputeLinear.from_linear(
            layer,
            site.policy,
            backend=valid_backend,
            require_hardware=require_hardware,
            shard_axes=site_shard_axes,
            out_feature_axis=site_out_axis,
            vmap_axes=vmap_axes,
        )
        replacements[str_to_path(site.path)] = comp

    return replace_at_paths(model, replacements)


def strip_compute[M: eqx.Module](model: M) -> M:
    """Replace every :class:`ComputeLinear` with plain ``eqx.nn.Linear`` zero-copy."""
    if not has_compute_layers(model):
        return model
    return jtu.tree_map(
        lambda node: node.to_linear() if is_compute_linear(node) else node,
        model,
        is_leaf=is_compute_layer,
    )


def with_compute_backend[M: eqx.Module](
    model: M,
    backend: ComputeBackend | None = None,
    *,
    require_hardware: bool | None = None,
    shard_axes: Any | Callable[[str, ComputeLinear], Any] = _UNSET,
    out_feature_axis: Any | Callable[[str, ComputeLinear], OutFeatureAxis] = _UNSET,
    vmap_axes: VmapAxesMode | None = None,
) -> M:
    """Update runtime compute execution settings without modifying weights or policies."""
    if not has_compute_layers(model):
        raise ValueError(
            "with_compute_backend expects a model containing at least one compute layer."
        )

    def _update(key_path: tuple[Any, ...], node: Any) -> Any:
        if not is_compute_layer(node):
            return node
        path_str = path_to_str(key_path_to_path(key_path))
        new_backend = node.backend if backend is None else backend
        new_req_hw = (
            node.require_hardware if require_hardware is None else require_hardware
        )
        new_vmap = node.vmap_axes if vmap_axes is None else vmap_axes
        new_shard_axes = _resolve_site_option(
            shard_axes, node.shard_axes, path_str, node
        )
        new_out_axis = _resolve_site_option(
            out_feature_axis, node.out_feature_axis, path_str, node
        )

        (
            valid_backend,
            valid_req_hw,
            valid_shard_axes,
            valid_out_axis,
            valid_vmap_axes,
        ) = _validate_runtime_options(
            backend=new_backend,
            require_hardware=new_req_hw,
            shard_axes=new_shard_axes,
            out_feature_axis=new_out_axis,
            vmap_axes=new_vmap,
        )
        return node._clone_with(
            backend=valid_backend,
            require_hardware=valid_req_hw,
            shard_axes=valid_shard_axes,
            out_feature_axis=valid_out_axis,
            vmap_axes=valid_vmap_axes,
        )

    return jtu.tree_map_with_path(_update, model, is_leaf=is_compute_layer)


__all__ = [
    "ComputeLinear",
    "ComputePlan",
    "ComputePlanReport",
    "ComputeSite",
    "bind_compute_keys",
    "compute_plan",
    "explain_compute",
    "prepare_compute",
    "strip_compute",
    "with_compute_backend",
]
