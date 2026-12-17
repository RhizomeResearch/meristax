"""Compute-layer checkpoint manifest extraction, validation, and QArray compatibility.

This module is downward-only: it never imports ``meristax.serialization`` or
``meristax.quantize`` and keeps all ``lignax`` imports strictly lazy so pure-float
checkpoint inspection and ``compute=False`` loading load zero ``lignax`` modules.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from meristax._checkpoint_limits import CheckpointLimits, limit_error
from meristax._io import canonical_json, require_fields
from meristax.core._quantize import (
    has_compute_layers,
    is_compute_layer,
    is_compute_linear,
    is_qarray,
    logical_weight_dtype,
    logical_weight_shape,
)
from meristax.core.layers._compute import ALLOWED_COMPUTE_DTYPES
from meristax.core.paths import tensor_name

_SUPPORTED_COMPUTE_KINDS = frozenset({"linear"})
_ALLOWED_COMPUTE_WIRE_DTYPES = frozenset(
    {np.dtype(jnp.bfloat16), np.dtype(jnp.float16), np.dtype(jnp.float32)}
)
_PROJECTION_ACT_SLOTS = frozenset({"quantizer", "output_quantizer"})


@dataclass(frozen=True)
class _ComputeEntry:
    kind: str
    policy_id: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "policy": self.policy_id}


@dataclass(frozen=True)
class _ComputeManifest:
    raw_policies: dict[str, dict[str, Any]]
    policies: dict[str, Any] | None
    entries: dict[str, _ComputeEntry]
    schema_version: int = 1
    lignax_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "lignax_version": self.lignax_version,
            "policies": {k: self.raw_policies[k] for k in sorted(self.raw_policies)},
            "entries": {k: self.entries[k].to_dict() for k in sorted(self.entries)},
        }

    def fingerprint(self) -> str:
        payload = self.to_dict()
        payload.pop("lignax_version")
        raw = canonical_json(payload, label="Compute quantization manifest")
        return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def extract_compute_manifest(model: Any) -> _ComputeManifest | None:
    """Extract a deduplicated ``_ComputeManifest`` from *model*, or ``None`` if absent."""
    if not has_compute_layers(model):
        return None

    import lignax

    nodes: list[tuple[str, Any]] = []
    for key_path, node in jtu.tree_leaves_with_path(model, is_leaf=is_compute_layer):
        if is_compute_layer(node):
            nodes.append((tensor_name(key_path), node))
    if not nodes:
        return None

    nodes.sort(key=lambda item: item[0])
    policy_key_to_id: dict[bytes, str] = {}
    raw_policies: dict[str, dict[str, Any]] = {}
    policies: dict[str, Any] = {}
    entries: dict[str, _ComputeEntry] = {}

    for path_str, node in nodes:
        if not is_compute_linear(node):
            raise ValueError(
                f"Unsupported compute layer {type(node).__name__} at {path_str!r}."
            )
        try:
            raw_policy = node.policy.to_dict()
        except TypeError as exc:
            raise TypeError(
                f"Cannot save ComputeLinear at {path_str!r} with a non-serializable "
                "custom OperandQuantizer; call meristax.quantize.strip_compute(model) "
                "before save_model to save a plain weight checkpoint."
            ) from exc
        policy_key = canonical_json(raw_policy, label=f"Compute policy at {path_str!r}")
        policy_id = policy_key_to_id.get(policy_key)
        if policy_id is None:
            policy_id = f"p{len(policy_key_to_id)}"
            policy_key_to_id[policy_key] = policy_id
            raw_policies[policy_id] = raw_policy
            policies[policy_id] = node.policy
        entries[path_str] = _ComputeEntry(kind="linear", policy_id=policy_id)

    return _ComputeManifest(
        raw_policies=raw_policies,
        policies=policies,
        entries=entries,
        schema_version=1,
        lignax_version=str(lignax.__version__),
    )


def validate_compute_manifest(
    payload: Any,
    *,
    limits: CheckpointLimits,
    load_compute: bool,
    label: str,
) -> _ComputeManifest:
    """Validate ``config.json["quantization"]["compute"]``.

    When *load_compute* is ``False``, validates structure, limits, and policy
    references using pure stdlib without importing ``lignax`` (returning
    ``policies=None``). When ``True``, deserializes every policy through
    ``lignax.compute.Policy.from_dict``.
    """
    section_label = f"{label} quantization compute"
    if not isinstance(payload, dict):
        raise ValueError(
            f"{section_label} must be a JSON object, got {type(payload).__name__}."
        )
    require_fields(
        payload,
        ("schema_version", "lignax_version", "policies", "entries"),
        label=section_label,
    )
    schema_version = payload["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(
            f"{section_label} uses unsupported schema_version {schema_version!r}."
        )
    lignax_version = payload["lignax_version"]
    if type(lignax_version) is not str or not lignax_version:
        raise ValueError(f"{section_label} lignax_version must be a non-empty string.")

    raw_entries = payload["entries"]
    if not isinstance(raw_entries, dict) or not raw_entries:
        raise ValueError(f"{section_label} manifest has no entries.")
    if len(raw_entries) > limits.max_tensor_count:
        raise limit_error(
            section_label,
            "max_tensor_count",
            len(raw_entries),
            limits.max_tensor_count,
        )

    raw_policies = payload["policies"]
    if not isinstance(raw_policies, dict) or not raw_policies:
        raise ValueError(f"{section_label} manifest has no policies.")
    if len(raw_policies) > len(raw_entries):
        raise ValueError(
            f"{section_label} defines {len(raw_policies)} policies for only "
            f"{len(raw_entries)} entries."
        )
    validated_raw_policies: dict[str, dict[str, Any]] = {}
    for policy_id, raw_policy in raw_policies.items():
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError(
                f"{section_label} contains invalid policy id {policy_id!r}."
            )
        if not isinstance(raw_policy, dict):
            raise ValueError(
                f"{section_label} policy {policy_id!r} must be a JSON object."
            )
        validated_raw_policies[policy_id] = raw_policy

    entries: dict[str, _ComputeEntry] = {}
    referenced_policies: set[str] = set()
    for path, raw_entry in raw_entries.items():
        if not isinstance(path, str):
            raise ValueError(f"{section_label} contains invalid path {path!r}.")
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{section_label} entry {path!r} must be a JSON object.")
        require_fields(
            raw_entry,
            ("kind", "policy"),
            label=f"{section_label} entry {path!r}",
        )
        kind = raw_entry["kind"]
        if type(kind) is not str or kind not in _SUPPORTED_COMPUTE_KINDS:
            raise ValueError(
                f"{section_label} entry {path!r} has unsupported kind {kind!r}; "
                f"expected one of {sorted(_SUPPORTED_COMPUTE_KINDS)}."
            )
        policy_id = raw_entry["policy"]
        if type(policy_id) is not str or policy_id not in validated_raw_policies:
            raise ValueError(
                f"{section_label} entry {path!r} references unknown policy {policy_id!r}."
            )
        referenced_policies.add(policy_id)
        entries[path] = _ComputeEntry(kind=kind, policy_id=policy_id)

    unreferenced = sorted(set(validated_raw_policies) - referenced_policies)
    if unreferenced:
        raise ValueError(
            f"{section_label} contains unreferenced policy id(s): "
            f"{', '.join(unreferenced)}."
        )

    policies: dict[str, Any] | None = None
    if load_compute:
        import lignax.compute as lc

        policies = {
            policy_id: lc.Policy.from_dict(raw_policy)
            for policy_id, raw_policy in validated_raw_policies.items()
        }

    return _ComputeManifest(
        raw_policies=validated_raw_policies,
        policies=policies,
        entries=entries,
        schema_version=1,
        lignax_version=lignax_version,
    )


def _paths_collide_with_activation(
    compute_path: str, act_paths: Mapping[str, Any]
) -> str | None:
    """Return the first activation manifest path colliding with *compute_path*, or ``None``."""
    comp_prefix = f"{compute_path}." if compute_path else ""
    for act_path in act_paths:
        if compute_path and (
            act_path == compute_path or act_path.startswith(comp_prefix)
        ):
            return act_path
        if not compute_path:
            return act_path
        # Check ActQuantized(ComputeLinear) where activation is "<owner>.quantizer"
        # and compute path is "<owner>.layer" (or nested inside "<owner>.layer.*").
        dot = act_path.rfind(".")
        if dot != -1 and act_path[dot + 1 :] in _PROJECTION_ACT_SLOTS:
            owner = act_path[:dot]
            layer_prefix = f"{owner}.layer"
            if (
                compute_path == owner
                or compute_path == layer_prefix
                or compute_path.startswith(f"{layer_prefix}.")
            ):
                return act_path
    return None


def validate_compute_headers(
    compute_manifest: _ComputeManifest,
    weights_manifest: Any | None,
    act_manifest: Any | None,
    tensors: Mapping[str, Any],
    limits: CheckpointLimits,
    *,
    label: str,
) -> None:
    """Validate untrusted safetensors headers against *compute_manifest* (zero ``lignax`` import)."""
    if not compute_manifest.entries:
        raise ValueError(f"{label}: quantization compute manifest has no entries.")
    if len(compute_manifest.entries) > limits.max_tensor_count:
        raise limit_error(
            f"{label} quantization compute",
            "max_tensor_count",
            len(compute_manifest.entries),
            limits.max_tensor_count,
        )
    if not compute_manifest.raw_policies or len(compute_manifest.raw_policies) > len(
        compute_manifest.entries
    ):
        raise ValueError(
            f"{label}: quantization compute manifest has invalid policy count."
        )

    weight_entries = weights_manifest.entries if weights_manifest is not None else {}
    act_entries = act_manifest.entries if act_manifest is not None else {}

    for path, entry in compute_manifest.entries.items():
        if path and path in tensors:
            raise ValueError(
                f"{label}: stray bare tensor header {path!r} collides with compute "
                "manifest entry."
            )
        if act_entries:
            colliding = _paths_collide_with_activation(path, act_entries)
            if colliding is not None:
                raise ValueError(
                    f"{label}: compute manifest entry {path!r} collides with activation "
                    f"quantization manifest entry {colliding!r}."
                )
        weight_name = f"{path}.weight" if path else "weight"
        bias_name = f"{path}.bias" if path else "bias"
        if entry.kind == "linear":
            if weight_name in weight_entries:
                w_entry = weight_entries[weight_name]
                if len(w_entry.logical_shape) != 2:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} requires a 2D weight "
                        f"at {weight_name!r}, got shape {list(w_entry.logical_shape)}."
                    )
                if jnp.dtype(w_entry.compute_dtype) not in ALLOWED_COMPUTE_DTYPES:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} weight {weight_name!r} "
                        f"has unsupported compute_dtype {w_entry.compute_dtype!r}."
                    )
            else:
                stored_w = tensors.get(weight_name)
                if stored_w is None:
                    raise ValueError(
                        f"{label}: missing weight tensor header {weight_name!r} "
                        f"required by compute manifest entry {path!r}."
                    )
                if len(stored_w.shape) != 2:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} requires a 2D weight "
                        f"at {weight_name!r}, got shape {list(stored_w.shape)}."
                    )
                if stored_w.dtype not in _ALLOWED_COMPUTE_WIRE_DTYPES:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} weight {weight_name!r} "
                        f"has unsupported dtype {stored_w.dtype}; expected one of "
                        "bfloat16, float16, or float32."
                    )
            stored_b = tensors.get(bias_name)
            if stored_b is not None:
                if len(stored_b.shape) != 1:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} bias {bias_name!r} "
                        f"must be 1D, got shape {list(stored_b.shape)}."
                    )
                if stored_b.dtype not in _ALLOWED_COMPUTE_WIRE_DTYPES:
                    raise ValueError(
                        f"{label}: compute linear entry {path!r} bias {bias_name!r} "
                        f"has unsupported dtype {stored_b.dtype}; expected one of "
                        "bfloat16, float16, or float32."
                    )


def validate_compute_qarray_compatibility(template: Any, *, label: str) -> None:
    """Validate that every ``QArray`` weight inside a ``ComputeLinear`` matches its ``Policy``."""
    if not has_compute_layers(template):
        return

    compute_q_nodes: list[tuple[str, Any]] = []
    for key_path, node in jtu.tree_leaves_with_path(template, is_leaf=is_compute_layer):
        if is_compute_linear(node) and is_qarray(node.weight):
            compute_q_nodes.append((tensor_name(key_path), node))
    if not compute_q_nodes:
        return

    import lignax.compute as lc

    for path_str, node in compute_q_nodes:
        weight = node.weight
        if getattr(weight, "packed", False):
            raise ValueError(
                f"{label}: ComputeLinear at {path_str!r} has a packed QArray weight."
            )
        w_shape = logical_weight_shape(weight)
        w_dtype = logical_weight_dtype(weight)
        if len(w_shape) != 2:
            raise ValueError(
                f"{label}: ComputeLinear at {path_str!r} requires a 2D QArray weight, "
                f"got shape {list(w_shape)}."
            )
        if w_dtype not in ALLOWED_COMPUTE_DTYPES:
            raise ValueError(
                f"{label}: ComputeLinear at {path_str!r} has unsupported QArray "
                f"compute_dtype {w_dtype}; expected bfloat16, float16, or float32."
            )
        lhs_sds = jax.ShapeDtypeStruct((128, int(w_shape[1])), w_dtype)
        explanation = lc.explain_policy(
            node.policy,
            lhs_sds,
            weight,
            backend=node.backend,
            capabilities=None,
        )
        if not explanation.compatible:
            reasons = [
                f"{pass_exp.gemm}: {pass_exp.error}"
                for pass_exp in (
                    explanation.fprop,
                    explanation.grad_lhs,
                    explanation.grad_rhs,
                )
                if pass_exp.error is not None
            ]
            detail = "; ".join(reasons) or "incompatible QArray encoding for Policy"
            raise ValueError(
                f"{label}: ComputeLinear at {path_str!r} has incompatible QArray "
                f"weight for its compute Policy ({detail})."
            )


__all__ = [
    "_ComputeEntry",
    "_ComputeManifest",
    "extract_compute_manifest",
    "validate_compute_headers",
    "validate_compute_manifest",
    "validate_compute_qarray_compatibility",
]
