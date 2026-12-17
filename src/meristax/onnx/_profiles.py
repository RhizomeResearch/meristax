"""Offline ONNX deployment profile validation for float and quantized models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from meristax.core._quantize import (
    has_quantized_activations,
    has_quantized_weights,
    is_activation_quantizer,
    is_compute_layer,
    is_dynamic_quantizer,
    is_fake_quantized,
    is_fixed_code_weight,
    is_learned_quantizer,
    is_peft_wrapper,
    is_qarray,
    is_resolution_wrapper,
    is_static_quantizer,
    logical_weight_dtype,
)
from meristax.core.paths import tensor_name

type OnnxProfileName = Literal["plain_onnx", "onnx_qdq", "ort_cpu"]

_VALID_PROFILES: frozenset[str] = frozenset({"plain_onnx", "onnx_qdq", "ort_cpu"})
_MIN_OPSET = 18
# The ONNX Q/DQ schemas accept a float8_e8m0fnu scale from opset 24; lignax 0.1.2
# lists 23 in MIN_ONNX_OPSET.
_E8M0_SCALE_OPSET = 24
_LEAF_TREEDEF = jtu.tree_structure(0)


@dataclass(frozen=True)
class OnnxProfileIssue:
    """Single validation violation collected by :func:`validate_onnx_profile`."""

    path: str
    code: str
    message: str
    required_opset: int | None = None


@dataclass(frozen=True)
class OnnxProfileReport:
    """Offline profile validation summary for a Meristax model."""

    ok: bool
    profile: OnnxProfileName
    opset: int
    required_opset: int | None
    issues: tuple[OnnxProfileIssue, ...]

    def raise_for_issues(self) -> None:
        """Raise ``ValueError`` describing all validation violations when ``not self.ok``."""
        if self.ok:
            return
        details = "; ".join(
            f"[{issue.code}] {issue.path or '<root>'}: {issue.message}"
            for issue in self.issues
        )
        raise ValueError(
            f"ONNX profile {self.profile!r} (opset {self.opset}) validation failed "
            f"with {len(self.issues)} issue(s): {details}"
        )


def _required_qdq_opset(encoding: Any, *, block_size: int | None) -> int:
    import lignax.export_ops

    opset_table = lignax.export_ops.MIN_ONNX_OPSET
    scale_dtype = encoding.scales[0].scale_dtype
    req = max(
        _MIN_OPSET,
        int(opset_table.get(encoding.format.native_dtype, _MIN_OPSET)),
        int(opset_table.get(scale_dtype, _MIN_OPSET)),
    )
    if scale_dtype == "float8_e8m0fnu":
        req = max(req, _E8M0_SCALE_OPSET)
    if block_size is not None:
        req = max(req, int(opset_table.get("block_size", 21)))
    return req


def _validate_weight_encoding(
    *,
    path: str,
    encoding: Any,
    logical_ndim: int,
    compute_dtype: jnp.dtype,
    scale_ndim: int,
    rounding: str,
    parent_is_linear: bool,
    profile: OnnxProfileName,
    opset: int,
    issues: list[OnnxProfileIssue],
    max_req_opset: list[int],
) -> None:
    if profile == "plain_onnx":
        return

    import lignax
    import lignax.export_ops

    eligible, _axis, block_size, _squeeze = lignax.export_ops.onnx_lowering_params(
        encoding,
        logical_ndim,
        rounding=rounding,
        is_activation=False,
        scale_ndim=scale_ndim,
    )
    if not eligible:
        issues.append(
            OnnxProfileIssue(
                path=path,
                code="unsupported_qdq_encoding",
                message=(
                    f"Weight encoding {encoding.format.name!r} "
                    f"(scales={len(encoding.scales)}, rounding={rounding!r}) "
                    "cannot lower to ONNX QuantizeLinear/DequantizeLinear."
                ),
            )
        )
        return

    req_opset = _required_qdq_opset(encoding, block_size=block_size)
    max_req_opset[0] = max(max_req_opset[0], req_opset)

    if profile == "ort_cpu":
        if compute_dtype != jnp.float32:
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="ort_cpu_compute_dtype",
                    message=(
                        f"Profile 'ort_cpu' requires float32 compute_dtype, "
                        f"got {compute_dtype}."
                    ),
                )
            )
        fmt = encoding.format
        if len(encoding.scales) != 1 or not isinstance(fmt, lignax.IntFormat):
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="ort_cpu_unsupported_format",
                    message=(
                        f"Profile 'ort_cpu' supports single-level integer weights only, "
                        f"got {fmt.name!r} with {len(encoding.scales)} scale level(s)."
                    ),
                )
            )
            return
        lvl = encoding.scales[0]
        if lvl.scale_dtype != "float32":
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="ort_cpu_scale_dtype",
                    message=(
                        f"Profile 'ort_cpu' requires float32 scales, "
                        f"got {lvl.scale_dtype!r}."
                    ),
                )
            )
            return
        gran = lvl.granularity
        if fmt.bits == 8:
            if not isinstance(gran, (lignax.Tensor, lignax.Channel)):
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="ort_cpu_weight_granularity",
                        message=(
                            "Profile 'ort_cpu' supports Tensor or Channel granularity "
                            f"for 8-bit weights, got {type(gran).__name__}."
                        ),
                    )
                )
                return
        elif fmt.bits == 4:
            if not parent_is_linear:
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="ort_cpu_int4_non_linear",
                        message=(
                            "Profile 'ort_cpu' supports 4-bit weights on eqx.nn.Linear "
                            "layers only (MatMulNBits fusion)."
                        ),
                    )
                )
                return
            if not isinstance(gran, (lignax.Tensor, lignax.Channel, lignax.Block)):
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="ort_cpu_weight_granularity",
                        message=(
                            "Profile 'ort_cpu' supports Tensor, Channel, or Block "
                            f"granularity for 4-bit Linear weights, got {type(gran).__name__}."
                        ),
                    )
                )
                return
            req_opset = max(req_opset, 21)
            max_req_opset[0] = max(max_req_opset[0], req_opset)
        else:
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="ort_cpu_unsupported_bits",
                    message=(
                        f"Profile 'ort_cpu' supports 8-bit or 4-bit integer weights, "
                        f"got {fmt.name!r}."
                    ),
                )
            )
            return

    if opset < req_opset:
        issues.append(
            OnnxProfileIssue(
                path=path,
                code="opset_too_low",
                message=(
                    f"Weight encoding {encoding.format.name!r} (compute_dtype={compute_dtype}) "
                    f"requires ONNX opset >= {req_opset}, got {opset}."
                ),
                required_opset=req_opset,
            )
        )


def _validate_activation_encoding(
    *,
    path: str,
    encoding: Any,
    scale_ndim: int,
    rounding: str,
    profile: OnnxProfileName,
    opset: int,
    issues: list[OnnxProfileIssue],
    max_req_opset: list[int],
) -> None:
    if profile == "plain_onnx":
        return

    import lignax
    import lignax.export_ops

    eligible, _axis, block_size, _squeeze = lignax.export_ops.onnx_lowering_params(
        encoding,
        max(scale_ndim, 1),
        rounding=rounding,
        is_activation=True,
        scale_ndim=scale_ndim,
    )
    if not eligible:
        issues.append(
            OnnxProfileIssue(
                path=path,
                code="unsupported_qdq_activation",
                message=(
                    f"Activation encoding {encoding.format.name!r} "
                    f"(scales={len(encoding.scales)}, rounding={rounding!r}) "
                    "cannot lower to ONNX QuantizeLinear/DequantizeLinear."
                ),
            )
        )
        return

    req_opset = _required_qdq_opset(encoding, block_size=block_size)
    max_req_opset[0] = max(max_req_opset[0], req_opset)

    if profile == "ort_cpu":
        fmt = encoding.format
        lvl = encoding.scales[0]
        if (
            len(encoding.scales) != 1
            or not isinstance(fmt, lignax.IntFormat)
            or fmt.bits != 8
            or fmt.narrow
            or lvl.scale_dtype != "float32"
            or not isinstance(lvl.granularity, lignax.Tensor)
            or lvl.granularity.reduce_axes is not None
        ):
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="ort_cpu_activation_unsupported",
                    message=(
                        "Profile 'ort_cpu' supports per-tensor int8/uint8 static "
                        f"activations with float32 scales only, got {fmt.name!r} "
                        f"({type(lvl.granularity).__name__}, scale_dtype={lvl.scale_dtype!r})."
                    ),
                )
            )
            return

    if opset < req_opset:
        issues.append(
            OnnxProfileIssue(
                path=path,
                code="opset_too_low",
                message=(
                    f"Activation encoding {encoding.format.name!r} requires ONNX "
                    f"opset >= {req_opset}, got {opset}."
                ),
                required_opset=req_opset,
            )
        )


def _check_addressable(node: Any, path: str, issues: list[OnnxProfileIssue]) -> None:
    for child in jtu.tree_leaves(node):
        if isinstance(child, jax.Array) and not getattr(
            child, "is_fully_addressable", True
        ):
            issues.append(
                OnnxProfileIssue(
                    path=path,
                    code="non_addressable_array",
                    message="Non-addressable multi-host array cannot be exported directly.",
                )
            )
            return


def _safe_weight_dtype(weight: Any) -> jnp.dtype | None:
    if is_fixed_code_weight(weight):
        return _safe_weight_dtype(weight.base)
    if is_qarray(weight):
        return jnp.dtype(weight.compute_dtype)
    if is_fake_quantized(weight):
        return logical_weight_dtype(weight)
    if eqx.is_array(weight) or isinstance(weight, jax.ShapeDtypeStruct):
        return jnp.dtype(weight.dtype)
    return None


def validate_onnx_profile(
    model: eqx.Module,
    profile: OnnxProfileName = "onnx_qdq",
    *,
    opset: int = 21,
    allow_unconverted: bool = False,
) -> OnnxProfileReport:
    """Validate *model* offline against a target ONNX deployment profile and opset."""
    if profile not in _VALID_PROFILES:
        raise ValueError(
            f"profile must be one of {sorted(_VALID_PROFILES)}, got {profile!r}."
        )
    if type(opset) is not int or opset < 1:
        raise ValueError(f"opset must be a positive int, got {opset!r}.")

    issues: list[OnnxProfileIssue] = []
    max_req_opset: list[int] = [_MIN_OPSET]
    if opset < _MIN_OPSET:
        issues.append(
            OnnxProfileIssue(
                path="",
                code="opset_too_low",
                message=f"Meristax ONNX export requires opset >= {_MIN_OPSET}, got {opset}.",
                required_opset=_MIN_OPSET,
            )
        )

    quantized = has_quantized_weights(model) or has_quantized_activations(model)

    def _walk(node: Any, key_path: tuple[Any, ...], parent: Any) -> None:
        if node is None:
            return

        if is_resolution_wrapper(node):
            issues.append(
                OnnxProfileIssue(
                    path=tensor_name(key_path),
                    code="resolution_wrapper",
                    message=(
                        "Model contains an ephemeral call_resolved wrapper; export the "
                        "unwrapped model instead."
                    ),
                )
            )
            return

        if is_compute_layer(node):
            issues.append(
                OnnxProfileIssue(
                    path=tensor_name(key_path),
                    code="compute_layer",
                    message=(
                        "ONNX export does not support low-precision compute layers "
                        f"({type(node).__name__}); call "
                        "meristax.quantize.strip_compute(model) before exporting."
                    ),
                )
            )
            return

        if quantized and is_peft_wrapper(node):
            issues.append(
                OnnxProfileIssue(
                    path=tensor_name(key_path),
                    code="unmerged_peft",
                    message=(
                        "Quantized model contains an active PEFT wrapper; merge or strip "
                        "PEFT adapters before ONNX export."
                    ),
                )
            )

        if (
            isinstance(node, eqx.Module)
            and getattr(node, "implementation", None) == "cudnn"
        ):
            issues.append(
                OnnxProfileIssue(
                    path=tensor_name(key_path),
                    code="cudnn_attention",
                    message=(
                        "ONNX export requires implementation='xla'; switch cuDNN "
                        "attention modules back via `with_attention_implementation(model, 'xla')`."
                    ),
                )
            )

        if isinstance(node, (eqx.nn.Conv, eqx.nn.ConvTranspose)) and hasattr(
            node, "weight"
        ):
            w_dtype = _safe_weight_dtype(node.weight)
            if w_dtype == jnp.bfloat16:
                max_req_opset[0] = max(max_req_opset[0], 22)
                if opset < 22:
                    issues.append(
                        OnnxProfileIssue(
                            path=tensor_name(key_path),
                            code="bf16_conv_opset",
                            message=(
                                "bfloat16 Conv/ConvTranspose requires ONNX opset >= 22, "
                                f"got {opset}."
                            ),
                            required_opset=22,
                        )
                    )

        if is_fixed_code_weight(node):
            issues.append(
                OnnxProfileIssue(
                    path=tensor_name(key_path),
                    code="fixed_codes",
                    message=(
                        "Fixed-code training weight cannot be exported; call "
                        "meristax.quantize.freeze_codes(model) first."
                    ),
                )
            )
            return

        if is_qarray(node):
            path = tensor_name(key_path)
            _check_addressable(node, path, issues)
            if getattr(node, "packed", False):
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="packed_qarray",
                        message="Packed QArray cannot be exported; call lignax.unpack_tree(model) first.",
                    )
                )
                return
            _validate_weight_encoding(
                path=path,
                encoding=node.encoding,
                logical_ndim=len(node.logical_shape),
                compute_dtype=jnp.dtype(node.compute_dtype),
                scale_ndim=int(node.scale.ndim),
                rounding="nearest",
                parent_is_linear=isinstance(parent, eqx.nn.Linear),
                profile=profile,
                opset=opset,
                issues=issues,
                max_req_opset=max_req_opset,
            )
            return

        if is_fake_quantized(node):
            path = tensor_name(key_path)
            _check_addressable(node, path, issues)
            if not allow_unconverted:
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="unconverted_fake_quantized",
                        message=(
                            "FakeQuantized weight cannot be exported directly; "
                            "call lignax.convert(model) first."
                        ),
                    )
                )
                return
            import lignax

            quantizer = node.quantizer
            enc = quantizer.spec.encoding
            compute_dtype = logical_weight_dtype(node)
            if isinstance(quantizer, lignax.LearnedQuantizer):
                scale_ndim = int(quantizer.base_scale.ndim)
            elif isinstance(quantizer, lignax.StaticQuantizer):
                scale_ndim = int(quantizer.scale.ndim)
            else:
                layout = enc.layout(
                    tuple(int(d) for d in node.weight.shape),
                    str(compute_dtype),
                    packed=False,
                )
                scale_ndim = len(layout.scale.shape)
            _validate_weight_encoding(
                path=path,
                encoding=enc,
                logical_ndim=int(node.weight.ndim),
                compute_dtype=compute_dtype,
                scale_ndim=scale_ndim,
                rounding="nearest",
                parent_is_linear=isinstance(parent, eqx.nn.Linear),
                profile=profile,
                opset=opset,
                issues=issues,
                max_req_opset=max_req_opset,
            )
            return

        if is_activation_quantizer(node):
            path = tensor_name(key_path)
            _check_addressable(node, path, issues)
            if is_dynamic_quantizer(node):
                if profile != "plain_onnx":
                    issues.append(
                        OnnxProfileIssue(
                            path=path,
                            code="dynamic_activation_qdq",
                            message=(
                                f"DynamicQuantizer cannot lower under profile={profile!r}; "
                                "use profile='plain_onnx' or calibrate static activations."
                            ),
                        )
                    )
                return
            if is_learned_quantizer(node):
                if not allow_unconverted:
                    issues.append(
                        OnnxProfileIssue(
                            path=path,
                            code="unconverted_learned_quantizer",
                            message=(
                                "LearnedQuantizer cannot be exported directly; "
                                "call lignax.convert(model) first."
                            ),
                        )
                    )
                    return
                _validate_activation_encoding(
                    path=path,
                    encoding=node.spec.encoding,
                    scale_ndim=int(node.base_scale.ndim),
                    rounding=str(node.spec.rounding),
                    profile=profile,
                    opset=opset,
                    issues=issues,
                    max_req_opset=max_req_opset,
                )
                return
            if is_static_quantizer(node):
                _validate_activation_encoding(
                    path=path,
                    encoding=node.spec.encoding,
                    scale_ndim=int(node.scale.ndim),
                    rounding=str(node.spec.rounding),
                    profile=profile,
                    opset=opset,
                    issues=issues,
                    max_req_opset=max_req_opset,
                )
                return

        if eqx.is_array(node) or isinstance(node, jax.ShapeDtypeStruct):
            path = tensor_name(key_path)
            _check_addressable(node, path, issues)
            if profile == "ort_cpu" and jnp.dtype(node.dtype) == jnp.bfloat16:
                issues.append(
                    OnnxProfileIssue(
                        path=path,
                        code="ort_cpu_bf16",
                        message=(
                            "Profile 'ort_cpu' requires float32 compute; found bfloat16 leaf."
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
            _walk(child, (*key_path, *sub_kp), node)

    _walk(model, (), None)
    return OnnxProfileReport(
        ok=not issues,
        profile=profile,
        opset=opset,
        required_opset=max_req_opset[0],
        issues=tuple(issues),
    )


__all__ = [
    "OnnxProfileIssue",
    "OnnxProfileName",
    "OnnxProfileReport",
    "validate_onnx_profile",
]
