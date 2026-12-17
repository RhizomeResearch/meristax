"""Unified float and quantized ONNX export with >2 GiB external-data staging."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import inspect
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from meristax import __version__
from meristax._io import atomic_file
from meristax.core._quantize import (
    extract_quantization_fingerprint,
    has_quantized_nodes,
    is_act_quant_wrapper,
    is_qarray,
    is_quantized_leaf,
    is_static_quantizer,
    resolve_unwrapped,
)
from meristax.core.layers._quantize import ActQuantized
from meristax.core.paths import tensor_name

from ._profiles import OnnxProfileName, validate_onnx_profile

type ExportProfileArg = Literal["auto", "plain_onnx", "onnx_qdq", "ort_cpu"]

_DEFAULT_EXTERNAL_DATA_THRESHOLD = 1_932_735_283  # 90% of the protobuf 2 GiB limit
_EXTERNAL_DATA_SIZE_THRESHOLD = 1024


def _import_onnx_deps() -> tuple[Any, Any, Any]:
    missing: list[str] = []
    deps: list[Any] = []
    first_exc: ImportError | None = None
    for mod_name in ("jax2onnx", "onnx", "onnx_ir"):
        try:
            deps.append(__import__(mod_name))
        except ImportError as exc:
            missing.append(mod_name)
            if first_exc is None:
                first_exc = exc
    if missing:
        raise ImportError(
            f"meristax.onnx.export_onnx requires {', '.join(missing)}. "
            "Install Meristax with the 'onnx' extra "
            '(for example, pip install "meristax[onnx]").'
        ) from first_exc
    return deps[0], deps[1], deps[2]


def _estimate_ir_constant_bytes(ir_model: Any, onnx_ir: Any) -> int:
    """Count serialized tensor payloads, including each use of a shared attribute."""
    kind = onnx_ir.AttributeType

    def graph_bytes(graph: Any) -> int:
        total = sum(
            val.const_value.nbytes
            for val in graph.initializers.values()
            if val.const_value is not None
        )
        for node in graph:
            for attr in node.attributes.values():
                if attr.is_ref() or attr.value is None:
                    continue
                if attr.type == kind.TENSOR:
                    total += attr.value.nbytes
                elif attr.type == kind.TENSORS:
                    total += sum(t.nbytes for t in attr.value)
                elif attr.type == kind.GRAPH:
                    total += graph_bytes(attr.value)
                elif attr.type == kind.GRAPHS:
                    total += sum(graph_bytes(g) for g in attr.value)
        return total

    return graph_bytes(ir_model.graph) + sum(
        graph_bytes(fn.graph) for fn in ir_model.functions.values()
    )


def _collect_qarray_state_inputs(
    model: eqx.Module, jax2onnx: Any, *, optimize_w4: bool
) -> list[Any]:
    seen_ids: set[int] = set()
    state_inputs: list[Any] = []
    for key_path, leaf in jtu.tree_leaves_with_path(model, is_leaf=is_qarray):
        if is_qarray(leaf) and leaf.values is not None and leaf.values.size > 0:
            arr_id = id(leaf.values)
            if arr_id in seen_ids:
                continue
            seen_ids.add(arr_id)
            # Only the exporter can prove the dense kernel has one consumer.
            allow_repack = (
                optimize_w4
                and leaf.values.ndim == 2
                and leaf.values.dtype.name in ("int4", "uint4")
            )
            state_inputs.append(
                jax2onnx.StateInput(
                    leaf.values,
                    name=f"mx_q_{len(state_inputs)}",
                    metadata={"meristax.path": tensor_name(key_path)},
                    overridable=False,
                    **({"allow_layout_change": True} if allow_repack else {}),
                )
            )
    return state_inputs


@jax.jit
def _shift_int8(codes: jax.Array) -> jax.Array:
    return (codes.astype(jnp.int16) + 128).astype(jnp.uint8)


@jax.jit
def _constant_weight(weight: Any) -> jax.Array:
    """Freeze a nonportable constant using the ordinary Lignax decoder."""
    import lignax.export_ops

    with lignax.export_ops.lowering_context(mode="default"):
        return weight.dequantize()


def _prepare_codes[M: eqx.Module](model: M, profile: OnnxProfileName) -> M:
    """Select a representation for each grid without changing the caller's model."""
    if profile == "onnx_qdq":
        return model
    import lignax

    # A decoded constant depends on the whole QArray. Only conversion of
    # the codes can be shared across uses with different scales or offsets.
    converted: dict[int, jax.Array] = {}

    def prepare(node: Any) -> Any:
        if not isinstance(node, (lignax.QArray, lignax.StaticQuantizer)):
            return node
        activation = isinstance(node, lignax.StaticQuantizer)
        encoding = node.spec.encoding if activation else node.encoding
        fmt = encoding.format
        if profile == "plain_onnx":
            if activation:
                return node
            if not isinstance(fmt, lignax.IntFormat) or node.scale.dtype != jnp.float32:
                if id(node) not in converted:
                    converted[id(node)] = _constant_weight(node)
                return converted[id(node)]
            if fmt.bits > 4:
                return node
            # Even at opset 21 ORT CPU lacks an INT4/UINT4 Identity kernel.
            # Widen integer storage without requantizing or expanding to FP32.
            wide = dataclasses.replace(fmt, bits=8)
            # Grouped rows describe sub-byte packing only.
            encoding = dataclasses.replace(encoding, format=wide, row_ndim=1)
            zero = (
                None
                if node.zero_point is None
                else node.zero_point.astype(wide.native_dtype)
            )
        else:
            # U8 allows more activation fusions and avoids saturated U8 x S8
            # pair sums on x86 CPUs without VNNI, including in loop bodies.
            if not (
                isinstance(fmt, lignax.IntFormat)
                and fmt.bits == 8
                and fmt.signed
                and not (activation and fmt.narrow)
            ):
                return node
            level = dataclasses.replace(encoding.scales[0], symmetric=False)
            encoding = dataclasses.replace(
                encoding,
                format=dataclasses.replace(fmt, signed=False, narrow=False),
                scales=(level, *encoding.scales[1:]),
            )
            zero = (
                jnp.full_like(node.scale, 128, dtype=jnp.uint8)
                if node.zero_point is None
                else _shift_int8(node.zero_point)
            )
            if activation:
                # The calibrated scale is fixed. Its original initializer can
                # require symmetric codes, which the shifted grid no longer has.
                spec = dataclasses.replace(
                    node.spec, encoding=encoding, range=lignax.fixed
                )
                return lignax.StaticQuantizer.from_parts(
                    node.scale, spec, zero_point=zero
                )
        key = id(node.values)
        if key not in converted:
            converted[key] = (
                _shift_int8(node.values)
                if profile == "ort_cpu"
                else node.values.astype(encoding.format.native_dtype)
            )
        return lignax.QArray.from_parts(
            converted[key],
            node.scale,
            encoding,
            zero_point=zero,
            global_scale=node.global_scale,
            compute_dtype=node.compute_dtype,
        )

    return jtu.tree_map(prepare, model, is_leaf=is_quantized_leaf)


def _insert_zeros(x: jax.Array, stride: tuple[int, ...]) -> jax.Array:
    """Put ``stride - 1`` zeros between neighbours along each spatial axis of ``x``."""
    for axis, step in enumerate(stride, start=1):
        if step == 1:
            continue
        size = x.shape[axis]
        widths = [(0, 0)] * (x.ndim + 1)
        widths[axis + 1] = (0, step - 1)
        spread = jnp.pad(jnp.expand_dims(x, axis + 1), widths)
        spread = spread.reshape(*x.shape[:axis], size * step, *x.shape[axis + 1 :])
        x = jax.lax.slice_in_dim(spread, 0, (size - 1) * step + 1, axis=axis)
    return x


class _ZeroInserted(ActQuantized):
    """Quantize and convolve an input after putting zeros between its neighbours."""

    stride: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        layer: eqx.nn.Conv,
        quantizer: Any,
        output_quantizer: Any,
        stride: tuple[int, ...],
    ) -> None:
        super().__init__(layer, quantizer, output_quantizer)
        self.stride = stride

    def __call__(self, x: jax.Array, *args: Any, **kwargs: Any) -> Any:
        return super().__call__(_insert_zeros(x, self.stride), *args, **kwargs)


def _as_convolution(layer: eqx.nn.ConvTranspose) -> eqx.nn.Conv | None:
    """Return the convolution that ``layer`` applies to its zero-filled input.

    ``"SAME"`` and ``"SAME_LOWER"`` depend on the stride. This rewrite handles
    ``"VALID"`` and explicit zero padding that leaves the expanded input intact.
    """
    if layer.padding_mode != "ZEROS":
        return None
    if isinstance(layer.padding, str):
        if layer.padding != "VALID":
            return None
        edges: Sequence[tuple[int, int]] = ((0, 0),) * layer.num_spatial_dims
    else:
        edges = layer.padding
    # Relationship 14 of https://arxiv.org/abs/1603.07285, as in equinox.
    padding = tuple(
        (dilation * (size - 1) - low, dilation * (size - 1) - high + extra)
        for dilation, size, extra, (low, high) in zip(
            layer.dilation, layer.kernel_size, layer.output_padding, edges, strict=True
        )
    )
    if any(amount < 0 for pair in padding for amount in pair):
        return None
    # Only the convolution layout is needed. A concrete constructor would
    # initialize a second full kernel just to discard it.
    conv = eqx.filter_eval_shape(
        eqx.nn.Conv,
        layer.num_spatial_dims,
        layer.in_channels,
        layer.out_channels,
        layer.kernel_size,
        padding=padding,
        dilation=layer.dilation,
        groups=layer.groups,
        use_bias=layer.use_bias,
        key=jax.random.key(0),
    )
    replaced = (
        (lambda c: (c.weight, c.bias)) if layer.use_bias else (lambda c: (c.weight,))
    )
    values = (layer.weight, layer.bias) if layer.use_bias else (layer.weight,)
    return eqx.tree_at(replaced, conv, values)


def _integer_transposed_convolutions[M: eqx.Module](model: M) -> M:
    """Give transposed convolutions the form ONNX Runtime runs on integers.

    ONNX Runtime has no integer kernel for ``ConvTranspose``. A transposed
    convolution is a convolution over its input with zeros between neighbours,
    and a quantizer maps zero to zero, so quantizing after the zeros are
    inserted gives the same values and leaves a plain ``Conv`` between two
    quantizers, which fuses into ``QLinearConv``. With a stride of one there
    are no zeros to insert and the layer is that convolution. Only a layer with
    quantized input, kernel and result can use the integer kernel; the others
    keep their own lowering.
    """

    def rewrite(node: Any) -> Any:
        if type(node) is not ActQuantized:
            return node
        layer = node.layer
        # Subclasses can change the call or the padding calculation.
        if type(layer) not in (
            eqx.nn.ConvTranspose,
            eqx.nn.ConvTranspose1d,
            eqx.nn.ConvTranspose2d,
            eqx.nn.ConvTranspose3d,
        ):
            return node
        if not (
            is_qarray(layer.weight)
            and is_static_quantizer(node.quantizer)
            and is_static_quantizer(node.output_quantizer)
        ):
            return node
        conv = _as_convolution(layer)
        if conv is None:
            return node
        if all(step == 1 for step in layer.stride):
            return ActQuantized(conv, node.quantizer, node.output_quantizer)
        return _ZeroInserted(conv, node.quantizer, node.output_quantizer, layer.stride)

    return jtu.tree_map(rewrite, model, is_leaf=is_act_quant_wrapper)


def export_onnx(
    model: eqx.Module,
    fn: Callable[..., Any],
    *,
    inputs: Sequence[Any],
    output_path: str | os.PathLike[str] | None = None,
    profile: ExportProfileArg = "auto",
    opset: int = 21,
    external_data_threshold: int = _DEFAULT_EXTERNAL_DATA_THRESHOLD,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    model_name: str | None = None,
    optimize_w4: bool = False,
    **to_onnx_kwargs: Any,
) -> Any:
    """Trace *fn(model, *inputs)* to ONNX, returning a ``ModelProto`` or written ``Path``.

    Pure-float models never import ``lignax``. Plain export widens sub-byte
    integer codes to eight bits and freezes noninteger weights or weights
    with non-FP32 scales at their compute dtype. The file can grow accordingly.
    Quantized models under ``mode="qdq"`` lift deduplicated non-empty ``QArray.values`` via
    ``jax2onnx.StateInput(..., overridable=False)`` so scales fold into
    constants while weights remain un-folded ``DequantizeLinear`` inputs.
    ``profile="ort_cpu"`` represents signed 8-bit weights and full-range static
    activations on the same grid with unsigned codes. This allows more fusions
    and avoids saturated pair sums on x86 CPUs without VNNI.
    With this profile, set ``optimize_w4=True`` to permit jax2onnx to repack fixed
    four-bit matrices in a layout eligible for ONNX Runtime's MatMulNBits fusion.
    The default preserves the orientation of four-bit matrices.
    """
    if profile not in ("auto", "plain_onnx", "onnx_qdq", "ort_cpu"):
        raise ValueError(
            f"profile must be 'auto', 'plain_onnx', 'onnx_qdq', or 'ort_cpu', got {profile!r}."
        )
    if type(opset) is not int or opset < 1:
        raise ValueError(f"opset must be a positive int, got {opset!r}.")
    if type(optimize_w4) is not bool or (optimize_w4 and profile != "ort_cpu"):
        raise ValueError(
            "optimize_w4 must be a bool and requires profile='ort_cpu' when enabled."
        )
    if type(external_data_threshold) is not int or external_data_threshold <= 0:
        raise ValueError(
            f"external_data_threshold must be a positive int, got {external_data_threshold!r}."
        )
    if "return_mode" in to_onnx_kwargs:
        raise ValueError(
            "Do not pass return_mode in to_onnx_kwargs; export_onnx manages IR conversion."
        )

    jax2onnx, _onnx, onnx_ir = _import_onnx_deps()
    quantized = has_quantized_nodes(model)
    has_qdq_plugins = False
    if quantized and profile != "plain_onnx":
        from jax2onnx.plugins import plugin_system

        plugin_system.import_all_plugins()
        has_qdq_plugins = (
            "lignax.dequantize_linear" in plugin_system.PLUGIN_REGISTRY
            and "lignax.quantize_dequantize_linear" in plugin_system.PLUGIN_REGISTRY
        )

    resolved_profile: OnnxProfileName
    if profile == "auto":
        resolved_profile = "onnx_qdq" if has_qdq_plugins else "plain_onnx"
    else:
        resolved_profile = profile
    report = validate_onnx_profile(model, resolved_profile, opset=opset)
    if profile == "auto" and resolved_profile == "onnx_qdq" and not report.ok:
        resolved_profile = "plain_onnx"
        report = validate_onnx_profile(model, resolved_profile, opset=opset)
    report.raise_for_issues()

    lowering_mode = "plain_onnx" if resolved_profile == "plain_onnx" else "qdq"
    if lowering_mode == "qdq" and quantized and not has_qdq_plugins:
        raise RuntimeError(
            f"Profile {resolved_profile!r} requires jax2onnx plugins for "
            "'lignax.dequantize_linear' and 'lignax.quantize_dequantize_linear', "
            "which are not registered in jax2onnx.plugins.plugin_system.PLUGIN_REGISTRY; "
            "pass profile='plain_onnx' or install a jax2onnx version with lignax Q/DQ support."
        )

    if (
        optimize_w4
        and "allow_layout_change"
        not in inspect.signature(jax2onnx.StateInput).parameters
    ):
        raise RuntimeError(
            "optimize_w4 requires a jax2onnx build with StateInput(allow_layout_change=...). "
            "Install a compatible build or disable optimize_w4."
        )

    trace_kwargs: dict[str, Any] = dict(to_onnx_kwargs)
    if input_names is not None:
        trace_kwargs["input_names"] = list(input_names)
    if output_names is not None:
        trace_kwargs["output_names"] = list(output_names)

    lowering: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if not quantized:
        traced_fn: Any = jtu.Partial(fn, model)
    else:
        import lignax

        traced_model = _prepare_codes(model, resolved_profile)
        if resolved_profile == "ort_cpu":
            traced_model = _integer_transposed_convolutions(traced_model)
        state_inputs = (
            _collect_qarray_state_inputs(
                traced_model, jax2onnx, optimize_w4=optimize_w4
            )
            if lowering_mode == "qdq"
            else None
        )
        if state_inputs:
            trace_kwargs["state"] = state_inputs
            trace_kwargs["allow_unused_state"] = True

        def _traced_entry(m: Any, *xs: Any) -> Any:
            return fn(resolve_unwrapped(m), *xs)

        traced_fn = jtu.Partial(_traced_entry, traced_model)
        # jax2onnx traces @onnx_function bodies while it lowers the graph, after
        # the entry point has returned, so the context has to span the conversion.
        lowering = lignax.export_ops.lowering_context(mode=lowering_mode)

    try:
        with lowering:
            ir_model = jax2onnx.to_onnx(
                traced_fn,
                inputs=list(inputs),
                opset=opset,
                model_name=model_name or type(model).__name__,
                return_mode="ir",
                **trace_kwargs,
            )
    except (TypeError, ValueError, RuntimeError) as exc:
        msg = str(exc)
        if any(tok in msg.lower() for tok in ("key", "prng", "dropout")):
            raise type(exc)(
                f"{msg} (Hint: pass inference=True inside the export fn so "
                "dropout/stochastic-depth modules do not require a PRNG key.)"
            ) from exc
        raise

    ir_model.metadata_props["meristax.version"] = __version__
    ir_model.metadata_props["meristax.jax2onnx_version"] = importlib.metadata.version(
        "jax2onnx"
    )
    ir_model.metadata_props["meristax.model_class"] = (
        f"{type(model).__module__}.{type(model).__qualname__}"
    )
    ir_model.metadata_props["meristax.onnx.profile"] = resolved_profile
    ir_model.metadata_props["meristax.onnx.lowering_mode"] = lowering_mode
    ir_model.metadata_props["meristax.onnx.opset"] = str(opset)
    if optimize_w4:
        ir_model.metadata_props["meristax.onnx.optimize_w4"] = "true"
    if quantized:
        import lignax

        ir_model.metadata_props["meristax.lignax_version"] = lignax.__version__
        qfp = extract_quantization_fingerprint(model, include_compute_dtype=False)
        if qfp is not None:
            ir_model.metadata_props["meristax.quantization.fingerprint"] = qfp

    total_const_bytes = _estimate_ir_constant_bytes(ir_model, onnx_ir)
    needs_external_data = total_const_bytes >= external_data_threshold

    if output_path is None:
        if needs_external_data:
            raise ValueError(
                f"Exported ONNX model constant size ({total_const_bytes} bytes) exceeds "
                f"external_data_threshold ({external_data_threshold} bytes) and cannot "
                "be returned as an in-memory ModelProto; pass output_path=... instead."
            )
        return onnx_ir.to_proto(ir_model)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data_name = f"{dest.name}.data"
    data_dest = dest.parent / data_name

    if needs_external_data:
        with tempfile.TemporaryDirectory(
            dir=dest.parent, prefix=f".{dest.name}."
        ) as staging_dir:
            staged_onnx = Path(staging_dir) / dest.name
            ir_model.metadata_props["meristax.onnx.external_data_file"] = data_name
            onnx_ir.save(
                ir_model,
                staged_onnx,
                external_data=data_name,
                size_threshold_bytes=_EXTERNAL_DATA_SIZE_THRESHOLD,
            )
            staged_data = Path(staging_dir) / data_name
            has_external_payload = (
                staged_data.exists() and staged_data.stat().st_size > 0
            )
            if has_external_payload:
                # Crash-ordered commit: replace external data first, then graph proto.
                os.replace(staged_data, data_dest)
            else:
                ir_model.metadata_props.pop("meristax.onnx.external_data_file", None)
                onnx_ir.save(ir_model, staged_onnx)
            os.replace(staged_onnx, dest)
            if not has_external_payload:
                data_dest.unlink(missing_ok=True)
    else:
        with atomic_file(dest) as tmp_path:
            onnx_ir.save(ir_model, tmp_path)
        data_dest.unlink(missing_ok=True)

    return dest


__all__ = ["export_onnx"]
