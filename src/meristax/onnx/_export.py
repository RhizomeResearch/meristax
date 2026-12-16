"""Unified float and quantized ONNX export with >2 GiB external-data staging."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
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
    is_static_quantizer,
    resolve_unwrapped,
)
from meristax.core.layers._quantize import ActQuantized
from meristax.core.paths import tensor_name

from ._profiles import OnnxProfileName, validate_onnx_profile

type ExportProfileArg = Literal["auto", "plain_onnx", "onnx_qdq", "ort_cpu"]

_DEFAULT_EXTERNAL_DATA_THRESHOLD = 1_932_735_283  # 2 GiB - 64 MiB safety margin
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
    """Recursively sum constant tensor bytes across initializers, subgraphs, and functions."""
    seen: set[int] = set()
    total = 0

    def _add_tensor(tensor: Any) -> None:
        nonlocal total
        if tensor is None:
            return
        tid = id(tensor)
        if tid in seen:
            return
        seen.add(tid)
        total += int(getattr(tensor, "nbytes", 0))

    def _walk_nodes(nodes: Any) -> None:
        for node in nodes:
            for attr in node.attributes.values():
                attr_type = attr.type
                if attr_type == onnx_ir.AttributeType.TENSOR:
                    _add_tensor(attr.value)
                elif attr_type == onnx_ir.AttributeType.TENSORS and attr.value:
                    for tensor in attr.value:
                        _add_tensor(tensor)
                elif (
                    attr_type == onnx_ir.AttributeType.GRAPH and attr.value is not None
                ):
                    _walk_graph(attr.value)
                elif attr_type == onnx_ir.AttributeType.GRAPHS and attr.value:
                    for subgraph in attr.value:
                        _walk_graph(subgraph)

    def _walk_graph(graph: Any) -> None:
        for val in graph.initializers.values():
            _add_tensor(getattr(val, "const_value", None))
        _walk_nodes(graph)

    _walk_graph(ir_model.graph)
    for func in ir_model.functions.values():
        _walk_nodes(func)
    return total


def _collect_qarray_state_inputs(model: eqx.Module, jax2onnx: Any) -> list[Any]:
    seen_ids: set[int] = set()
    state_inputs: list[Any] = []
    for key_path, leaf in jtu.tree_leaves_with_path(model, is_leaf=is_qarray):
        if is_qarray(leaf) and leaf.values is not None and leaf.values.size > 0:
            arr_id = id(leaf.values)
            if arr_id in seen_ids:
                continue
            seen_ids.add(arr_id)
            state_inputs.append(
                jax2onnx.StateInput(
                    leaf.values,
                    name=f"mx_q_{len(state_inputs)}",
                    metadata={"meristax.path": tensor_name(key_path)},
                    overridable=False,
                )
            )
    return state_inputs


def _unsigned_activation_codes[M: eqx.Module](model: M) -> M:
    """Give signed 8-bit static activation quantizers unsigned codes on the same grid.

    ONNX Runtime keeps a signed activation in floating point as soon as two
    operators read it, and fuses an unsigned one. Shifting the codes and the
    zero point by 128 leaves every dequantized value unchanged.
    """
    import lignax

    def to_unsigned(node: Any) -> Any:
        if not is_static_quantizer(node):
            return node
        encoding = node.spec.encoding
        fmt = encoding.format
        if not (
            isinstance(fmt, lignax.IntFormat)
            and fmt.bits == 8
            and fmt.signed
            and not fmt.narrow
        ):
            return node
        signed_zero_point = (
            jnp.zeros(node.scale.shape, jnp.int16)
            if node.zero_point is None
            else node.zero_point.astype(jnp.int16)
        )
        level = dataclasses.replace(encoding.scales[0], symmetric=False)
        spec = dataclasses.replace(
            node.spec,
            encoding=dataclasses.replace(
                encoding,
                format=dataclasses.replace(fmt, signed=False),
                scales=(level, *encoding.scales[1:]),
            ),
        )
        return lignax.StaticQuantizer.from_parts(
            node.scale, spec, zero_point=(signed_zero_point + 128).astype(jnp.uint8)
        )

    return jtu.tree_map(to_unsigned, model, is_leaf=is_static_quantizer)


def _unsigned_weight_codes[M: eqx.Module](model: M) -> M:
    """Give signed 8-bit weights unsigned codes on the same grid.

    On x86 CPUs without VNNI, ONNX Runtime adds the products of unsigned
    activations and signed weights in 16 bits, and large sums saturate. Its
    session entry ``session.x64quantprecision`` avoids that for weights that are
    constants of the graph, not for one that a loop body receives. Unsigned
    weights are multiplied exactly on every CPU. Shifting the codes and the
    zero point by 128 leaves every dequantized value unchanged.
    """
    import lignax

    # Layers that share a kernel keep sharing it, so the file stores it once.
    converted: dict[int, Any] = {}

    def to_unsigned(node: Any) -> Any:
        if not is_qarray(node) or node.values is None:
            return node
        encoding = node.encoding
        fmt = encoding.format
        if not (isinstance(fmt, lignax.IntFormat) and fmt.bits == 8 and fmt.signed):
            return node
        if id(node.values) not in converted:
            signed_zero_point = (
                jnp.zeros(node.scale.shape, jnp.int16)
                if node.zero_point is None
                else node.zero_point.astype(jnp.int16)
            )
            level = dataclasses.replace(encoding.scales[0], symmetric=False)
            converted[id(node.values)] = lignax.QArray.from_parts(
                (node.values.astype(jnp.int16) + 128).astype(jnp.uint8),
                node.scale,
                dataclasses.replace(
                    encoding,
                    format=dataclasses.replace(fmt, signed=False, narrow=False),
                    scales=(level, *encoding.scales[1:]),
                ),
                zero_point=(signed_zero_point + 128).astype(jnp.uint8),
                global_scale=node.global_scale,
                compute_dtype=node.compute_dtype,
            )
        return converted[id(node.values)]

    return jtu.tree_map(to_unsigned, model, is_leaf=is_qarray)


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

    ``"SAME"`` padding depends on the stride and circular padding wraps the
    input, so those layers have no such convolution here; neither has one whose
    padding crops the zero-filled input.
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
    conv = eqx.nn.Conv(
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
        if not (
            isinstance(layer, eqx.nn.ConvTranspose)
            and is_qarray(layer.weight)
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
    **to_onnx_kwargs: Any,
) -> Any:
    """Trace *fn(model, *inputs)* to ONNX, returning a ``ModelProto`` or written ``Path``.

    Pure-float models never import ``lignax``. Quantized models under
    ``mode="qdq"`` lift deduplicated non-empty ``QArray.values`` via
    ``jax2onnx.StateInput(..., overridable=False)`` so scales fold into 0D/1D
    constants while weights remain un-folded ``DequantizeLinear`` inputs.
    ``profile="ort_cpu"`` exports signed 8-bit static activations with unsigned
    codes on the same grid, which ONNX Runtime fuses whatever reads them, and
    signed 8-bit weights likewise, which it multiplies exactly on every CPU.
    """
    if profile not in ("auto", "plain_onnx", "onnx_qdq", "ort_cpu"):
        raise ValueError(
            f"profile must be 'auto', 'plain_onnx', 'onnx_qdq', or 'ort_cpu', got {profile!r}."
        )
    if type(opset) is not int or opset < 1:
        raise ValueError(f"opset must be a positive int, got {opset!r}.")
    if type(external_data_threshold) is not int or external_data_threshold <= 0:
        raise ValueError(
            f"external_data_threshold must be a positive int, got {external_data_threshold!r}."
        )
    if "return_mode" in to_onnx_kwargs:
        raise ValueError(
            "Do not pass return_mode in to_onnx_kwargs; export_onnx manages IR conversion."
        )

    jax2onnx, _onnx, onnx_ir = _import_onnx_deps()
    from jax2onnx.plugins import plugin_system

    plugin_system.import_all_plugins()
    has_qdq_plugins = (
        "lignax.dequantize_linear" in plugin_system.PLUGIN_REGISTRY
        and "lignax.quantize_dequantize_linear" in plugin_system.PLUGIN_REGISTRY
    )

    quantized = has_quantized_nodes(model)
    resolved_profile: OnnxProfileName
    if profile == "auto":
        if quantized:
            qdq_report = validate_onnx_profile(
                model, "onnx_qdq", opset=opset, allow_unconverted=False
            )
            if qdq_report.ok and has_qdq_plugins:
                resolved_profile = "onnx_qdq"
            else:
                resolved_profile = "plain_onnx"
                validate_onnx_profile(
                    model, "plain_onnx", opset=opset, allow_unconverted=False
                ).raise_for_issues()
        else:
            resolved_profile = "plain_onnx"
            validate_onnx_profile(
                model, "plain_onnx", opset=opset, allow_unconverted=False
            ).raise_for_issues()
    else:
        resolved_profile = profile
        validate_onnx_profile(
            model, resolved_profile, opset=opset, allow_unconverted=False
        ).raise_for_issues()

    lowering_mode = "plain_onnx" if resolved_profile == "plain_onnx" else "qdq"
    if lowering_mode == "qdq" and quantized and not has_qdq_plugins:
        raise RuntimeError(
            f"Profile {resolved_profile!r} requires jax2onnx plugins for "
            "'lignax.dequantize_linear' and 'lignax.quantize_dequantize_linear', "
            "which are not registered in jax2onnx.plugins.plugin_system.PLUGIN_REGISTRY; "
            "pass profile='plain_onnx' or install a jax2onnx version with lignax Q/DQ support."
        )

    trace_kwargs: dict[str, Any] = dict(to_onnx_kwargs)
    if input_names is not None:
        trace_kwargs["input_names"] = list(input_names)
    if output_names is not None:
        trace_kwargs["output_names"] = list(output_names)

    lowering: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if not quantized:
        traced_fn: Any = jtu.Partial(fn, model)
        state_inputs: list[Any] | None = None
    else:
        import lignax

        traced_model = (
            _unsigned_weight_codes(
                _integer_transposed_convolutions(_unsigned_activation_codes(model))
            )
            if resolved_profile == "ort_cpu"
            else model
        )
        state_inputs = (
            _collect_qarray_state_inputs(traced_model, jax2onnx)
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
                data_dest.unlink(missing_ok=True)
            os.replace(staged_onnx, dest)
    else:
        with atomic_file(dest) as tmp_path:
            onnx_ir.save(ir_model, tmp_path)
        data_dest.unlink(missing_ok=True)

    return dest


__all__ = ["export_onnx"]
