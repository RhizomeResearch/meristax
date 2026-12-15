"""Shifted rounding boundaries for Q/DQ graphs, used by ``verify_onnx``."""

from __future__ import annotations

from typing import Any

import numpy as np

_SHIFT_PREFIX = "meristax_rounding_shift_"

# (element type, rank, element count); ``None`` where the graph does not state it.
type _TensorFacts = tuple[int, int | None, int | None]


def _stated_tensor_facts(scope: Any) -> dict[str, _TensorFacts]:
    """Collect what a graph or function body states about its tensors."""
    facts: dict[str, _TensorFacts] = {}
    typed = [*scope.value_info]
    if hasattr(scope, "initializer"):
        typed += [*scope.input, *scope.output]
        for tensor in scope.initializer:
            facts[tensor.name] = (
                tensor.data_type,
                len(tensor.dims),
                int(np.prod(tensor.dims, dtype=np.int64)),
            )
    for value in typed:
        tensor_type = value.type.tensor_type
        rank = len(tensor_type.shape.dim) if tensor_type.HasField("shape") else None
        facts.setdefault(value.name, (tensor_type.elem_type, rank, None))
    for node in scope.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                facts[node.output[0]] = (
                    attr.t.data_type,
                    len(attr.t.dims),
                    int(np.prod(attr.t.dims, dtype=np.int64)),
                )
    return facts


def shift_rounding_boundaries(model_proto: Any, steps: float) -> tuple[Any, int]:
    """Return a copy of *model_proto* whose quantizers round ``steps`` steps off.

    Every ``QuantizeLinear`` reads ``x + steps * scale`` instead of ``x``, which
    moves each of its rounding boundaries by ``steps`` quantization steps. The
    second result counts the shifted nodes. A node is left alone when the graph
    does not state the type of its input and scale (or the rank of its input,
    for a scale along an axis), when the two types differ, and when it
    quantizes in blocks.
    """
    from onnx import TensorProto, helper, numpy_helper

    floats = (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE)
    model = type(model_proto).FromString(model_proto.SerializeToString())
    shifted = 0

    def shift_nodes(node: Any, facts_of: Any, serial: int) -> list[Any]:
        attrs = {attr.name: attr for attr in node.attribute}
        x, scale = facts_of(node.input[0]), facts_of(node.input[1])
        if (
            x is None
            or scale is None
            or scale[0] not in floats
            or x[0] != scale[0]
            or scale[1] is None
            or ("block_size" in attrs and attrs["block_size"].i)
        ):
            return []
        name = f"{_SHIFT_PREFIX}{serial}"
        dtype = helper.tensor_dtype_to_np_dtype(scale[0])
        nodes = [
            helper.make_node(
                "Constant",
                [],
                [f"{name}_steps"],
                value=numpy_helper.from_array(np.asarray(steps, dtype=dtype)),
            ),
            helper.make_node(
                "Mul", [node.input[1], f"{name}_steps"], [f"{name}_delta"]
            ),
        ]
        delta = f"{name}_delta"
        if scale[1] == 1 and scale[2] != 1:
            # One scale per slice along `axis`: line the shift up with that axis.
            axis = attrs["axis"].i if "axis" in attrs else 1
            if axis >= 0:
                if x[1] is None:
                    return []
                axis -= x[1]
            shape = np.asarray((-1,) + (1,) * (-axis - 1), dtype=np.int64)
            nodes += [
                helper.make_node(
                    "Constant",
                    [],
                    [f"{name}_shape"],
                    value=numpy_helper.from_array(shape),
                ),
                helper.make_node(
                    "Reshape", [delta, f"{name}_shape"], [f"{name}_along_axis"]
                ),
            ]
            delta = f"{name}_along_axis"
        nodes.append(helper.make_node("Add", [node.input[0], delta], [name]))
        node.input[0] = name
        return nodes

    def rewrite(scope: Any, outer: tuple[dict[str, _TensorFacts], ...]) -> None:
        nonlocal shifted
        scopes = (*outer, _stated_tensor_facts(scope))

        def facts_of(name: str) -> _TensorFacts | None:
            return next((s[name] for s in reversed(scopes) if name in s), None)

        nodes: list[Any] = []
        for node in scope.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    rewrite(attr.g, scopes)
                for subgraph in attr.graphs:
                    rewrite(subgraph, scopes)
            if node.op_type == "QuantizeLinear" and node.domain in ("", "ai.onnx"):
                added = shift_nodes(node, facts_of, shifted)
                shifted += bool(added)
                nodes += added
            nodes.append(node)
        del scope.node[:]
        scope.node.extend(nodes)

    rewrite(model.graph, ())
    for function in model.functions:
        rewrite(function, ())
    return model, shifted
