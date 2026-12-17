"""Flat use-def graph of a forward pass, with the calls of selected modules marked.

:func:`trace_marked` traces a model whose selected modules are wrapped in identity
markers, without running it. Call-like equations are inlined and control flow keeps
the identity of the values it closes over, so a value has one node however the
program is nested.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.extend.core as jex_core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.interpreters import batching

from meristax.core.paths import KeyPath, named_arrays, path_to_str
from meristax.core.tags import Path, key_path_to_path

from ._collector_rt import (
    CALL_PRIMITIVES,
    DEBUG_EFFECTS,
    add_call_hints,
    batch_args,
)


def is_array(value: Any) -> bool:
    """Return whether *value* is data of a call rather than configuration."""
    return isinstance(value, (jax.Array, jax.ShapeDtypeStruct, np.ndarray))


def to_structs(tree: Any) -> Any:
    """Replace the arrays of *tree* by their shapes and dtypes."""

    def _to_struct(leaf: Any) -> Any:
        if not is_array(leaf):
            return leaf
        # Weakly typed arrays do not promote the dtype of what they combine with.
        weak_type = getattr(leaf, "weak_type", False)
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, weak_type=weak_type)

    return jax.tree.map(_to_struct, tree)


def children_with_path(node: Any) -> tuple[list[tuple[KeyPath, Any]], Any]:
    """Return the direct children of a PyTree node, and the structure joining them."""
    children, treedef = jtu.tree_flatten_with_path(
        node, is_leaf=lambda child: child is not node
    )
    return ([] if jtu.treedef_is_leaf(treedef) else children), treedef


# --- Marking module calls -----------------------------------------------------


class ModuleProxy(eqx.Module):
    """Stand-in for a module that only intercepts calls.

    Attribute reads and ``isinstance`` checks see the module itself, so model code
    that inspects its submodules takes the same path as without the proxy.
    """

    # Send projections through ``__call__`` instead of the module's batched method.
    _is_batched_dispatch: ClassVar[bool] = False
    _proxied: Any

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_proxied"), name)

    @property
    def __class__(self) -> type:
        return type(self._proxied)


def wrap_modules[M](model: M, wrap: Callable[[str, Any], Any]) -> M:
    """Rebuild *model*, passing each module and its path to *wrap*, innermost first."""

    def _rebuild(path: Path, node: Any) -> Any:
        children, treedef = children_with_path(node)
        if children:
            node = jtu.tree_unflatten(
                treedef,
                [
                    _rebuild((*path, *key_path_to_path(key_path)), child)
                    for key_path, child in children
                ],
            )
        return wrap(path_to_str(path), node) if isinstance(node, eqx.Module) else node

    return _rebuild((), model)


def unwrap_modules(tree: Any) -> Any:
    """Undo :func:`wrap_modules` on any part of a model."""

    def _is_proxy(node: Any) -> bool:
        return isinstance(node, ModuleProxy)

    return jax.tree.map(
        lambda node: unwrap_modules(node._proxied) if _is_proxy(node) else node,
        tree,
        is_leaf=_is_proxy,
    )


@dataclass(eq=False)
class ModuleCall:
    """Python-side record of one traced call of a marked module.

    Arrays are kept as the shapes seen by the module, without ``vmap`` axes.
    ``inputs`` is the ``(args, kwargs)`` PyTree and ``config`` the module without its
    arrays. ``outputs`` is filled when the call returns.
    """

    path: str
    inputs: Any
    num_inputs: int
    config: Any
    outputs: Any = None


_mark_p = jex_core.Primitive("meristax_mark")
_mark_p.multiple_results = True
# Declared effectful, so that tracing keeps markers whose results are unused.
_mark_p.def_effectful_abstract_eval(
    lambda *arrays, **params: (list(arrays), DEBUG_EFFECTS)
)


def _mark_batcher(
    axis_data: Any,
    arrays: Any,
    dims: Any,
    *,
    batching_levels: tuple[tuple[Any, tuple[int | None, ...]], ...],
    **params: Any,
) -> tuple[Any, Any]:
    level = (axis_data, tuple(dims))
    results = _mark_p.bind(*arrays, batching_levels=(*batching_levels, level), **params)
    return results, dims


batching.fancy_primitive_batchers[_mark_p] = _mark_batcher


class MarkedModule(ModuleProxy):
    """Mark one module's calls so the graph can index them by path."""

    path: str = eqx.field(static=True)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        def _mark(tree: Any, *extra: Any, is_exit: bool) -> Any:
            arrays, config = eqx.partition(tree, is_array)
            leaves, treedef = jax.tree.flatten(arrays)
            marked = _mark_p.bind(
                *leaves, *extra, call=call, is_exit=is_exit, batching_levels=()
            )
            return eqx.combine(treedef.unflatten(marked[: len(leaves)]), config)

        inputs = (args, kwargs)
        parameters, config = eqx.partition(self._proxied, eqx.is_array)
        call = ModuleCall(
            path=self.path,
            inputs=to_structs(inputs),
            num_inputs=len(jax.tree.leaves(eqx.filter(inputs, is_array))),
            config=unwrap_modules(config),
        )
        args, kwargs = _mark(inputs, *jax.tree.leaves(parameters), is_exit=False)
        outputs = self._proxied(*args, **kwargs)
        call.outputs = to_structs(outputs)
        return _mark(outputs, is_exit=True)


# --- Graph --------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Op:
    """One operation.

    ``repeats`` multiplies the lengths of the enclosing scans. ``branches`` identifies the
    enclosing bodies of conditionals and while loops, which may not run.
    """

    name: str
    params: Mapping[str, Any]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    repeats: int
    in_control_flow: bool
    branches: tuple[int, ...]


@dataclass(frozen=True)
class Window:
    """One execution of a marked module: its operations lie between two markers."""

    call: ModuleCall
    start: int
    stop: int
    entry: Op
    exit: Op

    @property
    def inputs(self) -> tuple[int, ...]:
        return self.entry.inputs[: self.call.num_inputs]

    @property
    def parameters(self) -> tuple[int, ...]:
        return self.entry.inputs[self.call.num_inputs :]

    def contains(self, index: int) -> bool:
        return self.start <= index <= self.stop


def batch_axis_levels(mark: Op) -> tuple[int | None, ...]:
    """Return where each ``vmap`` around *mark*, innermost first, batches its first operand."""
    return tuple(dims[0] for _, dims in mark.params["batching_levels"])


def batched_axis(mark: Op, axis: int) -> int:
    """Translate an *axis* that the marked module sees to the traced, batched value."""
    for batch_axis in batch_axis_levels(mark):
        if batch_axis is not None and batch_axis <= axis:
            axis += 1
    return axis


# Control flow passes values in and out through these, which relate no axes.
_REGION_ENTRY, _REGION_EXIT = "region_entry", "region_exit"

# Results equal the operand of the same position, up to floating-point precision.
_IDENTITIES = frozenset(
    {
        "convert_element_type",
        "copy",
        "copy_p",
        "device_put",
        "meristax_mark",
        "name",
        "optimization_barrier",
        "reduce_precision",
        "sharding_constraint",
    }
)


@dataclass(eq=False)
class Graph:
    """Operations in execution order. Nodes are integers that index ``avals``."""

    ops: list[Op] = field(default_factory=list)
    avals: list[Any] = field(default_factory=list)
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    producers: dict[int, tuple[Op, int]] = field(default_factory=dict)
    consumers: dict[int, list[tuple[int, int]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    windows: dict[str, list[Window]] = field(default_factory=lambda: defaultdict(list))
    _constants: dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_jaxpr(cls, jaxpr: jex_core.ClosedJaxpr) -> Graph:
        graph = cls()
        graph.inputs = tuple(graph._new_node(aval) for aval in jaxpr.in_avals)
        graph.outputs = tuple(
            graph._inline(
                jaxpr, graph.inputs, repeats=1, in_control_flow=False, branches=()
            )
        )
        graph._index_windows()
        return graph

    def _new_node(self, aval: Any) -> int:
        self.avals.append(aval)
        return len(self.avals) - 1

    def _constant_node(self, value: Any) -> int:
        # The jaxpr keeps the constants alive, so their ids stay distinct.
        node = self._constants.get(id(value))
        if node is None:
            aval = jax.ShapeDtypeStruct(jnp.shape(value), jnp.result_type(value))
            node = self._constants[id(value)] = self._new_node(aval)
        return node

    def _add(
        self,
        name: str,
        params: Mapping[str, Any],
        inputs: Collection[int],
        out_avals: Collection[Any],
        **context: Any,
    ) -> tuple[int, ...]:
        outputs = tuple(map(self._new_node, out_avals))
        op = Op(name, params, tuple(inputs), outputs, **context)
        for position, node in enumerate(op.inputs):
            self.consumers[node].append((len(self.ops), position))
        for position, node in enumerate(outputs):
            self.producers[node] = (op, position)
        self.ops.append(op)
        return outputs

    def _inline(
        self,
        jaxpr: Any,
        arguments: Collection[int],
        *,
        repeats: int,
        in_control_flow: bool,
        branches: tuple[int, ...],
    ) -> list[int]:
        context = {
            "repeats": repeats,
            "in_control_flow": in_control_flow,
            "branches": branches,
        }
        env = dict(
            zip(jaxpr.constvars, map(self._constant_node, jaxpr.consts), strict=True)
        )
        env.update(zip(jaxpr.invars, arguments, strict=True))

        def _read(atom: Any) -> int:
            if isinstance(atom, jex_core.Literal):
                return self._new_node(atom.aval)
            return env[atom]

        for eqn in jaxpr.eqns:
            name, params = eqn.primitive.name, eqn.params
            operands = [_read(atom) for atom in eqn.invars]
            if name in CALL_PRIMITIVES:
                inner = params[CALL_PRIMITIVES[name]]
                outputs = self._inline(inner, operands, **context)
            else:
                regions = list(_nested_regions(name, params))
                shared: set[int] = set()
                results: list[int] = []
                for body, first, num_invariant, length in regions:
                    invariant = range(first, first + num_invariant)
                    shared.update(invariant)
                    branch = () if name == "scan" else (len(self.ops),)
                    carried = self._add(
                        _REGION_ENTRY,
                        {},
                        operands[invariant.stop :],
                        body.in_avals[num_invariant:],
                        **context,
                    )
                    results += self._inline(
                        body,
                        [*(operands[i] for i in invariant), *carried],
                        repeats=repeats * length,
                        in_control_flow=True,
                        branches=(*branches, *branch),
                    )
                if regions:
                    # The bodies above account for every use of a shared operand.
                    others = [n for i, n in enumerate(operands) if i not in shared]
                    name, params, operands = _REGION_EXIT, {}, [*others, *results]
                out_avals = [var.aval for var in eqn.outvars]
                outputs = self._add(name, params, operands, out_avals, **context)
            env.update(zip(eqn.outvars, outputs, strict=True))
        return [_read(atom) for atom in jaxpr.outvars]

    def _index_windows(self) -> None:
        open_calls: list[tuple[int, Op]] = []
        for index, op in enumerate(self.ops):
            if op.name != _mark_p.name:
                continue
            if not op.params["is_exit"]:
                open_calls.append((index, op))
                continue
            start, entry = open_calls.pop()
            call = op.params["call"]
            self.windows[call.path].append(Window(call, start, index, entry, op))
        for windows in self.windows.values():
            windows.sort(key=lambda window: window.start)

    # --- Value identity ---

    def rearranged_axes(
        self, op: Op, output: int
    ) -> tuple[int, tuple[int | None, ...]] | None:
        """Describe an output that only rearranges the values of one operand.

        Returns the position of that operand, and for each axis of the output the
        operand axis it indexes in the same order, or ``None`` for new or merged
        axes. Returns ``None`` if the output is not such a view.
        """
        if op.name in _IDENTITIES:
            target = self.avals[op.outputs[output]]
            if not jnp.issubdtype(target.dtype, jnp.inexact):
                return None
            return output, tuple(range(target.ndim))
        if op.name not in ("broadcast_in_dim", "reshape", "squeeze", "transpose"):
            return None
        source, target = self.avals[op.inputs[0]].shape, self.avals[op.outputs[0]].shape
        if op.name == "transpose":
            return 0, tuple(op.params["permutation"])
        if op.name == "broadcast_in_dim":
            axes: list[int | None] = [None] * len(target)
            for axis, position in enumerate(op.params["broadcast_dimensions"]):
                if source[axis] == target[position]:
                    axes[position] = axis
            return 0, tuple(axes)
        if 0 in source:
            return None
        # An axis survives a reshape if as many elements precede and follow it. Axes
        # of size one are ambiguous and carry nothing.
        offsets = {
            (math.prod(source[:axis]), size): axis
            for axis, size in enumerate(source)
            if size > 1
        }
        return 0, tuple(
            offsets.get((math.prod(target[:axis]), size))
            for axis, size in enumerate(target)
        )

    def unmarked(self, node: int) -> int:
        """Return the same array before any enclosing module markers."""
        while node in self.producers:
            op, output = self.producers[node]
            if op.name != _mark_p.name:
                break
            node = op.inputs[output]
        return node

    def origin(self, node: int, axis: int) -> tuple[int, int]:
        """Follow *axis* of *node* back to the first value it is a view of."""
        while node in self.producers:
            op, output = self.producers[node]
            # A cast preserves channel order but can change the observed values.
            if op.name in ("convert_element_type", "reduce_precision"):
                break
            view = self.rearranged_axes(op, output)
            if view is None or (source_axis := view[1][axis]) is None:
                break
            node, axis = op.inputs[view[0]], source_axis
        return node, axis

    def read_outside(self, node: int, windows: Collection[Window]) -> bool:
        """Return whether the value of *node* is used by an operation not in *windows*."""
        pending, seen = [node], {node}
        while pending:
            current = pending.pop()
            if current in self.outputs:
                return True
            for index, position in self.consumers.get(current, ()):
                op = self.ops[index]
                if op.name == _mark_p.name or any(w.contains(index) for w in windows):
                    continue
                views = [
                    result
                    for output, result in enumerate(op.outputs)
                    if (view := self.rearranged_axes(op, output)) is not None
                    and view[0] == position
                ]
                if not views:
                    return True
                pending += [view for view in views if view not in seen]
                seen.update(views)
        return False

    def descendants(self, nodes: Collection[int]) -> set[int]:
        """Return *nodes* and every value computed from them."""
        reached = set(nodes)
        for op in self.ops:
            if not reached.isdisjoint(op.inputs):
                reached.update(op.outputs)
        return reached


def _nested_regions(
    name: str, params: Mapping[str, Any]
) -> Iterator[tuple[Any, int, int, int]]:
    """Yield the bodies nested in an equation.

    Each comes with the position of its first operand, the number of operands from there
    that keep their value in every iteration, and the number of iterations, where
    data-dependent loops count once.
    """
    if name == "scan":
        yield params["jaxpr"], 0, len(params["ft_in"].unpack()[0]), params["length"]
    elif name == "while":
        num_condition = params["cond_nconsts"]
        num_body = params["body_nconsts"]
        yield params["body_jaxpr"], num_condition, num_body, 1
    elif name == "cond":
        for branch in params["branches"]:
            yield branch, 1, len(branch.invars), 1
    else:
        for body in jex_core.jaxprs_in_params(dict(params)):
            yield body, 0, 0, 1


@dataclass(frozen=True)
class MarkedTrace:
    """Graph of one forward pass, and the graph input holding each array of the model."""

    graph: Graph
    parameters: Mapping[str, int]


def trace_marked(
    model: eqx.Module,
    fn: Callable[..., Any],
    batch: Any,
    *,
    paths: Collection[str],
    decorate: Callable[[MarkedModule], eqx.Module] | None = None,
) -> MarkedTrace:
    """Trace ``fn(model, *batch)`` abstractly, marking the calls of the modules at *paths*."""

    def mark(path: str, node: eqx.Module) -> eqx.Module:
        if path not in paths:
            return node
        marked = MarkedModule(node, path)
        return marked if decorate is None else decorate(marked)

    marked = wrap_modules(model, mark)
    try:
        jaxpr, _, _ = eqx.filter_make_jaxpr(fn)(marked, *batch_args(batch))
    except jax.errors.ConcretizationTypeError as exc:
        exc.add_note(
            "fn is analyzed on abstract values, so it must not branch on the contents "
            "of its arrays, as under jax.jit."
        )
        raise
    except Exception as exc:
        add_call_hints(exc, batch)
        raise
    graph = Graph.from_jaxpr(jaxpr)
    # Proxies keep the order of the leaves, and the model is the first argument.
    parameters = dict(zip(named_arrays(model), graph.inputs, strict=False))
    return MarkedTrace(graph, parameters)


__all__ = [
    "Graph",
    "MarkedModule",
    "MarkedTrace",
    "ModuleCall",
    "ModuleProxy",
    "Op",
    "Window",
    "batch_axis_levels",
    "batched_axis",
    "children_with_path",
    "is_array",
    "to_structs",
    "trace_marked",
    "wrap_modules",
]
