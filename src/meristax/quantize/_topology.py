"""Read-only analysis of how the projections, norms and blocks of a model connect."""

from __future__ import annotations

import inspect
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from meristax.core._quantize import (
    is_activation_quantizer,
    is_fixed_code_weight,
    is_peft_wrapper,
    is_quantized_weight,
    logical_weight_dtype,
    logical_weight_shape,
)
from meristax.core.implicit import DEQBlock
from meristax.core.layers._apply import _unwrap_layer
from meristax.core.layers._quantize import ActQuantized, QuantScaleBridges
from meristax.core.layers.attention import _quantizes_attended_values
from meristax.core.layers.norm import (
    LayerNorm2d,
    RMSNorm2d,
    RMSNormGated,
    SimpleNorm,
    SimpleNorm2d,
)
from meristax.core.paths import (
    named_arrays,
    path_to_str,
    str_to_path,
)
from meristax.core.tags import Path, key_path_to_path

from ._dataflow import (
    Graph,
    MarkedModule,
    MarkedTrace,
    ModuleCall,
    Op,
    Window,
    batch_axis_levels,
    batched_axis,
    children_with_path,
    is_array,
    to_structs,
    trace_marked,
)
from ._input_sums import PatchLayout
from ._paths import detach_act_quant, is_inside, logical_path, node_at
from ._plan import CONV_TYPES, describe_unselected, filter_fan_in
from ._report import Report

type BridgeKind = Literal["affine", "multiplicative"]
type BridgeStatus = Literal["eligible", "migrated", "skipped"]


# --- Results --------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeMigrationEntry:
    """Reported state of one scale bridge, by module path.

    ``physical_path`` is the path of the upstream module in the analyzed model, when an
    activation wrapper makes it differ from ``upstream_path``.
    """

    upstream_path: str
    downstream_paths: tuple[str, ...]
    physical_path: str | None
    kind: BridgeKind
    status: BridgeStatus
    skip_reason: str | None
    scale_min: float | None = None
    scale_max: float | None = None
    scale_p99: float | None = None
    num_clamped_channels: int = 0
    shift_folded: bool = False
    shift_cancellation_warning: bool = False


@dataclass(frozen=True)
class PTQTopologyReport(Report):
    """Dry-run description of what calibration and PTQ would do on a model.

    ``traced`` tells whether a forward pass was analyzed. Without one,
    ``sequential_trunks`` lists every stack of modules that holds targeted weights, whether
    or not its blocks can run one by one, and ``shared_groups`` and ``windowed_paths`` are
    empty. ``unselected_weights`` tells why the options leave a weight in float: which of
    the filters of :func:`weight_plan` rejects it, or ``"not_in_plan"``. It is empty if no
    weights are to be quantized.
    """

    traced: bool
    shared_groups: tuple[tuple[str, ...], ...]
    bridges: tuple[BridgeMigrationEntry, ...]
    sequential_trunks: tuple[tuple[str, ...], ...]
    windowed_paths: tuple[str, ...]
    deq_paths: tuple[str, ...]
    state_index_paths: tuple[str, ...]
    weight_site_count: int
    activation_site_count: int
    unselected_weights: Mapping[str, str]
    filter_dimensions: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    transpose_phase_support: Mapping[str, tuple[tuple[int, ...], ...]] = field(
        default_factory=dict
    )
    embedding_methods: Mapping[str, tuple[str, str]] = field(default_factory=dict)

    def summary(self) -> str:
        """Describe the analyzed sites as plain text."""
        skipped = [entry for entry in self.bridges if entry.status == "skipped"]
        num_blocks = sum(map(len, self.sequential_trunks))
        counts = {
            "weight sites": self.weight_site_count,
            "activation sites": self.activation_site_count,
            "weights in DEQ cells": len(self.deq_paths),
            "eligible scale bridges": len(self.bridges) - len(skipped),
            "skipped scale bridges": len(skipped),
        }
        if self.traced:
            counts |= {
                "blocks run one by one": num_blocks,
                "weights that need the full model": len(self.windowed_paths),
                "shared-input groups": len(self.shared_groups),
            }
        lines = [f"{label}: {count}" for label, count in counts.items()]
        lines += describe_unselected(self.unselected_weights)
        if not self.traced:
            lines.append(
                f"blocks in stacks: {num_blocks} (whether they can run one by one, and "
                "which weights share inputs, needs a function and a sample batch)"
            )
        lines += [
            f"  {entry.upstream_path} -> {', '.join(entry.downstream_paths)}: "
            f"{entry.skip_reason}"
            for entry in skipped
        ]
        if self.state_index_paths:
            lines.append(
                "stateful layers that prevent running blocks one by one: "
                + ", ".join(self.state_index_paths)
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class ScaleBridge:
    """Output channels of one module that only reach the inputs of projections.

    Dividing ``scale_attr`` and ``bias_attr`` of the upstream module by a positive
    vector, and multiplying the input channels of every downstream weight by it, leaves
    the model unchanged. ``rows`` limits this to a slice of the upstream rows. Only with
    ``allow_shift`` may a constant also move from the upstream bias to the downstream
    biases.
    """

    upstream_path: str
    downstream_paths: tuple[str, ...]
    scale_attr: str
    bias_attr: str | None
    rows: tuple[int, int] | None
    allow_shift: bool
    physical_path: str | None = None
    skip_reason: str | None = None

    def entry(self) -> BridgeMigrationEntry:
        """Return the report entry of this bridge before any migration."""
        return BridgeMigrationEntry(
            upstream_path=self.upstream_path,
            downstream_paths=self.downstream_paths,
            physical_path=self.physical_path,
            kind="affine" if self.allow_shift else "multiplicative",
            status="eligible" if self.skip_reason is None else "skipped",
            skip_reason=self.skip_reason,
        )


@dataclass(frozen=True)
class SlotSource:
    """Where one array argument of a block comes from.

    ``carried`` arguments are the output of the previous block at position ``index``.
    The others are computed outside the trunk, and ``index`` numbers the distinct values.
    """

    carried: bool
    index: int


@dataclass(frozen=True)
class BlockCall:
    """How the model calls one block of a trunk.

    ``inputs`` is the ``(args, kwargs)`` PyTree of the call and ``outputs`` its result,
    with arrays given by the shapes that the block itself sees. ``in_axes`` and
    ``out_axes`` hold ``0`` for each array under the outer ``vmap``, if any, and ``None``
    otherwise. ``overrides`` lists configuration that the model changes before the call,
    such as ``inference`` flags.
    """

    path: str
    inputs: Any
    outputs: Any
    sources: tuple[SlotSource, ...]
    in_axes: tuple[int | None, ...]
    out_axes: tuple[int | None, ...]
    overrides: tuple[tuple[str, Any], ...]

    @property
    def carried(self) -> frozenset[int]:
        """Positions of the outputs of the previous block that this one takes."""
        return frozenset(source.index for source in self.sources if source.carried)


@dataclass(frozen=True)
class Trunk:
    """A tuple of blocks where each one only consumes the output of the previous one.

    It holds for the batches and model dtypes with the same :func:`trace_signature`.
    ``shared_bytes`` is the size of the distinct values that blocks receive from outside
    the trunk, and ``carried_bytes`` of the largest set passed between two blocks.
    """

    path: str
    signature: Hashable
    calls: tuple[BlockCall, ...]
    shared_bytes: int
    carried_bytes: int

    @property
    def block_paths(self) -> tuple[str, ...]:
        return tuple(call.path for call in self.calls)


@dataclass(frozen=True)
class TracedTopology:
    """Structure of a model, keyed by paths that ignore activation wrappers.

    ``stacks`` lists the block paths of each tuple of modules that holds targeted weights.
    If ``traced``, every targeted weight is in a block of ``trunks``, in ``deq_paths`` or in
    ``windowed_paths``. ``shared_groups`` lists the weights that always receive the same
    input vectors. ``macs_per_example`` counts multiply-accumulate operations of each
    executed weight, in execution order, for the whole batch if the model is not called
    under ``jax.vmap``. Without a trace, these are empty.
    """

    traced: bool
    stacks: tuple[tuple[str, ...], ...]
    shared_groups: tuple[tuple[str, ...], ...]
    bridges: tuple[ScaleBridge, ...]
    trunks: tuple[Trunk, ...]
    windowed_paths: tuple[str, ...]
    deq_paths: tuple[str, ...]
    state_index_paths: tuple[str, ...]
    macs_per_example: Mapping[str, float]
    filter_dimensions: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    transpose_phase_support: Mapping[str, tuple[tuple[int, ...], ...]] = field(
        default_factory=dict
    )

    def common_inputs(self, other: TracedTopology) -> TracedTopology:
        """Keep input sharing and scale bridges proved on both batch signatures."""
        leaders = {path: group[0] for group in other.shared_groups for path in group}
        groups = []
        for group in self.shared_groups:
            parts: dict[str, list[str]] = defaultdict(list)
            for path in group:
                if path in leaders:
                    parts[leaders[path]].append(path)
            groups.extend(tuple(g) for g in parts.values() if len(g) > 1)

        supported = set(other.bridges)
        bridges = tuple(
            bridge
            if bridge.skip_reason or bridge in supported
            else replace(bridge, skip_reason="batch_dependent_bridge")
            for bridge in self.bridges
        )
        return replace(self, shared_groups=tuple(groups), bridges=bridges)

    def report(
        self,
        *,
        embedding_methods: Mapping[str, tuple[str, str]] | None = None,
        weight_site_count: int,
        activation_site_count: int,
        unselected_weights: Mapping[str, str],
    ) -> PTQTopologyReport:
        """Return the public form of this analysis."""
        trunks = tuple(trunk.block_paths for trunk in self.trunks)
        return PTQTopologyReport(
            traced=self.traced,
            shared_groups=self.shared_groups,
            bridges=tuple(bridge.entry() for bridge in self.bridges),
            sequential_trunks=trunks if self.traced else self.stacks,
            windowed_paths=self.windowed_paths,
            deq_paths=self.deq_paths,
            state_index_paths=self.state_index_paths,
            weight_site_count=weight_site_count,
            activation_site_count=activation_site_count,
            unselected_weights=unselected_weights,
            filter_dimensions=self.filter_dimensions,
            transpose_phase_support=self.transpose_phase_support,
            embedding_methods=embedding_methods or {},
        )


# --- Modules of interest ----------------------------------------------------------


@dataclass(frozen=True)
class _NormAdapter:
    """Parameters applied last by a norm, and its channel axis."""

    scale_attr: str
    bias_attr: str | None
    channel_axis: int


_NORM_ADAPTERS: dict[type, _NormAdapter] = {
    eqx.nn.LayerNorm: _NormAdapter("weight", "bias", -1),
    eqx.nn.RMSNorm: _NormAdapter("weight", "bias", -1),
    eqx.nn.GroupNorm: _NormAdapter("weight", "bias", 0),
    LayerNorm2d: _NormAdapter("weight", "bias", 0),
    RMSNorm2d: _NormAdapter("weight", None, 0),
    SimpleNorm: _NormAdapter("weight", None, -1),
    SimpleNorm2d: _NormAdapter("weight", None, 0),
    RMSNormGated: _NormAdapter("w", None, -1),
}


def _norm_adapter(node: Any) -> _NormAdapter | None:
    """Return the adapter of *node*, or ``None`` if its output has no per-channel scale."""
    for norm, adapter in _NORM_ADAPTERS.items():
        # A subclass with its own ``__call__`` may transform the scaled values again.
        if isinstance(node, norm) and type(node).__call__ is norm.__call__:
            break
    else:
        return None
    if isinstance(node, eqx.nn.GroupNorm) and node.groups != node.channels:
        return None
    scale = getattr(node, adapter.scale_attr)
    return None if scale is not None and scale.ndim != 1 else adapter


@dataclass(frozen=True)
class Projection:
    """A linear or convolution layer, called through the module at ``path``.

    The two paths differ where a wrapper clamps the values around the layer.
    """

    path: str
    layer_path: str
    layer: Any
    input_bounds: tuple[float, float]
    output_bounds: tuple[float, float]

    @property
    def weight_path(self) -> str:
        return f"{self.layer_path}.weight" if self.layer_path else "weight"

    @property
    def input_kind(self) -> tuple[Any, ...]:
        """Settings that decide which vectors the weight sees, given one input."""
        if isinstance(self.layer, eqx.nn.Linear):
            return (self.input_bounds,)
        conv = self.layer
        return (
            self.input_bounds,
            PatchLayout.of(conv),
            conv.groups,
            conv.padding_mode,
        )

    @property
    def fan_in(self) -> int:
        """Number of inputs that each output value is computed from."""
        if isinstance(self.layer, eqx.nn.Linear):
            return self.layer.in_features
        conv = self.layer
        return filter_fan_in(conv)

    @property
    def is_stacked(self) -> bool:
        """Whether the weight has extra leading axes, for a scan or an ensemble."""
        conv = isinstance(self.layer, CONV_TYPES)
        ndim = 2 + (self.layer.num_spatial_dims if conv else 0)
        return len(logical_weight_shape(self.layer.weight)) != ndim

    @property
    def is_quantized(self) -> bool:
        weight = self.layer.weight
        return is_quantized_weight(weight) or is_fixed_code_weight(weight)

    @property
    def accepts_shift(self) -> bool:
        """Whether its bias can absorb a constant that is added to its inputs."""
        if self.layer.bias is None:
            return False
        if isinstance(self.layer, eqx.nn.Linear):
            return True
        # The zeros around an image, or between its pixels, would not receive the constant.
        layout = PatchLayout.of(self.layer)
        if max(layout.input_dilation) > 1:
            return False
        is_padded = isinstance(layout.padding, str) or any(map(any, layout.padding))
        return self.layer.padding_mode != "ZEROS" or not is_padded


_UNBOUNDED = (-math.inf, math.inf)


@dataclass
class _Survey:
    """The model without activation wrappers, and the paths of what is analyzed in it."""

    model: Any
    activation_quantized: set[str]
    value_quantized_attention: list[str]
    projections: dict[str, Projection]
    norms: dict[str, tuple[Any, _NormAdapter]]
    stacks: dict[str, tuple[str, ...]]
    declared_bridges: dict[str, QuantScaleBridges]
    deq_blocks: list[str]
    peft_wrappers: list[str]
    state_indices: list[str]

    @property
    def weight_projections(self) -> dict[str, Projection]:
        """The projections by logical weight path."""
        return {p.weight_path: p for p in self.projections.values()}


def _is_projection(node: Any) -> bool:
    # A subclass with its own ``__call__`` may transform the weight or the input.
    if isinstance(node, eqx.nn.Linear):
        return type(node).__call__ is eqx.nn.Linear.__call__ and "scalar" not in (
            node.in_features,
            node.out_features,
        )
    return any(
        isinstance(node, conv) and type(node).__call__ is conv.__call__
        for conv in CONV_TYPES
    )


def _peft_layer_path(path: Path, wrapper: Any) -> Path:
    """Return the path of the layer that ``_unwrap_layer`` finds in *wrapper*."""
    layer = _unwrap_layer(wrapper)
    while wrapper is not layer:
        attribute = "base" if hasattr(wrapper, "base") else "layer"
        path, wrapper = (*path, attribute), getattr(wrapper, attribute)
    return path


def _declared_bridges_of(node: Any) -> QuantScaleBridges:
    """Return the bridges that the class of *node* declares for its own forward pass."""
    hook, classes = "_quant_scale_bridges", type(node).__mro__
    owner = next((cls for cls in classes if hook in vars(cls)), None)
    if owner is None:
        return ()
    # A subclass that overrides a method may use the projections in another way.
    overrides = {
        name
        for cls in classes[: classes.index(owner)]
        for name in vars(cls)
        if name == "__call__" or not name.startswith("__")
    }
    if any(inspect.isfunction(getattr(owner, name, None)) for name in overrides):
        return ()
    return getattr(node, hook)()


def survey_model(model: Any) -> _Survey:
    model, stashed = detach_act_quant(model)
    wrapped = {path_to_str(e.path) for e in stashed if e.attention is None}
    # Such quantizers act between a value projection and the output projection.
    value_quantized = [
        path_to_str(e.path[:-1])
        for e in stashed
        if _quantizes_attended_values(e.attention)
    ]
    found = _Survey(model, wrapped, value_quantized, {}, {}, {}, {}, [], [], [])

    def _add_projection(
        path: Path, layer_path: Path, layer: Any, clamp: Any = None
    ) -> None:
        def _bound(name: str, default: float) -> float:
            return float(getattr(clamp, name, default))

        name = path_to_str(path)
        found.projections[name] = Projection(
            name,
            path_to_str(layer_path),
            layer,
            (_bound("input_min", -math.inf), _bound("input_max", math.inf)),
            (_bound("output_min", -math.inf), _bound("output_max", math.inf)),
        )

    def _walk(path: Path, node: Any, *, in_deq: bool) -> None:
        name = path_to_str(path)
        if isinstance(node, eqx.nn.StateIndex):
            found.state_indices.append(name)
            return
        if is_quantized_weight(node) or is_activation_quantizer(node):
            return
        # Its layers only exist as it reads them from each other, which a marker or probe
        # around one of them would break.
        if isinstance(node, eqx.nn.Shared):
            return
        if _is_projection(node):
            _add_projection(path, path, node)
            return
        clamped = getattr(type(node), "_act_quant_target_attr", None)
        if clamped is not None and _is_projection(getattr(node, clamped)):
            _add_projection(path, (*path, clamped), getattr(node, clamped), clamp=node)
            return
        if is_peft_wrapper(node):
            found.peft_wrappers.append(name)
            if _is_projection(layer := _unwrap_layer(node)):
                _add_projection(path, _peft_layer_path(path, node), layer)
                return
        if adapter := _norm_adapter(node):
            found.norms[name] = (node, adapter)
            return
        if isinstance(node, DEQBlock):
            found.deq_blocks.append(name)
            in_deq = True
        if bridges := _declared_bridges_of(node):
            found.declared_bridges[name] = bridges
        children, _ = children_with_path(node)
        if (
            isinstance(node, (tuple, list))
            and not in_deq
            and all(
                isinstance(child, eqx.Module) and not _is_projection(child)
                for child in node
            )
        ):
            found.stacks[name] = tuple(
                path_to_str((*path, index)) for index in range(len(node))
            )
        for key_path, child in children:
            _walk((*path, *key_path_to_path(key_path)), child, in_deq=in_deq)

    _walk((), model, in_deq=False)
    return found


def weight_projections(model: Any) -> dict[str, Projection]:
    """Return the projections of *model*, by logical weight path."""
    return survey_model(model).weight_projections


def unsupported_reason(projection: Projection | None) -> str | None:
    """Return why the inputs of a weight have no second-order statistics, if so.

    Pass ``None`` for a weight that belongs to no projection of :func:`weight_projections`.
    Those inside of ``eqx.nn.Shared`` modules are never listed there.
    """
    if projection is None:
        return "unsupported_layer"
    if projection.is_stacked:
        return "stacked_weight"
    if isinstance(projection.layer, CONV_TYPES):
        if projection.layer.groups != 1:
            return "grouped_conv"
        if projection.layer.padding_mode != "ZEROS":
            return "non_zero_padding_conv"
    return None


def _as_float_model[M](model: M) -> M:
    """Replace quantized weights by the shapes of the weights they stand for.

    An abstract trace needs no values, and the float model has the same topology
    without the operations that dequantize its weights.
    """

    def _is_weight(node: Any) -> bool:
        return is_quantized_weight(node) or is_fixed_code_weight(node)

    def _to_struct(node: Any) -> Any:
        if not _is_weight(node):
            return node
        weight = node.base if is_fixed_code_weight(node) else node
        return jax.ShapeDtypeStruct(
            logical_weight_shape(weight), logical_weight_dtype(weight)
        )

    return jax.tree.map(_to_struct, model, is_leaf=_is_weight)


# --- Shared inputs and cost ---------------------------------------------------------


class _MaskProbe(eqx.Module):
    """Mark the correspondence of rows to masks, invisible on a bare projection."""

    _is_calibration_probe: ClassVar[bool] = True
    path: str = eqx.field(static=True)

    def __call__(self, x: jax.Array, *, valid_mask: Any = None) -> jax.Array:
        if valid_mask is not None:
            marker = MarkedModule(eqx.nn.Identity(), self.path + ".valid_mask")
            marker((x, jnp.asarray(valid_mask, dtype=bool)))
        return x


class _TracedProjection(ActQuantized):
    """Keep attributes visible so the trace still detects direct parameter reads."""

    _is_batched_dispatch: ClassVar[bool] = True

    @property
    def __class__(self) -> type:
        return self.layer.__class__

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "layer"), name)


def _masked_input(graph: Graph, window: Window) -> tuple[Any, ...]:
    x, mask = map(graph.unmarked, window.inputs)
    shape = graph.avals[mask].shape
    # Repeated valid[:, None] expressions create distinct, equivalent views.
    if mask in graph.producers:
        op, _ = graph.producers[mask]
        if (
            op.name == "broadcast_in_dim"
            and graph.avals[op.inputs[0]].size == graph.avals[mask].size
        ):
            mask = graph.unmarked(op.inputs[0])
    entry = window.entry
    axes = tuple(dims for _, dims in entry.params["batching_levels"])
    return x, mask, shape, axes, entry.branches


def _input_axis(entry: Op, projection: Projection) -> int:
    """Return the channel axis of the input recorded by the *entry* marker."""
    x = jax.tree.leaves(eqx.filter(entry.params["call"].inputs, is_array))[0]
    axis = x.ndim - 1
    if isinstance(projection.layer, CONV_TYPES):
        axis -= projection.layer.num_spatial_dims
    return batched_axis(entry, axis)


def _input_vectors(
    graph: Graph, projection: Projection, window: Window
) -> tuple[Any, ...]:
    """Identify the vectors that one call of *projection* contracts with its weight."""
    node, axis = window.entry.inputs[0], _input_axis(window.entry, projection)
    positions = None
    if isinstance(projection.layer, eqx.nn.Linear):
        node, axis = graph.origin(node, axis)
    else:
        # The order of positions, and which of them vmap maps, decides the patches.
        positions = batch_axis_levels(window.entry)
    return (node, axis, positions, window.entry.branches, *projection.input_kind)


def _shared_groups(
    graph: Graph, projections: Collection[Projection]
) -> tuple[tuple[str, ...], ...]:
    groups: dict[frozenset[Any], list[str]] = {}
    for projection in projections:
        # A tied projection, scan or broadcast can repeat just part of a batch.
        # The same distinct vectors do not then imply the same moments or counts.
        counts: Counter[tuple[Any, ...]] = Counter()
        for window in graph.windows[projection.path]:
            x = graph.avals[window.entry.inputs[0]]
            counts[_input_vectors(graph, projection, window)] += (
                x.size * window.entry.repeats
            )
        for window in graph.windows.get(projection.path + ".valid_mask", ()):
            counts[_masked_input(graph, window)] += window.entry.repeats
        groups.setdefault(frozenset(counts.items()), []).append(projection.weight_path)
    return tuple(tuple(paths) for paths in groups.values() if len(paths) > 1)


def _macs_per_example(
    graph: Graph, projections: Collection[Projection]
) -> dict[str, float]:
    windows = {p.weight_path: graph.windows[p.path] for p in projections}
    # A vmap that surrounds every projection call is the one over examples.
    outermost = [
        window.entry.params["batching_levels"][-1:]
        for calls in windows.values()
        for window in calls
    ]
    batch_size = 1
    if outermost and all(outermost):
        [(axis_data, _)] = outermost[0]
        if all(level[0][0] is axis_data for level in outermost):
            batch_size = axis_data.size

    def _num_macs(projection: Projection, call: Window) -> int:
        node, macs_per_value = call.exit.inputs[0], projection.fan_in
        layer = projection.layer
        if isinstance(layer, eqx.nn.ConvTranspose):
            # The zeros between its inputs cost nothing, so count from the input side.
            node = call.entry.inputs[0]
            macs_per_value = (
                layer.out_channels // layer.groups * math.prod(layer.kernel_size)
            )
        return graph.avals[node].size * call.entry.repeats * macs_per_value

    return {
        p.weight_path: sum(_num_macs(p, call) for call in windows[p.weight_path])
        / batch_size
        for p in projections
    }


# --- Scale bridges --------------------------------------------------------------------


@dataclass
class _ChannelFlow:
    """Projection calls reached by the output channels of a norm.

    ``scaled_ops`` are the operations that scale the channels on the way.
    """

    calls: dict[str, set[int]] = field(default_factory=dict)
    scaled_ops: set[int] = field(default_factory=set)
    only_projections: bool = True
    only_views: bool = True


def _follow_channels(
    trace: MarkedTrace, survey: _Survey, start: int, axis: int, flow: _ChannelFlow
) -> None:
    """Follow every use of the channels along *axis* of the value *start*."""
    graph = trace.graph
    pending = [(start, axis)]
    while pending:
        node, axis = pending.pop()
        if node in graph.outputs:
            flow.only_projections = False
        for index, position in graph.consumers.get(node, ()):
            op = graph.ops[index]
            call = op.params.get("call")
            if call is not None and not op.params["is_exit"]:
                projection = survey.projections.get(call.path)
                if projection is not None:
                    if position == 0 and axis == _input_axis(op, projection):
                        flow.calls.setdefault(call.path, set()).add(index)
                    else:
                        flow.only_projections = False
                    continue
            next_axes = [
                (output, next_axis)
                for output in range(len(op.outputs))
                if (next_axis := _next_axis(graph, op, output, position, axis))
                is not None
            ]
            if not next_axes or index in flow.scaled_ops:
                flow.only_projections = False
                continue
            if op.name in _SCALING_OPS:
                flow.only_views = False
                # The product of two values that both carry the channels scales twice.
                flow.scaled_ops.add(index)
            pending += [(op.outputs[output], a) for output, a in next_axes]


# Operations that commute with a positive scale per channel, but not with a shift, and
# the operands that may carry the channels.
_SCALING_OPS = {"mul": (0, 1), "div": (0,)}


def _next_axis(
    graph: Graph, op: Op, output: int, position: int, axis: int
) -> int | None:
    """Return the axis of an output of *op* that indexes the channels of an operand."""
    view = graph.rearranged_axes(op, output)
    if view is not None and view[0] == position and axis in view[1]:
        return view[1].index(axis)
    if position in _SCALING_OPS.get(op.name, ()):
        return axis
    if op.name == "slice":
        # Dropping tokens is harmless, but dropping channels is not.
        before, after = graph.avals[op.inputs[0]], graph.avals[op.outputs[0]]
        return axis if before.shape[axis] == after.shape[axis] else None
    return None


def _norm_bridges(trace: MarkedTrace, survey: _Survey) -> Iterator[ScaleBridge]:
    """Yield the bridge of each norm whose output reaches a projection, in call order."""
    graph = trace.graph
    norms = [path for path in graph.windows if path in survey.norms]
    for path in sorted(norms, key=lambda path: graph.windows[path][0].start):
        norm, adapter = survey.norms[path]
        flow = _ChannelFlow()
        for window in graph.windows[path]:
            mark = window.exit
            output = jax.tree.leaves(window.call.outputs)[0]
            axis = batched_axis(mark, adapter.channel_axis % output.ndim)
            _follow_channels(trace, survey, mark.outputs[0], axis, flow)
        if not flow.calls:
            continue

        downstream = [
            survey.projections[name]
            for name in sorted(flow.calls, key=lambda name: min(flow.calls[name]))
        ]
        attributes = [
            attribute
            for attribute in (adapter.scale_attr, adapter.bias_attr)
            if attribute is not None
        ]
        bias = getattr(norm, adapter.bias_attr) if adapter.bias_attr else None
        if getattr(norm, adapter.scale_attr) is None:
            reason = "weightless_norm"
        elif not flow.only_projections:
            reason = "open_consumer_fanout"
        elif any(
            {window.start for window in graph.windows[projection.path]}
            != flow.calls[projection.path]
            for projection in downstream
        ):
            reason = "other_downstream_input"
        elif any(
            _is_read_elsewhere(trace, path, f"{path}.{attribute}")
            for attribute in attributes
        ) or any(_is_read_elsewhere(trace, p.path, p.weight_path) for p in downstream):
            reason = "parameter_read_elsewhere"
        else:
            reason = None
        yield ScaleBridge(
            upstream_path=path,
            downstream_paths=tuple(p.layer_path for p in downstream),
            scale_attr=adapter.scale_attr,
            bias_attr=adapter.bias_attr,
            rows=None,
            allow_shift=bias is not None
            and flow.only_views
            and all(
                p.accepts_shift
                and not _is_read_elsewhere(trace, p.path, f"{p.layer_path}.bias")
                for p in downstream
            ),
            skip_reason=reason,
        )


def _is_read_elsewhere(trace: MarkedTrace, module_path: str, name: str) -> bool:
    """Return whether the model uses parameter *name* other than by calling its module."""
    node = trace.parameters.get(name)
    windows = trace.graph.windows.get(module_path, ())
    return node is not None and trace.graph.read_outside(node, windows)


def _declared_bridges(
    survey: _Survey, trace: MarkedTrace | None = None
) -> Iterator[ScaleBridge]:
    """Yield the bridges that modules declare between their own projections.

    A module only vouches for its own forward pass, so *trace* is needed to see whether the
    model uses the projections elsewhere. Those replaced by another kind of layer have no
    bridge.
    """
    for parent, declarations in survey.declared_bridges.items():
        prefix = f"{parent}." if parent else ""
        for upstream, downstream, rows in declarations:
            names = [prefix + name for name in (upstream, *downstream)]
            if not survey.projections.keys() >= set(names):
                continue
            first, *rest = (survey.projections[name].layer_path for name in names)
            parameters = [f"{path}.weight" for path in (first, *rest)]
            is_shared = trace is not None and any(
                _is_read_elsewhere(trace, parent, name)
                for name in (*parameters, f"{first}.bias")
            )
            yield ScaleBridge(
                upstream_path=first,
                downstream_paths=tuple(rest),
                scale_attr="weight",
                bias_attr="bias",
                rows=rows,
                allow_shift=False,
                skip_reason="parameter_read_elsewhere" if is_shared else None,
            )


def _endpoint_problem(
    bridge: ScaleBridge, survey: _Survey, weight_paths: Collection[str]
) -> str | None:
    """Return why the modules at the ends of *bridge* cannot be rescaled, if so."""
    layers = {p.layer_path: p for p in survey.projections.values()}
    # The upstream module may be a norm instead.
    upstream = [layers[p] for p in (bridge.upstream_path,) if p in layers]
    downstream = [layers[path] for path in bridge.downstream_paths]
    ends = [*upstream, *downstream]
    if any(
        is_inside(path, survey.peft_wrappers)
        for path in (bridge.upstream_path, *bridge.downstream_paths)
    ):
        return "peft_wrapped"
    if any(
        p.is_quantized or p.path in survey.activation_quantized for p in ends
    ) or any(is_inside(p.path, survey.value_quantized_attention) for p in upstream):
        return "already_quantized"
    if any(p.input_bounds != _UNBOUNDED for p in downstream) or any(
        p.output_bounds != _UNBOUNDED for p in upstream
    ):
        return "finite_clippable_bounds"
    if any(isinstance(p.layer, CONV_TYPES) and p.layer.groups != 1 for p in downstream):
        return "grouped_conv"
    if any(p.is_stacked for p in ends):
        return "stacked_weight"
    if any(p.weight_path not in weight_paths for p in downstream):
        return "untargeted_downstream"
    return None


def with_endpoint_checks(
    bridge: ScaleBridge, survey: _Survey, weight_paths: Collection[str]
) -> ScaleBridge:
    """Skip *bridge* if the modules at its ends cannot be rescaled."""
    is_wrapped = bridge.upstream_path in survey.activation_quantized
    problem = _endpoint_problem(bridge, survey, weight_paths)
    # A wrapper uses its layer in ways of its own, which explains what the trace found.
    if problem != "peft_wrapped":
        problem = bridge.skip_reason or problem
    return replace(
        bridge,
        skip_reason=problem,
        physical_path=f"{bridge.upstream_path}.layer" if is_wrapped else None,
    )


# --- Trunks -----------------------------------------------------------------------------


class _NotStreamable(Exception):
    """A block stack cannot run one block at a time, for the reason given."""


def _nbytes(aval: Any) -> int:
    if jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key):
        aval = jax.eval_shape(jax.random.key_data, aval)
    return aval.size * aval.dtype.itemsize


def _batch_axes(mark: Op, num_operands: int) -> tuple[int | None, ...]:
    """Return the axis of each operand of *mark* that the only ``vmap`` around it maps."""
    vmaps = [level for level in mark.params["batching_levels"] if _any_mapped(level[1])]
    if len(vmaps) > 1:
        raise _NotStreamable("it runs under nested jax.vmap")
    if not vmaps:
        return (None,) * num_operands
    [(axis_data, axes)] = vmaps
    # JAX stands a bare object in for the name of an unnamed axis.
    if type(axis_data.name) is not object:
        raise _NotStreamable(f"the vmap axis {axis_data.name!r} may link its examples")
    return axes[:num_operands]


def _any_mapped(axes: Collection[int | None]) -> bool:
    return any(axis is not None for axis in axes)


def _leading(axes: Collection[int | None]) -> tuple[int | None, ...]:
    """Return the axes of values that are stored with the batch axis in front."""
    return tuple(None if axis is None else 0 for axis in axes)


def _reads_outside_values(graph: Graph, window: Window) -> bool:
    """Return whether a call uses traced values other than its arguments and parameters."""
    known = {*window.entry.outputs, *window.parameters}
    inputs = set(graph.inputs)
    for op in graph.ops[window.start + 1 : window.stop + 1]:
        if any(
            node not in known and (node in graph.producers or node in inputs)
            for node in op.inputs
        ):
            return True
        known.update(op.outputs)
    return False


def _config_overrides(block: Any, call: ModuleCall) -> tuple[tuple[str, Any], ...]:
    """List the settings of *block* that the model changed before *call*."""

    def _flatten(config: Any) -> Any:
        return jtu.tree_flatten_with_path(config, is_leaf=lambda leaf: leaf is None)

    before, treedef = _flatten(eqx.partition(block, _is_array_or_struct)[1])

    def is_probe(node: Any) -> bool:
        return isinstance(node, _TracedProjection)

    called = jax.tree.map(
        lambda node: node.layer if is_probe(node) else node,
        call.config,
        is_leaf=is_probe,
    )
    after, called_treedef = _flatten(called)
    if treedef != called_treedef:
        raise _NotStreamable("the model changes the structure of a block")
    return tuple(
        (logical_path(block, key_path), new)
        for (key_path, old), (_, new) in zip(before, after, strict=True)
        if new is not old and (type(new) is not type(old) or new != old)
    )


def _is_array_or_struct(leaf: Any) -> bool:
    return isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct))


def array_dtypes(model: Any) -> tuple[jnp.dtype, ...]:
    """Return the dtype in which *model* computes with each of its arrays."""
    return tuple(
        leaf.dtype
        for leaf in jax.tree.leaves(_as_float_model(model))
        if _is_array_or_struct(leaf)
    )


def trace_signature(dtypes: tuple[jnp.dtype, ...], batch: Any) -> Hashable:
    """Return what decides how ``fn(model, *batch)`` is traced, for one model structure.

    *dtypes* are the :func:`array_dtypes` of the model.
    """
    leaves, treedef = jax.tree.flatten(to_structs(batch))
    return dtypes, treedef, tuple(leaves)


def _build_trunk(
    trace: MarkedTrace,
    model: Any,
    path: str,
    block_paths: tuple[str, ...],
    signature: Hashable,
) -> Trunk:
    """Describe how to run the blocks at *block_paths* one by one.

    Raises:
        _NotStreamable: If a block depends on anything but constants of the trunk and
            the output of the previous block.
    """
    graph = trace.graph
    windows: list[Window] = []
    for block_path in block_paths:
        calls = graph.windows.get(block_path, ())
        if len(calls) != 1 or calls[0].entry.in_control_flow:
            raise _NotStreamable(f"{block_path!r} does not run exactly once")
        windows += calls

    trunk_values = graph.descendants(
        {node for window in windows for node in window.exit.outputs}
    )
    # A value that vmap maps along two axes is stored twice.
    shared: dict[tuple[int, int | None], int] = {}
    carried_bytes = 0
    previous: list[tuple[int, int | None]] = []
    block_calls = []
    blocks = node_at(model, path)
    for block, window in zip(blocks, windows, strict=True):
        call = window.call
        names = [f"{call.path}.{name}" for name in named_arrays(block)]
        if window.parameters != tuple(trace.parameters[name] for name in names):
            raise _NotStreamable("the model changes the parameters of a block")
        if _reads_outside_values(graph, window):
            raise _NotStreamable("a block uses values that are not among its arguments")
        axes = _batch_axes(window.entry, len(window.entry.inputs))
        if _any_mapped(axes[call.num_inputs :]):
            raise _NotStreamable("the parameters of a block are batched")
        in_axes = axes[: call.num_inputs]
        out_axes = _batch_axes(window.exit, len(window.exit.inputs))

        sources = []
        carried = set()
        for value in zip(window.inputs, in_axes, strict=True):
            node, _ = value
            if value in previous:
                carried.add(node)
                sources.append(SlotSource(True, previous.index(value)))
            elif node in trunk_values:
                raise _NotStreamable(
                    "the model transforms the output of a block before the next one"
                )
            else:
                index = shared.setdefault(value, len(shared))
                sources.append(SlotSource(False, index))
        if previous and not carried:
            raise _NotStreamable("its blocks do not follow each other")
        carried_bytes = max(
            carried_bytes, sum(_nbytes(graph.avals[node]) for node in carried)
        )
        previous = list(zip(window.exit.outputs, out_axes, strict=True))
        block_calls.append(
            BlockCall(
                path=call.path,
                inputs=call.inputs,
                outputs=call.outputs,
                sources=tuple(sources),
                in_axes=_leading(in_axes),
                out_axes=_leading(out_axes),
                overrides=_config_overrides(block, call),
            )
        )
    shared_bytes = sum(_nbytes(graph.avals[node]) for node, _ in shared)
    return Trunk(path, signature, tuple(block_calls), shared_bytes, carried_bytes)


def trace_trunk(
    model: eqx.Module, fn: Callable[..., Any], batch: Any, path: str
) -> Trunk:
    """Describe how ``fn(model, *batch)`` runs the block stack at *path*.

    Raises:
        ValueError: If the blocks cannot run one by one on this batch.
    """
    model = _as_float_model(model)
    blocks = node_at(model, path)
    block_paths = tuple(f"{path}.{index}" for index in range(len(blocks)))
    trace = trace_marked(model, fn, batch, paths=block_paths)
    try:
        signature = trace_signature(array_dtypes(model), batch)
        return _build_trunk(trace, model, path, block_paths, signature)
    except _NotStreamable as exc:
        raise ValueError(f"Cannot run {path!r} block by block: {exc}.") from None


def _select_trunks(
    trace: MarkedTrace,
    model: Any,
    survey: _Survey,
    weight_paths: Collection[str],
    signature: Hashable,
) -> tuple[Trunk, ...]:
    """Return disjoint trunks that hold targeted weights, in execution order.

    Blocks may hold stacks of their own. The inner ones are smaller units, and win if
    they hold most of the targeted weights. Stacks whose blocks are little more than one
    projection, such as convolutional stems, are not worth a forward pass of their own.
    """
    graph = trace.graph
    projections = list(survey.projections.values())
    sizes = {
        p.weight_path: math.prod(logical_weight_shape(p.layer.weight))
        for p in projections
        if p.weight_path in weight_paths
    }

    def _targeted_size(path: str) -> int:
        return sum(size for name, size in sizes.items() if is_inside(name, (path,)))

    def _is_candidate(path: str, block_paths: Collection[str]) -> bool:
        inner = [p for p in projections if is_inside(p.path, (path,))]
        blocks = [w for block in block_paths for w in graph.windows.get(block, ())]
        return (
            len(inner) >= 2 * len(block_paths)
            and not any(is_inside(deq, (path,)) for deq in survey.deq_blocks)
            # The model may also call the layers of a block directly.
            and all(
                any(block.contains(window.start) for block in blocks)
                for projection in inner
                for window in graph.windows.get(projection.path, ())
            )
        )

    chosen: dict[str, Trunk] = {}
    for path in sorted(survey.stacks, key=lambda p: len(str_to_path(p)), reverse=True):
        block_paths = survey.stacks[path]
        nested = [inner for inner in chosen if is_inside(inner, (path,))]
        if 2 * sum(map(_targeted_size, nested)) >= _targeted_size(path):
            continue
        if not _is_candidate(path, block_paths):
            continue
        try:
            trunk = _build_trunk(trace, model, path, block_paths, signature)
        except _NotStreamable:
            continue
        for inner in nested:
            del chosen[inner]
        chosen[path] = trunk
    return tuple(
        sorted(chosen.values(), key=lambda t: graph.windows[t.calls[0].path][0].start)
    )


# --- Entry points -------------------------------------------------------------------------


def static_topology(
    model: eqx.Module, *, weight_paths: Collection[str]
) -> TracedTopology:
    """Analyze *model* without a forward pass.

    Only the bridges that modules declare themselves are known then, and not whether the
    model also uses their parameters elsewhere.
    """
    return _static_topology(survey_model(model), weight_paths)


def _static_topology(survey: _Survey, weight_paths: Collection[str]) -> TracedTopology:
    return TracedTopology(
        traced=False,
        stacks=tuple(
            block_paths
            for path, block_paths in survey.stacks.items()
            if any(is_inside(weight, (path,)) for weight in weight_paths)
        ),
        shared_groups=(),
        bridges=tuple(
            with_endpoint_checks(bridge, survey, weight_paths)
            for bridge in _declared_bridges(survey)
        ),
        trunks=(),
        windowed_paths=(),
        deq_paths=tuple(p for p in weight_paths if is_inside(p, survey.deq_blocks)),
        state_index_paths=tuple(survey.state_indices),
        macs_per_example={},
        transpose_phase_support={
            p.weight_path: _phase_support(p.layer)
            for p in survey.projections.values()
            if isinstance(p.layer, eqx.nn.ConvTranspose)
        },
        filter_dimensions={
            projection.weight_path: (projection.layer.in_channels, projection.fan_in)
            for projection in survey.projections.values()
            if isinstance(projection.layer, CONV_TYPES)
        },
    )


def _phase_support(layer: eqx.nn.ConvTranspose) -> tuple[tuple[int, ...], ...]:
    """Interior spatial taps per output residue, factored by axis.

    Multiply the selected counts by channels per group. Boundaries may remove
    taps. A phase with few taps says nothing about pooled Gram matrix rank.
    """
    axes = []
    for kernel, stride, dilation, (low, _) in zip(
        layer.kernel_size,
        layer.stride,
        layer.dilation,
        layer._padding_transpose(),
        strict=True,
    ):
        counts = [0] * stride
        for tap in range(kernel):
            counts[(low - tap * dilation) % stride] += 1
        axes.append(tuple(counts))
    return tuple(axes)


def trace_topology(
    model: eqx.Module,
    fn: Callable[..., Any],
    sample_batch: Any,
    *,
    weight_paths: Collection[str],
) -> TracedTopology:
    """Analyze one abstract ``fn(model, *sample_batch)``, without running the model.

    Activation quantizers are not part of the traced function, but a scale bridge that
    would change what they see is skipped. *weight_paths* are the targeted weights, by
    logical path. Anything the trace does not prove safe is left out or marked as skipped:
    a scale bridge needs every use of the norm output to be a targeted projection, and a
    trunk needs each block to receive the previous output unchanged.
    """
    survey = survey_model(model)
    static = _static_topology(survey, weight_paths)
    float_model = _as_float_model(survey.model)
    block_paths = [path for paths in survey.stacks.values() for path in paths]

    weights = set(weight_paths)

    def mark_masks(marked: MarkedModule) -> eqx.Module:
        path = marked.path
        # Validity is sent to activation probes only, never to a bare Linear.
        if (
            path in survey.projections
            and survey.projections[path].weight_path in weights
        ):
            return _TracedProjection(marked, _MaskProbe(path))
        return marked

    trace = trace_marked(
        float_model,
        fn,
        sample_batch,
        decorate=mark_masks if len(weights) > 1 else None,
        paths={
            *survey.projections,
            *survey.norms,
            *survey.declared_bridges,
            *block_paths,
        },
    )
    windows = trace.graph.windows
    executed = [p for p in survey.projections.values() if p.path in windows]
    targeted = [
        projection
        for projection in sorted(executed, key=lambda p: windows[p.path][0].start)
        if projection.weight_path in weights
    ]
    # Running blocks separately would lose the updates of stateful layers.
    trunks: tuple[Trunk, ...] = ()
    if not survey.state_indices:
        signature = trace_signature(array_dtypes(float_model), sample_batch)
        trunks = _select_trunks(trace, float_model, survey, weight_paths, signature)
    streamed = [path for trunk in trunks for path in trunk.block_paths]
    bridges = (*_norm_bridges(trace, survey), *_declared_bridges(survey, trace))
    return replace(
        static,
        traced=True,
        shared_groups=_shared_groups(trace.graph, targeted),
        bridges=tuple(
            with_endpoint_checks(bridge, survey, weight_paths) for bridge in bridges
        ),
        trunks=trunks,
        windowed_paths=tuple(
            path
            for path in weight_paths
            if not is_inside(path, streamed) and path not in static.deq_paths
        ),
        macs_per_example=_macs_per_example(trace.graph, targeted),
    )


__all__ = [
    "BlockCall",
    "BridgeMigrationEntry",
    "PTQTopologyReport",
    "Projection",
    "ScaleBridge",
    "TracedTopology",
    "Trunk",
    "array_dtypes",
    "static_topology",
    "survey_model",
    "trace_signature",
    "trace_topology",
    "trace_trunk",
    "unsupported_reason",
    "weight_projections",
    "with_endpoint_checks",
]
