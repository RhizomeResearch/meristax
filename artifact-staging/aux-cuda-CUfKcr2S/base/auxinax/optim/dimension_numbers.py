"""Shared matrix dimension-number utilities for optimizer routing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from auxinax.utils import _is_aux_leaf

from .convolution import ConvLayout


class MatrixDimensionNumbers(NamedTuple):
    """Specification for flattening tensor axes into a matrix optimizer layout.

    Matrix optimizers in this package operate on tensors reshaped to
    ``(batch, reduction, output)``. Axes not listed in ``reduction_axis`` or
    ``output_axis`` are treated as batch axes and are processed independently.
    """

    reduction_axis: Sequence[int] | int = 0
    output_axis: Sequence[int] | int = 1


DimNumsTree = optax.Params
WeightDimNumOrFn = (
    MatrixDimensionNumbers
    | ConvLayout
    | DimNumsTree
    | Callable[[optax.Params], DimNumsTree]
)
# A bare MatrixDimensionNumbers is intentionally single-leaf only. It is useful
# for direct transforms over one array, but it is not broadcast over PyTrees:
# structured params must use a matching spec tree or callable so routing remains
# explicit for biases, embeddings, convolution kernels, and fallback leaves.
MaskOrFn = Any | Callable[[optax.Params], Any] | None
ReshapeFn = Callable[[jax.Array], jax.Array]


class _MatrixPartitionFns(NamedTuple):
    """Resolved matrix optimizer routing helpers for one branch label."""

    resolve: Callable[[optax.Params], optax.Params]
    labels: Callable[[optax.Params], optax.Params]
    masked_specs: Callable[[optax.Params], optax.Params]
    default_mask: Callable[[optax.Params], optax.Params]


def _is_dimension_numbers_leaf(x: Any) -> bool:
    return x is None or isinstance(
        x, (MatrixDimensionNumbers, ConvLayout, optax.MaskedNode)
    )


def _is_array_like_leaf(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype")


def _has_matrix_spec(dim_nums: Any) -> bool:
    return dim_nums is not None and not isinstance(dim_nums, optax.MaskedNode)


def _is_real_array(x: Any) -> bool:
    return hasattr(x, "dtype") and not jnp.issubdtype(
        jnp.dtype(x.dtype), jnp.complexfloating
    )


def _validate_matrix_operand(
    x: Any,
    dim_nums: MatrixDimensionNumbers | ConvLayout | None,
    transform_name: str,
) -> None:
    """Reject leaves that a direct matrix transform cannot safely handle."""
    if x is None or isinstance(x, optax.MaskedNode):
        return
    if isinstance(dim_nums, ConvLayout):
        dim_nums.grouped_shape(x.shape)
        if dim_nums.mode == "fourier" and transform_name not in (
            "scale_by_muon",
            "scale_by_normuon",
            "scale_by_prism",
        ):
            raise ValueError(f"{transform_name} requires a flatten convolution layout.")
    if dim_nums is None or isinstance(dim_nums, optax.MaskedNode):
        raise ValueError(
            f"`{transform_name}` only supports leaves with matrix dimension specs. "
            "Use the public wrapper for Adam fallback leaves, or pass a "
            "`weight_dimension_numbers` tree that marks every updated leaf."
        )
    if jnp.issubdtype(jnp.dtype(x.dtype), jnp.complexfloating):
        raise ValueError(
            f"`{transform_name}` does not support complex matrix leaves. Route "
            "complex parameters to an Adam fallback branch or convert them to a "
            "real-valued representation before using matrix optimizers."
        )


def _is_spec_function(spec, tree):
    if not callable(spec):
        return False
    # Equinox layout trees inherit their model's __call__. A callable that
    # does not have the parameter structure (including jax.tree_util.Partial)
    # is a resolver.
    return jax.tree_util.all_leaves([spec]) or (
        jax.tree.structure(spec, is_leaf=_is_dimension_numbers_leaf)
        != jax.tree.structure(tree, is_leaf=_is_dimension_numbers_leaf)
    )


def _is_weight_attr_key(key: Any) -> bool:
    return isinstance(key, jax.tree_util.GetAttrKey) and key.name == "weight"


def _is_weight_slot_key(key: Any) -> bool:
    return _is_weight_attr_key(key) or (
        isinstance(key, jax.tree_util.DictKey) and key.key == "weight"
    )


def _is_weight_wrapper(node: Any, parent_key: Any) -> bool:
    if (
        _is_aux_leaf(node)
        or _is_array_like_leaf(node)
        or isinstance(node, (list, dict, tuple, MatrixDimensionNumbers, ConvLayout))
    ):
        return False
    entries, _ = jax.tree_util.tree_flatten_with_path(
        node, is_leaf=lambda x: x is not node
    )
    if not entries or any(len(path) != 1 for path, _ in entries):
        return False
    child_keys = [path[0] for path, _ in entries]
    if not any(_is_weight_attr_key(k) for k in child_keys):
        return False
    if all(isinstance(k, jax.tree_util.GetAttrKey) for k in child_keys) and {
        k.name for k in child_keys
    } == {"weight", "quantizer"}:
        return True
    return _is_weight_slot_key(parent_key) and not callable(node)


def _unwrap_weight_path(weight_obj: Any) -> tuple[Any, tuple[Any, ...]] | None:
    weight_key = jax.tree_util.GetAttrKey("weight")
    cur = weight_obj
    path: list[Any] = [weight_key]
    while _is_weight_wrapper(cur, weight_key):
        entries, _ = jax.tree_util.tree_flatten_with_path(
            cur, is_leaf=lambda x, _cur=cur: x is not _cur
        )
        found = False
        next_cur = None
        for child_path, child in entries:
            if len(child_path) == 1 and _is_weight_attr_key(child_path[0]):
                next_cur = child
                found = True
                break
        if not found:
            return None
        cur = next_cur
        path.append(weight_key)
    if _is_aux_leaf(cur) or not hasattr(cur, "ndim"):
        return None
    return cur, tuple(path)


def _fill_excluded(tree: Any, excluded_value: Any) -> Any:
    return jax.tree.map(
        lambda x: x if _is_aux_leaf(x) else excluded_value,
        tree,
        is_leaf=_is_aux_leaf,
    )


def _assign_layer_weight_spec(layer: Any, make_spec: Callable[[Any], Any]) -> Any:
    unwrapped = _unwrap_weight_path(layer.weight)
    if unwrapped is None:
        target_path = None
        target_spec = None
    else:
        inner, target_path = unwrapped
        target_spec = make_spec(inner)

    def _leaf_spec(path: tuple[Any, ...], leaf: Any) -> Any:
        if _is_aux_leaf(leaf):
            return leaf
        if (
            target_path is not None
            and len(path) == len(target_path)
            and all(_is_weight_attr_key(k) for k in path)
        ):
            return target_spec
        return None

    return jax.tree_util.tree_map_with_path(_leaf_spec, layer, is_leaf=_is_aux_leaf)


def _map_default_matrix_leaf(
    params: Any,
    leaf_fn: Callable[[Any], Any],
    *,
    excluded_value: Any = None,
    node_handler: Callable[[Any], Any] | None = None,
) -> Any:
    def _visit(node: Any, parent_key: Any) -> Any:
        if _is_aux_leaf(node):
            return node
        if node_handler is not None:
            handled = node_handler(node)
            if handled is not None:
                return handled
        entries, treedef = jax.tree_util.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if len(entries) == 1 and entries[0][0] == () and entries[0][1] is node:
            return leaf_fn(node) if hasattr(node, "ndim") else excluded_value
        if not entries:
            return jax.tree_util.tree_unflatten(treedef, [])

        if _is_weight_wrapper(node, parent_key):
            mapped_children = []
            for child_path, child in entries:
                child_key = child_path[0] if child_path else None
                if _is_weight_attr_key(child_key):
                    mapped_children.append(_visit(child, child_key))
                else:
                    mapped_children.append(_fill_excluded(child, excluded_value))
            return jax.tree_util.tree_unflatten(treedef, mapped_children)

        mapped_children = []
        for child_path, child in entries:
            child_key = child_path[0] if child_path else None
            mapped_children.append(_visit(child, child_key))
        return jax.tree_util.tree_unflatten(treedef, mapped_children)

    return _visit(params, None)


def _get_dimension_numbers(
    weight_dimension_numbers: WeightDimNumOrFn | None, params: optax.Params
) -> optax.Params:
    """Resolve a dimension-number argument into a PyTree aligned with params."""
    if weight_dimension_numbers is None:
        return _map_default_matrix_leaf(
            params,
            lambda x: MatrixDimensionNumbers() if x.ndim == 2 else None,
            excluded_value=None,
        )

    if _is_spec_function(weight_dimension_numbers, params):
        dim_num_fn = cast(
            Callable[[optax.Params], DimNumsTree], weight_dimension_numbers
        )
        return dim_num_fn(params)

    if isinstance(weight_dimension_numbers, (MatrixDimensionNumbers, ConvLayout)):
        if _is_array_like_leaf(params):
            return cast(optax.Params, weight_dimension_numbers)
        raise ValueError(
            "A bare MatrixDimensionNumbers can only be used with a single array "
            "leaf. For PyTree params, pass a matching PyTree of specs/None or a "
            "callable dimension-spec function; bare specs are not broadcast."
        )

    return cast(DimNumsTree, weight_dimension_numbers)


def _resolve_update_dimension_numbers(
    weight_dimension_numbers: WeightDimNumOrFn | None,
    *,
    params: optax.Params | None,
    updates: optax.Updates,
    transform_name: str,
) -> optax.Params:
    """Resolve update-time dimension specs with consistent params requirements."""
    if params is None:
        if _is_spec_function(weight_dimension_numbers, updates):
            raise ValueError(
                f"`params` must be provided to `{transform_name}` when "
                "`weight_dimension_numbers` is callable."
            )
        return _get_dimension_numbers(weight_dimension_numbers, updates)
    return _get_dimension_numbers(weight_dimension_numbers, params)


def _mask_dimension_numbers(dim_nums_tree: optax.Params) -> optax.Params:
    """Replace ``None`` entries with ``MaskedNode`` for partition compatibility."""
    return jax.tree.map(
        lambda d: d if d is not None else optax.MaskedNode(),
        dim_nums_tree,
        is_leaf=_is_dimension_numbers_leaf,
    )


def _make_matrix_labels(
    dim_nums_tree: optax.Params,
    params: optax.Params,
    matrix_label: str,
    fallback_label: str = "adam",
) -> optax.Params:
    """Create optimizer branch labels from a resolved dimension-number tree."""
    return jax.tree.map(
        lambda d, p: (
            None
            if p is None
            else (
                matrix_label
                if _has_matrix_spec(d) and _is_real_array(p)
                else fallback_label
            )
        ),
        dim_nums_tree,
        params,
        is_leaf=_is_dimension_numbers_leaf,
    )


def _make_dimension_numbers_mask(
    dim_nums_tree: optax.Params,
    params: optax.Params,
) -> optax.Params:
    """Create a bool mask selecting leaves with real matrix dimension specs."""
    return jax.tree.map(
        lambda d, p: (
            False
            if p is None or isinstance(p, optax.MaskedNode)
            else _has_matrix_spec(d) and _is_real_array(p)
        ),
        dim_nums_tree,
        params,
        is_leaf=_is_dimension_numbers_leaf,
    )


def _make_matrix_partition_fns(
    weight_dimension_numbers: WeightDimNumOrFn | None,
    matrix_label: str,
    fallback_label: str = "adam",
) -> _MatrixPartitionFns:
    """Build repeated matrix/fallback partition closures.

    The default resolver preserves existing behavior: rank-2 array leaves route
    to the matrix branch; all other leaves route to the fallback branch.
    """

    def resolve(params: optax.Params) -> optax.Params:
        specs = _get_dimension_numbers(weight_dimension_numbers, params)

        if weight_dimension_numbers is None:
            return specs

        def validate(p, d):
            if isinstance(p, optax.MaskedNode) or p is None:
                return None
            if isinstance(d, ConvLayout):
                d.grouped_shape(p.shape)
                if d.mode == "fourier" and matrix_label not in (
                    "muon",
                    "normuon",
                    "prism",
                ):
                    raise ValueError(
                        f"{matrix_label} requires a flatten convolution layout."
                    )
            return d

        return jax.tree.map(validate, params, specs, is_leaf=_is_dimension_numbers_leaf)

    def labels(params: optax.Params) -> optax.Params:
        return _make_matrix_labels(
            resolve(params),
            params,
            matrix_label=matrix_label,
            fallback_label=fallback_label,
        )

    def masked_specs(params: optax.Params) -> optax.Params:
        return _mask_dimension_numbers(resolve(params))

    def default_mask(params: optax.Params) -> optax.Params:
        return _make_dimension_numbers_mask(resolve(params), params)

    return _MatrixPartitionFns(
        resolve=resolve,
        labels=labels,
        masked_specs=masked_specs,
        default_mask=default_mask,
    )


_STRUCTURAL_LAYER_KINDS = ("linear", "conv", "conv_transpose")


def _structural_layer_kind(node: Any) -> str | None:
    """Return validated ``_auxinax_layer_kind`` on non-type instances, else ``None``."""
    if isinstance(node, type):
        return None
    kind = getattr(node, "_auxinax_layer_kind", None)
    if kind in _STRUCTURAL_LAYER_KINDS:
        return kind
    return None


def _require_layer_attrs(
    node: Any,
    kind: str,
    static_attrs: tuple[str, ...],
) -> None:
    if not hasattr(node, "weight"):
        raise ValueError(
            f"Layer {type(node).__name__} with _auxinax_layer_kind={kind!r} "
            "must expose a 'weight' attribute."
        )
    for attr in static_attrs:
        if getattr(node, attr, None) is None:
            raise ValueError(
                f"Layer {type(node).__name__} with _auxinax_layer_kind={kind!r} "
                f"must provide a non-None {attr!r} attribute."
            )


def _make_equinox_matrix_spec(model: Any, *, skip_depthwise_conv: bool) -> DimNumsTree:
    """Build PRISM/Aurora dimension specs for Equinox Linear/Conv modules."""
    try:
        import equinox as eqx
    except ModuleNotFoundError as exc:
        if exc.name != "equinox":
            raise
        raise ImportError(
            'Install the optional Equinox dependency with `pip install "auxinax[equinox]"`.'
        ) from exc

    conv_types = (eqx.nn.Conv, eqx.nn.ConvTranspose)
    layer_types = (eqx.nn.Linear, *conv_types)

    def _layer_to_spec(layer: Any):
        if _is_aux_leaf(layer):
            return layer
        kind = _structural_layer_kind(layer)
        if isinstance(layer, eqx.nn.Linear) or kind == "linear":
            if kind == "linear":
                _require_layer_attrs(layer, kind, ())
            return _assign_layer_weight_spec(
                layer,
                lambda _: MatrixDimensionNumbers(reduction_axis=1, output_axis=0),
            )
        is_conv = isinstance(layer, conv_types)
        if kind in ("conv", "conv_transpose"):
            _require_layer_attrs(layer, kind, ("groups", "in_channels"))
            is_conv = True
        if is_conv and not (
            skip_depthwise_conv
            and layer.groups > 1
            and layer.groups == layer.in_channels
        ):
            return _assign_layer_weight_spec(
                layer,
                lambda inner: MatrixDimensionNumbers(
                    reduction_axis=tuple(range(1, inner.ndim)),
                    output_axis=0,
                ),
            )
        return _fill_excluded(layer, None)

    return jax.tree.map(
        _layer_to_spec,
        model,
        is_leaf=lambda x: (
            _is_aux_leaf(x)
            or isinstance(x, layer_types)
            or _structural_layer_kind(x) is not None
        ),
    )


def _is_standard_2d_spec(dim_nums: MatrixDimensionNumbers | ConvLayout) -> bool:
    """Return whether a spec is the ordinary 2D ``(reduction=0, output=1)`` layout."""
    if isinstance(dim_nums, ConvLayout):
        return False
    red = dim_nums.reduction_axis
    out = dim_nums.output_axis

    red_norm = (red,) if isinstance(red, int) else tuple(red)
    out_norm = (out,) if isinstance(out, int) else tuple(out)

    return red_norm == (0,) and out_norm == (1,)


def _normalize_axes(
    x: jax.Array, dim_nums: MatrixDimensionNumbers
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Normalize dimension specs to tuples of positive integers."""
    reduction_axes = _normalize_axis_group(x, dim_nums.reduction_axis, "reduction_axis")
    output_axes = _normalize_axis_group(x, dim_nums.output_axis, "output_axis")
    if set(reduction_axes).intersection(output_axes):
        raise ValueError(
            f"Reduction and output axes must be disjoint. Got {reduction_axes} and {output_axes}."
        )
    return reduction_axes, output_axes


def _normalize_axis_group(
    x: jax.Array,
    axes: Sequence[int] | int,
    name: str,
) -> tuple[int, ...]:
    axes_tuple = (axes,) if isinstance(axes, int) else tuple(axes)
    if not axes_tuple:
        raise ValueError(f"{name} must not be empty.")

    normalized = []
    for axis in axes_tuple:
        if axis < -x.ndim or axis >= x.ndim:
            raise ValueError(
                f"{name} axis {axis} is out of bounds for rank-{x.ndim} parameter."
            )
        normalized.append(axis if axis >= 0 else axis + x.ndim)

    normalized_tuple = tuple(normalized)
    if len(set(normalized_tuple)) != len(normalized_tuple):
        raise ValueError(f"{name} contains duplicate axes: {axes_tuple}.")

    return normalized_tuple


def _compute_matrix_reshape(
    x: jax.Array, dim_nums: MatrixDimensionNumbers | ConvLayout
) -> tuple[ReshapeFn, ReshapeFn]:
    """Build forward/inverse reshapes for ``(batch, reduction, output)`` layout."""
    if jnp.issubdtype(jnp.dtype(x.dtype), jnp.complexfloating):
        raise ValueError(
            "Matrix optimizers do not support complex matrix leaves. Route complex "
            "parameters to an Adam fallback branch or convert them to a real-valued "
            "representation before using matrix optimizers."
        )
    if x.ndim < 2:
        raise ValueError(
            f"Matrix-optimized parameters must have rank >= 2, got {x.ndim=}."
        )

    if isinstance(dim_nums, ConvLayout):
        return dim_nums.matrices, lambda matrix: dim_nums.ungroup(matrix, x.shape)
    reduction_axes, output_axes = _normalize_axes(x, dim_nums)
    matrix_axes = set(reduction_axes + output_axes)
    batch_axes = tuple(axis for axis in range(x.ndim) if axis not in matrix_axes)
    transpose = batch_axes + reduction_axes + output_axes
    inv_transpose_list = [0] * x.ndim
    for output_axis, input_axis in enumerate(transpose):
        inv_transpose_list[input_axis] = output_axis
    inv_transpose = tuple(inv_transpose_list)

    axes2shape = lambda axes: tuple(x.shape[ax] for ax in axes)

    flat_shape = (
        math.prod(axes2shape(batch_axes)),
        math.prod(axes2shape(reduction_axes)),
        math.prod(axes2shape(output_axes)),
    )
    unflat_shape = (
        axes2shape(batch_axes) + axes2shape(reduction_axes) + axes2shape(output_axes)
    )

    reshape_fn = lambda x: x.transpose(transpose).reshape(flat_shape)
    inverse_fn = lambda x: x.reshape(unflat_shape).transpose(inv_transpose)
    return reshape_fn, inverse_fn


__all__ = [
    "DimNumsTree",
    "MaskOrFn",
    "MatrixDimensionNumbers",
    "ReshapeFn",
    "WeightDimNumOrFn",
]
