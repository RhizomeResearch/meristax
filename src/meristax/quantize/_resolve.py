"""Per-layer weight-rematerialized forward resolution for quantized models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.tree_util as jtu
from jaxtyping import PRNGKeyArray

from meristax.core._quantize import (
    REMAT_SAVE_NAME,
    bind_compute_keys,
    has_compute_layers,
    has_quantized_nodes,
    has_unwrapped_quantized_weights,
    is_activation_quantizer,
    is_compute_layer,
    is_qarray,
    is_quantized_weight,
    is_resolution_wrapper,
    require_unpacked_qarray,
    resolve_unwrapped,
)
from meristax.core.implicit import DEQBlock, DEQCell
from meristax.core.layers._apply import (
    _apply_vectors,
    _static_layer_attr,
)

from ._plan import PROJECTION_TYPES

_LEAF_TREEDEF = jtu.tree_structure(0)


class _SelectedSlot:
    """Internal sentinel holding the index of a selected projection node during tree rewrite."""

    __slots__ = ("index",)

    def __init__(self, index: int) -> None:
        self.index = index


class _ResolvedEmbedding(eqx.Module):
    """Keep the original table opaque to the full-weight resolver."""

    layer: Any
    _is_resolution_wrapper: ClassVar[bool] = True

    def __getattr__(self, name: str) -> Any:
        return _static_layer_attr(self, name)

    def __call__(self, x: jax.Array, *, key: Any = None) -> jax.Array:
        import lignax

        if jax.numpy.ndim(x) != 0:
            raise ValueError("Embedding expects a scalar ID. Batch with jax.vmap.")
        return lignax.gather(self.layer.weight, x)


def _packed_embedding(node: Any) -> bool:
    return (
        type(node) is eqx.nn.Embedding and is_qarray(node.weight) and node.weight.packed
    )


class _ResolvedLayer(eqx.Module):
    """Ephemeral per-layer weight-rematerialization wrapper installed by ``call_resolved``."""

    _is_resolution_wrapper: ClassVar[bool] = True
    layer: Any
    quant_key: Any
    partition_axes: Any = eqx.field(static=True)
    prefix: str = eqx.field(static=True)

    @property
    def _needs_key(self) -> bool:
        return bool(getattr(self.layer, "_needs_key", False))

    def __getattr__(self, name: str) -> Any:
        return _static_layer_attr(self, name, path=self.prefix)

    _accepts_valid_mask: ClassVar[bool] = True

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
        site: int | None = 0,
        flatten_leading: bool = False,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        dyn, stat = eqx.partition(
            (self.layer, self.quant_key, x, key, valid_mask), eqx.is_array
        )

        def _run(d: Any) -> jax.Array:
            d = jax.lax.optimization_barrier(d)
            lyr, qk, cx, ckey, valid = eqx.combine(d, stat)
            resolved_lyr = resolve_unwrapped(
                lyr,
                key=qk,
                partition_axes=self.partition_axes,
                prefix=self.prefix,
            )
            return _apply_vectors(
                resolved_lyr,
                cx,
                key=ckey,
                inference=inference,
                site=site,
                flatten_leading=flatten_leading,
                valid_mask=valid,
            )

        return jax.checkpoint(
            _run,
            policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME),
        )(dyn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        dyn, stat = eqx.partition(
            (self.layer, self.quant_key, args, kwargs), eqx.is_array
        )

        def _run(d: Any) -> Any:
            d = jax.lax.optimization_barrier(d)
            lyr, qk, c_args, c_kwargs = eqx.combine(d, stat)
            resolved_lyr = resolve_unwrapped(
                lyr,
                key=qk,
                partition_axes=self.partition_axes,
                prefix=self.prefix,
            )
            return resolved_lyr(*c_args, **c_kwargs)

        return jax.checkpoint(
            _run,
            policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME),
        )(dyn)


def _should_select_node(node: Any) -> bool:
    return (
        bool(getattr(node, "_reads_base_weight", False))
        or isinstance(node, PROJECTION_TYPES)
    ) and has_unwrapped_quantized_weights(node)


def _stash_selected_projections(
    tree: Any,
) -> tuple[Any, list[tuple[str | None, Any]]]:
    import lignax

    selected: list[tuple[str | None, Any]] = []

    def _rewrite(node: Any, key_path: tuple[Any, ...], *, allow_select: bool) -> Any:
        if is_resolution_wrapper(node) or is_compute_layer(node):
            idx = len(selected)
            selected.append((None, node))
            return _SelectedSlot(idx)
        if (
            node is None
            or is_quantized_weight(node)
            or is_activation_quantizer(node)
            or eqx.is_array(node)
        ):
            return node
        if isinstance(node, (DEQBlock, DEQCell)):
            allow_select = False
        elif allow_select and _should_select_node(node):
            idx = len(selected)
            selected.append((lignax.paths.key_path_to_str(key_path), node))
            return _SelectedSlot(idx)
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return node
        new_children = [
            _rewrite(child, (*key_path, *sub_kp), allow_select=allow_select)
            for sub_kp, child in children_with_path
        ]
        return jtu.tree_unflatten(treedef, new_children)

    stashed = _rewrite(tree, (), allow_select=True)
    return stashed, selected


def call_resolved[M: eqx.Module, R](
    model: M,
    fn: Callable[[M], R],
    *,
    key: PRNGKeyArray | None = None,
    partition_axes: tuple[str, ...]
    | Callable[[str, Any], tuple[str, ...]]
    | None = None,
    checkpoint: bool = False,
) -> R:
    """Execute ``fn`` on *model* with quantized weights resolved cleanly.

    Pure-float models pass straight through to ``fn(model)``. With
    ``checkpoint=False`` (default), all unwrapped quantized weights are
    materialized via ``lignax.resolve`` before calling ``fn``, while preserving
    any existing resolution wrappers installed by an outer ``call_resolved``.
    With ``checkpoint=True``, quantized ``Linear``, ``Conv``,
    ``ConvTranspose``, and ``_reads_base_weight`` PEFT wrappers outside ``DEQBlock``/``DEQCell`` are
    ephemerally wrapped in per-layer rematerializing scopes so dequantized
    weight matrices are discarded between layers during training without
    recomputing base matrix multiplications on QLoRA/QDoRA.

    Raises:
        ValueError: If *model* holds packed codes outside supported lookup tables.
    """

    if not has_quantized_nodes(model):
        return fn(model)

    if require_unpacked_qarray(model, allow_embeddings=True):
        model = jtu.tree_map(
            lambda node: _ResolvedEmbedding(node) if _packed_embedding(node) else node,
            model,
            is_leaf=lambda node: is_resolution_wrapper(node) or _packed_embedding(node),
        )
    if has_compute_layers(model) and key is not None:
        if partition_axes is not None and any(
            is_compute_layer(leaf)
            and getattr(leaf.policy, "requires_key", False)
            and leaf.shard_axes is None
            for leaf in jtu.tree_leaves(model, is_leaf=is_compute_layer)
        ):
            raise ValueError(
                "call_resolved does not fold partition_axes into compute-layer "
                "PRNG keys (folding contracting shard indices would corrupt "
                "Random Hadamard Transform orthogonality under 2D shard_map). "
                "Configure ShardAxes via "
                "meristax.quantize.with_compute_backend(model, shard_axes=...) "
                "instead."
            )
        model = bind_compute_keys(model, key)

    if not has_unwrapped_quantized_weights(model):
        return fn(model)

    if not checkpoint:
        return fn(resolve_unwrapped(model, key=key, partition_axes=partition_axes))

    stashed, selected = _stash_selected_projections(model)
    if has_unwrapped_quantized_weights(stashed):
        stashed = resolve_unwrapped(stashed, key=key, partition_axes=partition_axes)

    if not selected:
        return fn(stashed)

    def _restore_slot(leaf: Any) -> Any:
        if not isinstance(leaf, _SelectedSlot):
            return leaf
        prefix, node = selected[leaf.index]
        if prefix is None:
            return node
        return _ResolvedLayer(
            layer=node,
            quant_key=key,
            partition_axes=partition_axes,
            prefix=prefix,
        )

    wrapped = jtu.tree_map(
        _restore_slot,
        stashed,
        is_leaf=lambda x: isinstance(x, _SelectedSlot),
    )
    return fn(wrapped)


__all__ = [
    "call_resolved",
]
