"""Resolve training precision policies and split BF16+INT8 master storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp

from auxinax._storage import (
    _key_to_words,
    split_bf16_int8_add_update,
    split_bf16_int8_decode,
    split_bf16_int8_encode,
)
from auxinax.optim.codecs import _is_encoded_state_leaf
from auxinax.optim.dimension_numbers import _is_weight_attr_key, _is_weight_wrapper
from auxinax.utils import (
    _UNSET,
    AxisName,
    ProjectParamsFn,
    _apply_validated_projection,
    _axis_name_tuple,
    _check_lignax_roles,
    _is_aux_leaf,
    _unzip_leaf_tuple_tree,
    astype_preserving_sharding,
    with_reference_sharding,
    zeros_like_preserving_sharding,
)

from .config import (
    AccumulationConfig,
    PrecisionConfig,
    PrecisionMode,
    PrecisionReport,
)
from .groups import QUANT_LATENT_TERMS, _group_matches_terms

_LOW_PRECISION = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_UNSUPPORTED_SPLIT_STATE_NAMES = frozenset(
    {
        "ScheduleFreeState",
        "HyperballState",
        "SodaState",
        "ScaleByPionState",
    }
)


def array_leaves(tree: Any) -> list[Any]:
    """Return the array leaves of ``tree``, skipping ``None`` placeholders."""
    return [
        leaf
        for leaf in jax.tree.leaves(tree, is_leaf=lambda x: x is None)
        if leaf is not None and hasattr(leaf, "dtype")
    ]


def gradient_leaf_dtype(leaf_dtype: Any, requested: Any) -> jnp.dtype:
    """Preserve both components when a real storage policy sees a complex gradient."""
    if jnp.issubdtype(leaf_dtype, jnp.complexfloating) and not jnp.issubdtype(
        jnp.dtype(requested), jnp.complexfloating
    ):
        return jnp.dtype(leaf_dtype)
    return jnp.dtype(requested)


@jax.jit
def _online_mean(mean: jax.Array, value: jax.Array, count: jax.Array) -> jax.Array:
    """Update an unrounded mean, including opposite finite values near the dtype limit."""
    dtype = jnp.result_type(mean, value, jnp.float32)
    mean, value = mean.astype(dtype), value.astype(dtype)
    diff = value - mean
    # Keep the online mean's accuracy on the ordinary path. Only the
    # difference of two large, opposite values can overflow.
    return jnp.where(
        jnp.isfinite(diff), mean + diff / count, (mean - mean / count) + value / count
    )


def _ema_value(old: jax.Array, value: jax.Array, decay: float) -> jax.Array:
    """Compute both weighted terms in at least FP32 before storing the average."""
    dtype = jnp.result_type(old, value, jnp.float32)
    result = decay * old.astype(dtype) + (1.0 - decay) * value.astype(dtype)
    return astype_preserving_sharding(result, old.dtype, old)


def master_leaf_dtype(leaf_dtype: Any, master_dtype: Any) -> jnp.dtype:
    """Return a master dtype that keeps the leaf's precision and imaginary part."""
    leaf_dtype = jnp.dtype(leaf_dtype)
    if not jnp.issubdtype(leaf_dtype, jnp.inexact):
        return leaf_dtype
    return jnp.promote_types(leaf_dtype, master_dtype)


def uses_master_params(trainable: Any, precision: PrecisionConfig) -> bool:
    """Return whether ``precision`` keeps master parameters for ``trainable``."""
    if precision.master_params in {"always", "split"}:
        return True
    if precision.master_params == "never":
        return False
    return any(
        jnp.dtype(leaf.dtype) in _LOW_PRECISION for leaf in array_leaves(trainable)
    )


def _check_split_supported_leaf_dtype(
    leaf: Any, path: tuple[Any, ...], caller: str
) -> None:
    if not hasattr(leaf, "dtype"):
        raise TypeError(
            f"{caller} requires floating-point array leaves; got {type(leaf).__name__} "
            f"at {jax.tree_util.keystr(path)}."
        )
    dtype = jnp.dtype(leaf.dtype)
    if jnp.issubdtype(dtype, jnp.complexfloating) or dtype == jnp.dtype(jnp.float16):
        raise TypeError(
            f"{caller} does not support {dtype.name} leaves; found one at "
            f"{jax.tree_util.keystr(path)}."
        )
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError(
            f"{caller} requires real floating-point leaves; found {dtype.name} at "
            f"{jax.tree_util.keystr(path)}."
        )


def _unwrap_weight_wrapper_leaf(wrapper: Any) -> Any:
    cur = wrapper
    while _is_weight_wrapper(cur, None):
        entries, _ = jax.tree_util.tree_flatten_with_path(
            cur, is_leaf=lambda x, _cur=cur: x is not _cur
        )
        next_cur = None
        for child_path, child in entries:
            if len(child_path) == 1 and _is_weight_attr_key(child_path[0]):
                next_cur = child
                break
        if next_cur is None:
            return None
        cur = next_cur
    return cur


def _check_no_bf16_qat_latent_wrappers(tree: Any, caller: str) -> None:
    """Passively detect BF16 weights inside ``{weight, quantizer}`` QAT wrappers."""

    def _visit(node: Any, path: tuple[Any, ...]) -> None:
        if _is_aux_leaf(node) or _is_encoded_state_leaf(node):
            return
        if hasattr(node, "shape") and hasattr(node, "dtype"):
            return
        if _is_weight_wrapper(node, None):
            inner = _unwrap_weight_wrapper_leaf(node)
            if (
                inner is not None
                and hasattr(inner, "dtype")
                and jnp.dtype(inner.dtype) == jnp.dtype(jnp.bfloat16)
            ):
                raise ValueError(
                    f"{caller}: master_params='split' does not support bfloat16 QAT "
                    f"latent weights at {jax.tree_util.keystr(path)}. Keep QAT "
                    "latent weights in float32."
                )
        entries, _ = jax.tree_util.tree_flatten_with_path(
            node, is_leaf=lambda x, _node=node: x is not _node
        )
        if len(entries) == 1 and entries[0][0] == () and entries[0][1] is node:
            return
        for child_path, child in entries:
            _visit(child, path + tuple(child_path))

    _visit(tree, ())


def _check_no_bf16_qat_latent_weights(
    trainable: Any,
    *,
    groups: tuple[Any, ...] | None = None,
    labels: Any | None = None,
    caller: str = "validate_precision",
) -> None:
    """Reject active BF16 QAT latent weights under ``master_params='split'``."""
    if groups is not None and labels is not None:
        latent_labels = {
            group.source_label
            for group in groups
            if _group_matches_terms(group, QUANT_LATENT_TERMS)
        }
        if latent_labels:
            entries, structure = jax.tree_util.tree_flatten_with_path(
                trainable, is_leaf=_is_aux_leaf
            )
            label_leaves = structure.flatten_up_to(labels)
            for (path, leaf), label in zip(entries, label_leaves, strict=True):
                if (
                    leaf is not None
                    and not _is_aux_leaf(leaf)
                    and label is not None
                    and str(label) in latent_labels
                    and hasattr(leaf, "dtype")
                    and jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16)
                ):
                    raise ValueError(
                        f"{caller}: master_params='split' does not support bfloat16 QAT "
                        f"latent weight at {jax.tree_util.keystr(path)} "
                        f"(group={label!r}). Keep QAT latent weights in float32."
                    )

    _check_lignax_roles(
        trainable,
        caller,
        forbidden_roles=QUANT_LATENT_TERMS,
        leaf_predicate=lambda leaf: (
            hasattr(leaf, "dtype") and jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16)
        ),
        message_fn=lambda name, path, _leaf, role: (
            f"{name}: master_params='split' does not support bfloat16 QAT latent "
            f"weight at {jax.tree_util.keystr(path)} (role={role!r}). Keep QAT "
            "latent weights in float32."
        ),
    )
    _check_no_bf16_qat_latent_wrappers(trainable, caller)


def _validate_split_optimizer_state(opt_state: Any, *, caller: str = "step") -> None:
    """Reject optimizer states incompatible with ``master_params='split'``."""

    def _visit(node: Any) -> None:
        if node is None or _is_encoded_state_leaf(node):
            return
        name = type(node).__name__
        if name in _UNSUPPORTED_SPLIT_STATE_NAMES:
            raise ValueError(
                f"{caller}: master_params='split' does not support optimizer state "
                f"{name!r}."
            )
        if hasattr(node, "shape") and hasattr(node, "dtype"):
            return
        children, treedef = jax.tree_util.tree_flatten(
            node, is_leaf=lambda x, _node=node: x is not _node
        )
        if treedef.num_leaves == 1 and len(children) == 1 and children[0] is node:
            return
        for child in children:
            _visit(child)

    _visit(opt_state)


def split_bf16_params(
    fp32_params: Any,
    *,
    template: Any | None = None,
    mask: Any | None = None,
    stochastic: bool = False,
    key: jax.Array | None = None,
) -> tuple[Any, Any]:
    """Split floating-point parameters into ``(visible_params, master_residuals)``.

    ``template`` and ``mask`` are mutually exclusive.
    - With ``template``, real ``float32``/``float64`` leaves whose matching
      ``template`` leaf is ``bfloat16`` split into ``(bf16, int8)`` while wider
      template leaves remain unchanged with ``None`` residuals.
    - With ``mask`` (a PyTree of booleans or leaf predicate
      ``Callable[[jax.Array], bool]``), leaves marked ``True`` split and
      ``False`` remain unchanged with ``None`` residuals.
    - With neither, ``float32`` leaves split into ``(bf16, int8)``, existing
      ``bfloat16`` leaves map to ``(leaf, zeros_int8)``, and ``float64`` leaves
      stay unchanged with ``None`` residuals.

    ``None`` and ``optax.MaskedNode`` leaves are preserved. ``complex*`` and
    ``float16`` leaves raise ``TypeError``.
    """
    if template is not None and mask is not None:
        raise ValueError(
            "split_bf16_params: `template` and `mask` are mutually exclusive."
        )
    if type(stochastic) is not bool:
        raise TypeError(
            f"split_bf16_params: stochastic must be bool, got {type(stochastic).__name__}."
        )
    if stochastic and key is None:
        raise ValueError(
            "split_bf16_params requires a PRNG `key` when stochastic=True."
        )

    entries, treedef = jax.tree_util.tree_flatten_with_path(
        fp32_params, is_leaf=_is_aux_leaf
    )
    if stochastic and entries:
        keys = list(_key_to_words(jax.random.split(cast(jax.Array, key), len(entries))))
    else:
        keys = [None] * len(entries)
    keys_tree = jax.tree.unflatten(treedef, keys)

    if template is not None:
        if jax.tree.structure(template, is_leaf=_is_aux_leaf) != treedef:
            raise ValueError(
                "split_bf16_params: `template` must have the same PyTree structure "
                "as `fp32_params`."
            )

        def _split_with_template(
            path: tuple[Any, ...], leaf: Any, tmpl: Any, k: jax.Array | None
        ) -> tuple[Any, Any]:
            if _is_aux_leaf(leaf):
                if not _is_aux_leaf(tmpl):
                    raise ValueError(
                        "split_bf16_params: `template` and `fp32_params` disagree on "
                        f"auxiliary leaf at {jax.tree_util.keystr(path)}."
                    )
                return leaf, leaf
            _check_split_supported_leaf_dtype(leaf, path, "split_bf16_params")
            if _is_aux_leaf(tmpl) or not hasattr(tmpl, "dtype"):
                raise ValueError(
                    "split_bf16_params: `template` must provide an array leaf at "
                    f"{jax.tree_util.keystr(path)}."
                )
            tmpl_dtype = jnp.dtype(tmpl.dtype)
            if tmpl_dtype == jnp.dtype(jnp.bfloat16):
                if jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16):
                    return leaf, zeros_like_preserving_sharding(leaf, jnp.int8)
                return split_bf16_int8_encode(leaf, stochastic=stochastic, key=k)
            return leaf, None

        mapped = jax.tree_util.tree_map_with_path(
            _split_with_template,
            fp32_params,
            template,
            keys_tree,
            is_leaf=_is_aux_leaf,
        )
        visible, residuals = _unzip_leaf_tuple_tree(
            mapped, 2, like=fp32_params, is_leaf=_is_aux_leaf
        )
        return visible, residuals

    if mask is not None:
        if callable(mask):
            mask_fn = cast(Any, mask)
            mask_tree = jax.tree.map(
                lambda x: False if _is_aux_leaf(x) else bool(mask_fn(x)),
                fp32_params,
                is_leaf=_is_aux_leaf,
            )
        else:

            def _expand_mask(flag: Any, subtree: Any) -> Any:
                return jax.tree.map(
                    lambda _: bool(flag) if flag is not None else False,
                    subtree,
                    is_leaf=_is_aux_leaf,
                )

            mask_tree = jax.tree.map(
                _expand_mask,
                mask,
                fp32_params,
                is_leaf=lambda x: x is None or isinstance(x, bool),
            )

        def _split_with_mask(
            path: tuple[Any, ...], leaf: Any, should_split: bool, k: jax.Array | None
        ) -> tuple[Any, Any]:
            if _is_aux_leaf(leaf):
                return leaf, leaf
            _check_split_supported_leaf_dtype(leaf, path, "split_bf16_params")
            if should_split:
                if jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16):
                    return leaf, zeros_like_preserving_sharding(leaf, jnp.int8)
                return split_bf16_int8_encode(leaf, stochastic=stochastic, key=k)
            return leaf, None

        mapped = jax.tree_util.tree_map_with_path(
            _split_with_mask,
            fp32_params,
            mask_tree,
            keys_tree,
            is_leaf=_is_aux_leaf,
        )
        visible, residuals = _unzip_leaf_tuple_tree(
            mapped, 2, like=fp32_params, is_leaf=_is_aux_leaf
        )
        return visible, residuals

    def _split_default(
        path: tuple[Any, ...], leaf: Any, k: jax.Array | None
    ) -> tuple[Any, Any]:
        if _is_aux_leaf(leaf):
            return leaf, leaf
        _check_split_supported_leaf_dtype(leaf, path, "split_bf16_params")
        dtype = jnp.dtype(leaf.dtype)
        if dtype == jnp.dtype(jnp.float32):
            return split_bf16_int8_encode(leaf, stochastic=stochastic, key=k)
        if dtype == jnp.dtype(jnp.bfloat16):
            return leaf, zeros_like_preserving_sharding(leaf, jnp.int8)
        return leaf, None

    mapped = jax.tree_util.tree_map_with_path(
        _split_default, fp32_params, keys_tree, is_leaf=_is_aux_leaf
    )
    visible, residuals = _unzip_leaf_tuple_tree(
        mapped, 2, like=fp32_params, is_leaf=_is_aux_leaf
    )
    return visible, residuals


def reconstruct_split_params(visible_params: Any, master_residuals: Any) -> Any:
    """Decode BF16 leaves and their ``int8`` residuals into FP32 weights."""

    def _reconstruct_leaf(visible: Any, residual: Any) -> Any:
        if _is_aux_leaf(visible) or residual is None:
            return visible
        return split_bf16_int8_decode(visible, residual)

    return jax.tree.map(
        _reconstruct_leaf,
        visible_params,
        master_residuals,
        is_leaf=_is_aux_leaf,
    )


def _fold_partition_key(key: jax.Array, partition_axes: AxisName | None) -> jax.Array:
    for axis in _axis_name_tuple(partition_axes):
        key = jax.random.fold_in(key, jax.lax.axis_index(axis))
    return key


@dataclass(frozen=True)
class _MasterStoragePolicy:
    """Unified internal policy for ``none``, ``full_fp32``, and ``split_bf16_int8``."""

    kind: Literal["none", "full_fp32", "split_bf16_int8"]
    master_param_dtype: Any = jnp.float32

    @classmethod
    def from_precision(
        cls, trainable: Any, precision: PrecisionConfig
    ) -> _MasterStoragePolicy:
        if precision.master_params == "split":
            return cls(
                kind="split_bf16_int8",
                master_param_dtype=jnp.dtype(jnp.float32),
            )
        if uses_master_params(trainable, precision):
            return cls(
                kind="full_fp32",
                master_param_dtype=jnp.dtype(precision.master_param_dtype),
            )
        return cls(
            kind="none",
            master_param_dtype=jnp.dtype(precision.master_param_dtype),
        )

    def init_aux(self, trainable: Any) -> Any | None:
        if self.kind == "none":
            return None
        if self.kind == "full_fp32":
            return jax.tree.map(
                lambda leaf: (
                    None
                    if leaf is None
                    else with_reference_sharding(
                        jnp.array(
                            leaf,
                            dtype=master_leaf_dtype(
                                leaf.dtype, self.master_param_dtype
                            ),
                            copy=True,
                        ),
                        leaf,
                    )
                ),
                trainable,
                is_leaf=lambda x: x is None,
            )
        return jax.tree.map(
            lambda leaf: (
                zeros_like_preserving_sharding(leaf, jnp.int8)
                if leaf is not None
                and hasattr(leaf, "dtype")
                and jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16)
                else None
            ),
            trainable,
            is_leaf=lambda x: x is None,
        )

    def check_aux(self, visible_params: Any, master_params: Any) -> None:
        if self.kind == "none":
            raise ValueError(
                "the precision policy keeps no master parameters for these "
                "parameters; pass master_params=None."
            )
        visible_paths = jax.tree_util.tree_leaves_with_path(
            visible_params, is_leaf=lambda x: x is None
        )
        master_leaves = jax.tree_util.tree_leaves(
            master_params, is_leaf=lambda x: x is None
        )
        if jax.tree.structure(
            visible_params, is_leaf=lambda x: x is None
        ) != jax.tree.structure(master_params, is_leaf=lambda x: x is None):
            raise ValueError(
                "master_params must have the visible parameters' structure."
            )
        if self.kind == "split_bf16_int8":
            for (path, visible), residual in zip(
                visible_paths, master_leaves, strict=True
            ):
                if visible is None:
                    if residual is not None:
                        raise ValueError(
                            "master_params and visible parameters disagree on missing "
                            f"leaves at {jax.tree_util.keystr(path)}."
                        )
                    continue
                v_dtype = jnp.dtype(visible.dtype)
                if v_dtype == jnp.dtype(jnp.bfloat16):
                    if residual is None:
                        raise ValueError(
                            f"split master residual at {jax.tree_util.keystr(path)} "
                            "must be an int8 array for bfloat16 parameters, got None."
                        )
                    if tuple(residual.shape) != tuple(visible.shape):
                        raise ValueError(
                            f"split master residual at {jax.tree_util.keystr(path)} "
                            f"has shape {tuple(residual.shape)}; expected "
                            f"{tuple(visible.shape)}."
                        )
                    if jnp.dtype(residual.dtype) != jnp.dtype(jnp.int8):
                        raise ValueError(
                            f"split master residual at {jax.tree_util.keystr(path)} "
                            f"has dtype {jnp.dtype(residual.dtype).name}; expected int8."
                        )
                elif residual is not None:
                    raise ValueError(
                        f"split master residual at {jax.tree_util.keystr(path)} "
                        f"must be None for {v_dtype.name} parameters, got "
                        f"{jnp.dtype(residual.dtype).name}."
                    )
            return

        for (path, visible), master in zip(visible_paths, master_leaves, strict=True):
            if visible is None or master is None:
                if (visible is None) != (master is None):
                    raise ValueError(
                        "master_params and visible parameters disagree on missing "
                        f"leaves at {jax.tree_util.keystr(path)}."
                    )
                continue
            if tuple(master.shape) != tuple(visible.shape):
                raise ValueError(
                    f"master parameter at {jax.tree_util.keystr(path)} has shape "
                    f"{tuple(master.shape)}; expected {tuple(visible.shape)}."
                )
            expected = master_leaf_dtype(visible.dtype, self.master_param_dtype)
            if jnp.promote_types(master.dtype, expected) != jnp.dtype(master.dtype):
                raise ValueError(
                    f"master parameter at {jax.tree_util.keystr(path)} has dtype "
                    f"{jnp.dtype(master.dtype).name}; expected at least {expected.name}."
                )

    def optimizer_param_template(self, visible_params: Any, master_params: Any) -> Any:
        if self.kind == "full_fp32":
            return master_params
        return visible_params

    def reconstruct_fp32(self, visible_params: Any, master_params: Any) -> Any:
        if self.kind == "split_bf16_int8":
            return reconstruct_split_params(visible_params, master_params)
        if self.kind == "full_fp32":
            return master_params
        return visible_params

    def aux_nbytes(self, visible_params: Any) -> int:
        leaves = array_leaves(visible_params)
        if self.kind == "none":
            return 0
        if self.kind == "split_bf16_int8":
            return sum(
                int(leaf.size)
                for leaf in leaves
                if jnp.dtype(leaf.dtype) == jnp.dtype(jnp.bfloat16)
            )
        return sum(
            int(
                leaf.size
                * master_leaf_dtype(leaf.dtype, self.master_param_dtype).itemsize
            )
            for leaf in leaves
        )

    def commit_per_leaf(
        self,
        visible_params: Any,
        master_residuals: Any,
        updates: Any,
        *,
        stochastic: bool,
        key: jax.Array | None,
        partition_axes: AxisName | None = None,
        project_params_fn: ProjectParamsFn | None = None,
        project_params_takes_frozen: bool = False,
        frozen: Any = _UNSET,
        caller: str = "_MasterStoragePolicy.commit_per_leaf",
    ) -> tuple[Any, Any]:
        """Apply updates to split ``(visible, master_residuals)`` leaf-locally."""
        if self.kind != "split_bf16_int8":
            raise ValueError(
                f"{caller}: commit_per_leaf is only valid for split_bf16_int8 policy."
            )
        leaves, treedef = jax.tree.flatten(visible_params, is_leaf=_is_aux_leaf)
        if stochastic:
            if key is None:
                raise ValueError(f"{caller}: stochastic rounding requires a PRNG key.")
            folded = _fold_partition_key(key, partition_axes)
            leaf_keys = (
                list(_key_to_words(jax.random.split(folded, len(leaves))))
                if leaves
                else []
            )
        else:
            leaf_keys = [None] * len(leaves)
        keys_tree = jax.tree.unflatten(treedef, leaf_keys)

        if project_params_fn is None:

            def _update_leaf(
                v: Any, r: Any, u: Any, k: jax.Array | None
            ) -> tuple[Any, Any]:
                if _is_aux_leaf(v) or _is_aux_leaf(u):
                    return v, r
                if r is None:
                    updated = jnp.asarray(v + u).astype(v.dtype)
                    return with_reference_sharding(updated, v), None
                return split_bf16_int8_add_update(v, r, u, stochastic=stochastic, key=k)

            mapped = jax.tree.map(
                _update_leaf,
                visible_params,
                master_residuals,
                updates,
                keys_tree,
                is_leaf=_is_aux_leaf,
            )
            next_visible, next_residuals = _unzip_leaf_tuple_tree(
                mapped, 2, like=visible_params, is_leaf=_is_aux_leaf
            )
            return next_visible, next_residuals

        def _candidate_leaf(v: Any, r: Any, u: Any) -> Any:
            if _is_aux_leaf(v) or _is_aux_leaf(u):
                return v
            if r is None:
                return with_reference_sharding(jnp.asarray(v + u).astype(v.dtype), v)
            return with_reference_sharding(
                split_bf16_int8_decode(v, r) + jnp.asarray(u, dtype=jnp.float32), v
            )

        candidate = jax.tree.map(
            _candidate_leaf,
            visible_params,
            master_residuals,
            updates,
            is_leaf=_is_aux_leaf,
        )
        projected = _apply_validated_projection(
            project_params_fn,
            candidate,
            caller=caller,
            frozen=frozen,
            takes_frozen=project_params_takes_frozen,
        )

        def _reencode_leaf(
            v: Any, r: Any, p: Any, k: jax.Array | None
        ) -> tuple[Any, Any]:
            if _is_aux_leaf(v):
                return v, r
            if r is None:
                return with_reference_sharding(p.astype(v.dtype), v), None
            hi, lo = split_bf16_int8_encode(p, stochastic=stochastic, key=k)
            # A coupled projection can move a coordinate with zero delta.
            keep = p == split_bf16_int8_decode(v, r)
            return (
                with_reference_sharding(jnp.where(keep, v, hi), v),
                with_reference_sharding(jnp.where(keep, r, lo), r),
            )

        mapped = jax.tree.map(
            _reencode_leaf,
            visible_params,
            master_residuals,
            projected,
            keys_tree,
            is_leaf=_is_aux_leaf,
        )
        next_visible, next_residuals = _unzip_leaf_tuple_tree(
            mapped, 2, like=visible_params, is_leaf=_is_aux_leaf
        )
        return next_visible, next_residuals


def validate_precision(
    trainable: Any,
    precision: PrecisionConfig,
    accumulation: AccumulationConfig,
) -> None:
    """Reject precision settings that the trainable tree cannot honor."""
    if jnp.dtype(precision.accumulation_dtype) != jnp.dtype(
        accumulation.accumulate_dtype
    ):
        raise ValueError(
            "PrecisionConfig.accumulation_dtype must match "
            "AccumulationConfig.accumulate_dtype, which controls gradient "
            f"accumulation; got {jnp.dtype(precision.accumulation_dtype).name} and "
            f"{jnp.dtype(accumulation.accumulate_dtype).name}."
        )
    dtypes = {jnp.dtype(leaf.dtype) for leaf in array_leaves(trainable)}
    if precision.master_params == "split":
        if jnp.dtype(jnp.float16) in dtypes:
            raise ValueError(
                "master_params='split' supports bfloat16 parameters only; "
                "keep float16 parameters with master_params='always'."
            )
        if any(jnp.issubdtype(dtype, jnp.complexfloating) for dtype in dtypes):
            raise ValueError(
                "master_params='split' does not support complex trainable parameters."
            )
        if jnp.dtype(jnp.bfloat16) not in dtypes:
            raise ValueError(
                "master_params='split' requires at least one bfloat16 trainable "
                "parameter; wider parameters already keep full precision."
            )
        _check_no_bf16_qat_latent_weights(trainable, caller="validate_precision")
        return

    if precision.parameter_rounding != "stochastic":
        return
    if jnp.dtype(jnp.float16) in dtypes:
        raise ValueError(
            "parameter_rounding='stochastic' supports bfloat16 parameters only; "
            "keep float16 parameters with master_params='always'."
        )
    if jnp.dtype(jnp.bfloat16) not in dtypes:
        raise ValueError(
            "parameter_rounding='stochastic' requires bfloat16 trainable "
            "parameters; wider parameters already keep small updates."
        )


def precision_report(
    trainable: Any,
    precision: PrecisionConfig,
    accumulation: AccumulationConfig,
    *,
    moment_storage: str,
    moment_rounding: str,
) -> PrecisionReport:
    """Describe the resolved storage, rounding, and memory of a precision policy."""
    leaves = array_leaves(trainable)
    dtypes = tuple(dict.fromkeys(jnp.dtype(leaf.dtype).name for leaf in leaves))
    policy = _MasterStoragePolicy.from_precision(trainable, precision)
    masters = policy.kind != "none"
    low_precision = any(jnp.dtype(leaf.dtype) in _LOW_PRECISION for leaf in leaves)
    mode: PrecisionMode
    if policy.kind == "split_bf16_int8":
        mode = "master_split_bf16"
        master_param_dtypes: tuple[str, ...] = ("int8",)
        cast_back: str | None = "split_bf16_int8"
    elif masters and low_precision:
        mode = "master_mixed_precision"
        master_dtypes = [
            master_leaf_dtype(leaf.dtype, precision.master_param_dtype)
            for leaf in leaves
        ]
        master_param_dtypes = tuple(dict.fromkeys(d.name for d in master_dtypes))
        cast_back = precision.cast_back
    elif masters:
        mode = "full_precision"
        master_dtypes = [
            master_leaf_dtype(leaf.dtype, precision.master_param_dtype)
            for leaf in leaves
        ]
        master_param_dtypes = tuple(dict.fromkeys(d.name for d in master_dtypes))
        cast_back = precision.cast_back
    elif low_precision and precision.parameter_rounding == "stochastic":
        mode = "master_free_stochastic"
        master_param_dtypes = ()
        cast_back = None
    elif low_precision:
        mode = "master_free_nearest"
        master_param_dtypes = ()
        cast_back = None
    else:
        mode = "full_precision"
        master_param_dtypes = ()
        cast_back = None
    expected = precision.expected_model_compute_dtype
    return PrecisionReport(
        mode=mode,
        trainable_dtypes=dtypes,
        master_params=masters,
        master_param_dtypes=master_param_dtypes,
        cast_back=cast_back,
        parameter_rounding=precision.parameter_rounding,
        gradient_dtype=jnp.dtype(precision.gradient_dtype).name,
        accumulation_dtype=jnp.dtype(accumulation.accumulate_dtype).name,
        moment_storage=moment_storage,
        moment_rounding=moment_rounding,
        loss_scale=precision.loss_scale,
        expected_model_compute_dtype=None
        if expected is None
        else jnp.dtype(expected).name,
        visible_param_bytes=sum(
            int(leaf.size * leaf.dtype.itemsize) for leaf in leaves
        ),
        master_param_bytes=policy.aux_nbytes(trainable),
    )
