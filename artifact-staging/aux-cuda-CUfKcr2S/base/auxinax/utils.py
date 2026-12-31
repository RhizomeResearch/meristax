import math
import os
import sys
from collections.abc import Callable
from numbers import Real
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.core
import jax.numpy as jnp
import optax

from auxinax._storage import (
    _key_to_words,
    _needs_bf16_stochastic_key,
    _stochastic_round_bf16,  # noqa: F401
    _store_float_leaf,
)

MomentumAccumulator = Literal["ema", "heavy_ball"]
MaskOrFn = Any | Callable[[optax.Params], Any] | None
ProjectParamsFn = Callable[[Any], Any] | Callable[[Any, Any], Any]

_UNSET = object()
_AUXINAX_SKIP_FILE_PREFIXES = tuple(
    dict.fromkeys(
        (
            os.path.dirname(os.path.abspath(__file__)) + os.sep,
            os.path.dirname(os.path.realpath(__file__)) + os.sep,
        )
    )
)


def _safe_increment(count: jax.typing.ArrayLike) -> jax.Array:
    """Return ``optax.safe_increment(count)`` typed as an array.

    Optax 0.2.8 annotates the result as ``ArrayLike`` and 0.2.9 as ``Array``. A
    cast is needed under the first and redundant under the second, while
    ``jnp.asarray`` types both and traces to the same program.
    """
    return jnp.asarray(optax.safe_increment(count))


def _reject_complex_tree(tree: Any, family: str) -> None:
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        if hasattr(leaf, "dtype") and jnp.issubdtype(
            jnp.dtype(leaf.dtype), jnp.complexfloating
        ):
            raise ValueError(
                f"{family} does not support complex leaves; found one at "
                f"{jax.tree_util.keystr(path)}."
            )


def _is_aux_leaf(x: Any) -> bool:
    return x is None or isinstance(x, optax.MaskedNode)


@jax.jit
def _array_all_finite(x: jax.Array) -> jax.Array:
    return jnp.all(jnp.isfinite(x))


def _tree_inexact_all_finite(
    tree: Any, *, check_python_scalars: bool = False
) -> jax.Array:
    """Return whether all inexact leaves in ``tree`` are finite using cached checks."""
    flags: list[jax.Array] = []
    for leaf in jax.tree.leaves(tree, is_leaf=lambda x: x is None):
        if _is_aux_leaf(leaf):
            continue
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None:
            if jnp.issubdtype(dtype, jnp.inexact):
                flags.append(_array_all_finite(leaf))
        elif check_python_scalars and isinstance(leaf, (float, complex)):
            is_fin = (
                math.isfinite(leaf.real) and math.isfinite(leaf.imag)
                if isinstance(leaf, complex)
                else math.isfinite(leaf)
            )
            flags.append(jnp.asarray(is_fin, dtype=jnp.bool_))
    if not flags:
        return jnp.ones([], dtype=jnp.bool_)
    if len(flags) == 1:
        return flags[0]
    return jnp.all(jnp.stack(flags))


def _select_scalar(cond_b: jax.Array, on_true: Any, on_false: Any) -> jax.Array:
    """Select between matching arrays via ``lax.select`` without ``jnp.where`` dispatch."""
    if (
        cond_b.ndim == 0
        and isinstance(on_true, (jax.Array, jax.core.Tracer))
        and isinstance(on_false, (jax.Array, jax.core.Tracer))
        and on_true.shape == on_false.shape
        and on_true.dtype == on_false.dtype
    ):
        return jax.lax.select(cond_b, on_true, on_false)
    return jnp.where(cond_b, on_true, on_false)


def _check_lignax_roles(
    tree: Any,
    caller: str,
    *,
    forbidden_roles: frozenset[str],
    leaf_predicate: Callable[[Any], bool] | None = None,
    message_fn: Callable[[str, tuple[Any, ...], Any, str], str] | None = None,
) -> None:
    """Passively inspect ``lignax.roles`` without importing ``lignax``."""
    lignax_mod = sys.modules.get("lignax")
    if lignax_mod is None:
        return
    roles_fn = getattr(lignax_mod, "roles", None)
    if not callable(roles_fn):
        return

    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(
        tree, is_leaf=_is_aux_leaf
    )
    has_masked = any(isinstance(leaf, optax.MaskedNode) for _, leaf in leaves_with_path)
    if has_masked:
        clean_tree = jax.tree.map(
            lambda x: None if isinstance(x, optax.MaskedNode) else x,
            tree,
            is_leaf=_is_aux_leaf,
        )
    else:
        clean_tree = tree

    roles_tree = roles_fn(clean_tree)
    clean_entries, _ = jax.tree_util.tree_flatten_with_path(
        clean_tree, is_leaf=lambda x: x is None
    )
    role_leaves, _ = jax.tree_util.tree_flatten(roles_tree, is_leaf=lambda x: x is None)
    for (path, leaf), role in zip(clean_entries, role_leaves, strict=True):
        if leaf is None:
            continue
        if role in forbidden_roles and (leaf_predicate is None or leaf_predicate(leaf)):
            if message_fn is not None:
                raise ValueError(message_fn(caller, path, leaf, role))
            raise ValueError(
                f"{caller} received a forbidden leaf at {jax.tree_util.keystr(path)} "
                f"(role={role!r})."
            )


def _check_lignax_frozen_leaves(tree: Any, caller: str) -> None:
    _check_lignax_roles(
        tree,
        caller,
        forbidden_roles=frozenset({"quant.frozen"}),
        message_fn=lambda caller, path, _leaf, role: (
            f"{caller} received an active frozen quantization leaf at "
            f"{jax.tree_util.keystr(path)} (role={role!r}). "
            "Partition frozen leaves (e.g., via lignax.trainable_mask or "
            "equinox.partition) before optimizer initialization."
        ),
    )


def _is_inexact_array_leaf(leaf: Any) -> bool:
    return (
        hasattr(leaf, "dtype")
        and hasattr(leaf, "shape")
        and leaf.dtype is not None
        and bool(jnp.issubdtype(leaf.dtype, jnp.inexact))
    )


def _is_inexact_leaf(leaf: Any) -> bool:
    if isinstance(leaf, (bool, int)):
        return False
    if hasattr(leaf, "dtype"):
        return leaf.dtype is not None and bool(jnp.issubdtype(leaf.dtype, jnp.inexact))
    return isinstance(leaf, (float, complex))


def _require_trainable_tree(
    tree: Any,
    caller: str,
    *,
    check_lignax: bool = True,
) -> None:
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree, is_leaf=_is_aux_leaf)[
        0
    ]:
        if _is_aux_leaf(leaf):
            continue
        if not _is_inexact_array_leaf(leaf):
            dtype_desc = getattr(leaf, "dtype", type(leaf).__name__)
            raise TypeError(
                f"{caller} requires floating-point or complex trainable leaves; "
                f"found non-inexact leaf at {jax.tree_util.keystr(path)} "
                f"(dtype={dtype_desc}). Partition frozen leaves (e.g., via "
                "lignax.trainable_mask or equinox.partition) before optimizer "
                "initialization."
            )
    if check_lignax:
        _check_lignax_frozen_leaves(tree, caller)


def _validate_projection_mode(
    project_params_fn: ProjectParamsFn | None,
    project_params_takes_frozen: bool,
    *,
    caller: str,
) -> None:
    if type(project_params_takes_frozen) is not bool:
        raise TypeError(
            f"{caller}: project_params_takes_frozen must be a bool, "
            f"got {type(project_params_takes_frozen).__name__}."
        )
    if project_params_fn is not None and not callable(project_params_fn):
        raise TypeError(
            f"{caller}: project_params_fn must be callable or None, "
            f"got {type(project_params_fn).__name__}."
        )
    if project_params_takes_frozen and project_params_fn is None:
        raise ValueError(
            f"{caller}: project_params_takes_frozen=True requires "
            "project_params_fn to be provided."
        )


def _apply_validated_projection(
    project_fn: ProjectParamsFn,
    candidate: Any,
    *,
    caller: str,
    frozen: Any = _UNSET,
    takes_frozen: bool = False,
) -> Any:
    if takes_frozen:
        if frozen is _UNSET:
            raise ValueError(
                f"{caller}: frozen must be provided when "
                "project_params_takes_frozen=True."
            )
        projected = cast(Callable[[Any, Any], Any], project_fn)(candidate, frozen)
    else:
        projected = cast(Callable[[Any], Any], project_fn)(candidate)
    raw_entries, raw_def = jax.tree_util.tree_flatten_with_path(
        candidate, is_leaf=_is_aux_leaf
    )
    proj_leaves, proj_def = jax.tree_util.tree_flatten(projected, is_leaf=_is_aux_leaf)
    if raw_def != proj_def:
        raise ValueError(
            f"{caller}: project_params_fn changed PyTree structure "
            f"(expected {raw_def}, got {proj_def})."
        )

    merged_leaves: list[Any] = []
    for (path, raw_leaf), proj_leaf in zip(raw_entries, proj_leaves, strict=True):
        if raw_leaf is None:
            if proj_leaf is not None:
                raise ValueError(
                    f"{caller}: project_params_fn changed None leaf at "
                    f"{jax.tree_util.keystr(path)} to {type(proj_leaf).__name__}."
                )
            merged_leaves.append(raw_leaf)
            continue
        if isinstance(raw_leaf, optax.MaskedNode):
            if not isinstance(proj_leaf, optax.MaskedNode):
                raise ValueError(
                    f"{caller}: project_params_fn changed MaskedNode leaf at "
                    f"{jax.tree_util.keystr(path)} to {type(proj_leaf).__name__}."
                )
            merged_leaves.append(raw_leaf)
            continue
        if _is_aux_leaf(proj_leaf):
            raise ValueError(
                f"{caller}: project_params_fn replaced active leaf at "
                f"{jax.tree_util.keystr(path)} with {type(proj_leaf).__name__}."
            )
        if not hasattr(proj_leaf, "shape") or not hasattr(proj_leaf, "dtype"):
            raise ValueError(
                f"{caller}: project_params_fn returned non-array leaf at "
                f"{jax.tree_util.keystr(path)} ({type(proj_leaf).__name__})."
            )
        if proj_leaf is raw_leaf:
            merged_leaves.append(raw_leaf)
            continue
        raw_arr = jnp.asarray(raw_leaf)
        proj_arr = jnp.asarray(proj_leaf)
        if proj_arr.shape != raw_arr.shape:
            raise ValueError(
                f"{caller}: project_params_fn changed shape at "
                f"{jax.tree_util.keystr(path)} from {raw_arr.shape} to {proj_arr.shape}."
            )
        if proj_arr.dtype != raw_arr.dtype:
            raise ValueError(
                f"{caller}: project_params_fn changed dtype at "
                f"{jax.tree_util.keystr(path)} from {raw_arr.dtype} to {proj_arr.dtype}."
            )
        merged = jnp.where(jnp.isfinite(raw_arr), proj_arr, raw_arr)
        merged_leaves.append(with_reference_sharding(merged, raw_leaf))
    return jax.tree_util.tree_unflatten(raw_def, merged_leaves)


def _map_non_aux(fn: Callable[[jax.Array], jax.Array], tree: Any) -> Any:
    return jax.tree.map(
        lambda x: x if _is_aux_leaf(x) else fn(x),
        tree,
        is_leaf=_is_aux_leaf,
    )


def _zeros_like_tree(params: optax.Params, dtype: jax.typing.DTypeLike) -> optax.Params:
    target_dtype = jnp.dtype(dtype)

    def _zeros_leaf(x):
        if _is_aux_leaf(x):
            return x
        leaf_dtype = (
            jnp.complex64
            if jnp.issubdtype(x.dtype, jnp.complexfloating)
            and not jnp.issubdtype(target_dtype, jnp.complexfloating)
            else target_dtype
        )
        return zeros_like_preserving_sharding(x, leaf_dtype)

    return jax.tree.map(
        _zeros_leaf,
        params,
        is_leaf=_is_aux_leaf,
    )


def _cast_state_tree(tree: optax.Params, dtype: jax.typing.DTypeLike) -> optax.Params:
    target_dtype = jnp.dtype(dtype)

    def _cast_leaf(x):
        if _is_aux_leaf(x):
            return x
        if jnp.issubdtype(x.dtype, jnp.complexfloating) and not jnp.issubdtype(
            target_dtype, jnp.complexfloating
        ):
            return astype_preserving_sharding(x, jnp.complex64)
        return astype_preserving_sharding(x, target_dtype)

    return jax.tree.map(
        _cast_leaf,
        tree,
        is_leaf=_is_aux_leaf,
    )


def _init_magma_state(params: optax.Params) -> optax.Params:
    return jax.tree.map(
        lambda x: x if _is_aux_leaf(x) else jnp.array(0.5, dtype=jnp.float32),
        params,
        is_leaf=_is_aux_leaf,
    )


def _is_rbg_key(key: jax.Array) -> bool:
    return str(jax.random.key_impl(key)) in ("rbg", "unsafe_rbg")


def _map_with_keys(fn: Callable[..., Any], keys: jax.Array, *args: Any) -> Any:
    """Map independent streams, including RBG whose vmap samples from only the first key."""
    if _is_rbg_key(keys):
        return jax.lax.map(lambda inputs: fn(*inputs), (keys, *args))
    return jax.vmap(fn)(keys, *args)


def _shared_prng_key(key: jax.Array, axis_name: str | None) -> jax.Array:
    """Use one full key for a random choice shared across a mapped axis."""
    if axis_name is None:
        return key
    bits = jax.random.key_data(key)
    bits = jax.lax.psum(
        jnp.where(jax.lax.axis_index(axis_name) == 0, bits, 0), axis_name
    )
    return jax.random.wrap_key_data(bits, impl=jax.random.key_impl(key))


def _fresh_prng_key(key: jax.Array | None, seed: int = 42) -> jax.Array:
    """Return a fresh PRNG key buffer for optimizer state initialization."""
    source = jax.random.PRNGKey(seed) if key is None else key
    return jnp.array(source, copy=True)


def _apply_weight_decay_leaf(
    update: jax.Array,
    param: jax.Array,
    weight_decay_step: jax.typing.ArrayLike,
    mask: Any = True,
) -> jax.Array:
    """Add decoupled weight decay to one update leaf with array-mask support."""
    if _is_aux_leaf(update) or _is_aux_leaf(param) or _is_aux_leaf(mask):
        return update

    decayed_update = update + weight_decay_step * param.astype(update.dtype)
    return jnp.where(jnp.asarray(mask, dtype=jnp.bool_), decayed_update, update)


def _resolve_scalar(
    value: optax.ScalarOrSchedule,
    count: jax.Array,
) -> jax.typing.ArrayLike:
    """Resolve a scalar-or-schedule value at the given optimizer count."""
    if callable(value):
        return cast(Callable[[jax.typing.ArrayLike], jax.typing.ArrayLike], value)(
            count
        )
    return value


def _has_nonzero_or_scheduled(value: optax.ScalarOrSchedule) -> bool:
    """Return True when weight decay can affect updates."""
    if isinstance(value, Real):
        _validate_nonnegative_static_scalar("weight_decay", float(value))
        return bool(value != 0.0)
    return True


def _validate_positive_static_scalar(
    name: str,
    value: jax.typing.ArrayLike | None,
) -> None:
    """Validate static scalars that must be positive."""
    if isinstance(value, Real) and not 0.0 < float(value) < math.inf:
        raise ValueError(f"{name} must be positive, got {value!r}.")


def _validate_nonnegative_static_scalar(
    name: str,
    value: jax.typing.ArrayLike | None,
) -> None:
    """Validate static scalars that must be nonnegative."""
    if isinstance(value, Real) and not 0.0 <= float(value) < math.inf:
        raise ValueError(f"{name} must be nonnegative, got {value!r}.")


def _validate_beta_static_scalar(
    name: str,
    value: jax.typing.ArrayLike | None,
) -> None:
    """Validate static scalars that must be in [0, 1)."""
    if isinstance(value, Real) and not 0.0 <= float(value) < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value!r}.")


def _validate_grad_clip_max_amps(
    grad_clip_max_amps: float | tuple[float, float] | None,
) -> None:
    """Validate static post-shaping clipping thresholds."""
    if grad_clip_max_amps is None:
        return
    if isinstance(grad_clip_max_amps, tuple):
        max_rms, max_val = grad_clip_max_amps
        _validate_positive_static_scalar("grad_clip_max_amps[0]", max_rms)
        _validate_positive_static_scalar("grad_clip_max_amps[1]", max_val)
        return
    _validate_positive_static_scalar("grad_clip_max_amps", grad_clip_max_amps)


def _is_mask_callable(mask: Any) -> bool:
    callable_leaves = jax.tree.leaves(jax.tree.map(callable, mask))
    return callable(mask) and len(callable_leaves) > 0 and all(callable_leaves)


def _resolve_mask(
    mask: MaskOrFn,
    params: optax.Params,
    default_fn: Callable[[optax.Params], optax.Params] | None = None,
) -> optax.Params | None:
    """Resolve a callable-or-tree mask, optionally using a default when unset."""
    if mask is None:
        return None if default_fn is None else default_fn(params)
    if _is_mask_callable(mask):
        return cast(Callable[[optax.Params], Any], mask)(params)
    return cast(optax.Params, mask)


def _apply_weight_decay_tree(
    updates: optax.Updates,
    params: optax.Params,
    weight_decay_step: jax.typing.ArrayLike,
    weight_decay_mask: optax.Params | None = None,
    *,
    is_leaf: Callable[[Any], bool] = _is_aux_leaf,
) -> optax.Updates:
    """Apply decoupled weight decay across a tree with optional array masks."""
    _validate_nonnegative_static_scalar("weight_decay", weight_decay_step)
    if weight_decay_mask is None:
        return jax.tree.map(
            lambda u, p: _apply_weight_decay_leaf(u, p, weight_decay_step),
            updates,
            params,
            is_leaf=is_leaf,
        )
    return jax.tree.map(
        lambda u, p, m: _apply_weight_decay_leaf(u, p, weight_decay_step, m),
        updates,
        params,
        jax.tree.broadcast(weight_decay_mask, updates, is_leaf=is_leaf),
        is_leaf=is_leaf,
    )


def _add_decayed_weights(
    rate: optax.ScalarOrSchedule, mask: MaskOrFn = None
) -> optax.GradientTransformation:
    """Keep the decay product wide while Optax handles masking and scheduling."""
    # A weak scalar multiplies the FP16 parameter before adding the FP32 update.
    if callable(rate):
        return optax.add_decayed_weights(
            lambda count: jnp.asarray(rate(count), dtype=jnp.float32), mask
        )
    _validate_nonnegative_static_scalar("weight_decay", rate)
    return optax.add_decayed_weights(jnp.asarray(rate, dtype=jnp.float32), mask)


def _run_if(pred: jax.Array, fn: Callable[[Any], Any], operand: Any) -> Any:
    """Return ``fn(operand)`` when ``pred`` holds and ``operand`` otherwise.

    Use it to skip expensive, usually-idle work such as a preconditioner
    refresh. A ``lax.cond`` that XLA captures into a CUDA graph costs about
    390 ms per execution on H100 GPUs with NVIDIA driver 595.91 (JAX 0.11 and
    0.12), even when its branch is not taken; driver 580.173 and A100, B200 and
    RTX GPUs do not stall. XLA does not capture while loops into CUDA graphs
    by default, so this zero-or-one-trip loop skips the work without that
    stall. Each loop still splits the surrounding CUDA graph, so skip related
    work in one call rather than one per leaf. ``fn`` must return a tree with
    ``operand``'s structure and dtypes. For cheap work, compute it and select
    with ``jnp.where`` instead.
    """

    def run(carry):
        _, value = carry
        return jnp.zeros([], dtype=jnp.bool_), fn(value)

    _, result = jax.lax.while_loop(
        lambda carry: carry[0], run, (jnp.asarray(pred, dtype=jnp.bool_), operand)
    )
    return result


def add_tiny(x):
    """Add smallest normal number to avoid division by zero."""
    return x + jnp.finfo(x.dtype).tiny


AxisName = str | tuple[str, ...]


def _is_single_device_sharding(sharding: Any) -> bool:
    """Recognize plain device placement across supported JAX versions."""
    if hasattr(jax.sharding, "is_single_device_sharding"):
        return jax.sharding.is_single_device_sharding(sharding)
    return isinstance(sharding, jax.sharding.SingleDeviceSharding)


def with_reference_sharding(value: Any, reference: Any) -> Any:
    """Constrain ``value`` to the same JAX sharding as ``reference`` when possible."""

    if value is None or reference is None:
        return value
    sharding = getattr(reference, "sharding", None)
    if sharding is None or not hasattr(value, "shape"):
        return value
    if getattr(value, "sharding", None) == sharding:
        return value
    return jax.lax.with_sharding_constraint(value, sharding)


def astype_preserving_sharding(
    value: Any, dtype: Any, reference: Any | None = None
) -> Any:
    """Cast an array and keep its reference sharding explicit."""

    if value is None:
        return None
    cast = value.astype(dtype)
    return with_reference_sharding(cast, value if reference is None else reference)


def zeros_like_preserving_sharding(value: Any, dtype: Any | None = None) -> Any:
    """Create zeros that explicitly follow the input leaf's sharding."""

    if value is None:
        return None
    zeros = (
        jnp.zeros_like(value) if dtype is None else jnp.zeros_like(value, dtype=dtype)
    )
    return with_reference_sharding(zeros, value)


def dist_reduce(
    x: jax.Array,
    axis_name: AxisName | None,
    op: str = "mean",
) -> jax.Array:
    """Applies a distributed reduction (pmean, pmax, psum) if an axis name is provided.

    Args:
        x: The input array.
        axis_name: The name of the mapped axis (e.g., 'batch'). If None, returns x unchanged.
        op: The reduction operation ('mean', 'max', 'sum').

    Returns:
        The reduced array across devices.
    """
    if op not in ("mean", "max", "sum"):
        raise ValueError(f"op must be one of 'mean', 'max', or 'sum', got {op!r}.")
    if axis_name is None:
        return x
    if op == "mean":
        return jax.lax.pmean(x, axis_name=axis_name)
    if op == "max":
        return jax.lax.pmax(x, axis_name=axis_name)
    return jax.lax.psum(x, axis_name=axis_name)


def resolve_partition_norm_axis_name(
    *,
    axis_name: AxisName | None = None,
    partition_axis_names: AxisName | None = None,
    replicated_axis_names: AxisName | None = None,
) -> AxisName | None:
    """Resolve the collective axes that own parameter-value shards.

    ``axis_name`` is the legacy distributed-axis argument. When
    ``partition_axis_names`` is provided it wins, because replicated axes must
    not contribute to the squared parameter norm. When only legacy
    ``axis_name`` is present, explicit ``replicated_axis_names`` are filtered
    out.
    """

    partition_axes = _axis_name_tuple(partition_axis_names)
    replicated_axes = _axis_name_tuple(replicated_axis_names)
    overlap = set(partition_axes) & set(replicated_axes)
    if overlap:
        raise ValueError(
            "partition_axis_names and replicated_axis_names must be disjoint: "
            f"{tuple(sorted(overlap))!r}."
        )
    if partition_axis_names is not None:
        return _axis_name_or_none(partition_axes)

    axes = _axis_name_tuple(axis_name)
    if not axes:
        return None
    if replicated_axes:
        axes = tuple(axis for axis in axes if axis not in replicated_axes)
    return _axis_name_or_none(axes)


def _axis_name_tuple(axis_name: AxisName | None) -> tuple[str, ...]:
    if axis_name is None:
        return ()
    if isinstance(axis_name, str):
        return (axis_name,)
    return tuple(axis_name)


def _axis_name_or_none(axis_names: tuple[str, ...]) -> AxisName | None:
    if not axis_names:
        return None
    if len(axis_names) == 1:
        return axis_names[0]
    return axis_names


def _bias_correction(
    beta: jax.typing.ArrayLike, step: jax.typing.ArrayLike
) -> jax.Array:
    """Compute 1 - beta**step without cancellation for beta close to one."""
    if isinstance(beta, Real):
        value = float(beta)
        log_beta = math.log(value) if value > 0 else -math.inf
    else:
        log_beta = jnp.log(jnp.asarray(beta, jnp.float32))
    return -jnp.expm1(step * jnp.asarray(log_beta, jnp.float32))


def _safe_bias_correction(tree, factor):
    """Safely bypasses MaskedNodes to prevent division TypeErrors in partitioned graphs."""
    return jax.tree.map(
        lambda t: t if _is_aux_leaf(t) else t / factor,
        tree,
        is_leaf=_is_aux_leaf,
    )


def _momentum_grad_scale(
    decay: jax.typing.ArrayLike,
    momentum_accumulator: MomentumAccumulator,
) -> jax.Array:
    if momentum_accumulator == "ema":
        if isinstance(decay, Real) and decay != 0.5:
            return jnp.float32(1.0 - decay)
        # With equal weights XLA can factor the sum into (g + m) / 2,
        # overflowing a representable average. Only fence the scalar.
        return jax.lax.optimization_barrier(1.0 - jnp.asarray(decay, jnp.float32))
    if momentum_accumulator == "heavy_ball":
        return jnp.array(1.0, dtype=jnp.float32)
    raise ValueError(
        "momentum_accumulator must be 'ema' or 'heavy_ball', got "
        f"{momentum_accumulator!r}."
    )


def _squared_magnitude_f32(
    x: jax.Array,
    *,
    weight: jax.typing.ArrayLike = 1.0,
) -> jax.Array:
    """Return weight * |x|², promoting and applying the weight before squaring."""

    def square(component):
        value = component.astype(jnp.float32)
        return (weight * value) * value

    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        return square(x.real) + square(x.imag)
    return square(x)


@jax.jit(static_argnames=("axis", "keepdims"))
def _max_component(
    x: jax.Array, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> jax.Array:
    x = jax.lax.stop_gradient(x)
    magnitude = jnp.abs(x.real)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        magnitude = jnp.maximum(magnitude, jnp.abs(x.imag))
    return jnp.max(magnitude, axis=axis, keepdims=keepdims, initial=0).astype(
        jnp.float32
    )


@jax.jit(static_argnames=("axis", "keepdims"))
def _scaled_sum_squares(
    x: jax.Array,
    scale: jax.Array,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> jax.Array:
    return jnp.sum(_squared_magnitude_f32(x * scale), axis=axis, keepdims=keepdims)


def _norm_prescale(peak: jax.Array) -> jax.Array:
    """Bound FP32 squares and the reciprocal norm used in reverse mode."""
    # The upper two bands avoid a jump from 2**40 to 2**-56. With the
    # latter, the cotangent of sqrt would overflow after undoing 2**-96.
    return jnp.where(
        peak > 2.0**80,
        2.0**-96,
        jnp.where(peak > 2.0**40, 2.0**-56, jnp.where(peak < 2.0**-40, 2.0**80, 1.0)),
    ).astype(jnp.float32)


def _sqrt_norm(total: jax.Array) -> jax.Array:
    # Define a zero derivative at the origin, including for a masked SAM step.
    return jnp.where(total == 0, 0, jnp.sqrt(jnp.where(total == 0, 1, total)))


@jax.jit(static_argnames=("axis", "keepdims", "axis_name"))
def _scaled_array_l2_norm(
    x: jax.Array,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    axis_name: AxisName | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return (norm(scale * x), scale) in FP32, reducing the same axes in both.

    Real and complex inputs share a power-of-two scale per reduction slice.
    Only pass a named partition axis when the caller supplies local shards.
    """
    peak = _max_component(x, axis, keepdims=axis is not None or keepdims)
    scale = _norm_prescale(dist_reduce(peak, axis_name, "max"))
    total = _scaled_sum_squares(x, scale, axis, keepdims=keepdims)
    norm = _sqrt_norm(dist_reduce(total, axis_name, "sum"))
    return norm, scale.reshape(norm.shape)


def _scaled_l2_norm(
    tree: Any, axis_name: AxisName | None
) -> tuple[jax.Array, jax.Array]:
    """Return (norm(scale * tree), scale) without squaring extreme gradients."""
    leaves = [x for x in jax.tree.leaves(tree) if hasattr(x, "dtype")]
    if not leaves:
        return jnp.float32(0.0), jnp.float32(1.0)
    if len(leaves) == 1:
        return _scaled_array_l2_norm(leaves[0], axis_name=axis_name)
    peak = jnp.max(jnp.stack([_max_component(x) for x in leaves]))
    peak = dist_reduce(peak, axis_name, "max")
    scale = _norm_prescale(peak)
    sums = jnp.stack([_scaled_sum_squares(x, scale) for x in leaves])
    total = dist_reduce(jnp.sum(sums), axis_name, "sum")
    return _sqrt_norm(total), scale


def _global_clip(
    tree: Any,
    max_norm: float | jax.Array,
    axis_name: AxisName | None,
    *,
    rms: bool = False,
    input_scale: float | jax.Array = 1.0,
) -> tuple[Any, jax.Array, jax.Array]:
    """Return scaled updates, a clipping flag and the input norm's finiteness."""
    norm, scale = _scaled_l2_norm(tree, axis_name)
    if rms:
        count = sum(x.size for x in jax.tree.leaves(tree))
        size = dist_reduce(jnp.float32(count), axis_name, "sum")
        norm = norm * jax.lax.rsqrt(jnp.maximum(size, 1))
    finite = jnp.isfinite(norm)
    clipped = finite & (norm > max_norm * scale * input_scale)
    # A positive input scale cancels when clipping. Restore units only for
    # smaller directions, without ever constructing an overflowing norm.
    prescale = jnp.where(clipped, scale, 1)
    factor = jnp.where(clipped, max_norm / jnp.where(clipped, norm, 1), 1 / input_scale)

    def apply(x):
        # Raw gradient dtype determines both noise and epsilon in KronWhiten.
        # Post-projection RMS clipping keeps its FP32 working precision.
        value = x * prescale * factor
        return value if rms else value.astype(x.dtype)

    return _map_non_aux(apply, tree), clipped, finite


def _tree_stochastic_cast(
    tree: optax.Params, target_dtype: Any, key: jax.Array
) -> optax.Params:
    """Safely maps stochastic rounding across a PyTree while ignoring Partitioning masks
    and non-differentiable static leaves (e.g., Equinox Callables).

    Args:
        tree: The input PyTree of parameters or updates.
        target_dtype: The target dtype for casting.
        key: A PRNG key for generating noise during rounding.

    Returns:
        A new PyTree with the casted and stochastically rounded leaves.
    """
    leaves, treedef = jax.tree.flatten(tree, is_leaf=_is_aux_leaf)
    if not leaves:
        return tree
    keys = _key_to_words(jax.random.split(key, len(leaves)))

    canonical_target_dtype = jnp.dtype(target_dtype)

    def _cast_leaf(leaf, k):
        # Short-circuit MaskedNodes and static Callables before ANY cast attempt.
        # This completely replaces the unsafe `optax.tree.cast` fast-path.
        if _is_aux_leaf(leaf) or not hasattr(leaf, "dtype"):
            return leaf
        return _store_float_leaf(
            leaf,
            canonical_target_dtype,
            key=k,
            stochastic=True,
            preserve_complex=True,
            reference=leaf,
        )

    rounded_leaves = [_cast_leaf(leaf, k) for leaf, k in zip(leaves, keys)]
    return jax.tree.unflatten(treedef, rounded_leaves)


def _store_moment_tree(
    tree: optax.Params,
    dtype: jax.typing.DTypeLike,
    key: jax.Array | None,
    *,
    sr_key: jax.Array | None = None,
) -> tuple[optax.Params, jax.Array | None]:
    """Store a moment tree, using stochastic rounding for BF16 state."""
    target_dtype = jnp.dtype(dtype)
    if _needs_bf16_stochastic_key(target_dtype):
        if sr_key is None:
            key, sr_key = jax.random.split(cast(jax.Array, key), 2)
        return _tree_stochastic_cast(tree, target_dtype, sr_key), key
    return _cast_state_tree(tree, target_dtype), key


def _unzip_leaf_tuple_tree(
    tree: optax.Params,
    width: int,
    *,
    like: optax.Params,
    is_leaf: Callable[[Any], bool] | None = None,
) -> tuple[optax.Params, ...]:
    """Split per-leaf ``width``-tuples into ``width`` trees shaped like ``like``.

    ``like`` and ``is_leaf`` are the first tree and predicate of the map that
    produced ``tree``. The split follows that structure because a parameter
    container can itself be a tuple of ``width`` leaves.
    """
    treedef = jax.tree.structure(like, is_leaf=is_leaf)
    rows = treedef.flatten_up_to(tree)
    return tuple(treedef.unflatten([row[i] for row in rows]) for i in range(width))


def _tree_update_moment_f32(
    updates: optax.Updates,
    moments: optax.Updates,
    decay: jax.typing.ArrayLike,
    *,
    momentum_accumulator: MomentumAccumulator = "ema",
) -> optax.Updates:
    """
    Prevents accumulator truncation. Optax internally casts to the state's dtype.
    This enforces strict FP32 calculation regardless of the state's storage precision.
    """
    decay32 = jnp.asarray(decay, dtype=jnp.float32)
    grad_scale = _momentum_grad_scale(decay, momentum_accumulator)

    def _update_moment_f32(g, t):
        if _is_aux_leaf(g) or _is_aux_leaf(t):
            return g
        compute_dtype = (
            jnp.complex64
            if jnp.issubdtype(g.dtype, jnp.complexfloating)
            or jnp.issubdtype(t.dtype, jnp.complexfloating)
            else jnp.float32
        )
        return grad_scale * g.astype(compute_dtype) + decay32 * t.astype(compute_dtype)

    return jax.tree.map(
        _update_moment_f32,
        updates,
        moments,
        is_leaf=_is_aux_leaf,
    )


def _tree_bias_correction_momentum(
    tree: optax.Updates,
    decay: jax.typing.ArrayLike,
    count: jax.typing.ArrayLike,
    *,
    momentum_accumulator: MomentumAccumulator,
) -> optax.Updates:
    if momentum_accumulator == "heavy_ball":
        return _cast_state_tree(tree, jnp.float32)
    correction = _bias_correction(decay, count)
    return _safe_bias_correction(tree, correction)


class FirstMomentRuntime(NamedTuple):
    """Prepared first-moment state for Muon-family matrix transforms."""

    count: jax.Array
    mu: optax.Updates
    direction: optax.Updates
    mu_stored: optax.Updates
    key: jax.Array | None
    sr_key: jax.Array | None
    extra_keys: tuple[jax.Array, ...]


def _init_first_moment_tree(
    params: optax.Params,
    mu_dtype: Any,
    *,
    forbidden_axes: tuple[int, ...] = (),
    resolved_fallback: jax.typing.DTypeLike = jnp.float32,
) -> optax.Params:
    """Initialize first-moment storage for float dtypes or a ``StateCodec``."""
    from auxinax.optim.codecs import StateCodec

    if isinstance(mu_dtype, StateCodec):
        return jax.tree.map(
            lambda x: (
                x
                if _is_aux_leaf(x)
                else mu_dtype.init_leaf(
                    x,
                    role="mu",
                    forbidden_axes=forbidden_axes,
                    resolved_fallback=resolved_fallback,
                )
            ),
            params,
            is_leaf=_is_aux_leaf,
        )
    return _zeros_like_tree(params, mu_dtype)


def _split_first_moment_keys(
    key: jax.Array | None,
    dtype: Any,
    *,
    reserve_sr_key: bool,
    extra_key_count: int,
    needs_sr_override: bool | None = None,
) -> tuple[jax.Array | None, jax.Array | None, tuple[jax.Array, ...]]:
    if needs_sr_override is not None:
        needs_sr_key = needs_sr_override or reserve_sr_key
    else:
        needs_sr_key = _needs_bf16_stochastic_key(dtype) or reserve_sr_key
    split_count = 1 + int(needs_sr_key) + extra_key_count
    if split_count == 1:
        return key, None, ()

    split_keys = jax.random.split(cast(jax.Array, key), split_count)
    next_key = split_keys[0]
    sr_key = split_keys[1] if needs_sr_key else None
    extra_start = 2 if needs_sr_key else 1
    return next_key, sr_key, tuple(split_keys[extra_start:])


def _prepare_first_moment_runtime(
    updates: optax.Updates,
    moments: optax.Updates,
    count: jax.Array,
    key: jax.Array | None,
    decay: jax.typing.ArrayLike,
    mu_dtype: Any,
    *,
    nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    nesterov_moment_count_offset: int = 0,
    reserve_sr_key: bool = False,
    extra_key_count: int = 0,
    keep_mu_f32: bool = True,
) -> FirstMomentRuntime:
    """Update first moment, form the direction, store state, and advance keys."""
    from auxinax.optim.codecs import StateCodec, _is_state_or_aux_leaf

    count_inc = _safe_increment(count)

    if isinstance(mu_dtype, StateCodec):
        decay32 = jnp.asarray(decay, dtype=jnp.float32)
        grad_scale = _momentum_grad_scale(decay, momentum_accumulator)
        if bias_correction and momentum_accumulator != "heavy_ball":
            moment_count = count_inc
            if nesterov:
                for _ in range(nesterov_moment_count_offset):
                    moment_count = _safe_increment(moment_count)
            mu_corr = _bias_correction(decay, moment_count)
            g_corr = _bias_correction(decay, count_inc)
        else:
            mu_corr = None
            g_corr = None

        moment_leaves, moment_treedef = jax.tree.flatten(
            moments, is_leaf=_is_state_or_aux_leaf
        )
        any_bf16_fallback = any(
            (not _is_state_or_aux_leaf(leaf))
            and hasattr(leaf, "dtype")
            and leaf.dtype == jnp.bfloat16
            for leaf in moment_leaves
        )
        needs_codec_key = mu_dtype.needs_prng_key("mu") or any_bf16_fallback
        next_key, sr_key, extra_keys = _split_first_moment_keys(
            key,
            mu_dtype,
            reserve_sr_key=reserve_sr_key,
            extra_key_count=extra_key_count,
            needs_sr_override=needs_codec_key,
        )
        if needs_codec_key and moment_leaves:
            leaf_keys = list(
                jax.random.split(cast(jax.Array, sr_key), len(moment_leaves))
            )
        else:
            leaf_keys = [None] * len(moment_leaves)
        leaf_keys_tree = jax.tree.unflatten(moment_treedef, leaf_keys)

        def _update_codec_leaf(g, m_stored, leaf_key):
            if _is_aux_leaf(g) or _is_aux_leaf(m_stored):
                return (None if not keep_mu_f32 else g, g, m_stored)
            m_prev = mu_dtype.decode_leaf(m_stored, role="mu")
            compute_dtype = (
                jnp.complex64
                if jnp.issubdtype(g.dtype, jnp.complexfloating)
                or jnp.issubdtype(m_prev.dtype, jnp.complexfloating)
                else jnp.float32
            )
            g_c = g.astype(compute_dtype)
            mu_leaf = grad_scale * g_c + decay32 * m_prev.astype(compute_dtype)
            if mu_corr is not None:
                mu_target = mu_leaf / mu_corr
                g_target = g_c / cast(jax.Array, g_corr) if nesterov else g_c
            else:
                mu_target = mu_leaf
                g_target = g_c
            dir_leaf = (
                decay32 * mu_target + grad_scale * g_target if nesterov else mu_target
            )
            mu_next = mu_dtype.encode_leaf(mu_leaf, m_stored, role="mu", key=leaf_key)
            return (mu_leaf if keep_mu_f32 else None, dir_leaf, mu_next)

        mapped = jax.tree.map(
            _update_codec_leaf,
            updates,
            moments,
            leaf_keys_tree,
            is_leaf=_is_state_or_aux_leaf,
        )
        mu_out, direction, mu_stored = _unzip_leaf_tuple_tree(
            mapped, 3, like=updates, is_leaf=_is_state_or_aux_leaf
        )
        return FirstMomentRuntime(
            count=count_inc,
            mu=mu_out,
            direction=direction,
            mu_stored=mu_stored,
            key=next_key,
            sr_key=sr_key,
            extra_keys=extra_keys,
        )

    mu = _tree_update_moment_f32(
        updates,
        moments,
        decay,
        momentum_accumulator=momentum_accumulator,
    )

    if bias_correction:
        moment_count = count_inc
        if nesterov:
            for _ in range(nesterov_moment_count_offset):
                moment_count = _safe_increment(moment_count)
        mu_target = _tree_bias_correction_momentum(
            mu,
            decay,
            moment_count,
            momentum_accumulator=momentum_accumulator,
        )
        updates_target = (
            _tree_bias_correction_momentum(
                updates,
                decay,
                count_inc,
                momentum_accumulator=momentum_accumulator,
            )
            if nesterov
            else updates
        )
    else:
        mu_target = mu
        updates_target = updates

    if nesterov:
        direction = _tree_update_moment_f32(
            updates_target,
            mu_target,
            decay,
            momentum_accumulator=momentum_accumulator,
        )
    else:
        direction = mu_target

    next_key, sr_key, extra_keys = _split_first_moment_keys(
        key,
        mu_dtype,
        reserve_sr_key=reserve_sr_key,
        extra_key_count=extra_key_count,
    )
    mu_stored, next_key = _store_moment_tree(
        mu,
        mu_dtype,
        next_key,
        sr_key=sr_key,
    )
    mu_out = (
        mu
        if keep_mu_f32
        else jax.tree.map(lambda _: None, updates, is_leaf=_is_aux_leaf)
    )

    return FirstMomentRuntime(
        count=count_inc,
        mu=mu_out,
        direction=direction,
        mu_stored=mu_stored,
        key=next_key,
        sr_key=sr_key,
        extra_keys=extra_keys,
    )


def _apply_update_leaf(
    path: tuple[Any, ...],
    p: Any,
    u: Any,
    k: jax.Array | None,
    *,
    stochastic: bool,
    caller: str = "apply_updates",
) -> Any:
    if _is_aux_leaf(p) or _is_aux_leaf(u):
        return p

    if not _is_inexact_leaf(p):
        dtype_desc = getattr(p, "dtype", type(p).__name__)
        raise TypeError(
            f"{caller} requires floating-point or complex parameter leaves; "
            f"found non-inexact leaf at {jax.tree_util.keystr(path)} "
            f"(dtype={dtype_desc})."
        )

    p_arr = jnp.asarray(p)
    u_arr = jnp.asarray(u)

    if p_arr.dtype == jnp.bfloat16:
        sum_f32 = p_arr.astype(jnp.float32) + u_arr.astype(jnp.float32)
        return _store_float_leaf(
            sum_f32,
            jnp.bfloat16,
            key=k,
            stochastic=stochastic,
            preserve_complex=False,
        )

    return jnp.asarray(p_arr + u_arr).astype(p_arr.dtype)


def apply_updates(
    params: optax.Params,
    updates: optax.Updates,
    key: jax.Array | None = None,
    stochastic: bool = True,
) -> optax.Params:
    """Applies an update to the corresponding parameters with optional stochastic
    rounding for bf16.

    Why:
    1. Mirrors optax.apply_updates structural traversal and exact dtype enforcement.
    2. Overrides the deterministic RNE cast ONLY for bfloat16 parameters, preventing
       sub-representable update signals from collapsing to zero.

    Args:
        params: The current parameters.
        updates: The updates to apply.
        key: A PRNG key for stochastic rounding. Required if stochastic=True.
        stochastic: Whether to use stochastic rounding for bfloat16 params (default: True).

    Returns:
        The updated parameters.
    """
    if stochastic and key is None:
        raise ValueError(
            "apply_updates requires a PRNG `key` when stochastic=True. "
            "Pass stochastic=False for deterministic rounding."
        )

    leaves, treedef = jax.tree.flatten(params, is_leaf=_is_aux_leaf)

    # Skip PRNG work entirely when deterministic — avoids materializing
    # len(leaves) unused uint32[2] arrays on device.
    if stochastic and leaves:
        keys = _key_to_words(jax.random.split(cast(jax.Array, key), len(leaves)))
        keys_tree = jax.tree.unflatten(treedef, list(keys))
    else:
        keys_tree = jax.tree.unflatten(treedef, [None] * len(leaves))

    return jax.tree_util.tree_map_with_path(
        lambda path, p, u, k: _apply_update_leaf(
            path, p, u, k, stochastic=stochastic, caller="apply_updates"
        ),
        params,
        updates,
        keys_tree,
        is_leaf=_is_aux_leaf,
    )


def apply_updates_prefix(
    model: optax.Params,
    updates: optax.Updates,
    key: jax.Array | None = None,
    stochastic: bool = True,
) -> optax.Params:
    """Equinox-compatible apply_updates: `updates` may be a prefix of `model`.

    Semantics:
    - None / MaskedNode update: corresponding model subtree returned unchanged.
    - Otherwise: model + update, with stochastic rounding for bfloat16 leaves.

    `updates` is the first tree passed to `jax.tree.map`, so its structure
    is the reference. `flatten_up_to` extracts entire model subtrees at
    positions where updates is a leaf (None), preserving non-differentiable
    Equinox leaves (Callables, static fields) without any cast attempt.

    Args:
        model: The current model parameters.
        updates: The updates to apply (may be a prefix tree of the model).
        key: A PRNG key for stochastic rounding. Required if stochastic=True.
        stochastic: Whether to use stochastic rounding for bfloat16 params (default: True).

    Returns:
        The updated model parameters.
    """
    if stochastic and key is None:
        raise ValueError(
            "apply_updates requires a PRNG `key` when stochastic=True. "
            "Pass stochastic=False for deterministic rounding."
        )

    update_leaves, update_treedef = jax.tree.flatten(updates, is_leaf=_is_aux_leaf)

    if stochastic and update_leaves:
        keys = _key_to_words(jax.random.split(cast(jax.Array, key), len(update_leaves)))
        keys_tree = jax.tree.unflatten(update_treedef, list(keys))
    else:
        keys_tree = jax.tree.unflatten(update_treedef, [None] * len(update_leaves))

    return jax.tree_util.tree_map_with_path(
        lambda path, u, p, k: _apply_update_leaf(
            path, p, u, k, stochastic=stochastic, caller="apply_updates_prefix"
        ),
        updates,
        model,
        keys_tree,
        is_leaf=_is_aux_leaf,
    )
