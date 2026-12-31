"""Small gradient transforms used by training builders."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from math import isfinite
from numbers import Integral
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.schedules.schedulefree import ScheduleFreeState
from auxinax.utils import (
    AxisName,
    _global_clip,
    _is_aux_leaf,
    _run_if,
    _safe_increment,
    _select_scalar,
    _tree_inexact_all_finite,
    astype_preserving_sharding,
    resolve_partition_norm_axis_name,
    zeros_like_preserving_sharding,
)

from ._precision import _online_mean, gradient_leaf_dtype
from .adapter_optim import AdapterState
from .update_status import _last_finite


def zeros_like_accumulator(params, dtype):
    return jax.tree.map(
        lambda leaf: zeros_like_preserving_sharding(
            leaf, gradient_leaf_dtype(leaf.dtype, dtype)
        ),
        params,
    )


class GlobalNormClipState(NamedTuple):
    """State for the global-norm clipping transform."""

    count: jax.Array


class AlwaysSkipNonFiniteState(NamedTuple):
    """State for a fail-closed nonfinite-update guard."""

    inner_state: optax.OptState
    consecutive_nonfinite: jax.Array
    total_nonfinite: jax.Array
    last_finite: jax.Array
    threshold_reached: jax.Array


class FreezeGroupsState(NamedTuple):
    """State for per-group freeze horizons."""

    freeze_count: jax.Array
    inner_state: optax.OptState


def _all_partitions_finite(flag, axis_name):
    if axis_name is None:
        return flag
    return jax.lax.pmin(flag.astype(jnp.int32), axis_name).astype(jnp.bool_)


def always_skip_nonfinite(
    inner: optax.GradientTransformation,
    *,
    alert_threshold: int,
    partition_axis_names: AxisName | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Reject nonfinite updates without advancing the inner transform.

    A nonfinite value on a named parameter partition rejects the update on
    every participant in that partition group.
    """

    if alert_threshold <= 0:
        raise ValueError("alert_threshold must be positive.")
    inner = optax.with_extra_args_support(inner)

    def init_fn(params):
        return AlwaysSkipNonFiniteState(
            inner_state=inner.init(params),
            consecutive_nonfinite=jnp.zeros([], dtype=jnp.int32),
            total_nonfinite=jnp.zeros([], dtype=jnp.int32),
            last_finite=jnp.ones([], dtype=jnp.bool_),
            threshold_reached=jnp.zeros([], dtype=jnp.bool_),
        )

    def update_fn(updates, state, params=None, **extra_args):
        # Composite steps check the complete candidate after projection. They
        # already validate unscaled gradients except at an accumulation boundary.
        commit = extra_args.pop("_joint_commit", None)
        if commit == "step":
            delta, next_state = inner.update(
                updates, state.inner_state, params, **extra_args
            )
            return delta, state._replace(
                inner_state=next_state,
                consecutive_nonfinite=jnp.zeros_like(state.consecutive_nonfinite),
                last_finite=jnp.asarray(True),
                threshold_reached=jnp.asarray(False),
            )

        finite = extra_args.pop("_window_finite", None)
        if finite is None:
            finite = _tree_inexact_all_finite(updates, check_python_scalars=True)
        finite = _all_partitions_finite(finite, partition_axis_names)

        # Select per leaf instead of branching. A lax.cond that XLA captures
        # into a CUDA graph costs ~390 ms per update on H100 GPUs (driver
        # 595), and it copies donated state buffers. Zeros keep nonfinite values out of the
        # inner transform's numerics.
        new_updates, new_inner_state = inner.update(
            _zero_unless(finite, updates),
            state.inner_state,
            params,
            **extra_args,
        )
        # A finite gradient may overflow a stored moment even when the
        # resulting update (for example division by infinite variance) is zero.
        if commit != "window":
            candidate_finite = _tree_inexact_all_finite(
                (new_updates, new_inner_state), check_python_scalars=True
            )
            finite = jnp.logical_and(
                finite, _all_partitions_finite(candidate_finite, partition_axis_names)
            )
        guarded_updates = _zero_unless(finite, new_updates)
        inner_state = jax.tree.map(
            lambda old, new: _select_scalar(
                finite, new, _preserved_state_leaf(old, new)
            ),
            state.inner_state,
            new_inner_state,
        )
        consecutive_nonfinite = jnp.where(
            finite,
            jnp.zeros_like(state.consecutive_nonfinite),
            state.consecutive_nonfinite + 1,
        )
        total_nonfinite = state.total_nonfinite + jnp.logical_not(finite).astype(
            jnp.int32
        )
        return guarded_updates, AlwaysSkipNonFiniteState(
            inner_state=inner_state,
            consecutive_nonfinite=consecutive_nonfinite,
            total_nonfinite=total_nonfinite,
            last_finite=finite,
            threshold_reached=jnp.logical_and(
                jnp.logical_not(finite),
                consecutive_nonfinite >= alert_threshold,
            ),
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _zero_unless(condition, tree):
    cond_b = jnp.asarray(condition, dtype=jnp.bool_)
    return jax.tree.map(
        lambda leaf: (
            None
            if leaf is None
            else _select_scalar(cond_b, leaf, zeros_like_preserving_sharding(leaf))
        ),
        tree,
        is_leaf=lambda x: x is None,
    )


def _preserved_state_leaf(old, new):
    """Return ``old`` in the dtype the inner transform gave its state leaf."""

    if not hasattr(old, "dtype") or not hasattr(new, "dtype"):
        return old
    if old.dtype == new.dtype:
        return old
    if jnp.issubdtype(old.dtype, jnp.complexfloating) and not jnp.issubdtype(
        new.dtype, jnp.complexfloating
    ):
        return astype_preserving_sharding(jnp.real(old), new.dtype, old)
    return astype_preserving_sharding(old, new.dtype)


def _zero_frozen_groups(
    tree: Any,
    labels: Any,
    active_by_label: Mapping[str, jax.Array],
) -> Any:
    active_bool = {
        k: jnp.asarray(v, dtype=jnp.bool_) for k, v in active_by_label.items()
    }

    def _zero_leaf(leaf: Any, label: Any) -> Any:
        if _is_aux_leaf(leaf) or _is_aux_leaf(label):
            return leaf
        active = active_bool.get(str(label))
        if active is None:
            return leaf
        return _select_scalar(active, leaf, zeros_like_preserving_sharding(leaf))

    return jax.tree.map(_zero_leaf, tree, labels, is_leaf=_is_aux_leaf)


def _any_label_active(
    group_labels: set[str], active_by_label: Mapping[str, jax.Array]
) -> jax.Array:
    if not group_labels:
        return jnp.asarray(False)
    if not group_labels.issubset(active_by_label):
        return jnp.asarray(True)
    active = jnp.asarray(False)
    for lbl in group_labels:
        active = jnp.logical_or(active, active_by_label[lbl])
    return active


def _select_state_tree(active: jax.Array, new_tree: Any, old_tree: Any) -> Any:
    active_b = jnp.asarray(active, dtype=jnp.bool_)

    def _select_leaf(old_leaf: Any, new_leaf: Any) -> Any:
        if _is_aux_leaf(old_leaf) or _is_aux_leaf(new_leaf):
            return new_leaf
        if not hasattr(old_leaf, "dtype") or not hasattr(new_leaf, "dtype"):
            return new_leaf
        return _select_scalar(
            active_b, new_leaf, _preserved_state_leaf(old_leaf, new_leaf)
        )

    return jax.tree.map(_select_leaf, old_tree, new_tree, is_leaf=_is_aux_leaf)


def _preserve_frozen_state(
    old_state: Any,
    new_state: Any,
    *,
    labels: Any,
    flat_labels: list[Any],
    active_by_label: Mapping[str, jax.Array],
    any_group_active: jax.Array,
) -> Any:
    if isinstance(old_state, AlwaysSkipNonFiniteState) and isinstance(
        new_state, AlwaysSkipNonFiniteState
    ):
        return new_state._replace(
            inner_state=_preserve_frozen_state(
                old_state.inner_state,
                new_state.inner_state,
                labels=labels,
                flat_labels=flat_labels,
                active_by_label=active_by_label,
                any_group_active=any_group_active,
            )
        )

    if (
        type(old_state) is tuple
        and type(new_state) is tuple
        and len(old_state) == len(new_state)
    ):
        return tuple(
            _preserve_frozen_state(
                o,
                n,
                labels=labels,
                flat_labels=flat_labels,
                active_by_label=active_by_label,
                any_group_active=any_group_active,
            )
            for o, n in zip(old_state, new_state, strict=True)
        )

    if isinstance(old_state, optax.MultiTransformState) and isinstance(
        new_state, optax.MultiTransformState
    ):
        preserved_inner: dict[Any, Any] = {}
        for label, old_sub in old_state.inner_states.items():
            new_sub = new_state.inner_states[label]
            active = active_by_label.get(str(label))
            if active is None:
                preserved_inner[label] = new_sub
            else:
                preserved_inner[label] = _select_state_tree(active, new_sub, old_sub)
        return optax.MultiTransformState(preserved_inner)

    if isinstance(old_state, ScheduleFreeState) and isinstance(
        new_state, ScheduleFreeState
    ):
        sf_labels: set[str] = set()
        z_leaves = jax.tree.leaves(old_state.z, is_leaf=_is_aux_leaf)
        label_leaves = jax.tree.leaves(labels, is_leaf=_is_aux_leaf)
        for z_leaf, lbl in zip(z_leaves, label_leaves, strict=True):
            if not _is_aux_leaf(z_leaf) and not _is_aux_leaf(lbl):
                sf_labels.add(str(lbl))
        any_sf_active = _any_label_active(sf_labels, active_by_label)

        def _preserve_sf_tree(old_tree: Any, new_tree: Any) -> Any:
            if old_tree is None or new_tree is None:
                return new_tree

            def _sel(o: Any, n: Any, lbl: Any) -> Any:
                if _is_aux_leaf(o) or _is_aux_leaf(n) or _is_aux_leaf(lbl):
                    return n
                active = active_by_label.get(str(lbl))
                if active is None:
                    return n
                return jnp.where(active, n, _preserved_state_leaf(o, n))

            return jax.tree.map(_sel, old_tree, new_tree, labels, is_leaf=_is_aux_leaf)

        preserved_base = _preserve_frozen_state(
            old_state.base_state,
            new_state.base_state,
            labels=labels,
            flat_labels=flat_labels,
            active_by_label=active_by_label,
            any_group_active=any_group_active,
        )
        updated_sf = new_state._replace(
            base_state=None,
            z=_preserve_sf_tree(old_state.z, new_state.z),
            weight_sum=_preserve_sf_tree(old_state.weight_sum, new_state.weight_sum),
            lr_max=_preserve_sf_tree(old_state.lr_max, new_state.lr_max),
            scheduled_lr=_preserve_sf_tree(
                old_state.scheduled_lr, new_state.scheduled_lr
            ),
        )
        preserved_sf = _select_state_tree(
            any_sf_active,
            updated_sf,
            old_state._replace(base_state=None),
        )
        return preserved_sf._replace(base_state=preserved_base)

    if isinstance(old_state, AdapterState) and isinstance(new_state, AdapterState):
        preserved_mu = []
        preserved_nu = []
        adapter_labels = set()
        for o_mu, n_mu, o_nu, n_nu, lbl in zip(
            old_state.mu,
            new_state.mu,
            old_state.nu,
            new_state.nu,
            flat_labels,
            strict=True,
        ):
            # LoRA-Pro stores both factors' moments under B. Their freeze
            # horizons agree. Independent AdamW groups own no adapter slots.
            if o_mu is not None:
                adapter_labels.add(str(lbl))
            active = None if _is_aux_leaf(lbl) else active_by_label.get(str(lbl))
            if active is None:
                preserved_mu.append(n_mu)
                preserved_nu.append(n_nu)
            else:
                preserved_mu.append(_select_state_tree(active, n_mu, o_mu))
                preserved_nu.append(_select_state_tree(active, n_nu, o_nu))
        preserved_count = jnp.where(
            _any_label_active(adapter_labels, active_by_label),
            new_state.count,
            _preserved_state_leaf(old_state.count, new_state.count),
        )
        return AdapterState(
            count=preserved_count,
            mu=tuple(preserved_mu),
            nu=tuple(preserved_nu),
            corrections=new_state.corrections,
        )

    return _select_state_tree(any_group_active, new_state, old_state)


def freeze_groups(
    inner: optax.GradientTransformation,
    *,
    labels: Any,
    group_freeze_steps: Mapping[str, int],
    step_counter: Literal["optimizer", "attempt"] = "optimizer",
) -> optax.GradientTransformationExtraArgs:
    """Freeze selected parameter groups after per-group step horizons using ``jnp.where``."""

    if step_counter not in ("optimizer", "attempt"):
        raise ValueError(
            f"step_counter must be 'optimizer' or 'attempt', got {step_counter!r}."
        )
    normalized_steps: dict[str, int] = {}
    for label, step in group_freeze_steps.items():
        if isinstance(step, bool) or not isinstance(step, Integral) or int(step) < 0:
            raise ValueError(
                f"freeze_after_steps for group {label!r} must be a non-negative integer, got {step!r}."
            )
        normalized_steps[str(label)] = int(step)

    inner_tx = optax.with_extra_args_support(inner)
    flat_labels = jax.tree.leaves(labels, is_leaf=lambda x: x is None)
    all_active_labels = {str(lbl) for lbl in flat_labels if not _is_aux_leaf(lbl)}

    def init_fn(params):
        return FreezeGroupsState(
            freeze_count=jnp.zeros([], dtype=jnp.int32),
            inner_state=inner_tx.init(params),
        )

    def update_fn(updates, state, params=None, **extra_args):
        active_by_label = {
            label: state.freeze_count
            < jnp.asarray(step, dtype=state.freeze_count.dtype)
            for label, step in normalized_steps.items()
        }
        any_group_active = _any_label_active(all_active_labels, active_by_label)

        if extra_args.get("_joint_commit") == "window":
            # Composite steps vote on every raw gradient. Freezing a group
            # must not hide a prior failed microbatch from the window guard.
            extra_args["_window_finite"] = _tree_inexact_all_finite(
                updates, check_python_scalars=True
            )
        filtered_updates = _zero_frozen_groups(updates, labels, active_by_label)
        inner_updates, next_inner_state = inner_tx.update(
            filtered_updates,
            state.inner_state,
            params,
            **extra_args,
        )
        out_updates = _zero_frozen_groups(inner_updates, labels, active_by_label)
        preserved_inner = _preserve_frozen_state(
            state.inner_state,
            next_inner_state,
            labels=labels,
            flat_labels=flat_labels,
            active_by_label=active_by_label,
            any_group_active=any_group_active,
        )
        if step_counter == "optimizer":
            accepted = _last_finite(next_inner_state)
            next_freeze_count = jnp.where(
                accepted, _safe_increment(state.freeze_count), state.freeze_count
            )
        else:
            next_freeze_count = _safe_increment(state.freeze_count)
        return out_updates, FreezeGroupsState(
            freeze_count=next_freeze_count,
            inner_state=preserved_inner,
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _apply_once(fn, boundary, operand, *constants):
    return _run_if(boundary, lambda x: fn(x, *constants), operand)


@_apply_once.defjvp
def _apply_once_jvp(fn, primals, tangents):
    # A dynamic while loop has no reverse-mode transpose. Its conditional
    # equivalent supports differentiation through an optimizer update.
    def differentiable(boundary, operand, *constants):
        return jax.lax.cond(boundary, lambda: fn(operand, *constants), lambda: operand)

    return jax.jvp(differentiable, primals, tangents)


def at_window_boundary(boundary, fn, operand, *, has_collectives):
    if has_collectives:
        # All participants must reach named collectives even when a caller
        # supplies different counters on different shards.
        return jax.tree.map(
            lambda new, old: jnp.where(boundary, new, old), fn(operand), operand
        )
    # Parameters and optimizer-specific keywords may themselves be differentiated.
    apply, constants = jax.closure_convert(fn, operand)
    return _apply_once(apply, boundary, operand, *constants)


def accumulate_gradients(inner, config, *, has_collectives):
    """Stream gradients into the checkpoint-compatible MultiSteps state."""

    inner = optax.with_extra_args_support(inner)

    def init(params):
        return optax.MultiStepsState(
            jnp.zeros((), jnp.int32),
            jnp.zeros((), jnp.int32),
            inner.init(params),
            zeros_like_accumulator(params, config.accumulate_dtype),
        )

    def update(updates, state, params=None, **extra_args):
        def propose(grads, inner_state):
            return inner.update(grads, inner_state, params, **extra_args)

        count = state.mini_step + 1
        boundary = count == config.steps

        def accumulate(acc, grad):
            if config.normalization == "none":
                return acc + grad.astype(jnp.result_type(acc, grad, jnp.float32))
            return _online_mean(acc, grad, count)

        accumulated = jax.tree.map(accumulate, state.acc_grads, updates)
        shapes = jax.eval_shape(propose, accumulated, state.inner_opt_state)[0]
        # Reuse the accumulator storage for the delta on the boundary. Holding
        # a separate full-size zero delta through the loop raises peak memory.
        work = jax.tree.map(
            lambda g, spec: g.astype(jnp.result_type(g, spec.dtype)),
            accumulated,
            shapes,
        )

        def commit(pair):
            delta, next_state = propose(*pair)
            # MultiSteps preserves the storage dtypes of its loop state.
            return optax.tree.cast_like((delta, next_state), pair)

        buffer, inner_state = at_window_boundary(
            boundary,
            commit,
            (work, state.inner_opt_state),
            has_collectives=has_collectives,
        )
        delta = jax.tree.map(
            lambda x, spec: jnp.where(boundary, x, 0).astype(spec.dtype), buffer, shapes
        )
        return delta, state._replace(
            mini_step=jnp.where(boundary, 0, count),
            gradient_step=jnp.where(
                boundary, _safe_increment(state.gradient_step), state.gradient_step
            ),
            inner_opt_state=inner_state,
            acc_grads=jax.tree.map(
                lambda x, acc: jnp.where(boundary, 0, x).astype(acc.dtype),
                buffer,
                state.acc_grads,
            ),
        )

    return optax.GradientTransformationExtraArgs(init, update)


def clip_by_global_norm(
    max_norm: float,
    *,
    axis_name: AxisName | None = None,
    partition_axis_names: AxisName | None = None,
    replicated_axis_names: AxisName | None = None,
) -> optax.GradientTransformation:
    """Clip by global norm over local leaves and parameter-partition axes."""

    if not isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError("max_norm must be positive.")

    def init_fn(params):
        del params
        return GlobalNormClipState(count=jnp.zeros([], dtype=jnp.int32))

    def update_fn(updates, state, params=None):
        del params
        axes = resolve_partition_norm_axis_name(
            axis_name=axis_name,
            partition_axis_names=partition_axis_names,
            replicated_axis_names=replicated_axis_names,
        )
        clipped, _, _ = _global_clip(updates, max_norm, axes)
        return clipped, GlobalNormClipState(count=state.count + 1)

    return optax.GradientTransformation(init_fn, update_fn)


__all__ = (
    "AlwaysSkipNonFiniteState",
    "FreezeGroupsState",
    "always_skip_nonfinite",
    "clip_by_global_norm",
    "freeze_groups",
)
