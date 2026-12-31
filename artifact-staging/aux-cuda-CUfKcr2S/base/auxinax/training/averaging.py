"""EMA/SWA wrappers and evaluation views for training optimizers."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from jax.core import Tracer

from auxinax.schedules.schedulefree import ScheduleFreeState
from auxinax.utils import (
    _UNSET,
    ProjectParamsFn,
    _apply_validated_projection,
    _validate_projection_mode,
    apply_updates,
    astype_preserving_sharding,
    with_reference_sharding,
    zeros_like_preserving_sharding,
)

from ._precision import (
    _ema_value,
    _online_mean,
    gradient_leaf_dtype,
    reconstruct_split_params,
)
from .config import (
    AveragingSourceView,
    EMAConfig,
    EvalFn,
    SWAConfig,
    _FrozenEvalFn,
)
from .update_status import _update_status, _wrapped_states


class AveragingState(NamedTuple):
    """Optimizer state augmented with optional EMA/SWA parameter averages."""

    inner_state: optax.OptState
    step: jax.Array
    ema_params: Any
    ema_mask: Any
    ema_count: jax.Array
    swa_params: Any
    swa_count: jax.Array


class _AveragingSetup(NamedTuple):
    tx: optax.GradientTransformationExtraArgs
    eval_fn: EvalFn | None
    eval_views: tuple[str, ...]
    default_eval_view: str


def _build_averaging(
    tx: optax.GradientTransformation,
    *,
    ema: EMAConfig,
    swa: SWAConfig,
    total_steps: int | None,
    labels: Any,
    groups: tuple[Any, ...],
    inner_eval_fn: EvalFn | None = None,
    inner_views: tuple[str, ...] = ("optimizer",),
    inner_default: str = "optimizer",
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
    requires_split_residuals: bool = False,
) -> _AveragingSetup:
    """Assemble parameter averaging and its matching evaluation views."""
    return _AveragingSetup(
        tx=wrap_with_averaging(
            tx,
            ema=ema,
            swa=swa,
            total_steps=total_steps,
            labels=labels,
            groups=groups,
            source_eval_fn=inner_eval_fn,
            project_params_fn=project_params_fn,
            project_params_takes_frozen=project_params_takes_frozen,
            requires_split_residuals=requires_split_residuals,
        ),
        eval_fn=make_averaging_eval_fn(
            ema=ema,
            swa=swa,
            inner_eval_fn=inner_eval_fn,
            project_params_fn=project_params_fn,
            project_params_takes_frozen=project_params_takes_frozen,
        ),
        eval_views=eval_views(ema=ema, swa=swa, inner_views=inner_views),
        default_eval_view=default_eval_view(
            ema=ema, swa=swa, inner_default=inner_default
        ),
    )


def averaging_enabled(ema: EMAConfig, swa: SWAConfig) -> bool:
    """Return whether any parameter averaging wrapper is enabled."""

    return ema.enabled or swa.enabled


def wrap_with_averaging(
    tx: optax.GradientTransformation,
    *,
    ema: EMAConfig,
    swa: SWAConfig,
    total_steps: int | None,
    labels: Any | None = None,
    groups: tuple[Any, ...] = (),
    source_eval_fn: EvalFn | None = None,
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
    requires_split_residuals: bool = False,
) -> optax.GradientTransformationExtraArgs:
    """Wrap an optimizer and maintain EMA/SWA params after applied updates."""

    _validate_projection_mode(
        project_params_fn,
        project_params_takes_frozen,
        caller="wrap_with_averaging",
    )
    if not averaging_enabled(ema, swa):
        return optax.GradientTransformationExtraArgs(tx.init, tx.update)
    if (
        ema.source_view == "schedule_free_eval"
        or swa.source_view == "schedule_free_eval"
    ) and source_eval_fn is None:
        raise ValueError(
            "schedule_free_eval averaging requires a schedule-free source eval fn."
        )
    ema_mask = _ema_mask_from_labels(labels, groups, ema)

    swa_start_step = swa.resolved_start_step(total_steps)

    def init_fn(params):
        ema_params = _init_ema_params(params, ema)
        swa_params = _copy_cast_tree(params, swa.state_dtype) if swa.enabled else None
        return AveragingState(
            inner_state=tx.init(params),
            step=jnp.zeros([], dtype=jnp.int32),
            ema_params=ema_params,
            ema_mask=ema_mask,
            ema_count=jnp.zeros([], dtype=jnp.int32),
            swa_params=swa_params,
            swa_count=jnp.zeros([], dtype=jnp.int32),
        )

    def update_fn(updates, state, params=None, **extra_args):
        if params is None:
            raise ValueError("EMA/SWA averaging requires params in optimizer.update.")
        frozen = extra_args.pop("frozen", _UNSET)
        master_residuals = extra_args.pop("master_residuals", _UNSET)
        if requires_split_residuals:
            if master_residuals is _UNSET or master_residuals is None:
                raise ValueError(
                    "wrap_with_averaging requires master_residuals=... when "
                    "requires_split_residuals=True."
                )
            extra_args["master_residuals"] = master_residuals
        schedule_free_active = any(
            isinstance(node, ScheduleFreeState)
            for node in _wrapped_states(state.inner_state)
        )
        if schedule_free_active and project_params_takes_frozen:
            if frozen is _UNSET:
                raise ValueError(
                    "wrap_with_averaging requires frozen=... when "
                    "project_params_takes_frozen=True with Schedule-Free."
                )
            extra_args["frozen"] = frozen
        if extra_args:
            base_updates, inner_state = tx.update(
                updates,
                state.inner_state,
                params,
                **extra_args,
            )
        else:
            base_updates, inner_state = tx.update(updates, state.inner_state, params)

        base_params = (
            reconstruct_split_params(params, master_residuals)
            if requires_split_residuals
            else params
        )
        next_params = apply_updates(base_params, base_updates, stochastic=False)
        applied = _update_status(state.inner_state, inner_state).update_applied
        next_step = state.step + applied.astype(jnp.int32)

        needs_projected_next = (
            project_params_fn is not None
            and not schedule_free_active
            and (
                (ema.enabled and ema.source_view in {None, "optimizer"})
                or (swa.enabled and swa.source_view in {None, "optimizer"})
            )
        )
        projected_next_params = (
            _apply_validated_projection(
                project_params_fn,
                next_params,
                caller="wrap_with_averaging",
                frozen=frozen,
                takes_frozen=project_params_takes_frozen,
            )
            if needs_projected_next
            else None
        )

        if ema.enabled:
            ema_input = (
                projected_next_params
                if projected_next_params is not None
                and ema.source_view in {None, "optimizer"}
                else next_params
            )
            ema_source_params = _averaging_source_params(
                ema.source_view,
                ema_input,
                inner_state,
                source_eval_fn,
                frozen=frozen,
                project_params_takes_frozen=project_params_takes_frozen,
            )
            ema_params, ema_count = _update_ema(
                state.ema_params,
                state.ema_count,
                ema_source_params,
                ema,
                next_step,
                applied,
                mask=state.ema_mask,
            )
        else:
            ema_params, ema_count = state.ema_params, state.ema_count

        if swa.enabled:
            swa_input = (
                projected_next_params
                if projected_next_params is not None
                and swa.source_view in {None, "optimizer"}
                else next_params
            )
            swa_source_params = _averaging_source_params(
                swa.source_view,
                swa_input,
                inner_state,
                source_eval_fn,
                frozen=frozen,
                project_params_takes_frozen=project_params_takes_frozen,
            )
            swa_params, swa_count = _update_swa(
                state.swa_params,
                state.swa_count,
                swa_source_params,
                swa,
                next_step,
                applied,
                swa_start_step=swa_start_step,
            )
        else:
            swa_params, swa_count = state.swa_params, state.swa_count
        return base_updates, AveragingState(
            inner_state=inner_state,
            step=next_step,
            ema_params=ema_params,
            ema_mask=state.ema_mask,
            ema_count=ema_count,
            swa_params=swa_params,
            swa_count=swa_count,
        )

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _averaging_source_params(
    source_view: AveragingSourceView | None,
    params: Any,
    inner_state: optax.OptState,
    source_eval_fn: EvalFn | None,
    *,
    frozen: Any = _UNSET,
    project_params_takes_frozen: bool = False,
) -> Any:
    if source_view in {None, "optimizer"}:
        return params
    if source_view == "schedule_free_eval":
        if source_eval_fn is None:
            raise ValueError(
                "schedule_free_eval averaging requires a schedule-free source eval fn."
            )
        if project_params_takes_frozen:
            return cast(_FrozenEvalFn, source_eval_fn)(
                params, inner_state, "schedule_free", frozen=frozen
            )
        return source_eval_fn(params, inner_state, "schedule_free")
    raise ValueError(f"unknown averaging source_view: {source_view!r}.")


def make_averaging_eval_fn(
    *,
    ema: EMAConfig,
    swa: SWAConfig,
    inner_eval_fn: EvalFn | None = None,
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
) -> EvalFn | None:
    """Build an eval-parameter resolver for optimizer, EMA, and SWA views."""

    _validate_projection_mode(
        project_params_fn,
        project_params_takes_frozen,
        caller="make_averaging_eval_fn",
    )
    if not averaging_enabled(ema, swa) and inner_eval_fn is None:
        return None

    def eval_fn(
        params: Any,
        state: optax.OptState | None,
        view: str,
        *,
        frozen: Any = _UNSET,
    ) -> Any:
        if view == "optimizer":
            return params
        averaging_state = state if isinstance(state, AveragingState) else None
        inner_state = (
            averaging_state.inner_state if averaging_state is not None else state
        )
        if view in {"ema", "swa"}:
            if view == "ema":
                if not ema.enabled or averaging_state is None:
                    raise ValueError("EMA eval params are not enabled for this bundle.")
                resolved = _eval_ema(params, averaging_state, ema)
            else:
                if not swa.enabled or averaging_state is None:
                    raise ValueError("SWA eval params are not enabled for this bundle.")
                _require_initialized(averaging_state.swa_count, "SWA")
                resolved = averaging_state.swa_params
            if project_params_fn is not None:
                return _apply_validated_projection(
                    project_params_fn,
                    resolved,
                    caller="make_averaging_eval_fn",
                    frozen=frozen,
                    takes_frozen=project_params_takes_frozen,
                )
            return resolved
        if inner_eval_fn is not None:
            if project_params_takes_frozen:
                return cast(_FrozenEvalFn, inner_eval_fn)(
                    params, inner_state, view, frozen=frozen
                )
            return inner_eval_fn(params, inner_state, view)
        raise ValueError(f"unknown eval params view: {view!r}.")

    return eval_fn


def eval_views(
    *,
    ema: EMAConfig,
    swa: SWAConfig,
    inner_views: tuple[str, ...] = ("optimizer",),
) -> tuple[str, ...]:
    """Return the named evaluation views exposed by averaging configuration."""

    views = list(inner_views)
    if ema.enabled:
        views.append("ema")
    if swa.enabled:
        views.append("swa")
    return tuple(dict.fromkeys(views))


def default_eval_view(
    *,
    ema: EMAConfig,
    swa: SWAConfig,
    inner_default: str = "optimizer",
) -> str:
    """Return the preferred evaluation view for a compiled optimizer bundle."""

    if ema.enabled:
        return "ema"
    if swa.enabled:
        return "swa"
    return inner_default


def _reseed_averaging_state(
    opt_state: Any,
    params_24: Any,
    *,
    ema: EMAConfig,
    swa: SWAConfig,
) -> Any:
    """Seed step-0 EMA/SWA buffers from the decoded split parameters."""
    if not isinstance(opt_state, AveragingState):
        return opt_state
    ema_params = (
        _copy_cast_tree(params_24, ema.state_dtype)
        if ema.enabled and not ema.debias and opt_state.ema_params is not None
        else opt_state.ema_params
    )
    swa_params = (
        _copy_cast_tree(params_24, swa.state_dtype)
        if swa.enabled and opt_state.swa_params is not None
        else opt_state.swa_params
    )
    return opt_state._replace(ema_params=ema_params, swa_params=swa_params)


def _init_ema_params(params: Any, ema: EMAConfig) -> Any:
    if not ema.enabled:
        return None
    if ema.debias:
        return jax.tree.map(
            lambda x: zeros_like_preserving_sharding(
                x, gradient_leaf_dtype(x.dtype, ema.state_dtype)
            ),
            params,
        )
    return _copy_cast_tree(params, ema.state_dtype)


def _update_ema(
    ema_params: Any,
    ema_count: jax.Array,
    params: Any,
    config: EMAConfig,
    step: jax.Array,
    applied: jax.Array,
    *,
    mask: Any,
) -> tuple[Any, jax.Array]:
    if not config.enabled:
        return ema_params, ema_count

    cadence = (step - config.start_step) % config.update_every == 0
    should_update = applied & (step >= config.start_step) & cadence

    def update(current):
        next_ema = jax.tree.map(
            lambda old, new: _ema_value(old, new, config.decay), current, params
        )
        if mask is None:
            return next_ema
        excluded = jax.tree.map(lambda x, old: x.astype(old.dtype), params, current)
        return _where_mask_tree(mask, next_ema, excluded)

    # Select instead of skipping. A lax.cond captured into a CUDA graph stalls
    # H100 GPUs (driver 595) for ~390 ms per step, and any skip copies the
    # averaged state that the step's commit select still reads. The elementwise
    # update costs less than that copy, even at update_every=4.
    return (
        _where_tree(should_update, update(ema_params), ema_params),
        ema_count + should_update.astype(jnp.int32),
    )


def _update_swa(
    swa_params: Any,
    swa_count: jax.Array,
    params: Any,
    config: SWAConfig,
    step: jax.Array,
    applied: jax.Array,
    *,
    swa_start_step: int,
) -> tuple[Any, jax.Array]:
    if not config.enabled:
        return swa_params, swa_count

    cadence = (step - swa_start_step) % config.frequency == 0
    should_update = applied & (step >= swa_start_step) & cadence

    def update(current):
        next_count = swa_count + jnp.asarray(1, dtype=jnp.int32)

        def average(old, new):
            # The first snapshot replaces the initial template exactly.
            value = jnp.where(swa_count == 0, new, _online_mean(old, new, next_count))
            return astype_preserving_sharding(value, old.dtype, old)

        return jax.tree.map(average, current, params)

    return (
        _where_tree(should_update, update(swa_params), swa_params),
        swa_count + should_update.astype(jnp.int32),
    )


def _eval_ema(params: Any, state: AveragingState, config: EMAConfig) -> Any:
    _require_initialized(state.ema_count, "EMA")
    if not config.debias:
        return _where_mask_tree(state.ema_mask, state.ema_params, params)
    # Keep the same decay as the host-computed (1 - decay) in the EMA.
    # Rounding decay to FP32 before subtracting can bias the first views.
    correction = (
        -jnp.expm1(state.ema_count.astype(jnp.float32) * math.log(config.decay))
        if config.decay
        else jnp.float32(1)
    )
    corrected = jax.tree.map(
        lambda x: (x / correction).astype(x.dtype), state.ema_params
    )
    return _where_mask_tree(state.ema_mask, corrected, params)


def _require_initialized(count: jax.Array, name: str) -> None:
    # View selection is a host-side decision; updates remain JIT compatible.
    if isinstance(count, Tracer):
        raise TypeError(f"{name} evaluation view must be selected outside jax.jit.")
    if int(jax.device_get(count)) == 0:
        raise ValueError(f"{name} evaluation view has no recorded averages yet.")


def _copy_cast_tree(tree: Any, dtype: Any) -> Any:
    """Copy and cast array leaves so initial averages never alias donated params."""
    return jax.tree.map(
        lambda x: (
            with_reference_sharding(
                jnp.array(x, dtype=gradient_leaf_dtype(x.dtype, dtype), copy=True), x
            )
            if x is not None and hasattr(x, "astype")
            else x
        ),
        tree,
        is_leaf=lambda x: x is None,
    )


def _where_tree(condition: jax.Array, true_tree: Any, false_tree: Any) -> Any:
    return jax.tree.map(
        lambda true, false: None if true is None else jnp.where(condition, true, false),
        true_tree,
        false_tree,
        is_leaf=lambda x: x is None,
    )


def _where_mask_tree(mask: Any, true_tree: Any, false_tree: Any) -> Any:
    if mask is None:
        return true_tree
    return jax.tree.map(
        lambda include, true, false: (
            None if false is None else jnp.where(include, true, false)
        ),
        mask,
        true_tree,
        false_tree,
        is_leaf=lambda x: x is None,
    )


def _ema_mask_from_labels(
    labels: Any | None,
    groups: tuple[Any, ...],
    ema: EMAConfig,
) -> Any | None:
    if not ema.enabled or (not ema.include_tags and not ema.exclude_tags):
        return None
    if labels is None:
        raise ValueError("EMA include_tags/exclude_tags require plan labels.")
    groups_by_label = {group.source_label: group for group in groups}
    include_tags = {tag.lower() for tag in ema.include_tags}
    exclude_tags = {tag.lower() for tag in ema.exclude_tags}
    return jax.tree.map(
        lambda label: (
            None
            if label is None
            else _ema_include_label(
                str(label),
                groups_by_label.get(str(label)),
                include_tags=include_tags,
                exclude_tags=exclude_tags,
            )
        ),
        labels,
        is_leaf=lambda x: x is None,
    )


def _ema_include_label(
    label: str,
    group: Any,
    *,
    include_tags: set[str],
    exclude_tags: set[str],
) -> bool:
    terms = {label.lower()}
    if group is not None:
        terms.add(str(getattr(group, "role", "")).lower())
        terms.update(str(tag).lower() for tag in getattr(group, "tags", ()))
    included = not include_tags or bool(terms & include_tags)
    excluded = bool(terms & exclude_tags)
    return included and not excluded


__all__ = (
    "AveragingState",
    "averaging_enabled",
    "default_eval_view",
    "eval_views",
    "make_averaging_eval_fn",
    "wrap_with_averaging",
)
