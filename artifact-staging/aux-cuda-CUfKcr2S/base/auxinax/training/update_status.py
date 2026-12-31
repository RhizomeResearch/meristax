"""Applied-update status and accumulation lifecycle checks."""

from __future__ import annotations

from collections.abc import Iterator
from operator import index
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.core import Tracer

if TYPE_CHECKING:
    from .config import AccumulationConfig, AccumulationState


class UpdateStatus(NamedTuple):
    """Outcome of one optimizer invocation, with JAX scalar fields.

    Exactly one of ``accumulating``, ``update_applied``, and
    ``window_discarded`` is true. A discarded window consumed its scheduled
    microsteps without applying parameter updates or advancing the guarded
    inner optimizer.
    """

    accumulating: jax.Array
    update_applied: jax.Array
    window_discarded: jax.Array
    microsteps_in_window: jax.Array


def _update_status(old_state: Any, new_state: Any) -> UpdateStatus:
    if hasattr(old_state, "gradient_step") and hasattr(new_state, "gradient_step"):
        completed = new_state.gradient_step > old_state.gradient_step
        accepted = _last_finite(new_state.inner_opt_state)
        applied = jnp.logical_and(completed, accepted)
        return UpdateStatus(
            accumulating=jnp.logical_not(completed),
            update_applied=applied,
            window_discarded=jnp.logical_and(completed, jnp.logical_not(accepted)),
            microsteps_in_window=new_state.mini_step,
        )
    if hasattr(new_state, "last_finite"):
        applied = jnp.asarray(new_state.last_finite, dtype=jnp.bool_)
        return UpdateStatus(
            accumulating=jnp.asarray(False),
            update_applied=applied,
            window_discarded=jnp.logical_not(applied),
            microsteps_in_window=jnp.asarray(0, dtype=jnp.int32),
        )
    name = _inner_state_name(new_state)
    if name is not None:
        return _update_status(getattr(old_state, name), getattr(new_state, name))
    return UpdateStatus(
        accumulating=jnp.asarray(False),
        update_applied=jnp.asarray(True),
        window_discarded=jnp.asarray(False),
        microsteps_in_window=jnp.asarray(0, dtype=jnp.int32),
    )


def _last_finite(state: Any) -> jax.Array:
    for wrapped in _wrapped_states(state):
        if hasattr(wrapped, "last_finite"):
            return jnp.asarray(wrapped.last_finite, dtype=jnp.bool_)
    return jnp.asarray(True)


def _inner_state_name(state: Any) -> str | None:
    """Return the attribute holding the state wrapped by ``state``, if any."""
    for name in ("inner_state", "inner_opt_state"):
        if hasattr(state, name):
            return name
    return None


def _wrapped_states(state: Any) -> Iterator[Any]:
    """Yield ``state`` and each optimizer state it wraps, outermost first."""
    while True:
        yield state
        name = _inner_state_name(state)
        if name is None:
            return
        state = getattr(state, name)


def _pending_microsteps(state: Any) -> Any | None:
    """Return the microsteps accumulated in ``state``'s open window, if any."""
    for current in _wrapped_states(state):
        if hasattr(current, "microsteps_in_window"):
            return current.microsteps_in_window
        if hasattr(current, "mini_step"):
            return current.mini_step
    return None


def _validate_window_position(
    optimizer_state: Any,
    window: AccumulationState,
    steps: int,
    *,
    aggregate: bool = False,
) -> None:
    """Keep the observer window aligned with the optimizer's gradient buffer."""
    pending = _pending_microsteps(optimizer_state)
    if pending is None:
        if steps > 1:
            raise ValueError("Optimizer state has no accumulation window.")
        pending = 0
    counters = (
        pending,
        window.microsteps_in_window,
        window.pending_model_state_valid,
        window.all_finite,
    )
    # Templates and traced initializers have no values to compare. Strict
    # restore repeats this check on the materialized checkpoint.
    if any(isinstance(x, (Tracer, jax.ShapeDtypeStruct)) for x in counters):
        return
    mini_step, position, valid, finite = jax.device_get(counters)
    pending, recorded = index(mini_step), index(position)
    if pending != recorded or not 0 <= pending < steps:
        raise ValueError(
            f"Inconsistent accumulation window: optimizer mini_step={pending}, "
            f"microsteps_in_window={recorded}, steps={steps}. Restore the matching "
            "accumulation record with the optimizer state."
        )
    if valid and (not recorded or window.pending_model_state is None):
        raise ValueError("No open observer window for the pending model state.")
    if aggregate and recorded and finite and not valid:
        raise ValueError("A finite aggregate window requires pending model state.")


def validate_accumulation_complete(
    state: Any, accumulation_config: AccumulationConfig
) -> None:
    """Raise when a host-side lifecycle boundary has pending microsteps.

    ``state`` may be a compiled optimizer state, an explicit
    ``AccumulationState``, or a ``TrainState``. Call after the final
    microbatch and before declaring an epoch or run complete. This function
    does not modify the state.
    """

    if accumulation_config.steps == 1:
        return
    pending = _pending_microsteps(getattr(state, "optimizer_state", state))
    if pending is None:
        raise ValueError("state has no accumulation window for the supplied config.")
    pending_count = int(jax.device_get(pending))
    if pending_count:
        raise ValueError(
            f"incomplete accumulation window: {pending_count} of "
            f"{accumulation_config.steps} microsteps; no update was applied."
        )


__all__ = ("UpdateStatus", "validate_accumulation_complete")
