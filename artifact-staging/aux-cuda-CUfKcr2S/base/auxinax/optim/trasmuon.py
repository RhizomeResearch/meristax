"""TrasMuon optimizer.

TrasMuon is a Muon-style matrix optimizer with explicit magnitude controls. It
orthogonalizes first momentum with Newton-Schulz, calibrates each matrix update
to a global RMS target, and damps high-energy columns with a trust-region clip.
Non-matrix leaves are routed to AdamW by the public ``trasmuon`` helper.
"""

import math
from collections.abc import Callable
from numbers import Real
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    validate_dimension,
)
from auxinax.optim.adam import adamw
from auxinax.optim.codecs import MomentStorage, _resolve_moment_storage
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    WeightDimNumOrFn,
    _compute_matrix_reshape,
    _get_dimension_numbers,
    _is_dimension_numbers_leaf,
    _make_matrix_partition_fns,
    _resolve_update_dimension_numbers,
    _validate_matrix_operand,
)
from auxinax.optim.orthogonalization import (
    MuonNsCoeffs,
    MuonPreconditioning,
    quintic_newton_schulz,
    resolve_ns_coeffs,
)
from auxinax.utils import (
    MomentumAccumulator,
    _add_decayed_weights,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _init_first_moment_tree,
    _is_aux_leaf,
    _prepare_first_moment_runtime,
    _require_trainable_tree,
    _resolve_scalar,
    _scaled_array_l2_norm,
    _unzip_leaf_tuple_tree,
    _validate_beta_static_scalar,
    _validate_nonnegative_static_scalar,
    _validate_positive_static_scalar,
)


class ScaleByTrasMuonState(NamedTuple):
    """State for TrasMuon's matrix branch."""

    count: jax.Array
    mu: optax.Updates
    v_row: optax.Updates
    # Store sqrt(reference energy / rows) to cover the full FP32 input range.
    energy_rms: optax.Updates
    clip_ema: optax.Updates
    clip_average: optax.Updates
    lr_squared_sum: jax.Array
    key: jax.Array | None


def _initial_stats(param, dim_nums, min_columns, averaging):
    if _is_aux_leaf(param) or dim_nums is None:
        return (param,) * 4
    reshape, _ = _compute_matrix_reshape(param, dim_nums)
    matrix = reshape(param)
    batch, rows, cols = matrix.shape
    v_row = jnp.zeros(
        (batch, rows, 1), jnp.float32, device=factor_sharding(matrix, 0, 1, None)
    )
    if cols < min_columns:
        return v_row, None, None, None
    energy_rms = jnp.zeros(
        (batch, 1, 1), jnp.float32, device=factor_sharding(matrix, 0, None, None)
    )
    clip = jnp.ones(
        (batch, 1, cols), jnp.float32, device=factor_sharding(matrix, 0, None, 2)
    )
    return v_row, energy_rms, clip, jnp.ones_like(clip) if averaging else None


def _column_clip(
    matrix,
    energy_rms,
    clip_ema,
    clip_average,
    *,
    energy_beta,
    clip_alpha,
    trigger,
    clip_min,
    clip_beta,
    mix,
    average_weights,
    refresh,
    count,
):
    """Update the robust reference each step and the gate only on refreshes."""
    rows, cols = matrix.shape[-2:]
    # Normalize per column. A single extreme value must not erase the other
    # columns when computing the reference or silently bias the lower median.
    norm, scale = _scaled_array_l2_norm(matrix, axis=-2, keepdims=True)
    rms = (norm / math.sqrt(rows)) / scale
    mid = (cols - 1) // 2
    current = jnp.sort(rms, axis=-1)[..., mid : mid + 1]

    # Only the reduced columns need enough exponent range to square an FP32
    # amplitude. The trigger controls eligibility, not the strength of the gate.
    with jax.enable_x64(True):
        previous = jnp.square(energy_rms.astype(jnp.float64))
        median = jnp.square(current.astype(jnp.float64))
        reference = jnp.where(
            count == 1, median, energy_beta * previous + (1 - energy_beta) * median
        )
        energy_rms = jnp.sqrt(reference).astype(jnp.float32)
        ratio = jnp.square(rms.astype(jnp.float64)) / (reference + 1e-12 / rows)
        log_ratio = jnp.log1p(ratio).astype(jnp.float32)
        active = ratio > trigger
    damped = jnp.clip(1 / (1 + clip_alpha * log_ratio), clip_min, 1)
    raw = jnp.where(active, damped, 1)
    next_ema = jnp.where(
        refresh, clip_beta * clip_ema + (1 - clip_beta) * raw, clip_ema
    )

    if clip_average is None:
        return next_ema, energy_rms, next_ema, None
    # History averages the previously applied clip with squared learning-rate
    # weights. Reconstruct it from the two components to save one column buffer.
    previous_clip = (1 - mix) * clip_ema + mix * clip_average
    old, new = average_weights
    average = old * clip_average + new * previous_clip
    return (1 - mix) * next_ema + mix * average, energy_rms, next_ema, average


def _trasmuon_leaf_update(
    mu: Any,
    dim_nums: MatrixDimensionNumbers | None,
    v_row: Any,
    energy_rms: Any,
    clip_ema: Any,
    clip_average: Any,
    count: jax.Array,
    *,
    beta2: jax.typing.ArrayLike,
    eps: jax.typing.ArrayLike,
    ns_iters: int,
    ns_coeffs: jax.Array,
    preconditioning: MuonPreconditioning,
    clip_alpha: jax.typing.ArrayLike,
    clip_beta: jax.typing.ArrayLike,
    energy_beta: jax.typing.ArrayLike,
    clip_min: jax.typing.ArrayLike,
    trigger: jax.typing.ArrayLike,
    refresh: jax.Array,
    average_weights: tuple[jax.Array, jax.Array],
    rms_constant: jax.typing.ArrayLike,
    mix: jax.typing.ArrayLike,
) -> tuple[Any, Any, Any, Any, Any]:
    if _is_aux_leaf(mu) or dim_nums is None:
        return mu, v_row, energy_rms, clip_ema, clip_average
    reshape_fn, inverse_fn = _compute_matrix_reshape(mu, dim_nums)
    matrix = reshape_fn(mu).astype(jnp.float32)
    ortho = quintic_newton_schulz(
        matrix, ns_coeffs, ns_steps=ns_iters, preconditioning=preconditioning, eps=eps
    )
    v_row = beta2 * v_row + (1 - beta2) * jnp.mean(
        jnp.square(ortho), axis=-1, keepdims=True
    )
    direction = ortho / (jnp.sqrt(v_row) + eps)
    target = rms_constant * math.sqrt(matrix.shape[-2] * matrix.shape[-1])
    norm = jnp.linalg.norm(direction, axis=(-2, -1), keepdims=True)
    direction = direction * (target / (norm + 1e-12))
    if energy_rms is not None:
        clip, energy_rms, clip_ema, clip_average = _column_clip(
            matrix,
            energy_rms,
            clip_ema,
            clip_average,
            energy_beta=energy_beta,
            clip_alpha=clip_alpha,
            trigger=trigger,
            clip_min=clip_min,
            clip_beta=clip_beta,
            mix=mix,
            average_weights=average_weights,
            refresh=refresh,
            count=count,
        )
        direction = direction * clip
    return inverse_fn(direction), v_row, energy_rms, clip_ema, clip_average


def scale_by_trasmuon(
    beta1: jax.typing.ArrayLike = 0.95,
    beta2: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = "dion",
    *,
    clip_alpha: jax.typing.ArrayLike = 1.0,
    energy_beta: jax.typing.ArrayLike = 0.99,
    clip_beta: jax.typing.ArrayLike = 0.9,
    clip_min: jax.typing.ArrayLike = 0.7,
    trigger: jax.typing.ArrayLike = 3.0,
    min_columns: int = 8,
    update_period: int = 4,
    warmup_steps: int = 0,
    mix: jax.typing.ArrayLike = 0.3,
    rms_constant: jax.typing.ArrayLike = 0.2,
    averaging_lr: optax.ScalarOrSchedule = 1.0,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """Scale updates with TrasMuon's matrix direction.

    The returned updates are positive descent directions. Compose with
    ``optax.scale_by_learning_rate`` or use ``trasmuon`` for a complete
    optimizer with AdamW fallback. ``averaging_lr`` only weights the history
    of past column multipliers. Pass the training rate or schedule to match
    the reference denominator, especially for rates near 1e-6 and smaller.
    Set ``mix=0`` to keep only the exponential average.
    """
    validate_dimension("ns_iters", ns_iters)
    validate_dimension("min_columns", min_columns)
    validate_dimension("update_period", update_period)
    validate_dimension("warmup_steps", warmup_steps, minimum=0)
    _validate_positive_static_scalar("rms_constant", rms_constant)
    if not callable(averaging_lr):
        _validate_nonnegative_static_scalar("averaging_lr", averaging_lr)
    _validate_beta_static_scalar("beta1", beta1)
    _validate_beta_static_scalar("beta2", beta2)
    _validate_positive_static_scalar("eps", eps)
    _validate_nonnegative_static_scalar("clip_alpha", clip_alpha)
    _validate_beta_static_scalar("energy_beta", energy_beta)
    _validate_beta_static_scalar("clip_beta", clip_beta)
    _validate_positive_static_scalar("trigger", trigger)
    for name, value in (("clip_min", clip_min), ("mix", mix)):
        if isinstance(value, Real) and not 0 <= float(value) <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {value!r}.")

    averaging = not isinstance(mix, Real) or mix != 0
    resolved_mu_storage = _resolve_moment_storage(
        mu_dtype,
        allow_ema_codec=(momentum_accumulator == "ema"),
        allow_split_codec=True,
        caller="scale_by_trasmuon",
    )

    def resolve_dim_nums(params_or_updates):
        return _get_dimension_numbers(weight_dimension_numbers, params_or_updates)

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_trasmuon")
        state_key = _fresh_prng_key(key)
        dim_nums = resolve_dim_nums(params)
        stats = jax.tree.map(
            lambda p, d: _initial_stats(p, d, min_columns, averaging),
            params,
            dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
        )
        v_row, energy_rms, clip_ema, clip_average = _unzip_leaf_tuple_tree(
            stats, 4, like=params, is_leaf=_is_dimension_numbers_leaf
        )
        return ScaleByTrasMuonState(
            count=jnp.zeros([], jnp.int32),
            mu=_init_first_moment_tree(params, resolved_mu_storage),
            v_row=v_row,
            energy_rms=energy_rms,
            clip_ema=clip_ema,
            clip_average=clip_average,
            lr_squared_sum=jnp.float32(0),
            key=state_key,
        )

    @auto_partition_matrix_update
    def update_fn(updates, state, params=None):
        dim_nums = _resolve_update_dimension_numbers(
            weight_dimension_numbers,
            params=params,
            updates=updates,
            transform_name="scale_by_trasmuon",
        )
        jax.tree.map(
            lambda u, d: _validate_matrix_operand(u, d, "scale_by_trasmuon"),
            updates,
            dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
        )

        runtime = _prepare_first_moment_runtime(
            updates,
            state.mu,
            state.count,
            state.key,
            beta1,
            resolved_mu_storage,
            nesterov=False,
            bias_correction=False,
            momentum_accumulator=momentum_accumulator,
        )
        mu = runtime.direction
        count_inc = runtime.count

        active = count_inc > warmup_steps
        refresh = active & ((count_inc == 1) | (count_inc % update_period == 0))
        lr_squared_sum = state.lr_squared_sum
        average_weights = (jnp.float32(1), jnp.float32(0))
        if averaging:
            lr = jnp.float32(_resolve_scalar(averaging_lr, state.count))
            weight = jnp.where(active, jnp.square(lr), 0)
            lr_squared_sum = lr_squared_sum + weight
            # Upstream adds epsilon to the cumulative denominator. The initial
            # all-ones gate contributes no numerator until the first nonzero LR.
            fraction = weight / (lr_squared_sum + 1e-12)
            first = (state.lr_squared_sum == 0) & (weight > 0)
            average_weights = (jnp.where(first, 0, 1 - fraction), fraction)
        resolved_ns_coeffs = resolve_ns_coeffs(ns_coeffs, ns_iters)
        tras_result = jax.tree.map(
            lambda m, d, v, e, ce, cl: _trasmuon_leaf_update(
                m,
                d,
                v,
                e,
                ce,
                cl,
                count_inc,
                beta2=beta2,
                eps=eps,
                ns_iters=ns_iters,
                ns_coeffs=resolved_ns_coeffs,
                preconditioning=preconditioning,
                clip_alpha=clip_alpha,
                clip_beta=clip_beta,
                energy_beta=energy_beta,
                clip_min=clip_min,
                trigger=trigger,
                refresh=refresh,
                average_weights=average_weights,
                rms_constant=rms_constant,
                mix=mix,
            ),
            mu,
            dim_nums,
            state.v_row,
            state.energy_rms,
            state.clip_ema,
            state.clip_average,
            is_leaf=_is_dimension_numbers_leaf,
        )
        tras_updates, v_row, energy_rms, clip_ema, clip_average = (
            _unzip_leaf_tuple_tree(
                tras_result, 5, like=mu, is_leaf=_is_dimension_numbers_leaf
            )
        )

        return tras_updates, ScaleByTrasMuonState(
            count=count_inc,
            mu=runtime.mu_stored,
            v_row=v_row,
            energy_rms=energy_rms,
            clip_ema=clip_ema,
            clip_average=clip_average,
            lr_squared_sum=lr_squared_sum,
            key=runtime.key,
        )

    return optax.GradientTransformation(init_fn, update_fn)


def trasmuon(
    learning_rate: optax.ScalarOrSchedule,
    beta1: jax.typing.ArrayLike = 0.95,
    beta2: jax.typing.ArrayLike = 0.95,
    eps: jax.typing.ArrayLike = 1e-8,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = "dion",
    *,
    clip_alpha: jax.typing.ArrayLike = 1.0,
    energy_beta: jax.typing.ArrayLike = 0.99,
    clip_beta: jax.typing.ArrayLike = 0.9,
    clip_min: jax.typing.ArrayLike = 0.7,
    trigger: jax.typing.ArrayLike = 3.0,
    min_columns: int = 8,
    update_period: int = 4,
    warmup_steps: int = 0,
    mix: jax.typing.ArrayLike = 0.3,
    rms_constant: jax.typing.ArrayLike = 0.2,
    preconditioning: MuonPreconditioning = "frobenius",
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    adam_b1: jax.typing.ArrayLike = 0.9,
    adam_b2: jax.typing.ArrayLike = 0.999,
    adam_eps: jax.typing.ArrayLike | None = None,
    adam_eps_root: jax.typing.ArrayLike = 0.0,
    adam_weight_decay: optax.ScalarOrSchedule | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    trasmuon_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    key: jax.Array | None = None,
    adam_nesterov: bool = False,
) -> optax.GradientTransformation:
    """TrasMuon with RMS calibration and AdamW fallback for nonmatrix leaves.

    Follow Cheng et al.'s reference profile on matrix momentum. The gate
    uses the lower median energy for matrices with at least ``min_columns``.
    Refresh on step one and on multiples of ``update_period`` after warmup.
    ``mix`` weights past gates averaged with the squared learning rate.
    """
    if adam_learning_rate is None:
        adam_learning_rate = learning_rate
    effective_adam_weight_decay = (
        weight_decay if adam_weight_decay is None else adam_weight_decay
    )

    key_trasmuon, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    partition = _make_matrix_partition_fns(
        trasmuon_weight_dimension_numbers,
        "trasmuon",
    )
    trasmuon_components = [
        scale_by_trasmuon(
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            ns_iters=ns_iters,
            ns_coeffs=ns_coeffs,
            clip_alpha=clip_alpha,
            energy_beta=energy_beta,
            clip_beta=clip_beta,
            clip_min=clip_min,
            trigger=trigger,
            min_columns=min_columns,
            rms_constant=rms_constant,
            averaging_lr=learning_rate,
            update_period=update_period,
            warmup_steps=warmup_steps,
            mix=mix,
            preconditioning=preconditioning,
            momentum_accumulator=momentum_accumulator,
            mu_dtype=mu_dtype,
            weight_dimension_numbers=partition.masked_specs,
            key=key_trasmuon,
        ),
    ]
    if _has_nonzero_or_scheduled(weight_decay):
        trasmuon_components.append(
            _add_decayed_weights(weight_decay, weight_decay_mask)
        )
    trasmuon_components.append(optax.scale_by_learning_rate(learning_rate))

    return optax.partition(
        transforms={
            "trasmuon": optax.chain(*trasmuon_components),
            "adam": adamw(
                learning_rate=adam_learning_rate,
                b1=adam_b1,
                b2=adam_b2,
                eps=eps if adam_eps is None else adam_eps,
                eps_root=adam_eps_root,
                weight_decay=effective_adam_weight_decay,
                weight_decay_mask=weight_decay_mask,
                mu_dtype=mu_dtype,
                nesterov=adam_nesterov,
                key=key_adam,
            ),
        },
        param_labels=partition.labels,
    )


__all__ = [
    "ScaleByTrasMuonState",
    "scale_by_trasmuon",
    "trasmuon",
]
