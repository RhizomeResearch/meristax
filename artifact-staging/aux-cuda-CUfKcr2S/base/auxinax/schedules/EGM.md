# `auxinax.schedules`

## Overview

Learning-rate schedules, interval-stepped schedule wrappers, and Schedule-Free iterate-averaging optimizer wrappers
built around Optax schedules and `GradientTransformationExtraArgs`.

## Interface

- Learning-Rate Schedules (`[__init__.py:__all__]`):
  - `cosine_annealing_schedule(peak_lr, t_max, *, end_lr_ratio=0.0, warmup_steps=0, after_end="clamp") -> optax.Schedule`
    (`[cosine_annealing.py:cosine_annealing_schedule]`), with `AfterEnd = Literal["clamp", "cycle"]`
    (`[cosine_annealing.py:AfterEnd]`).
  - `interval_schedule(schedule, steps_per_interval) -> optax.Schedule` (`[interval.py:interval_schedule]`): Indexes
    `schedule` by integer-divided update intervals (`count // steps_per_interval`).
  - `wsd_schedule(peak_lr, total_steps, warmup_fraction=0.1, decay_fraction=0.1, warmup_shape="linear", decay_shape="linear", final_lr_ratio=0.0, *, warmup_steps=None, decay_steps=None, end_lr_ratio=None, warmup_power=1.0, decay_power=1.0, exponential_rate=5.0) -> optax.Schedule`
    (`[wsd.py:wsd_schedule]`), with `ScheduleShape = Literal["linear", "cosine", "power", "exponential"]`
    (`[wsd.py:ScheduleShape]`).
  - `power_decay_schedule(peak_lr, total_steps, power, warmup_fraction=0.0, warmup_shape="linear", final_lr_ratio=0.0, warmup_power=1.0, exponential_rate=5.0) -> optax.Schedule`
    (`[wsd.py:power_decay_schedule]`).
- Schedule-Free Transformations & Helpers (`[schedulefree.py:__all__]`, `[__init__.py:__all__]`):
  - `WeightingMode` (`[schedulefree.py:WeightingMode]`): `str` `Enum` with modes `THEORETICAL` (`"theoretical"`),
    `PRACTICAL` (`"practical"`), `SCHEDULET` (`"schedulet"`), and `POWER` (`"power"`).
  - `ScheduleFreeLearningRate` (`[schedulefree.py:ScheduleFreeLearningRate]`): Schedule/scalar or
    `(count, params) -> tree` learning-rate type alias.
  - `ScheduleFreeState` (`[schedulefree.py:ScheduleFreeState]`): `NamedTuple` carrying
    `(b1, weight_sum, step_count, base_state, z, key, lr_max, scheduled_lr, grad_l1_ema, grad_l1_ema_corr, polyak_lr, polyak_value, ip_term)`.
  - `schedule_free(base_optimizer, learning_rate, b1=0.9, weighting_mode=WeightingMode.SCHEDULET, state_dtype=None, key=None, *, r=0.0, c_warmup=0, weight_lr_power=2.0, use_lr_max=False, b1_anneal_steps=0, b1_max=0.965, polyak=False, polyak_beta=0.0, polyak_f_star=0.0, polyak_eps=1e-30, polyak_axis_name=None, lr_max_init=1e-8, adamc_weight_decay=0.0, adamc_weight_decay_mask=None, averaging_mask=None, project_params_fn=None, project_params_takes_frozen=False) -> optax.GradientTransformationExtraArgs`
    (`[schedulefree.py:schedule_free]`).
  - `schedule_free_adam`, `schedule_free_aurora`, `schedule_free_kron`, `schedule_free_prism`
    (`[schedulefree.py:schedule_free_adam]`, `[schedulefree.py:schedule_free_aurora]`,
    `[schedulefree.py:schedule_free_kron]`, `[schedulefree.py:schedule_free_prism]`): Pre-configured WSD-scheduled
    Schedule-Free (and Schedule-Free+) optimizer wrappers (`schedule_free_adam`, `schedule_free_aurora`, and
    `schedule_free_prism` widen `mu_dtype` to `MomentStorage` while `state_dtype` accepts plain dtypes or `None`).
  - `schedule_free_eval_params(state, params, *, project_params_fn=None, project_params_takes_frozen=False, frozen=_UNSET) -> optax.Params`
    (`[schedulefree.py:schedule_free_eval_params]`): Reconstructs the averaged `x` evaluation sequence from training
    iterate `y` (`params`) and `ScheduleFreeState.z`, passing non-participating (`z is None`) leaves through verbatim
    and applying validated `project_params_fn` (unary or 2-argument with dynamic `frozen`) when provided.
- Compatibility Re-exports:
  - `GradClipMode`, `PreconditionerMode`, `precond_update_prob_schedule` (`[__init__.py:__all__]`): Re-exported from
    `auxinax.optim.psgd`.
  - `soda`, `soda_adam`, `soda_kron`, `soda_muon`, `soda_prism`, `soda_rmnp` (`[soda.py:__all__]`): Submodule re-exports
    from `auxinax.optim.soda`. The `soda_muon` alias accepts the Muon arguments `beta1` and `ns_iters`.

## Invariants

- Cosine annealing bounds (`[cosine_annealing.py:cosine_annealing_schedule]`): Requires `t_max > 0`,
  `end_lr_ratio >= 0.0`, `warmup_steps >= 0`, and `after_end in ("clamp", "cycle")` (`ValueError`); casts `count` to
  `float32` and evaluates `sin(0.5 * pi * remaining)^2` to prevent `float32` cancellation near zero. The first
  post-warmup slot is the peak and the floor occurs `t_max` slots later.
- Interval stepping (`[interval.py:interval_schedule]`): Requires `steps_per_interval` to be a non-`bool` `int >= 1`
  (`ValueError`); returns `schedule` unchanged when `steps_per_interval == 1`.
- WSD and power-decay validation (`[wsd.py:wsd_schedule]`, `[wsd.py:power_decay_schedule]`, `[wsd.py:_validate_shape]`):
  Requires `total_steps > 0`, valid `ScheduleShape`, fractions and `final_lr_ratio` in `[0.0, 1.0]`, matching
  `final_lr_ratio` and `end_lr_ratio` when both are non-default/provided, positive power exponents,
  `exponential_rate != 0.0`, `resolved_warmup_steps >= 0`, `resolved_decay_steps >= 0`, and
  `resolved_warmup_steps + resolved_decay_steps <= total_steps` (`ValueError`); clamps outputs via
  `jnp.maximum(0.0, val)`. WSD includes count `warmup_steps` in the warmup and its positive-length decay reaches the
  requested floor at count `total_steps - 1`.
- Schedule-Free constructor, parameter, masking, projection, and dtype contracts (`[schedulefree.py:schedule_free]`):
  Validates `c_warmup >= 0`, `b1_anneal_steps >= 0`, `0.0 <= polyak_beta < 1.0`, `polyak_eps > 0`,
  `adamc_weight_decay >= 0` and interpolation coefficients `b1` and active `b1_max` in `(0, 1]` (`ValueError`); calls
  `_require_trainable_tree` in `init` and rejects complex-valued PyTrees in `init` and `update` via
  `_reject_complex_tree`; requires `params is not None` on `update`; allows `None` and `optax.MaskedNode` auxiliary
  leaves; allows `None` learning rates only for excluded leaves and requires every other learning-rate leaf to be scalar
  (`shape == ()`); rejects `StateCodec` on `state_dtype` via `_resolve_moment_storage(..., preserve_none=True)`;
  accumulates `z` updates in `float32` with stochastic `bfloat16` rounding via `_storage._store_float_leaf` when `z`
  leaves are `bfloat16`; strips `{"function_value", "loss", "value", "frozen"}` from `extra_args` before calling
  `base_optimizer.update` (requiring a scalar loss when `polyak=True` and requiring `frozen=` when
  `project_params_takes_frozen=True`). Validates `(project_params_fn, project_params_takes_frozen)` at entry via
  `_validate_projection_mode`. When `averaging_mask` marks leaves `False`, per-leaf state trees (`z`, `weight_sum`,
  `lr_max`, `scheduled_lr`) store `None` across both `init` and `update`, non-participating gradients are excluded from
  `_sum_abs_tree` / `polyak_lr` / `adamc_decay_updates` / `y` interpolation, and `base_updates` pass directly through.
  When `project_params_fn` is set, an unmasked candidate tree (`z_next` on participating leaves,
  `(params + base_updates).astype(params.dtype)` on non-participating leaves) passes once through
  `_apply_validated_projection(..., frozen=frozen, takes_frozen=project_params_takes_frozen)` before `y` interpolation,
  with non-participating output deltas emitted in FP32.
- Schedule-Free warmup and Schedule-Free+ defaults (`[schedulefree.py:schedule_free]`,
  `[schedulefree.py:schedule_free_adam]`, `[schedulefree.py:schedule_free_aurora]`,
  `[schedulefree.py:schedule_free_kron]`, `[schedulefree.py:schedule_free_prism]`): `WeightingMode.POWER` forces
  `use_lr_max=True`; while `step_count < c_warmup`, `weight_sum` is held constant and `ck = 1.0`;
  `schedule_free_plus=True` defaults `polyak`, `use_adamc`, and `sf_use_lr_max` to `True`, moves weight decay to outer
  `adamc_weight_decay`, and shifts omitted Adam `(b1, b2)` defaults to `(0.9, 0.95)`. When the inner optimizer owns
  decay, `[schedulefree.py:_append_decayed_weights_and_lr]` uses the common FP32 coefficient before learning-rate
  scaling. The Polyak step carries the raw gradient-norm EMA and bias-corrects it for the denominator. A zero EMA gives
  a zero multiplier. Averaging uses differences of iterates to preserve a stationary `x == y == z` exactly. The four
  prebuilt wrappers pass `final_lr_ratio=1 / decay_steps` to their WSD schedule (`[schedulefree.py:_cooldown_floor]`),
  so the cooldown is `(total_steps - count) / decay_steps` and the last update of a run is not zero.
- Evaluation reconstruction (`[schedulefree.py:schedule_free_eval_params]`): Validates
  `(project_params_fn, project_params_takes_frozen)` via `_validate_projection_mode`, accepts `ScheduleFreeState` (or
  objects with non-`None` `b1` and a `z` attribute, including single-leaf `z is None` trees; `ValueError` otherwise),
  reconstructs `x = y + ((1 - b1) / b1) * (y - z)` on participating (`z is not None`) leaves, applies
  `_apply_validated_projection` when `project_params_fn` is set (ignoring `frozen` when `project_params_fn is None`),
  and restores non-participating leaves to current `params` verbatim.

## Side Effects

- `schedule_free_kron` shares the default refit schedule with `kron` (`[../optim/psgd.py:_DEFAULT_KRON_SCHEDULE]`).
- SPMD collectives (`[schedulefree.py:schedule_free]`): Emits `jax.lax.psum` (on `grad_l1` and `ip_term`) and
  `jax.lax.pmean` (on `f_value`) across `polyak_axis_name` during `update` when `polyak=True` and `polyak_axis_name` is
  set.
- PRNG ownership (`[schedulefree.py:schedule_free]`, `[../utils.py:_fresh_prng_key]`). Each initialized state owns its
  rounding key. Omitting `key` uses a deterministic default seed. The update splits the state key and returns the
  advanced key with the new iterate.

## Verification

- `uv run pytest tests/test_schedulefree.py tests/test_wsd.py tests/training/test_schedules.py tests/training/test_schedule_free_from_plan.py`
