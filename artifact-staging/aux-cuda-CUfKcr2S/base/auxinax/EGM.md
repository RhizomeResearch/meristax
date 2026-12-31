# `auxinax`

## Overview

Top-level Python package (`auxinax`) re-exporting experimental JAX/Optax gradient transformations, full optimizer
wrappers, learning-rate schedules, Schedule-Free wrappers, and shared low-precision/sharding/PyTree runtime helpers,
while organizing plan-based training and third-party adapters into dedicated subpackages. The
[3.x public API snapshot](../../tests/compat/public_api_v3.json) lists the exports for each package.

## Interface

- `py.typed` exposes inline annotations to wheel consumers. The [packaged skill](.agents/skills/auxinax/SKILL.md)
  carries optimizer contracts for the installed version. Its discovery requires no import-time hooks.

- Top-Level Package Exports (`[__init__.py:__all__]`):

  - `__version__` (`[__init__.py:__version__]`): Package version string (`"3.0.0"`).
  - Parameter Update Application (`[utils.py:apply_updates]`, `[utils.py:apply_updates_prefix]`):
    - `apply_updates(params, updates, key=None, stochastic=True) -> optax.Params`
    - `apply_updates_prefix(model, updates, key=None, stochastic=True) -> optax.Params`
  - Re-exported Optimizer Symbols (`[__init__.py:__all__]` from `./optim`): `MUON_NS_COEFFS`, `AuroraDimensionNumbers`,
    `ConvLayout`, `equinox_convolution_spec`, `grouped_convolution`, `partition_convolutions`, `GradClipMode`,
    `MatrixDimensionNumbers`, `MomentumAccumulator`, `MuonDimensionNumbers`, `MuonNsCoeffs`, `MuonState`, `NsCoeffs`,
    `PreconditionerMode`, `PrismDimensionNumbers`, `WeightDimNumOrFn`, `Blockwise8Codec`, `CompandedCodec`,
    `PairedStateCodec`, `SplitCodec`, `StateCodec`, `adafactor`, `dion`, `dion2`, `dion3`, `adamw`, `adamw8`,
    `adamw_hyperball`, `apply_hyperball`, `aurora`, `aurora_hyperball`, `contramuon`, `contranormuon`,
    `get_equinox_aurora_spec`, `get_equinox_prism_spec`, `global_l2_norm`, `hyperball_riemannian_aurora`, `kron`,
    `kron_hyperball`, `track3_hyperball`, `validate_hyperball_radii`, `muon`, `muon_hyperball`, `normuon`,
    `orthogonalize_via_newton_schulz`, `pion`, `polar_express_coeffs`, `precond_update_prob_schedule`, `prism`,
    `prism_hyperball`, `resolve_ns_coeffs`, `riemannian_aurora`, `riemannian_aurora_hyperball`, `rmnp`,
    `rmnp_hyperball`, `sam_perturbation`, `scale_by_adam`, `scale_by_aurora`, `scale_by_hyperball`, `scale_by_kron`,
    `scale_by_muon`, `scale_by_muon_shape`, `scale_by_normuon`, `scale_by_normuon_shape`, `scale_by_pion`,
    `scale_by_prism`, `scale_by_riemannian_aurora`, `scale_by_rmnp`, `scale_by_rmnp_shape`, `scale_by_trasmuon`, `soda`,
    `soda_adam`, `soda_kron`, `soda_muon`, `soda_prism`, `soda_rmnp`, `trasmuon`, `soap`, `shampoo`,
    `cautious_preconditioner`.
  - Re-exported Schedule Symbols (`[__init__.py:__all__]` from `./schedules`): `WeightingMode`,
    `cosine_annealing_schedule`, `interval_schedule`, `power_decay_schedule`, `schedule_free`, `schedule_free_adam`,
    `schedule_free_aurora`, `schedule_free_eval_params`, `schedule_free_kron`, `schedule_free_prism`, `wsd_schedule`.

- Shared Runtime Utilities (`[utils.py]`):

  - `MomentumAccumulator`, `MaskOrFn`, `AxisName`, `ProjectParamsFn`, `FirstMomentRuntime`
    (`[utils.py:MomentumAccumulator]`, `[utils.py:MaskOrFn]`, `[utils.py:AxisName]`, `[utils.py:ProjectParamsFn]`,
    `[utils.py:FirstMomentRuntime]`).
  - `add_tiny`, `with_reference_sharding`, `astype_preserving_sharding`, `zeros_like_preserving_sharding`,
    `dist_reduce`, `resolve_partition_norm_axis_name` (`[utils.py:add_tiny]`, `[utils.py:with_reference_sharding]`,
    `[utils.py:astype_preserving_sharding]`, `[utils.py:zeros_like_preserving_sharding]`, `[utils.py:dist_reduce]`,
    `[utils.py:resolve_partition_norm_axis_name]`), plus internal trainable-tree, projection, and warning helpers
    `[utils.py:_check_lignax_frozen_leaves]`, `[utils.py:_require_trainable_tree]`, `[utils.py:_UNSET]`,
    `[utils.py:_validate_projection_mode]`, `[utils.py:_apply_validated_projection]`, and
    `[utils.py:_AUXINAX_SKIP_FILE_PREFIXES]`.

- Internal Leaf Storage & Split-Precision Primitives (`[_storage.py]`):

  - `_needs_bf16_stochastic_key`, `_elementwise_threefry_u32`, `_elementwise_uniform_f32`, `_stochastic_round_bf16`,
    `_store_float_leaf`, `_widen_bf16_exact`, `_half_shifted_log_ulp`, `_exp2_int32`, `split_bf16_int8_encode`,
    `split_bf16_int8_decode`, `split_bf16_int8_add_update`.

- Subpackages:

  - [`training`](./training/EGM.md): Plan validation, parameter-group rules, recipes, optimizer/step compilation, paired
    adapter methods, AdaLoRA, Flora microbatch accumulation, split-master precision, state codecs, evaluation views,
    diagnostics, host offload, state migration, and checkpoints.
  - [`integrations`](./integrations/EGM.md): Lazy PEP 562 adapters for optional third-party libraries (`meristax` plans,
    `lignax` `LignaxQSpecCodec`).
  - [`optim`](./optim/EGM.md): First-order, 8-bit quantized, subspace-projected, matrix and tensor optimizers, including
    convolution routing, Dion3 restarted Gram iterations and triangular CUDA products, cautious masking, Hyperball, SODA
    and SAM.
  - [`schedules`](./schedules/EGM.md): Learning-rate schedules (`wsd`, `cosine_annealing`, `power_decay`, `interval`)
    and Schedule-Free iterate-averaging wrappers.

## Invariants

- Base dependencies (`[__init__.py:__all__]`): JAX and Optax are the two direct runtime requirements. The root imports
  `.optim`, `.schedules` and `.utils`. Equinox loads when a caller requests an Equinox layer spec. Optional third-party
  packages (`lignax`, `equinox`, `meristax`, `auxinax.training`, `auxinax.integrations`) remain absent from
  `sys.modules` after `import auxinax`. Training and Meristax integrations have separate entry points.
- Trainable-tree validation, passive `"quant.frozen"` guard, and overflow-preserving projection
  (`[utils.py:_require_trainable_tree]`, `[utils.py:_check_lignax_frozen_leaves]`,
  `[utils.py:_validate_projection_mode]`, `[utils.py:_apply_validated_projection]`,
  `[utils.py:_AUXINAX_SKIP_FILE_PREFIXES]`, `[utils.py:apply_updates]`, `[utils.py:apply_updates_prefix]`):
  `_require_trainable_tree` rejects all active non-inexact leaves uniformly (integer/boolean arrays, JAX extended PRNG
  key dtypes, and non-array Python leaves) with `TypeError` naming caller, PyTree path, and dtype/type, and passively
  inspects `sys.modules.get("lignax")` (never importing `lignax`) to reject active `"quant.frozen"` leaves with
  `ValueError` while allowing `"quant.scale"` / `"quant.zero_point"`. `apply_updates` and `apply_updates_prefix` reject
  active non-inexact leaves on updated positions while leaving `None`/`MaskedNode`-updated frozen integer leaves and
  subtrees untouched. `_validate_projection_mode` enforces `type(project_params_takes_frozen) is bool` (`TypeError`),
  callable `project_params_fn` when provided (`TypeError`), and non-`None` `project_params_fn` when
  `project_params_takes_frozen=True` (`ValueError`). `_apply_validated_projection` supports unary (`takes_frozen=False`)
  and dynamic 2-argument `(candidate, frozen)` (`takes_frozen=True`, rejecting omitted `_UNSET` with `ValueError` while
  accepting explicit `frozen=None`) modes, enforces trace-time PyTreeDef, active-leaf position, shape, and dtype
  invariants (`ValueError`), and preserves pre-projection non-finite values elementwise
  (`jnp.where(jnp.isfinite(raw), projected, raw)`) so saturating projections never mask `+/-inf` or `NaN` overflows.
  `_AUXINAX_SKIP_FILE_PREFIXES` provides package-root path prefixes for Python 3.12+
  `warnings.warn(..., skip_file_prefixes=...)` external-frame attribution across `auxinax.training` and
  `auxinax.integrations`.
- Explicit stochastic-rounding PRNG ownership and DAZ/FTZ-safe split storage (`[utils.py:apply_updates]`,
  `[utils.py:apply_updates_prefix]`, `[_storage.py:_key_to_words]`, `[_storage.py:_elementwise_threefry_u32]`,
  `[_storage.py:_elementwise_uniform_f32]`, `[_storage.py:_stochastic_round_bf16]`, `[_storage.py:_store_float_leaf]`,
  `[_storage.py:split_bf16_int8_encode]`, `[_storage.py:split_bf16_int8_decode]`,
  `[_storage.py:split_bf16_int8_add_update]`): `apply_updates` and `apply_updates_prefix` raise `ValueError` when
  `stochastic=True` and `key is None`, skip `jax.random.split` when `stochastic=False`, accumulate `bfloat16` parameter
  updates in `float32`, and apply integer-only `uint32` stochastic rounding via elementwise 12-round Weyl-premixed
  Threefry-2x32-12 (`_key_to_words` unwraps Threefry/RBG keys directly without per-leaf scalar 20-round
  `jax.random.bits`, and shape-cached `@jax.jit` kernels back `_elementwise_threefry_u32`, `_elementwise_uniform_f32`,
  `_stochastic_round_bf16`, and `split_bf16_int8_*` with `_with_sharding` kept outside `@jax.jit`, avoiding both
  unrolled per-leaf trace bloat and XLA GPU `iota_2x32_shape` CSE / `< 12`-round `HorizontalInputFusion` HBM spikes
  while propagating explicit `out_sharding` under `AxisType.Explicit` and remaining bit-exact across 1-device and
  multi-device Auto/Explicit meshes) that preserves infinities and sets the quiet NaN bit (`0x00400000`) so payload-only
  NaNs never truncate to infinity. Split storage encodes the signed FP32 bit distance to the BF16 high word. A carry
  into a larger normal exponent doubles the spacing, except at the transition from subnormal to minimum normal.
  `split_bf16_int8_decode` uses integer arithmetic to reconstruct the representable FP32 value even under flush-to-zero.
  A zero update keeps both halves bit-for-bit, including at a BF16 midpoint. A nonfinite high word has a zero residual.
  The residual uses deterministic nearest rounding with ties away from zero or unbiased stochastic rounding with an
  explicit key. The diagnostic helpers `_half_shifted_log_ulp` and `_exp2_int32` report the corresponding spacings.
- Decoupled weight decay (`[utils.py:_add_decayed_weights]`) supplies a strong FP32 scalar for both constant and
  scheduled rates. Keep the product with FP16 or BF16 parameters wide before adding the update. Optax owns the mask and
  schedule state.
- Prefix-tree and auxiliary-leaf preservation (`[utils.py:apply_updates_prefix]`, `[utils.py:_is_aux_leaf]`,
  `[utils.py:_zeros_like_tree]`, `[utils.py:_cast_state_tree]`, `[utils.py:_tree_inexact_all_finite]`,
  `[utils.py:_select_scalar]`): `None` and `optax.MaskedNode` leaves pass through untouched; `apply_updates_prefix` maps
  with `updates` as the leading tree so `None`/`MaskedNode` update leaves preserve entire model subtrees (including
  callable Equinox modules); complex leaves promote to `jnp.complex64` rather than truncating imaginary parts when cast
  with a real target dtype; `_tree_inexact_all_finite` skips non-inexact arrays (such as `int8` split residuals) at
  trace time and combines shape-cached `@jax.jit` `_array_all_finite` checks via `jnp.all(jnp.stack(...))`;
  `_select_scalar` emits direct `jax.lax.select` when shapes and dtypes match (falling back to `jnp.where` otherwise).
- Sharding and distributed-axis invariants (`[utils.py:with_reference_sharding]`, `[utils.py:dist_reduce]`,
  `[utils.py:resolve_partition_norm_axis_name]`): Sharding helpers preserve existing `value.sharding` /
  `reference.sharding` via `jax.lax.with_sharding_constraint`; `dist_reduce` accepts only `op in ("mean", "max", "sum")`
  (`ValueError`); `resolve_partition_norm_axis_name` rejects overlapping `partition_axis_names` and
  `replicated_axis_names` (`ValueError`) and strips replicated axes from global norm reductions.
  `_is_single_device_sharding` distinguishes plain device placement from a one-device named mesh across supported JAX
  versions.
- `_scaled_array_l2_norm` and `_scaled_l2_norm` return the norm in rescaled units and the power-of-two input multiplier.
  For local shards, reduce the peak before the sum of squares. Normalize in these units before undoing the multiplier.
  An exact zero norm has zero derivative. Apply the second-moment weight before the last multiply in
  `_squared_magnitude_f32`. Protect an EMA with equal weights from reassociation that can overflow the unweighted sum.
  Use `_map_with_keys` for batches of independently keyed draws. RBG uses scalar draws.
- CUDA-graph-safe conditional skip & Optax counter typing (`[utils.py:_run_if]`, `[utils.py:_safe_increment]`):
  `_run_if` gates expensive conditional work with a 0-or-1-trip `jax.lax.while_loop` (requiring identical input/output
  PyTree structure and dtypes) instead of `jax.lax.cond`; `_safe_increment` wraps `optax.safe_increment` with
  `jnp.asarray` to guarantee a `jax.Array` across Optax versions.

## Side Effects

- Import-time submodule loading (`[__init__.py:__all__]`): Importing `auxinax` imports the referenced `.optim` and
  `.schedules` modules (which register `EncodedStateLeaf`, `APOLLOLeafState`, and `GaLoreLeafState` as JAX PyTree nodes
  and construct default probability schedule closures); `utils.py` and `_storage.py` have no module-level side effects
  (`[utils.py]`, `[_storage.py]`).
- SPMD collectives (`[utils.py:dist_reduce]`): Invokes `jax.lax.pmean`, `jax.lax.pmax`, or `jax.lax.psum` across
  `axis_name` when `axis_name is not None`.

## Verification

- `uv build --no-sources && env -u UV_PROJECT_ENVIRONMENT python tests/doctor/verify_release.py` for PAX tar headers and
  package data.

- `uv run pytest tests/compat tests/test_api.py tests/test_utils.py tests/test_stochastic_rounding.py tests/test_split_storage.py tests/test_codecs.py tests/test_research_profiles.py`
