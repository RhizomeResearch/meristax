# `auxinax.integrations`

## Overview

Lazy PEP 562 optional third-party integration adapters connecting external training plan objects (`meristax`) and
arbitrary quantization specifications (`lignax`) to `auxinax.optim` and `auxinax.training` without adding hard
third-party dependencies to Auxinax's base import path.

## Interface

- Lazy Submodules (`[__init__.py:__all__]`, `[__init__.py:__getattr__]`, `[__init__.py:__dir__]`):
  - `lignax` (`[__init__.py:lignax]`): Optional Lignax `QSpec`-backed optimizer-state codec adapter.
  - `meristax` (`[__init__.py:meristax]`): Structural adapter helpers for Meristax-compatible training plans.
- Lignax State Codec (`[lignax.py:__all__]`):
  - `LignaxQSpecCodec(mu_spec, nu_spec=None, *, min_size=4096, fallback_dtype=None, packed=False)`
    (`[lignax.py:LignaxQSpecCodec]`): Immutable `StateCodec` (`codec_id="lignax_qspec"`, `ema_only=True`) wrapping
    dynamic-range `lignax.QSpec` descriptors (`w8_per_channel`, `mxfp8`, `mxfp4`, `nvfp4`, `nvfp4_2d`, `nf4`, asymmetric
    `minmax` with `zero_point`, `rounding="stochastic"`, and `packed=True` bit-packing).
- Meristax Plan Adapters (`[meristax.py:__all__]`):
  - `adapter_method_from_plan(plan, method)` returns a `LoRAFAConfig` or `LoRAProConfig` for `compile_optimizer`. It
    combines the current model, reads each adapter's forward scale and matches its factors to logical IDs in
    `plan.identities` (`[meristax.py:adapter_method_from_plan]`).
  - `from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:from_meristax_plan]`): Validates
    structural plan attributes and compiles an `auxinax.training.OptimizerBundle` via `compile_optimizer`.
  - `adamw_from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:adamw_from_meristax_plan]`):
    Validates structural plan attributes and compiles a grouped AdamW `OptimizerBundle` via `adamw_from_plan`.
  - `make_meristax_update_step(plan: Any, loss_fn: Any, optimizer: OptimizerBundle, **kwargs: Any)`
    (`[meristax.py:make_meristax_update_step]`): Validates structural plan attributes plus `combine` support and
    delegates to `make_plan_update_step`.
  - `transition_lpft_stage(plan: Any, **kwargs: Any) -> OptimizerBundle` (`[meristax.py:transition_lpft_stage]`):
    Compiles a fresh `OptimizerBundle` for a prepared linear-probe-to-fine-tuning (LP-FT) stage via
    `from_meristax_plan`.

## Invariants

- Lazy import firewall (`[__init__.py:__getattr__]`, `[lignax.py:_import_lignax]`): Importing `auxinax.integrations` or
  `auxinax.integrations.lignax` does not import `lignax`, `meristax`, or `equinox`. `lignax` is imported lazily inside
  `LignaxQSpecCodec` methods and raises `ImportError` with installation guidance when absent.
- `LignaxQSpecCodec` spec validation, init, and non-finite contracts (`[lignax.py:LignaxQSpecCodec]`): Remains hashable
  as a frozen dataclass (marking cached `to_dict()` representations `hash=False`/`compare=False`), eagerly rejects
  `Fixed` and `Learned` range estimators (`ValueError`), moment codebooks lacking an exact zero, multi-axis flattened
  rows (`encoding.row_ndim != 1`) and specs lacking JSON-serializable `to_dict()`, emits a stateless `UserWarning`
  whenever `nu_spec is None` and `mu_spec` uses a signed format, checks `forbidden_axes` and shape divisibility via
  `lignax.spec.compute_blocked_view` (falling back cleanly to `resolved_fallback_dtype`), returns independent
  descriptors from `to_dict()`, initializes exact step-0 zeros (using `zero_code=7` for `NF4` with zeroed trailing pad
  lanes when `packed=True` and `pad_last > 0`, and unit `0x7F` bits for `float8_e8m0fnu` scales), clamps finite `nu`
  values to `>= 0` while preserving non-finite sentinels, poisons per-group scales (`NaN` / `0xFF` on E8M0) whenever any
  input element in a group is non-finite, reshards halo/packed/codebook buffers safely under `AxisType.Explicit` meshes
  (`_reshard_for_lignax_explicit`), and packs flat `(values, scale[, zero_point][, global_scale])` arrays into
  `EncodedStateLeaf` with sharding preserved via `_scale_sharding_like`.
- Structural plan validation (`[meristax.py:_validate_meristax_like_plan]`): Plans passed to the adapters must expose
  `trainable`, `frozen`, `labels`, `group_specs`, and `identities` attributes; missing attributes raise `TypeError`
  listing their names.
- Combinable plan requirement and quantized/projection safeguards (`[meristax.py:_require_combine]`,
  `[meristax.py:make_meristax_update_step]`): `plan` passed to `make_meristax_update_step` must additionally expose a
  `combine` attribute (`hasattr(plan, "combine")`), raising `TypeError` if absent. Because it delegates to
  `make_plan_update_step`, it rejects `project_params_takes_frozen=True` bundles with `ValueError` (ahead of any
  warnings) and emits a quantized-closure `UserWarning` (attributed to the external caller) when `plan.frozen` holds
  `lignax`-backed quantized arrays, directing callers to `auxinax.training.make_train_step` / `make_sam_train_step`.
- Adapter discovery also calls `plan.combine(plan.trainable)`. For LoRA-FA it requires a common gradient correction
  policy and Gram ridge across the discovered modules. A module with a custom VJP and `gradient_mode="corrected_v3"`
  supplies corrected gradients. The raw-gradient path assigns the correction to the optimizer.

## Side Effects

- Lazy submodule loading (`[__init__.py:__getattr__]`): Accessing `auxinax.integrations.meristax` loads
  `auxinax.training` (and calling `adapter_method_from_plan` imports `meristax.training`); accessing
  `auxinax.integrations.lignax` loads `auxinax.optim.codecs`, and instantiating `LignaxQSpecCodec` imports `lignax` and
  emits a `UserWarning` when a signed `mu_spec` is reused for `nu`.

## Verification

- Run: `uv run pytest tests/integrations tests/test_meristax_integration.py`
