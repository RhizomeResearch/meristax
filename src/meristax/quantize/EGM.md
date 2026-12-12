# meristax.quantize

## Overview

Equinox-native quantization planning, per-layer weight-rematerialized forward resolution, and host-to-device
layer-streamed LoftQ initialization built atop `lignax` (`>=0.1.1,<0.2.0`). Callers import the package directly as
`import meristax.quantize as mxq` (matching `meristax.finetune`); top-level `import meristax` never imports this package
or `lignax`.

## Interface

- `weight_plan(model, spec, *, target=None, min_in_features=64, allow_conv=False, include_head=False, include_embeddings=False, tagger=None) -> lignax.QuantPlan`
  \[\_plan.py:weight_plan\]: selects safe `eqx.nn.Linear.weight` leaves (plus `groups == 1` `eqx.nn.Conv.weight` leaves
  when `allow_conv=True`), adapts per-output-channel `Channel((-1,))` specs to `Channel(tuple(range(-(ndim - 1), 0)))`
  on `ndim > 2` convolutions while skipping spatial `Block`/`Block2D` scales, escapes literal glob metacharacters in
  Lignax canonical paths, and groups matched paths by adapted `QSpec` into compact JSON-serializable `lignax.Rule`
  entries.
- `prepare_fixed_codes(model, *, train_zero_points=False)` and `freeze_codes(model)` [\_fixed.py] expose separate
  trainable FP32 scales and optional rounded zero points over frozen single-level integer QArrays. Only `call_resolved`
  materializes the trainable dequantizer. Export restores QArrays with identical codes.
- `call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False) -> R` \[\_resolve.py:call_resolved\]:
  passes pure-float models and already-wrapped trees straight through to `fn(model)`, rejects packed
  `QArray(packed=True)` upfront, delegates unwrapped quantized leaves to `lignax.resolve` (preserving any outer
  resolution wrappers) when `checkpoint=False`, and ephemerally wraps unwrapped quantized `Linear`, `Conv`, and
  `_reads_base_weight = True` PEFT wrappers outside `DEQBlock`/`DEQCell` in `_ResolvedLayer` when `checkpoint=True`.
- `apply_loftq(model, plan, lora_config, *, num_iters=1, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None) -> M`
  \[\_loftq.py:apply_loftq\]: streams one weight matrix at a time onto `device` (placing `key` onto `device` and
  aligning low-rank SVD random projections to each weight's device/mesh via `_align_key_to_matrix`) for `float32`
  alternating quantization and rank-$r$ SVD (`svd="lowrank"` QR-stabilized subspace iteration or `svd="full"` exact SVD)
  over `target ∩ plan`, quantizes `plan \ target`, wraps `target \ plan` in standard float `LoRALinear`, and places all
  remaining array leaves on `device`.

## Invariants

- **One-way import DAG:** `meristax.quantize` depends on `meristax.core._quantize`, `meristax.core.implicit`,
  `meristax.core.layers.ffn`, `meristax.core.parameters`, `meristax.core.tags`, and `lignax`. It imports
  `meristax.finetune` lazily inside function bodies only (`weight_plan` with `target is not None`, and `apply_loftq`),
  so `weight_plan(..., target=None)` and `call_resolved` never import `meristax.finetune`. Neither `meristax.finetune`
  nor `meristax.serialization` imports `meristax.quantize`.
- **Per-layer rematerialization contract (`_ResolvedLayer`):**
  - `_ResolvedLayer` declares `_is_resolution_wrapper: ClassVar[bool] = True`, delegates `_needs_key` and static
    dataclass fields (`field.metadata.get("static", False)`), partitions dynamic arrays from static arguments via
    `eqx.partition(..., eqx.is_array)`, applies `jax.lax.optimization_barrier` strictly to dynamic arrays inside
    `jax.checkpoint(..., policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME))`, and resolves unwrapped
    children via `meristax.core._quantize.resolve_unwrapped(..., prefix=self.prefix)` so nested resolution wrappers are
    preserved and stochastic QAT draws match `checkpoint=False` bit-for-bit.
  - Wrappers that read `self.base.weight` directly rather than calling `self.base(x)` (`DoRALinear`, `OrthogonalLinear`,
    and custom third-party wrappers) declare `_reads_base_weight: ClassVar[bool] = True` so `call_resolved` wraps the
    enclosing wrapper rather than its inner `base`.
  - Recursion stops at `DEQBlock` and `DEQCell` (`meristax.core.implicit`) so implicit fixed-point weights resolve once
    outside `lax.while_loop`.
- **PEFT exclusion and LoftQ preconditions:** `weight_plan` excludes modules under `_is_peft_wrapper` ancestors via
  `meristax.core._quantize.is_peft_wrapper`, rejects already-quantized models (`ValueError`), and rejects empty matches
  (`ValueError`). `apply_loftq` accepts only exact `LoRAConfig` / `RsLoRAConfig` with `init="kaiming_A_zero_B"`,
  `alpha > 0`, dynamic ranges, and `rounding="nearest"`, and requires `key` whenever `svd="lowrank"` or `target \ plan`
  is non-empty. Quantization and SVD compile per shape with a counted refinement loop, and each layer finishes before
  the next transfer to bound device scratch.

## Verification

```bash
devenv shell -- uv run ty check src && \
devenv shell -- uv run pytest tests/quantize -q
```
