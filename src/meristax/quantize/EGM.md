# meristax.quantize

## Overview

Equinox-native weight and activation quantization planning, streaming O(1)-memory activation calibration, per-layer
weight-rematerialized forward resolution, fixed-code scale tuning, and host-to-device layer-streamed LoftQ
initialization built atop `lignax` (`>=0.1.2,<0.2.0`). Callers import the package directly as
`import meristax.quantize as mxq` (matching `meristax.finetune`); top-level `import meristax` never imports this package
or `lignax`.

## Interface

- `weight_plan(model, spec, *, target=None, min_in_features=64, allow_conv=False, include_head=False, include_embeddings=False, tagger=None) -> lignax.QuantPlan`
  `[_plan.py:weight_plan]`: selects safe `eqx.nn.Linear.weight` leaves (plus `eqx.nn.Conv.weight` and
  `eqx.nn.ConvTranspose.weight` leaves, grouped or not, when `allow_conv=True`; both store `(out, in / groups, *k)`),
  adapts per-output-channel `Channel((-1,))` specs to `Channel(tuple(range(-(ndim - 1), 0)))` on `ndim > 2` convolutions
  while skipping spatial `Block`/`Block2D` scales, escapes literal glob metacharacters in Lignax canonical paths, and
  groups matched paths by adapted `QSpec` into compact JSON-serializable `lignax.Rule` entries. Guards on
  `has_quantized_weights(model)` so it can run after `prepare_activations` (bidirectional `W <-> A` order-invariance).
- `ActivationSite(path, kind, spec, asymmetry_reason)`, `ActivationPlan(sites, asymmetry)`, and
  `ActivationPlanReport(matched, skipped)` `[_act_plan.py]`: frozen dataclasses describing planned activation sites.
  `kind` is `"input"`, `"output"`, `"q"`, `"k"`, `"v"` or `"probs"`, with paths `<module>.quantizer`,
  `<module>.output_quantizer` and `<attention>.act_quant.<site>`.
- `activation_plan(model, spec, *, target=None, allow_conv=True, include_head=False, include_embeddings=False, include_attention_probs=True, include_qkv_inputs=False, include_conv_outputs=False, asymmetry="auto", min_in_features=1, tagger=None) -> ActivationPlan`
  `[_act_plan.py:activation_plan]`: targets `eqx.nn.Linear` / `eqx.nn.Conv` / `eqx.nn.ConvTranspose` projection inputs
  (unwrapping `_act_quant_target_attr` such as `ClippableLinear.linear` and wrapping projection-level PEFT wrappers
  while descending through block/attention/root PEFT wrappers) and attention `act_quant.{q,k,v,probs}` sites on every
  module with an `act_quant` field; with `include_conv_outputs=True` also the result of every `eqx.nn.Conv` /
  `eqx.nn.ConvTranspose` whose input site is selected (`<module>.output_quantizer`, kept two-sided), and with
  `include_qkv_inputs=True` the result of every projection that its parent names in `_product_operand_children()`
  (`AudioAttention.relative_k_proj`, same path, skip reasons `qkv_inputs_disabled` / `qkv_inputs_excluded`); adapts
  channels-first `Conv` specs; rewrites integer symmetry and `spec.range` (`AbsMax <-> MinMax`,
  `Learned(init="absmax" | None) <-> Learned(init="minmax")`) via `_one_sided_input_children()` when `asymmetry="auto"`;
  and raises `ValueError` summarizing filter reasons on 0 matches.
- `explain_activations(model, plan, *, tagger=None) -> ActivationPlanReport` (skip reasons include
  `conv_outputs_excluded` for an unselected convolution result and `unsupported_attention` for a module whose class name
  contains `attention`, that declares no `act_quant` field and that contains no other module named so),
  `prepare_activations(model, plan) -> M` (installs `DynamicQuantizer` directly and rejects static/learned specs with
  `ValueError` pointing to `calibrate_activations`), and `strip_activations(model) -> M` (unwraps `ActQuantized` to
  `.layer` and resets `act_quant = None`) `[_act_plan.py]`.
- `SiteCalibrationStats(path, observed, sample_count, min_val, max_val, scale, zero_point, eps_clamped)`,
  `CalibrationReport(mode, method, batches_processed, sites)` (with `.to_dict()`), and
  `calibrate_activations(model, plan, fn, batches, *, mode="static", method="minmax", allow_unobserved=False, align_biases=True) -> tuple[M, CalibrationReport]`
  `[_calibrate.py]`: streams an `Iterable` of batches through a public-API `DebugEffect` primitive
  (`_calibration_emit_p`, zero `jax._src` imports) whose `vmap` batcher reduces
  `(r_min, r_max, sample_count, nonfinite_count)` on-device (16 bytes per per-tensor site per batch, using saturating
  `uint32` counts and `initial=±inf` reductions so empty batches never crash), flushes callbacks via
  `jax.effects_barrier()`, synchronizes across hosts via `process_allgather` (splitting 64-bit counts into `uint32`
  `(lo, hi)` pairs) when `jax.process_count() > 1`, fails closed on `NaN`/`Inf` or unobserved sites (unless
  `allow_unobserved=True`), and installs zero-inclusive `StaticQuantizer.from_range` (`mode="static"`, normalizing
  `range=lignax.fixed`) or `LearnedQuantizer.from_range` (`mode="learned"`). With `mode="static"` and
  `align_biases=True` the result goes through `align_biases`.
- `align_biases(model) -> M` `[_bias.py:align_biases]`: rounds the `float32` bias of every
  `ActQuantized(Linear | Conv | ConvTranspose)` with a static per-tensor input quantizer and a single-level `QArray`
  weight (one scale per tensor or per output channel) to a multiple of `input scale * weight scale`, computed in
  `float32` like ONNX Runtime's bias quantization. `QLinearConv` and `QGemm` round the bias to that grid anyway, so an
  aligned bias is the same number on integer and float kernels; an unaligned one shifts the accumulator by up to half a
  step, which moves values across rounding boundaries of the next quantizer. Layers with float or two-level weights,
  dynamic or learned input quantizers, per-channel input scales, or a bias beyond `int32` codes are returned unchanged.
- `prepare_fixed_codes(model, *, train_zero_points=False, min_scale=1e-8)` and `freeze_codes(model)` `[_fixed.py]`:
  expose separate trainable FP32 scales and optional rounded zero points over frozen single-level integer `QArray`s.
  `_FixedCodes.dequantize()` clamps `scale` below at `min_scale` via an inward-passing lower-bound STE (preserving
  non-zero recovery gradients when `g < 0` below the floor while blocking deeper negative drift), and
  `_FixedCodes.freeze()` hard-clamps `scale >= min_scale` so exported `QArray`s always carry positive scales with
  identical integer codes. Only `call_resolved` materializes the trainable dequantizer.
- `call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False) -> R` `[_resolve.py:call_resolved]`:
  passes pure-float and activation-only models (no unwrapped quantized weights) and already-wrapped trees straight
  through to `fn(model)`, rejects packed `QArray(packed=True)` upfront, delegates unwrapped quantized weights to
  `lignax.resolve` (preserving any outer resolution wrappers) when `checkpoint=False`, and ephemerally wraps unwrapped
  quantized `Linear`, `Conv`, and `_reads_base_weight = True` PEFT wrappers outside `DEQBlock`/`DEQCell` in
  `_ResolvedLayer` when `checkpoint=True` (recursing inside `ActQuantized.layer` so `ActQuantized` stays outermost).
- `apply_loftq(model, plan, lora_config, *, num_iters=1, svd="lowrank", compute_dtype=None, device=None, key=None, tagger=None) -> M`
  `[_loftq.py:apply_loftq]`: streams one weight matrix at a time onto `device` (placing `key` onto `device` and aligning
  low-rank SVD random projections to each weight's device/mesh via `_align_key_to_matrix`) for `float32` alternating
  quantization and rank-$r$ SVD (`svd="lowrank"` QR-stabilized subspace iteration or `svd="full"` exact SVD) over
  `target ∩ plan`, quantizes `plan \ target`, wraps `target \ plan` in standard float `LoRALinear`, and places all
  remaining array leaves on `device`. Guards on `has_quantized_weights(model)` and raises `ValueError` on stale
  pre-`ActQuantized` `QuantPlan` paths.

## Invariants

- **One-way import DAG:** `meristax.quantize` depends on `meristax.core._quantize`, `meristax.core.implicit`,
  `meristax.core.layers.{_apply,_quantize,activation,ffn}`, `meristax.core.parameters`, `meristax.core.paths`,
  `meristax.core.tags`, and `lignax`. It imports `meristax.finetune` lazily inside function bodies only (`weight_plan` /
  `activation_plan` with `target is not None`, and `apply_loftq`), so `weight_plan(..., target=None)`,
  `activation_plan(..., target=None)`, `calibrate_activations`, and `call_resolved` never import `meristax.finetune`.
  Neither `meristax.finetune`, `meristax.serialization`, nor `meristax.onnx` imports `meristax.quantize`.
- **Per-layer rematerialization contract (`_ResolvedLayer`):**
  - `_ResolvedLayer` declares `_is_resolution_wrapper: ClassVar[bool] = True`, delegates `_needs_key` and static
    dataclass fields through `core.layers._apply._unwrap_layer(self)`, implements `_call_batched` forwarding
    `flatten_leading` inside
    `jax.checkpoint(..., policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME))`, partitions dynamic
    arrays from static arguments via `eqx.partition(..., eqx.is_array)`, applies `jax.lax.optimization_barrier` strictly
    to dynamic arrays, and resolves unwrapped children via
    `meristax.core._quantize.resolve_unwrapped(..., prefix=self.prefix)` so nested resolution wrappers are preserved and
    stochastic QAT draws match `checkpoint=False` bit-for-bit.
  - Under `ActQuantized`, `_stash_selected_projections` skips `is_activation_quantizer` nodes and recurses into
    `ActQuantized.layer`, preserving QLoRA (`ActQuantized -> LoRALinear -> _ResolvedLayer -> Linear`) and QDoRA
    (`ActQuantized -> _ResolvedLayer -> DoRALinear -> Linear`) wrapper lattices.
  - Wrappers that read `self.base.weight` directly rather than calling `self.base(x)` (`DoRALinear`, `OrthogonalLinear`,
    and custom third-party wrappers) declare `_reads_base_weight: ClassVar[bool] = True` so `call_resolved` wraps the
    enclosing wrapper rather than its inner `base`.
  - Recursion stops at `DEQBlock` and `DEQCell` (`meristax.core.implicit`) so implicit fixed-point weights resolve once
    outside `lax.while_loop`.
- **Calibration transform safety:** `_calibration_emit_p` obtains `DebugEffect` strictly via
  `jax.make_jaxpr(lambda: jax.debug.callback(lambda: None, ordered=False))().effects` (zero `jax._src` imports),
  composes through `jax.jit`, nested `jax.vmap`, `jax.checkpoint`, `lax.map`, `lax.cond`, and `DEQBlock`, appends an
  `inference=True` hint to missing-PRNG-key `(TypeError, ValueError, RuntimeError)` exceptions, and leaves unobserved
  sites unwrapped under `allow_unobserved=True`.
- **PEFT exclusion and LoftQ preconditions:** `weight_plan` excludes modules under `_is_peft_wrapper` ancestors via
  `meristax.core._quantize.is_peft_wrapper`, rejects already-weight-quantized models (`ValueError`), and rejects empty
  matches (`ValueError`). `apply_loftq` accepts only exact `LoRAConfig` / `RsLoRAConfig` with `init="kaiming_A_zero_B"`,
  `alpha > 0`, dynamic ranges, and `rounding="nearest"`, and requires `key` whenever `svd="lowrank"` or `target \ plan`
  is non-empty. Quantization and SVD compile per shape with a counted refinement loop, and each layer finishes before
  the next transfer to bound device scratch.

## Verification

```bash
devenv shell -- uv run ty check src && \
devenv shell -- uv run pytest tests/quantize -q
```
