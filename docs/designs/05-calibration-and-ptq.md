# Calibration, Cross-Layer PTQ, and Calibrated Low-Bit Initialization

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-14

______________________________________________________________________

## Overview

This specification extends Meristax's quantization stack (built on `lignax` in
[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) and
[docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)) across Meristax's five
modalities (`vision`, `language`, `audio`, `tabular`, and `time-series`, plus `multimodal` compositions), coordinated
with `lignax>=0.2.0,<0.3.0` (`lignax` Design 02, `02-calibration-and-ptq.md`). It adds multi-statistic streaming
calibration collectors, cross-layer affine scale migration, second-order and error-propagated post-training quantization
(`PTQ`), block-streamed soft-rounding reconstruction, mixed-precision sensitivity scoring and allocation drivers, and
closed-form calibrated QLoRA initialization (`CLoQ`, Calibrated LoRA Initialization). Throughout this document, `mxq`
denotes `meristax.quantize`, `mxft` denotes `meristax.finetune`, and `mxonnx` denotes `meristax.onnx`.

Background conventions inherited from Designs `03` and `04`:

- **Unbatched Equinox modules and implicit blocks:** Meristax models and layers process one unbatched example
  (`jax.vmap` supplies batch axes externally); deep equilibrium (`DEQBlock`) layers run fixed-point `while_loop`
  iterations inside `banax.solver.Picard` (`banax` is Meristax's companion implicit-differentiation fixed-point solver
  library).
- **Activation containers and weight rematerialization:** Projection-input quantization uses
  `ActQuantized(layer, quantizer)` and attention operands use `AttentionActQuant(q, k, v, probs)` (both `lignax`-free in
  `meristax.core.layers`). Weight-quantized models execute through `mxq.call_resolved` (`_ResolvedLayer` per-layer
  rematerialization when `checkpoint=True`).
- **Packed `safetensors` checkpoints:** `meristax.serialization` stores quantized weights and static/dynamic activation
  manifests in `config.json["quantization"]` under a closed `schema_version = 1` schema (omitted on float checkpoints),
  preserving exact `model_signature` (array leaf names and shapes) and `FineTuneBundle` lineage hashes.

This design serves two audiences through one layered API while maintaining package firewalls (`import meristax` and
pure-float paths never import `lignax`; `meristax` adds zero dependency on `optax`, `auxinax`—Meristax's companion
optimizer and training-step library—or `scipy`; `meristax.quantize` never imports modality packages or `meristax.onnx`,
and imports `meristax.finetune` lazily inside function bodies only when `target` or PEFT/LoRA is requested):

- **Engineers** call one top-level orchestrator (`mxq.quantize_ptq`) parameterized by frozen stage configs (or preset
  shorthands). It validates preconditions before batch 1, enforces acyclic phase ordering
  (`topology -> spec-independent scale migration -> optional mixed-precision allocation -> optional spec-dependent AWQ migration -> weight PTQ + optional bias adjustment -> activation preparation/calibration -> post-PTQ health audit`),
  streams host-loaded `bfloat16` 7B sequential trunks within an analytical `<= 8 GiB` single-GPU HBM target, and emits a
  JSON-serializable `PTQPipelineReport` compatible with `save_model(..., provenance=...)`.
- **Researchers** compose the underlying public stage primitives (`explain_ptq`, `collect_input_stats`,
  `migrate_scales`, `score_sensitivity`, `allocation_to_quant_plan`, `quantize_weights`, `reconstruct_blocks`,
  `calibrate_activations`, and `apply_cloq`), with model-value provenance digests guarding against stale statistics and
  uniform `ActQuantized` path reconciliation.

### Cross-Library Ownership and Glossary

Ownership across `lignax`, `meristax`, and `auxinax` follows one boundary. **`lignax` owns single-tensor quantization,
range calibration, Cholesky/Hessian factoring, matrix PTQ, and table allocation without mutating or coupling two
parameter leaves and without shipping iterative optimizer loops.** `meristax` Design `05` owns Equinox topology
discovery, streaming forward/backward collectors, multi-leaf transforms, block reconstruction, and `CLoQ`. `auxinax`
requires zero runtime or API changes. Upstream `lignax` classifies public APIs as `Normative` (SemVer-stable across
`0.2.x`) or `Provisional` (subject to refinement); Meristax maps these onto its `Stable` and `Experimental`
(`docs/stability.md`) tiers.

| Term / Symbol                                                                                                                                                                                            | Owner                          | Stability Tier                                                       | Role in Design 05                                                                                                                                                                                                                                   |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------- | :------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Histogram`, `minmax`, `percentile`, `mse`, `estimate_scales`, `CalibratedParams`                                                                                                                        | `lignax.calibrate` (`v0.2.0`)  | `Normative`                                                          | Single-pass 64-bit split-`uint32` histograms (Meristax single-pass `calibrate_activations` uses `"log_linear"`), outlier-resistant offline range solvers, and scale/zero-point bridges retiring `_compute_eps_clamped`.                             |
| `InputStats`, `damped_cholesky`, `factor_hessian`, `gptq`, `gptq_conv`, `grid_brackets`, `soft_round`, `soft_round_init`, `quantize_plan`                                                                | `lignax.ptq` (`v0.2.0`)        | `Normative`                                                          | Associative second-order input Gram monoid, single reversed-Cholesky solver, left-looking 2D / `OIHW` Conv GPTQ with General Single-Program Multiple-Data (`GSPMD`) tensor-parallel (`TP`) resharding, and stateless soft-rounding grid neighbors.  |
| `asymmetric_weight_target`                                                                                                                                                                               | `lignax.ptq` (`v0.2.0`)        | `Normative` *(promoted from `Provisional`)*                          | Closed-form completing-the-square pre-shift $W_{\text{eff}} = W + \alpha (W G^\top)\tilde{H}_{\text{damped}}^{-1}$ for Quantization Error Propagation (`QEP`, $\alpha \in (0, 1)$) and asymmetric GPTQ (`GPTAQ`, $\alpha = 1.0$).                   |
| `magr`                                                                                                                                                                                                   | `lignax.ptq` (`v0.2.0`)        | `Provisional` *(Meristax `Experimental`)*                            | Single-leaf fixed-count `lax.fori_loop` Weight Magnitude Reduction (`MagR`) $\ell_\infty$ preprocessor via power-iteration $\lambda_{\max}(H)$ step bounding and Moreau $\ell_1$-ball projection.                                                   |
| `SensitivityTable`, `score_sse`, `score_hessian_trace`, `score_fisher_diagonal`, `allocate_lp_hull`, `allocate_milp`, `bisect_budget`                                                                    | `lignax.allocate` (`v0.2.0`)   | `Normative` *(MILP via `lignax[milp]`)*                              | Versioned JSON sensitivity tables, additive local damage scorers, zero-SciPy single-budget Linear-Programming upper-envelope (`LP-hull`) solver, and optional `lignax[milp]` Mixed-Integer Linear Programming (`MILP`) solver.                      |
| `escape_glob_path`, `split_unescaped_dots`, `key_path_to_str`, `spec.normalize_float_dtype_name`, `paths.validate_node_integrity`, `StaticQuantizer.validate_scale_structure`, `quantizer_health`        | `lignax` (`v0.2.0`)            | `Normative`                                                          | Already-public path/dtype utilities plus two new `v0.2.0` integrity/scale-structure validators replacing internal `lignax` hooks Meristax currently calls, and opt-in `quantizer_health(..., include_qarray=True)`.                                 |
| `quantize_ptq`, `explain_ptq`, `collect_input_stats`, `migrate_scales`, `score_sensitivity`, `allocation_to_quant_plan`, `quantize_weights`, `calibrate_activations`, `apply_cloq`, frozen stage configs | `meristax.quantize` (`v3.0.0`) | `Stable`                                                             | Two-tier Equinox PTQ orchestrator and composable stage primitives, dataflow shared-input grouping, local scale bridges, host-to-device block streaming, and shared QLoRA streaming.                                                                 |
| `reconstruct_blocks` (`loss="mse"` vs. `loss="fim"`), `WeightPTQConfig(magr=True)`                                                                                                                       | `meristax.quantize` (`v3.0.0`) | `Stable` (`loss="mse"`) / `Experimental` (`loss="fim"`, `magr=True`) | Block-streamed post-activation soft-rounding reconstruction (private pure-JAX FP32 Adam kernel); `WeightPTQConfig(magr=True)` and `ReconstructionConfig(loss="fim")` are documented under `docs/stability.md` `## Explicitly experimental surface`. |
| Dependency pin update (`lignax<0.3.0`)                                                                                                                                                                   | `auxinax` (`v3.0.0`)           | Dev pin only                                                         | Zero runtime, API, or spec changes in `auxinax`.                                                                                                                                                                                                    |

A final companion specification (`06-low-precision-compute.md`) will layer hardware-native `FP8`/`MXFP8`/`NVFP4` compute
wrappers onto the unchanged `QArray`, `ActQuantized`, and checkpoint contracts established here.

## The Problem

[docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) and
[docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md) delivered round-to-nearest
(`RTN`) weight quantization, data-free `LoftQ`, QAT, min-max activation calibration, and ONNX `Q/DQ` export. Four
concrete numerical, memory, architectural, and workflow barriers remain before engineers and researchers can deploy
accurate 4-bit, mixed-precision, and `W4A8`/`W8A8` PTQ models across Meristax's model zoo:

- **Min-max activation calibration breaks on heavy-tailed outliers, 32-bit counters, and unmonitored padding:**
  - Vision Transformers (`DINOv2`, `DINOv3`, `SigLIP2`), `ConvNeXt`, and `EmbeddingGemma2` towers produce isolated
    multi-order-of-magnitude activation outliers. Under `calibrate_activations(..., method="minmax")`, a single outlier
    token stretches the static scale and collapses bulk activations onto a handful of integer levels.
  - `_saturating_u32_sum` in [src/meristax/quantize/\_calibrate.py](../../src/meristax/quantize/_calibrate.py) saturates
    per-batch counts at $2^{32} - 1$ (using a `float32` threshold that rounds to $2^{32}$) without split-64-bit
    accumulation inside the `vmap` batcher, while `_compute_eps_clamped` and `_escape_lignax_path` duplicate `lignax`
    logic.
  - Attention `probs` sites propagate `valid_mask=allowed`, whereas projection probes (`ActQuantized._call_batched`)
    receive `valid_mask=None` with no diagnostic telemetry today. On padded inputs (`NaFlexImage`, `EmbeddingGemma2`
    text/audio/vision masks, `TextTransformerEncoder`, `Sam3` `ConceptPrompt`), padding tokens can silently bias
    per-channel means (`bias_correction`), variances (`RepQ-ViT`), and histogram quantiles unless diagnosed or excluded
    via unpadded calibration batches.
- **Data-free `RTN` and `LoftQ` degrade sharply at 2–4 bits, while naive second-order and Fisher collectors OOM
  single-GPU and multi-host hardware:**
  - Independent `RTN` and unweighted `LoftQ` SVD ignore input channel correlations $H = \frac{1}{N} X^\top X$ and
    cross-layer error compounding, causing severe accuracy drops on 4-bit integer, `NF4`, `MXFP4`, and `NVFP4` weights.
  - Conversely, materializing full `float32` `InputStats.xxt` across all 40 blocks of `dinov3_vit7b16` (`dim = 4096`,
    `SwiGlu` `hidden_dim = 8192`) simultaneously consumes **17.5–18.8 GiB** (**37.6 GiB** dual-stream for `QEP`/`GPTAQ`)
    even after sibling deduplication, pushing live weights and in-flight `DebugEffect` callback buffers past 30 GiB HBM
    and transferring `~280 GiB` over PCIe across 16 batches.
  - Unfolding `eqx.nn.Conv` patches (`im2col`) across a full batch before contracting $X^\top X$ materializes **11.39
    GiB** in `float32` for one `3x3` `Sam3` pyramid conv (`B = 16`, `C = 256`, spatial grid `H = W = 288`), and
    extending `_sync_accumulators_multihost`'s `process_allgather` to `xxt` materializes
    $P \times d_{\text{in}}^2 \times 4$ bytes per host (**2.00 GiB** for `P = 8` hosts, `d_in = 8192`, `float32` on one
    `w3` layer) while hanging on unequal batch counts and double-counting tensor-parallel (`TP`) shards.
  - For sensitivity scoring and Fisher Information Matrix Approximation for Quantization (`FIMA-Q`), squaring
    batch-averaged gradients attenuates true empirical Fisher by $\sim 1/B$ while `jax.vmap(eqx.filter_grad(...))`
    exceeds **200 GiB** on 7B models (`B >= 8`, `6.72B` params, `float32`), `bfloat16` squared gradients underflow
    silently to `0.0`, unexercised towers receive `fisher = 0` (collapsing to 2-bit), and caching uncompressed per-block
    output gradients `(N, T, D)` across 40 blocks (`D = 4096`, `float32`) requires **~15.7–20.4 GiB** at `224x224`
    (`N = 128`, `T = 201–261`) and **~107–215 GiB** at `518x518` (`N = 128–256`, `T = 1374`).
- **Standard LLM PTQ assumptions break on Meristax's shipped multimodal, vision, and implicit architectures:**
  - Zero shipped conv backbones in Meristax use `eqx.nn.BatchNorm` (`MobileNetV3`, `SHViT`, `AttNet`, `FasterViT`,
    `LowFormer`, and `ConvNeXt` all use stateless `GroupNorm`), making `Conv-BN` folding dead code on shipped models.
  - Flagship models (`dinov3_vit7b16`, `EmbeddingGemma2` towers, `TabPFN`, `T0`—Meristax's pre-batched time-series
    model—and `PMDAttention`) have bias-free projections and weightless unscaled `RMSNorm`s; `ClippableLinear` applies
    scalar `[input_min, input_max]` buffers before `self.linear` (breaking per-channel scaling whenever bounds are
    finite); `MaskedKeyAttention` zeroes `qkv.bias[dim : 2*dim]` at forward time (discarding folded shifts or bias
    adjustments on keys); and `GRN`, `Lateral.norm`, and terminal backbone norms feed residual skips or external
    `forward_features()`/`PMT` (Pre-trained Multimodal Transformer carrying stateful `ReferenceBatchNorm` and cached
    `PMT.backbone_digest` / `encoder_array_digest`) consumers.
  - `CrossAttention` passes `context` to `k` and `context if values is None else values` to `v` (`Sam3` passes distinct
    tensors for `context` and `values`), so static class-level `(k, v)` shared-input declarations silently corrupt `v`'s
    Hessian.
  - Almost no shipped sequential trunk has a unary `block(x)` signature (`EmbeddingGemma2` `TextBlock` takes per-layer
    `per_layer_inputs` totaling **~24–48 GiB** if cached across `N = 128–256`, `seq_len = 8192`, `24` layers,
    `ple_dim = 512`, `bfloat16`, plus `key_valid` and alternating `rotary`; `VisionBlock`, `AudioBlock`, `HATBlock`,
    `PartialFormerBlock`, `T0Block`, `WindowedSequence`—window-partitioned attention wrapper—`EoMT`, `Sam3`
    `ConceptDecoder`, and stateful `PMT` threading frozen inference `eqx.nn.State` through `fn` all vary), while
    `DEQBlock` runs `DEQCell` inside a `Picard` `while_loop` that fires probes across 20–50 unconverged solver
    iterations per example from `z0 = 0`.
- **Multi-stage PTQ pipelines expose circular phase ordering, silent stat staleness, path/schema traps, and SemVer
  coupling:**
  - Activation-aware Weight Quantization (`AWQ`) evaluates `Q(W * diag(s), spec)` and therefore depends on resolved
    target `QSpec`s, while mixed-precision allocation needs post-migration damage scores. Applying `migrate_scales`
    without transforming or invalidating previously collected `InputStats` silently feeds unscaled $H$ to scaled weights
    $W D$ with zero shape error, while running weight PTQ after activation calibration invalidates static activation
    scales.
  - `ActQuantized` `.layer` segments cause `QuantPlan` path mismatches (`apply_loftq` currently rejects pre-wrapped
    plans), and Equinox `eqx.nn.Conv.bias` has broadcast shape `(C_out, *([1] * spatial_dims))` rather than `(C_out,)`.
    In addition, `meristax.core._quantize._canonical_array_bytes` masks sub-byte padding bits only for 2-bit and 4-bit
    types, `FineTuneBundle._bundle_calibration_references` treats any `"calibration_*"` key in `LoRALinear.metadata` as
    a 5-key Explained Variance Adaptation (`EVA`) reference, `config.json["quantization"]` enforces a closed
    `schema_version = 1` key allowlist, and exposing `Provisional` `lignax` defaults or private `lignax` hooks inside
    Meristax `v3.0.0` risks SemVer and checkpoint fingerprint regressions across `0.2.x` updates.

## Goals

- **Coordinated `lignax v0.2.0` contract (`"lignax>=0.2.0,<0.3.0"`) and zero `auxinax` runtime churn:**
  - Pin byte-identical `v0.1.x` `QSpec`, `Encoding`, and `PlanManifest` `to_dict()` JSON output (verified by a frozen
    `v0.1.x` quantized-checkpoint load fixture in Meristax CI), migrate off internal `lignax` hooks onto existing public
    `lignax.paths.{escape_glob_path, split_unescaped_dots, key_path_to_str}` and
    `lignax.spec.normalize_float_dtype_name` plus new `v0.2.0` `lignax.paths.validate_node_integrity` and
    `StaticQuantizer.validate_scale_structure`, promote `lignax.ptq.asymmetric_weight_target` to `Normative`, add
    `Provisional` single-leaf `lignax.ptq.magr`, and keep `lignax.ptq` free of iterative optimizer loops.
  - Follow the coordinated three-repository rollout sequence in
    [Compatibility, Rollout, and Rollback](#compatibility-rollout-and-rollback).
- **Outlier-safe streaming activation calibration and memory-bounded `InputStats` / Fisher collection:**
  - Extend `mxq.calibrate_activations(..., method="minmax" | "percentile" | "mse")` over single-pass `"log_linear"`
    `lignax.calibrate.Histogram` and `CalibratedParams` (preserving `CalibrationReport.to_dict()` keys additively for
    `minmax`, validating `percentile` in `(50, 100]`, guarding high-cardinality `Channel` histograms, and retiring
    private `_compute_eps_clamped` and `_escape_lignax_path`).
  - Extract a unified public-API `DebugEffect` collector runtime (`_collector_rt.py`) with 64-bit split-`uint32`
    batchers, `1x1` channel-trailing `Conv` fast path, `<= 64 MiB` row/patch-tiled `lax.scan` contractions with
    `preferred_element_type=jnp.float32`, host-to-device block streaming targeting analytically `<= 8 GiB` peak GPU HBM
    on host-loaded `bfloat16` 7B sequential trunks, and `max_stats_device_bytes = 1 GiB` wave-chunking when materialized
    in `collect_input_stats`.
  - Keep raw stats ephemeral in-memory (persisting compact JSON via `lignax.allocate.SensitivityTable` and
    `PTQPipelineReport`), synchronize multi-host `InputStats` via 4-element pre-sync consensus checks plus `shard_map`
    `psum`/`pmax`/`pmin` and 16-byte `process_allgather` 64-bit counters, report `valid_mask_active` /
    `zero_row_fraction` diagnostics, and collect checkpointed `micro_batch = 1` `float32` `fisher_diagonal` and
    `~10.6 MiB` online Diagonal Plus Low-Rank (`DPLR`) adjoint sketches via an explicit `loss_fn`.
- **Automatic dataflow shared-input grouping and invariant cross-layer scale migration:**
  - Discover shared-input sibling projections, exact norm consumer closure, and direct `Norm -> Projection` affine
    bridges automatically via one zero-compute read-only `eqx.filter_make_jaxpr` (`ClosedJaxpr`) trace (zero
    `_quant_shared_input_groups()` or `_quant_entry_projections()` boilerplate, separating `CrossAttention(values=...)`
    from `values=None` and gating `ClippableLinear` siblings on equal clamp buffers).
  - Discover intra-module multiplicative bridges (`SwiGlu.w2 -> w3`, `SwiGluFused.w12[H:2H] -> w3`,
    `TextMLP`/`VisionMLP` `up -> down`, and `v/qkv[2D:3D] -> proj`, with `PMDAttention` overriding
    `_quant_scale_bridges()` to return `()` so external `value_bias` stays exact) through zero-field, zero-import local
    `_quant_scale_bridges()` descriptors with explicit norm adapters (excluding `GRN`, `Lateral.norm`, terminal feature
    norms, weightless norms, and finite-bound `ClippableLinear`).
  - Ship three explicit `mxq.migrate_scales` modes: `"smoothquant"` and algebraic-$H$ `"awq"` (multiplicative modes
    applicable to both biased and bias-free architectures), plus fail-fast `"repq_ln"` executing exact post-LayerNorm
    affine `(scale, shift)` reparameterization on biased `LayerNorm -> Linear` bridges and raising `ValueError` when 0
    eligible bridges exist; stamp `InputStatsBundle` with a deterministic associative integer bit-hash model digest and
    return algebraically pushed-forward stats ($H' = D^{-1} H D^{-1}$ for $D = \operatorname{diag}(s)$).
- **Modality-agnostic closed-form and iterative PTQ, `CLoQ`, and mixed-precision allocation:**
  - Ship `mxq.quantize_weights` delegating symmetric `GPTQ`/`RTN`/`MSE` to `lignax.ptq.quantize_plan` and executing
    block-local `fold_weight_2d -> factor_hessian -> asymmetric_weight_target -> _apply_magr -> gptq` for `Normative`
    `QEP`/`GPTAQ` (`error_prop_alpha`) and experimental `MagR`, plus exact `bias.shape`-preserving `bias_correction`
    (skipping `bias=None` and `MaskedKeyAttention` key slices) and uniform transient `ActQuantized` detach/re-attach
    across all `mxq` `QuantPlan` consumers.
  - Stream host-loaded sequential multi-argument trunks across Phases 1–4 through a generic `_BlockBoundaryProxy` engine
    (NumPy-detached compute-dtype host caches capped at `max_host_cache_bytes = 4 GiB`, portable optional `memmap_dir`
    with symlink checks and `tmpfs` warnings), fall back uniformly to Hessian-windowed full-model `fn(model, *batch)`
    probing for DAGs, inter-block mutations (`EoMT`, `ConceptDecoder`), and frozen-inference `eqx.nn.State` models
    (scoping `StateIndex` fail-closed rejection to `_BlockBoundaryProxy` / `reconstruct_blocks`), and probe `DEQBlock`
    via a single post-convergence `DEQCell(z*, x_ctx)` evaluation with convergence guards.
  - Ship `mxq.reconstruct_blocks` (`loss="mse"` post-activation `AdaRound`/`BRECQ` and experimental `loss="fim"`
    `FIMA-Q` Frequent-Directions DPLR-FIM, plus opt-in `activation_aware=False` QDrop) using a private scanned `float32`
    Adam + annealed-$\beta$ kernel with monotonic hard-loss rollback and `try/finally` wrapper cleanup.
  - Extract `_qlora_stream.py` shared by `mxq.apply_loftq` and `mxq.apply_cloq`, supporting both float models (sharing
    one `lignax.ptq.factor_hessian` `HessianFactor` across `GPTQ` and `CLoQ`) and pre-quantized `quantized_base=`
    checkpoints, guarding ill-conditioned triangular solves, stamping `"cloq_*"` metadata (never partial
    `"calibration_*"` keys), and returning `(model, CLoQReport)`.
  - Ship `mxq.score_sensitivity` returning `lignax.allocate.SensitivityTable` directly (restricted to power-of-2
    bitwidths matching `_canonical_array_bytes` + `None` `"keep_float"`, per-layer `_adapt_conv_spec` filtering,
    optional `candidate_filter`, and `lignax[milp]` delegation), `mxq.allocation_to_quant_plan` for hybrid `Conv` +
    `Linear` plan assembly, dry-run `mxq.explain_ptq`, and automatic post-PTQ
    `lignax.hygiene.quantizer_health(..., include_qarray=True)`.
- **Two-tier public API, SemVer/checkpoint stability, and reference parity CI:**
  - Expose `mxq.quantize_ptq` parameterized by frozen stage configs (`MigrationConfig`, `WeightPTQConfig`,
    `MixedPrecisionConfig`, `ReconstructionConfig`, `ActivationPTQConfig`) and preset shorthands, with `Stable` defaults
    executing `Normative` `lignax` APIs (`error_prop_alpha = 0.0`, `magr = False`, `reconstruct = None`,
    `bias_correction = False` under symmetric `GPTQ`), replayable `batches` validation, upfront preflight checks,
    canonical logical report paths, and `PTQPipelineReport.to_provenance_dict()` routed to open
    `config.json["provenance"]` (`config.json["quantization"]` unchanged at `schema_version = 1`).
  - Document experimental surfaces under `## Explicitly experimental surface` in [docs/stability.md](../stability.md),
    and verify numerical parity in CI against `IST-DASLab/gptq`, `GPTAQ`/`QEP` equations, `mit-han-lab/smoothquant`,
    `mit-han-lab/llm-awq`, `zkkli/RepQ-ViT`, Nagel et al. / `quic/aimet` `AdaRound`, `FIMA-Q` equations, `MagR`, `CLoQ`,
    and `HAWQ-V3` / `scipy.optimize.milp`, alongside memory-ceiling and 4-CPU-device GSPMD/DP tests.

## Non-Goals

- **`Conv-BN` folding:** Shipped Meristax conv backbones use stateless `GroupNorm` (non-foldable); the sole BatchNorm in
  the repository (`ReferenceBatchNorm` in `pmd.py`) follows a residual add rather than a convolution, and folding
  `eqx.nn.BatchNorm` mutates `has_state` and `model_signature`.
- **Projection-level padded-token mask propagation:** Threading sequence padding masks through arbitrary Equinox module
  calls into `ActQuantized` and `collect_input_stats` is out of scope for `v3.0.0`. Attention `probs` sites continue to
  receive `valid_mask=allowed`; callers on variable-length padded backbones supply unpadded or packed calibration
  sequences, with telemetry and limitations documented in [Risks & Mitigations](#risks--mitigations).
- **Cross-Layer Weight Equalization (`CLE`) and global residual-stream rotations (`QuaRot`, `SpinQuant`, `FlatQuant`,
  `DuQuant`):** `CLE` is invalid across non-homogeneous `GELU`/`SiLU` activations, and global orthogonal rotations do
  not commute with `LayerScale`, 2D `RoPE`, `ConvNeXt` `GRN`, or spatial convolutions while breaking ONNX `Q/DQ`.
- **$\log_2$ post-Softmax ONNX activation grids and low-precision compute kernels:** ONNX has no native $\log_2$ `Q/DQ`
  op, and runtime local-Hadamard `FP8`/`MXFP8`/`NVFP4`/`MXFP4` compute wrappers (`MR-GPTQ`, `Quartet`) belong to
  `06-low-precision-compute.md`.
- **`ApiQ` gradient adapter init and autoregressive KV-cache quantization:** Multi-hour end-to-end gradient training of
  joint quantizer and adapter parameters belongs in `auxinax` QAT training recipes rather than PTQ initialization;
  KV-cache quantization remains parked until Meristax ships an autoregressive KV-cache decoder.
- **New runtime dependencies, pass-through `meristax[milp]`, on-disk raw `InputStats`, optimizer loops in `lignax.ptq`,
  checkpoint schema churn, or `auxinax` runtime edits:** `meristax` adds zero dependency on `optax`, `auxinax`, or
  `scipy` (multi-budget MILP stays owned by `lignax[milp]`), `InputStats` and `Histogram` remain ephemeral in-memory for
  `v3.0.0`, `lignax.ptq` remains free of iterative optimizer loops, `config.json["quantization"]` stays at
  `schema_version = 1`, and `auxinax` requires no code changes.

## Open Questions

All design questions are resolved:

- **Question 1 (Resolved — `lignax.ptq` optimizer boundary, `magr`, and `RepQ-ViT`):** `lignax.ptq` stays free of
  iterative optimizer loops (adding only fixed-count single-leaf `magr`), Meristax owns the private pure-JAX
  soft-rounding Adam step, and `migrate_scales` exposes explicit fail-fast `"repq_ln"` with no silent scale-only
  fallback (see [Technical Plan §1](#1-module-topology-import-firewalls-and-coordinated-lignax-v020-contract),
  [§4](#4-trace-time-dataflow-grouping-typed-scale-bridges-_topologypy-and-scale-migration-_migratepy), and
  [Alternatives H–J](#alternatives-considered)).
- **Question 2 (Resolved — `v3.0.0` SemVer vs. upstream `Provisional` APIs):** `asymmetric_weight_target` promotes to
  `Normative` in `lignax v0.2.0`, all `mxq.quantize_ptq` `Stable` defaults execute `Normative` `lignax` APIs, and
  `WeightPTQConfig(magr=True)` / `ReconstructionConfig(loss="fim")` live under `## Explicitly experimental surface` in
  [docs/stability.md](../stability.md) (see
  [Compatibility, Rollout, and Rollback](#compatibility-rollout-and-rollback)).
- **Question 3 (Resolved — stats persistence and `milp` extra):** Raw `InputStats` and `Histogram` stay ephemeral
  in-memory (persisting compact `SensitivityTable` and `PTQPipelineReport` JSON), and multi-budget MILP delegates
  directly to upstream `lignax[milp]` (see
  [Alternative K](#alternative-k-on-disk-persistence-for-raw-inputstatsxxt-and-a-pass-through-meristaxmilp-extra)).
- **Question 4 (Resolved — stateful `eqx.nn.StateIndex` models such as BatchNorm `PMT`):** Fail-closed `StateIndex`
  rejection is scoped to `_BlockBoundaryProxy` block-streaming and `reconstruct_blocks`, keeping frozen-inference
  stateful models working through `calibrate_activations`, `collect_input_stats`, and windowed `quantize_weights` (see
  [Technical Plan §5](#5-modality-agnostic-_blockboundaryproxy-streaming-and-windowed-full-model-fallback)).

## Critical User Journeys (CUJs)

### CUJ 1: Engineer Single-GPU 7B `W4A8` PTQ Pipeline and Verified Checkpoint

- **Given:** A host-loaded `bfloat16` `dinov3_vit7b16` or `EmbeddingGemma2` model in `inference_mode(model, True)`, a
  single 16–24 GiB GPU, and a replayable calibration sequence of 128 unlabeled batches.
- **When:** The engineer calls
  `q_model, report = mxq.quantize_ptq(model, fn, batches, weights=lignax.presets.w4_per_channel, activations=lignax.presets.a8_static_per_tensor, migration="smoothquant", device=gpu)`,
  saves `save_model(out_dir, q_model, cfg, provenance=report.to_provenance_dict())`, and validates with
  `mxonnx.validate_onnx_profile(q_model, "onnx_qdq")`.
- **Then:**
  - Preflight validation executes before batch 1.
  - Multiplicative scale migration skips weightless `RMSNorm`s and finite-bound `ClippableLinear` layers with explicit
    reasons in `report.migration` while covering `SwiGlu.w2 -> w3` and `TextMLP`/`VisionMLP` `up -> down`.
  - Block-streamed execution across Phases 1, 3, and 4 keeps host-loaded `bfloat16` 7B peak GPU HBM within an analytical
    `<= 8 GiB` target when `model` is host-resident (`device=gpu` stages compute transiently while output leaves
    preserve the input model's per-leaf device/sharding placement; GPU-resident unpacked `QArray` models fit within the
    16–24 GiB GPU envelope with `call_resolved(..., checkpoint=True)`), with zero PCIe Hessian transfers.
  - Post-PTQ activation calibration runs on the weight-quantized model using single-pass `"log_linear"` `Histogram`s
    (`method="mse"` or `"percentile"`).
  - `lignax.hygiene.quantizer_health(q_model, include_qarray=True)` confirms zero non-finite leaves, and
    `config.json["quantization"]` stays `schema_version = 1` with PTQ metadata stored in `config.json["provenance"]`.

### CUJ 2: Biased ViT `W4A8` with `repq_ln` and Error-Propagated `QEP` / `GPTAQ`

- **Given:** A biased pre-LayerNorm ViT (`DINOv2`, `SigLIP2`, or `TIPS`) with full `LayerNorm` + biased `qkv`/`fc1`
  projections, alongside a bias-free `EmbeddingGemma2` model.
- **When:** The engineer runs `mxq.quantize_ptq` on the biased ViT with `migration="repq_ln"`,
  `weights=mxq.WeightPTQConfig(spec=w4_spec, method="gptq", error_prop_alpha=0.5)`, and
  `activations=mxq.ActivationPTQConfig(spec=a8_spec, method="mse")`, and also attempts `migration="repq_ln"` on
  bias-free `EmbeddingGemma2`.
- **Then:**
  - On the biased ViT, `"repq_ln"` absorbs both per-channel scale and mean shift across eligible `LayerNorm -> Linear`
    bridges (skipping any `MaskedKeyAttention` key slice), `quantize_ptq` collects post-migration `InputStats` for
    block-streamed `QEP` (`alpha = 0.5` via `Normative` `lignax.ptq.asymmetric_weight_target`), and calibrates static
    per-tensor activations on the quantized weights. (Standalone `migrate_scales` also supports closed-form
    `transport_input_stats` when pre-collected stats are passed.)
  - On bias-free `EmbeddingGemma2`, `"repq_ln"` fails fast with an actionable `ValueError` naming zero eligible biased
    `LayerNorm -> Linear` bridges and pointing to `"smoothquant"` or `"awq"`.

### CUJ 3: Researcher Dry-Run Audit, Mixed-Precision Allocation, and Hybrid `Conv` + DAG Quantization on `Sam3`

- **Given:** A multi-branch `Sam3` model containing sequential `ViTDet` blocks, high-resolution `3x3` pyramid
  convolutions, and `GeometryBlock` `CrossAttention` layers where `values` differs from `context`, plus a candidate
  mapping
  `candidates = {"w4_block64": w4_block64, "w4_per_channel": w4_per_channel, "w8_per_channel": w8_per_channel, "keep_float": None}`.
- **When:** The researcher previews topology with `mxq.explain_ptq(model, fn, sample_batch)`, scores candidates with
  `table = mxq.score_sensitivity(model, candidates, fn=fn, batches=batches, metric="hessian_trace", allow_conv=True)`,
  saves and reloads `table.to_json()` for offline budget sweeps with
  `alloc = lignax.allocate.allocate_lp_hull(table, budget=...)` (or `lignax.allocate.allocate_milp` when `lignax[milp]`
  is installed), builds `plan = mxq.allocation_to_quant_plan(model, alloc, table, candidates)`, and runs
  `mxq.quantize_weights(model, plan, fn=fn, batches=batches)`.
- **Then:**
  - Trace-time `ClosedJaxpr` grouping separates `GeometryBlock.cross_attn.k` from `v` while sharing Hessians across true
    sibling projections.
  - `_adapt_conv_spec` filters incompatible `Block` candidates per 4D `Conv` layer, `allocation_to_quant_plan` binds
    rank-adapted `QSpec`s per member path, and `SensitivityTable` enforces power-of-2 bitwidths matching
    `_canonical_array_bytes`.
  - `3x3` pyramid convolutions contract $X^\top X$ inside `<= 64 MiB` tiled `lax.scan` micro-chunks (avoiding an
    `11.39 GiB` `float32` `im2col` spike at `B = 16`, `C = 256`, `H = W = 288`).
  - Sequential `ViTDet` trunks stream per block while non-sequential decoder leaves (`ConceptDecoder`, multi-branch
    DAGs) fall back to windowed full-model symmetric `GPTQ` with per-leaf provenance recorded in `WeightPTQReport`.

### CUJ 4: Sub-4-Bit / `W4A4` Block-Streamed Soft-Rounding Reconstruction and Stateful `PMT` Handling

- **Given:** A Vision Transformer targeting aggressive `W4A4` PTQ with a differentiable scalar task
  `loss_fn(model, *batch)` and activation spec `a4_spec`, plus a stateful BatchNorm `PMT` model with frozen inference
  `eqx.nn.State` threaded through `fn`.
- **When:** The researcher runs
  `mxq.reconstruct_blocks(model, plan, fn, batches, config=mxq.ReconstructionConfig(loss="fim", micro_batch_size=16, num_steps=1000, activation_aware=True), activation_plan=a4_spec, loss_fn=loss_fn, key=key)`
  on the ViT, and separately runs `mxq.quantize_weights` vs. `mxq.reconstruct_blocks` on frozen-inference `PMT`.
- **Then:**
  - On the ViT, one checkpointed `micro_batch = 1` backward pass emits terminal-backward block-output cotangents into an
    order-independent Frequent-Directions DPLR sketch (`~10.6 MiB` across 40 `D = 4096` blocks at `fim_rank = 16`).
  - Each block reconstructs via scanned `float32` Adam + annealed-$\beta$ soft-rounding in private `_adaround_math.py`
    (`optax`-free), enforces a monotonic hard-loss / finiteness rollback guard, logs per-block `initial_loss`,
    `final_soft_loss`, `final_hard_loss`, `hard_rounding_gap`, and `fraction_near_binary`, and hard-snaps to unaliased
    `QArray` leaves with zero leaked wrappers.
  - On stateful `PMT`, `quantize_weights` succeeds through windowed `fn(model, *batch)` probing, while
    `reconstruct_blocks` fails closed with `ValueError` naming `state_index_paths` because isolated block boundary
    replay cannot thread `eqx.nn.State`.

### CUJ 5: Calibrated `CLoQ` QLoRA Initialization and Delta-Bundle Round-Trip

- **Given:** A float model (or a float model paired with an already quantized `GPTQ`/`SmoothQuant` `quantized_base`), a
  `QuantPlan`, a `LoRAConfig` / `RsLoRAConfig` (including fused-QKV `projection_segments`), and calibration batches or
  provenance-matched `InputStatsBundle`.
- **When:** The engineer or researcher runs `cloq_model, cloq_report = mxq.apply_cloq(model, plan, lora_config, ...)` on
  a single GPU via `device=gpu`, strips adapters to persist the calibrated base via
  `save_model(base_dir, mxft.strip_lora(cloq_model), cfg)`, and saves the adapter delta via
  `mxft.save_delta(delta_dir, cloq_model, ...)`.
- **Then:**
  - `_qlora_stream.py` streams one layer at a time onto `device` and shares one `lignax.ptq.factor_hessian`
    `HessianFactor` ($U^\top U = H_{p,\text{damped}}^{-1}$) per sibling group across `GPTQ` and whitened SVD
    ($\|(W - Q)_{:, p} U^{-1} - s B (A_{:, p} U^{-1})\|_F^2$).
  - Minimum damping (`>= 0.01`) and post-solve finite/range checks prevent `bfloat16` overflow on wide projections.
  - `LoRALinear` stamps `"cloq_*"` metadata (leaving `FineTuneBundle`'s `"calibration_*"` EVA parser untouched), returns
    `CLoQReport` diagnostics, and round-trips `from_pretrained(base_dir)` + `mxft.load_delta(delta_dir)` with matching
    `ModelLineage.quantization_fingerprint`.

## Technical Plan (Architecture)

Design 05 layers modular internal subsystems under `meristax.quantize` above `lignax v0.2.0` and `meristax.core` without
breaking the one-way import DAG, without modifying `config.json["quantization"]` `schema_version = 1`, and without
introducing `optax`, `auxinax`, or `scipy` dependencies into `meristax`.

### 1. Module Topology, Import Firewalls, and Coordinated `lignax v0.2.0` Contract

```mermaid
flowchart TD
    LIG["lignax v0.2.0 (numerics, paths, hygiene, lazy calibrate / ptq / allocate; optional lignax[milp])"]
    CORE["meristax.core (_quantize, layers._quantize, layers._apply, implicit DEQBlock/DEQCell, parameters, paths, tags)"]
    MOD["Modality & core modules (zero-field intra-module _quant_scale_bridges / _quant_masked_bias_slices only)"]
    QBASE["meristax.quantize core (_paths, _configs, _plan, _act_plan, _resolve, _fixed)"]
    QRT["meristax.quantize collector runtime (_collector_rt)"]
    QTOP["meristax.quantize topology (_topology)"]
    QCAL["meristax.quantize calibration & stats (_calibrate)"]
    QMIG["meristax.quantize scale migration (_migrate)"]
    QPTQ["meristax.quantize weight PTQ (_ptq, _adaround_math, _reconstruct, _sensitivity)"]
    QLORA["meristax.quantize QLoRA (_qlora_stream, _loftq, _cloq)"]
    QPIPE["meristax.quantize orchestrator (_pipeline: quantize_ptq, explain_ptq)"]
    FT["meristax.finetune (lazy function-body import only: target resolution & LoRALinear)"]
    ONNX["meristax.onnx (disconnected leaf; never imported by meristax.quantize)"]
    AUX["auxinax v3.0.0 (zero runtime changes; dev pin widened to lignax<0.3.0)"]

    LIG --> QBASE
    CORE --> QBASE
    QBASE --> QRT
    QBASE --> QTOP
    QRT --> QTOP
    QRT --> QCAL
    QTOP --> QCAL
    QTOP --> QMIG
    QCAL --> QMIG
    QCAL --> QPTQ
    QTOP --> QPTQ
    QCAL --> QLORA
    QPTQ --> QLORA
    QTOP --> QPIPE
    QMIG --> QPIPE
    QPTQ --> QPIPE
    QCAL --> QPIPE
    QLORA -.->|"lazy inside body"| FT
    QBASE -.->|"lazy when target != None"| FT
    MOD -.->|"Inversion of Control (IoC) duck-typed hooks (no import)"| QTOP
    LIG -.-> ONNX
    LIG -.-> AUX
```

- **Import boundaries:**

  - Top-level `import meristax`, pure-float `meristax.core`, and pure-float `meristax.onnx` exports never import
    `lignax` or `meristax.quantize`.
  - `meristax.quantize` never imports any modality subpackage (`vision`, `language`, `audio`, `tabular`, `timeseries`,
    `multimodal`), `meristax.onnx`, `optax`, `auxinax`, or `scipy`.
  - `meristax.quantize` imports `meristax.finetune` inside function bodies only when `target is not None`
    (`weight_plan`, `activation_plan`, `score_sensitivity`, `quantize_ptq`) or inside QLoRA constructors (`apply_loftq`,
    `apply_cloq`).
  - `meristax.quantize` and `meristax.finetune.calibration` remain disjoint (zero imports between them, distinct public
    function and type names).

- **Coordinated `lignax v0.2.0` prerequisites (implemented in `../lignax`; PyPI publication precedes Meristax's bump to
  `"lignax>=0.2.0,<0.3.0"`):**

  1. **Byte-identical `v0.1.x` wire serialization:** Every `v0.1.x` `QSpec`, `Encoding`, `RangeEstimator`, and
     `PlanManifest` emits byte-identical `to_dict()` JSON in `lignax v0.2.0` (pinned against
     `tests/data/v0_1_wire_reference.json`), preserving quantized checkpoint fingerprints
     (`meristax.serialization._quantization_fingerprint`) and `FineTuneBundle` lineage hashes.
  1. **Migrating off internal `lignax` hooks:**
     - Reuse **already-public** `lignax` utilities (with `numerics`, `paths`, and `spec` re-exported in `lignax.__all__`
       for PEP 561 type-checking): `lignax.paths.escape_glob_path`, `lignax.paths.split_unescaped_dots` (retiring
       `_plan.py:_escape_lignax_path`), `lignax.paths.key_path_to_str` (replacing `lignax.errors.format_key_path` across
       `core/_quantize.py`, `_resolve.py`, and `_plan.py`), and `lignax.spec.normalize_float_dtype_name` (used by
       `_qlora_stream.py` and `_loftq.py`).
     - Use the **two new public `lignax v0.2.0` validators**:
       - `lignax.paths.validate_node_integrity(node: Any, *, path: str = "") -> None` (re-exported as
         `lignax.validate_node_integrity`, replacing private `node._check_integrity(...)` calls across
         `core/_quantize.py`, `quantize/_fixed.py`, and `serialization.py`).
       - `lignax.StaticQuantizer.validate_scale_structure(encoding: Encoding, scale_shape: tuple[int, ...], zero_point: Array | None = None, global_scale: Array | None = None) -> None`
         (public classmethod replacing `lignax.quantizer._validate_static_scale_structure` in
         `serialization._validate_activation_manifest`).
  1. **Promoted `Normative` `asymmetric_weight_target`:**
     `lignax.ptq.asymmetric_weight_target(weight: Array, cross_cov: Array, h_tilde_factor: HessianFactor, *, alpha: float = 1.0) -> Array`
     is promoted from `Provisional` to `Normative` in `lignax v0.2.0` (verified against `GPTAQ` / `QEP` closed-form
     equations in `lignax` CI and returning `float32`).
  1. **Added `Provisional` single-leaf `lignax.ptq.magr`:**
     ```python
     def magr(
         weight: Array,
         hessian: Array | InputStats,
         *,
         alpha: float = 1e-4,
         num_iters: int = 200,
         ridge: float = 1e-4,
     ) -> Array: ...
     ```
     Operates on one 2D `(d_out, d_in)` weight and `(d_in, d_in)` Hessian inside a fixed-count `jax.lax.fori_loop` (zero
     Equinox dependency, zero cross-batch optimizer state). Validates `alpha >= 0.0`, `isinstance(num_iters, int)` with
     `num_iters >= 1`, `ridge >= 0.0`, and 2D `weight`; symmetrizes
     $H_{\text{reg}} = \frac{1}{2}(H + H^\top) + \text{ridge}\cdot I$; estimates $\lambda_{\max}(H_{\text{reg}})$ via
     15-step `float32` `Precision.HIGHEST` power iteration from a non-uniform deterministic unit seed floored by
     $\|H_{\text{reg}} v_{\text{top}}\|_2$ and $\max(\operatorname{diag}(H_{\text{reg}}))$ (avoiding zero-row-sum
     constant-vector nullspaces) to bound step size $\eta = 0.95 / \max(\lambda_{\max}(H_{\text{reg}}), 10^{-8})$;
     minimizes $\frac{1}{2}\operatorname{tr}((W - W_0) H_{\text{reg}} (W - W_0)^\top) + \alpha \|W\|_\infty$ in
     displacement coordinates $\Delta_t = W_t - W_0$ via telescoping water-filling Moreau $\ell_1$-ball projection of
     radius $\tau = \eta \alpha$ ($W_{t+1} = Z_t - \Pi_{\|\cdot\|_1 \le \eta\alpha}(Z_t)$,
     $Z_t = W_0 + \Delta_t - \eta \Delta_t H_{\text{reg}}$, with transient GSPMD TP column-to-row resharding matching
     `gptq`); and returns unmutated `weight` in `weight.dtype` if `alpha == 0.0` or any input/intermediate becomes
     non-finite. `lignax.ptq` remains free of iterative gradient optimizer loops.

### 2. Canonical Path Addressing (`_paths.py`), Transient `ActQuantized` Extraction, and Value Digests

All Design 05 stages share one internal path module (`src/meristax/quantize/_paths.py`) to eliminate drift between
`lignax.paths` strings, `meristax.core.paths.path_to_str`, and physical `ActQuantized.layer` segments:

- **Logical vs. physical path contract:**
  - Design 05 extends `meristax.core._quantize.strip_act_quant_layer_path` (which currently takes/returns
    `meristax.core.tags.Path` and strips `.layer` beneath `ActQuantized`) to also strip `.layer` immediately beneath
    `_ResolvedLayer` (`is_resolution_wrapper`). Logical paths format `meristax.core.tags.Path` via
    `meristax.core.paths.path_to_str` and JAX `KeyPath` via existing `lignax.paths.key_path_to_str`.
  - All Design 05 reports (`StatsCollectionReport`, `MigrationReport`, `WeightPTQReport`, `ReconstructionReport`,
    `CLoQReport`, `PTQTopologyReport`, `PTQPipelineReport`, and extended `CalibrationReport`) key per-layer entries by
    canonical **logical path** and include an optional `physical_path: str | None` field whenever the live PyTree path
    differs.
- **Transient `ActQuantized` detach / re-attach and canonical plan reconciliation (no glob string rewriting):**
  - Instead of rewriting arbitrary `lignax.QuantPlan` `Pattern` / `Or` ASTs to insert or strip `.layer`, `_paths.py`
    provides `_detach_act_quant_wrappers(model) -> tuple[stripped_model, tuple[_StashedActQuant, ...]]`,
    `_reattach_act_quant_wrappers(stripped_model, stashed) -> wrapped_model` (mirroring
    `_resolve.py:_stash_selected_projections`), and
    `_canonicalize_weight_plan(model, stripped_model, plan) -> lignax.QuantPlan`.
  - `_canonicalize_weight_plan` evaluates `plan` against `stripped_model` and (whenever `ActQuantized` or
    `_ResolvedLayer` wrappers were detached) against wrapped `model`, normalizing wrapped physical paths via
    `strip_act_quant_layer_path`, raising `ValueError` if both match the same logical leaf with conflicting `QSpec`s,
    and emitting exact-path rules via `lignax.paths.escape_glob_path`.
  - Every `QuantPlan` consumer (`quantize_weights`, `score_sensitivity`, `reconstruct_blocks`, `apply_cloq`,
    `apply_loftq`, and `quantize_ptq`) transiently detaches `ActQuantized` wrappers around projections, canonicalizes
    `plan` via `_canonicalize_weight_plan` (reconciling plans built either before or after `prepare_activations`),
    applies `lignax.ptq.quantize_plan` on canonical `.layer`-free paths, and re-attaches the exact stashed
    `ActQuantized` containers around the quantized projections.
- **Zero-`finetune` associative integer model-value digest (`compute_model_value_digest`):**
  - Computes a deterministic `sha256:` digest over sorted `(logical_path, shape, dtype, u32_sum, u32_xor)` records
    across every array leaf (parameters, buffers, `QArray` / `FakeQuantized` / quantizer leaves) with zero
    `meristax.finetune` import.
  - On device, each leaf canonicalizes floating `-0.0 -> +0.0` and all `NaN` bit patterns to canonical quiet `NaN`,
    unwraps typed PRNG keys via `jax.random.key_data` if encountered, and converts raw element bits per bitwidth without
    collapsing shapes: `bool_` -> `x.astype(jnp.uint32)`, 2-bit (`int2`, `uint2`) ->
    `jax.lax.bitcast_convert_type(x, jnp.uint2).astype(jnp.uint32)` (inherently masking to `0..3`), 4-bit (`int4`,
    `uint4`, `float4_e2m1fn`) -> `jax.lax.bitcast_convert_type(x, jnp.uint4).astype(jnp.uint32)` (inherently masking to
    `0..15`), 8-bit (`int8`, `uint8`, `float8_*` including `float8_e8m0fnu`) -> `jnp.uint8` -> `jnp.uint32`, 16-bit
    (including `bfloat16`) -> `jnp.uint16` -> `jnp.uint32`, 32-bit -> `jnp.uint32`, and 64-bit ->
    `jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(-1)`. Each `uint32` word mixes with its flat linear index via
    the pinned 3-op SplitMix32 `uint32` finalizer
    (`x = v + idx * 0x9E3779B9; x ^= x >> 16; x *= 0x85EBCA6B; x ^= x >> 13; x *= 0xC2B2AE35; x ^= x >> 16`), and
    reduces via exact associative/commutative `(u32_sum, u32_xor)`. All leaf scalar pairs transfer in one batched
    `jax.device_get` (`8 bytes/leaf`, `< 100 KiB` device-to-host (`D2H`) on a 7B model), guaranteeing CPU/GPU/GSPMD
    bit-determinism, permutation sensitivity, and overflow freedom.
  - Stamped on `InputStatsBundle.model_digest`; downstream stages (`migrate_scales`, `quantize_weights`,
    `score_sensitivity`, `apply_cloq`) fail closed with `ValueError` on digest mismatch unless the caller explicitly
    passes `allow_stale=True`.

### 3. Unified Streaming Collector Runtime (`_collector_rt.py`) and Activation Calibration (`_calibrate.py`)

Design 05 extracts the public-API `DebugEffect` primitive mechanics from `_calibrate.py` into a shared transport module
(`src/meristax/quantize/_collector_rt.py`, zero `jax._src` imports) serving `MinMax`, `Histogram`, `InputStats`, and
`DEQConvergenceStats` reducers:

- **Shared preflight validator (`_validate_probe_preconditions`):**
  - Executes before any JIT trace or batch 1:
    1. Rejects any module with `implementation == "cudnn"` when attention probes are enabled (`ValueError` pointing to
       `meristax.core.layers.with_attention_implementation(model, "xla")`).
    1. Inspects `eqx.nn.Dropout`, `DropPath`, `DropPathAdd` (`inference is not True` with `p > 0`), and unfinalized
       (unfused multi-branch training) `GenericGhostModule` / `GhostBottleneck` detected via zero-import structural
       checks (`bool(getattr(m, "primary_rpr_conv", ())) or bool(getattr(m, "dw_rpr_conv", ()))`): emits a `loguru`
       warning on single-stream calibration and fails closed with `ValueError` on deterministic stages
       (`error_prop_alpha > 0` dual-stream `QEP`/`GPTAQ` and `reconstruct_blocks`).
    1. Verifies unpacked `QArray` leaves (`require_unpacked_qarray`) and logs (`loguru.logger`) a pre-flight host/HBM
       memory estimate and active probe count.
- **64-bit split-`uint32` `vmap` batching:**
  - Replaces `_saturating_u32_sum` in `_calibrate.py` with exact split-64-bit unsigned carry addition inside `vmap`
    batchers (`lo = a_lo + b_lo; carry = (lo < a_lo).astype(jnp.uint32); hi = a_hi + b_hi + carry`), matching
    `lignax.calibrate.Histogram` and `lignax.ptq.InputStats` under default `jax_enable_x64 = False`.
- **Two-step post-convergence `DEQBlock` probing (`_DEQConvergedProbeWrapper`):**
  - Grounded in [src/meristax/core/implicit/deq.py](../../src/meristax/core/implicit/deq.py), `DEQBlock.__call__` runs
    `self.cell.prepare(x, key_prep, inference=inference)` once outside `banax.solver.Picard`, solves the fixed point
    inside a `lax.while_loop`, and returns `(z_star, aux)` carrying `aux["key"]`, `aux["x_context"]`, `aux["depth"]`,
    and `aux["error"]`.
  - When probes target projections inside a `DEQBlock`, `_collector_rt.py` replaces the block transiently with
    `_DEQConvergedProbeWrapper(clean_block, probed_cell)`:
    1. Runs `(z_star, aux) = clean_block(x, z0=z0, inference=inference, key=key)` probe-free (zero Picard transient
       firings from `z0 = 0`).
    1. Re-derives `key_prep, _, _ = split_for_mode(key, 3, inference=inference)`, runs
       `probed_x_ctx = probed_cell.prepare(x, key_prep, inference=inference)` once (observing `ProjAdd` / `PreNormAdd` /
       `FiLM` prepare projections once per example), then calls
       `_ = probed_cell(z_star, probed_x_ctx, inference=inference, key=aux["key"])` once at converged `z_star`.
    1. Emits `(aux["depth"] >= clean_block.max_steps) | (~jnp.isfinite(aux["error"]))` and `aux["error"]` through a
       dedicated `vmap`-batched scalar `DebugEffect` primitive aggregating
       `(total_examples, non_converged_count, max_error)` into `DEQConvergenceStats` (`mean_depth`, `max_depth`,
       `max_residual_error`, `non_converged_fraction`) and returns `(z_star, aux)` unchanged. Emits a `loguru` warning
       whenever `non_converged_count > 0`, and fails closed with `ValueError` if `non_converged_fraction > 0.10` or
       `~np.isfinite(max_error)` unless `allow_nonconverged_deq: bool = False` is set. All projections inside a cyclic
       `DEQCell` quantize symmetrically (`error_prop_alpha = 0.0`) from the float fixed point $z^*$.
- **Multi-host synchronization and sharding safety:**
  - After `jax.effects_barrier()`, multi-host runs (`jax.process_count() > 1`) first run a lightweight 4-element
    consensus `process_allgather` over `(host_id, batches_processed, error_flag, site_shape_digest)`, raising
    `ValueError` naming any diverging host or site before entering payload collectives.
  - Per-tensor `MinMax` and `Histogram` accumulators (`~18 KiB`/site for `"log_linear"` `Tensor()`) synchronize via
    `process_allgather` (per-channel histograms are capped at `max_histogram_channels = 4096`, `<= 72 MiB`/site, raising
    `ValueError` when exceeded).
  - $O(d_{\text{in}}^2)$ `InputStats` never call `process_allgather` on `xxt`. Over an explicit `data_axis` mesh axis,
    `_collector_rt.py` reduces one site at a time inside
    `jax.experimental.shard_map.shard_map(..., axis_name=data_axis)` using `lax.psum` for `float32`
    `(xxt, x_sum, act_abs_sum)` and `lax.pmax` / `lax.pmin` for `(act_abs_max, act_max)` / `act_min`, while 64-bit split
    counters `(sample_count_lo, sample_count_hi)` and `(nonfinite_count_lo, nonfinite_count_hi)` synchronize via 16-byte
    `process_allgather` followed by exact 64-bit host integer addition (never `lax.psum` on `uint32` halves).
  - Probes inspect input sharding upfront and fail closed with `ValueError` whenever a probed projection's input is
    sharded along its contracting feature axis `d_in` (Megatron row-parallel TP) or has non-addressable multi-host
    shards while `data_axis is None`. Multi-host runs with replicated inputs (`data_axis=None` where all hosts process
    identical batches) retain local host accumulators without cross-host double-counting after consensus verification.
- **Extended activation calibration (`calibrate_activations` in `_calibrate.py`):**
  ```python
  def calibrate_activations[M: eqx.Module](
      model: M,
      plan: ActivationPlan,
      fn: Callable[..., Any],
      batches: Iterable[Any],
      *,
      mode: CalibrationMode = "static",
      method: Literal["minmax", "percentile", "mse"] = "minmax",
      percentile: float = 99.99,
      num_candidates: int = 100,
      max_histogram_channels: int = 4096,
      allow_unobserved: bool = False,
      allow_nonconverged_deq: bool = False,
      device: Placement = None,
      data_axis: str | None = None,
  ) -> tuple[M, CalibrationReport]: ...
  ```
  - Keeps the 16-byte/site fast path for `method="minmax"`; uses single-pass
    `lignax.calibrate.Histogram(layout="log_linear")` (validating `50.0 < percentile <= 100.0` and raising `ValueError`
    when a per-channel site exceeds `max_histogram_channels`) plus `lignax.calibrate.{minmax, percentile, mse}` and
    `CalibratedParams.{to_static_quantizer, to_learned_quantizer}` (normalizing static `spec.range = lignax.fixed`),
    retiring private `_compute_eps_clamped`.
  - When `model` is host-resident and `device` is an accelerator, streams sequential trunks block-by-block through
    `_BlockBoundaryProxy` (§5); on non-streamed or windowed paths containing `QArray` leaves, invokes
    `call_resolved(probed_model, fn, checkpoint=True)` so per-layer weight rematerialization avoids materializing all
    dequantized float weights simultaneously.
  - Preserves existing `v3.0` `SiteCalibrationStats` / `CalibrationReport.to_dict()` keys **additively** (`min_val`,
    `max_val`, `scale`, `zero_point`, `eps_clamped` keep unchanged semantics for `minmax`) while appending `clip_min`,
    `clip_max`, `clipping_fraction`, `valid_mask_active`, and `zero_row_fraction` (logging a `loguru` warning when an
    unmasked site exhibits `zero_row_fraction > 0.25`).
- **Ephemeral `InputStats` collector (`collect_input_stats`):**
  ```python
  def collect_input_stats(
      model: eqx.Module,
      fn: Callable[..., Any],
      batches: Iterable[Any] | Callable[[], Iterable[Any]],
      *,
      plan: lignax.QuantPlan | None = None,
      stats: Collection[Literal["hessian_diag", "hessian_full", "act_abs_max", "act_minmax"]] = ("hessian_full",),
      max_stats_device_bytes: int = 1 << 30,
      conv_chunk_bytes: int = 64 << 20,
      allow_unobserved: bool = False,
      allow_nonconverged_deq: bool = False,
      device: Placement = None,
      data_axis: str | None = None,
  ) -> InputStatsBundle: ...
  ```
  - Returns an ephemeral in-memory `InputStatsBundle` (`model_digest`, `stats_requested`, `shared_groups`,
    `sites: Mapping[str, SiteInputStats]`, `deq_stats`, `report: StatsCollectionReport`), kept distinct from
    `meristax.finetune.calibration.CalibrationArtifact`. Public `SiteInputStats` stores
    `input_stats: lignax.ptq.InputStats | None` (providing exact `xxt`, `x_sum`, `act_abs_sum` / `.act_abs_mean()` for
    `AWQ`, and 64-bit counters whenever `"hessian_full"` is collected) alongside `act_abs_mean_valid: bool = True` and
    optional 1D `float32[d_in]` vectors `hessian_diag`, `act_abs_max` (for `"smoothquant"`), and signed
    `(act_min, act_max)` (for `"repq_ln"`). `StatsCollectionReport` records per-site `sample_count`, `nonfinite_count`,
    `valid_mask_active`, `zero_row_fraction`, `macs_per_example`, `shift_cancellation_warning`, and `skip_reason`.
  - **Batch-flattened, row/patch-tiled contractions:** `_input_stats_emit_p`'s `vmap` batcher (composing through nested
    `WindowedSequence`, `TabPFN`, and `Sam3` `vmap`s) flattens leading batch axes without forming `(B, d_in, d_in)`.
    Inside the lowered emitter:
    - `1x1` stride-1 unpadded `eqx.nn.Conv` (`groups == 1`) moves the channel axis trailing via
      `jnp.moveaxis(x, -len(spatial) - 1, -1)` before calling `InputStats.observe` (never scrambling channels via a raw
      C-order reshape).
    - `k > 1` or padded/strided `Conv1d`/`Conv2d`/`Conv3d` (`groups == 1`, `padding_mode == "ZEROS"`) unfolds patches
      via `jax.lax.conv_general_dilated_patches` (matching `lignax.ptq.fold_weight_2d` row-major `(C_in, *kernel)`
      order) and both conv and wide linear contractions tile over micro-chunks capped at `conv_chunk_bytes`
      (`<= 64 MiB`) inside `jax.lax.scan`, accumulating `X_chunk.T @ X_chunk` with `preferred_element_type=jnp.float32`
      (never materializing a full `float32` `(B*T, d_in)` copy).
    - `weight_plan(..., allow_conv=True)` continues excluding `groups != 1` convs; when a caller-built custom
      `QuantPlan` targets `eqx.nn.Conv` layers with `groups > 1` (depthwise/grouped convolutions), they are skipped from
      second-order `InputStats` probing (`skip_reason="grouped_conv"`) and pre-split inside `quantize_weights` to
      `"mse"` (when `config.method == "mse"`) or `"rtn"` (`fallback_reason="grouped_conv"`). `padding_mode != "ZEROS"`
      convs are rejected from `conv_general_dilated_patches` (raising `ValueError` under `GPTQ` or routing per
      `unobserved_weights`).
    - Probes unwrap `_act_quant_target_attr` (so `ClippableLinear` observes clipped inputs matching `self.linear`).
    - When `hessian_full` is materialized in `collect_input_stats` and total active `xxt` bytes exceed
      `max_stats_device_bytes` (`1 GiB`), sites automatically split into memory-bounded probe waves (requiring
      replayable `batches` if more than 1 wave is needed) or stream block-by-block when `device` is supplied for a
      host-resident sequential model.

### 4. Trace-Time Dataflow Grouping, Typed Scale Bridges (`_topology.py`), and Scale Migration (`_migrate.py`)

- **Zero-hook read-only `ClosedJaxpr` dataflow analyzer (`_topology.py`):**
  - During one zero-compute abstract `eqx.filter_make_jaxpr` trace of `fn(probed_model, *sample_batch)` with trivial
    identity marker primitives around norms and targeted projections, `_topology.py` builds a use-def DAG that
    simultaneously resolves:
    1. **Shared-input sibling groups:** Projections consuming the same upstream `Var` (across transparent view/cast ops:
       `convert_element_type`, `reshape`, `broadcast_in_dim`, `transpose`, `vmap`) with identical `ClippableLinear`
       `(input_min, input_max)` buffers collapse into one shared-input group—pairing `SwiGlu.{w1, w2}`,
       `EmbeddingGemma2` `TextAttention.{q, k, v}`, `VisionAttention.{q, k, v}`, and `Sam3` `GeometryBlock.attn`, while
       separating `Sam3` `GeometryBlock.cross_attn.k` from `v` (`values != context`). Zero
       `_quant_shared_input_groups()` hooks are needed anywhere in the codebase.
    1. **Sound consumer closure and direct `Norm -> Projection` affine bridges:** Verifies across the `ClosedJaxpr`
       use-def graph (including `vmap`, `reshape`, and `convert_element_type` inside `AttentionBlock` and `rms_norm`)
       that an upstream norm's output `Var` feeds exclusively targetable downstream projections and never leaks to a
       residual `add`, terminal `jaxpr.outvars`, or unrecognized op. This automatically discovers every direct
       `Norm -> Projection` bridge across all five modalities and multimodal models (including `AttentionBlock`,
       `ConvNeXtBlock.norm -> pwconv1`, optional post-activation `Mlp.norm -> fc2`, `EmbeddingGemma2`
       `TextBlock`/`VisionBlock`/`AudioBlock`, `T0Block`, `tabular.AttentionBlock`, `AudioSpectrogramTransformer (AST)`,
       and third-party Equinox modules), automatically excludes `GRN`, `Lateral.norm`, and terminal readout norms
       (`VisionTransformer.norm`, `AST.norm`), and marks `Mamba2Mixer`'s `LayerNorm(y) * z -> out_proj` bridge as
       multiplicative-only (`allow_shift=False` because of the intervening dynamic `mul` with `z`). Zero
       `_quant_entry_projections()` or block-level `_quant_scale_bridges()` hooks are needed.
- **Minimal intra-module `_quant_scale_bridges()` protocol (multiplicative bridges only):**
  - Only modules with non-adjacent intra-module multiplicative paths expose pure zero-field, zero-import 4-tuple
    descriptors
    `_quant_scale_bridges(self) -> tuple[tuple[Literal["multiplicative"], str, tuple[str, ...], tuple[int, int] | None], ...]`
    (keeping `model_signature` byte-identical):
    - `SwiGlu`: `("multiplicative", "w2", ("w3",), None)` (linear gate partner only, excluding `silu(w1)`).
    - `SwiGluFused`: `("multiplicative", "w12", ("w3",), (H, 2 * H))`.
    - `EmbeddingGemma2` `TextMLP` / `VisionMLP`: `("multiplicative", "up", ("down",), None)` (matching actual fields
      `gate`, `up`, `down`).
    - `core.Attention` / `CrossAttention`: `("multiplicative", "qkv", ("proj",), (2 * D, 3 * D))` /
      `("multiplicative", "v", ("proj",), None)` gated on `act_quant` having no active `v` or `probs` quantizer
      (`PrefixAttention` sets `_is_peft_wrapper = True` and is skipped via `skip_reason="peft_wrapped"`).
    - `EmbeddingGemma2` `TextAttention` / `VisionAttention` (`q`, `k`, `v`, `proj`): define no `_quant_scale_bridges()`
      because unscaled `self.v_norm` sits unconditionally on `v`.
    - `PMDAttention` (subclassing `Attention` in `src/meristax/vision/models/pmd.py`): overrides
      `_quant_scale_bridges(self) -> tuple[()]` to return `()` so inherited `qkv[2*D : 3*D] -> proj` scaling never
      leaves external `self.value_bias` unscaled while keeping the 4-tuple protocol uniform.
    - `MaskedKeyAttention`: exposes `_quant_masked_bias_slices() -> (("qkv", self.dim, 2 * self.dim),)` so `"repq_ln"`
      and `bias_correction` respect masked key biases without `meristax.quantize` importing `meristax.vision`.
  - **Norm adapter table & fail-closed skip reasons:**
    - Norm adapters map supported upstream modules to `(scale_attr, bias_attr)`: `eqx.nn.LayerNorm` / `LayerNorm2d` /
      `eqx.nn.RMSNorm` -> `("weight", "bias")` (handling `eqx.nn.RMSNorm(use_bias=True)` and skipping bias updates when
      `.bias is None`), `RMSNorm2d` / `SimpleNorm` / `SimpleNorm2d` -> `("weight", None)`, `RMSNormGated` ->
      `("w", None)`, `eqx.nn.GroupNorm` (only when `groups == channels`) -> `("weight", "bias")`, `eqx.nn.Linear` ->
      `("weight", "bias")` (output-row scaling).
    - Bridges fail closed to `status="skipped"` with explicit `skip_reason` in `MigrationReport` on: `weightless_norm`
      (`getattr(up, scale_attr) is None`), `finite_clippable_bounds` (downstream `ClippableLinear` with finite
      `input_min`/`input_max`, or upstream `ClippableLinear` with finite `output_min`/`output_max`),
      `open_consumer_fanout`, `untargeted_downstream`, `already_quantized`, or `peft_wrapped`.
- **Two-phase topological bridge execution, N-D `Conv` broadcasting, and `migrate_scales` (`_migrate.py`):**
  ```python
  def migrate_scales[M: eqx.Module](
      model: M,
      stats_or_fn: InputStatsBundle | Callable[..., Any],
      batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
      *,
      config: MigrationConfig | Literal["smoothquant", "awq", "repq_ln"] = "smoothquant",
      plan: lignax.QuantPlan | lignax.QSpec | None = None,
      allow_empty: bool = False,
      allow_stale: bool = False,
      device: Placement = None,
      data_axis: str | None = None,
  ) -> tuple[M, InputStatsBundle | None, MigrationReport]: ...
  ```
  - **Bridge ordering & N-D `Conv` folding:** Direct `Norm -> Projection` bridges execute first in forward topological
    order (updating FP32 weights); intra-module `Projection -> Projection` multiplicative bridges execute second using
    the updated weights. On N-D `eqx.nn.Conv` (`(C_out, C_in, *spatial)`), `migrate_scales` broadcasts channel scales to
    `(1, C_in, *([1] * len(spatial)))` and contracts affine shift biases as
    `jnp.einsum("oi...,i->o", w_f32.sum(axis=spatial_axes), r_2).reshape(bias.shape)`.
  1. **`method="smoothquant"` (`alpha: float = 0.5`, multiplicative):** Computes channel scale
     $s_j = \operatorname{clip}(\max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}, s_{\min}, s_{\max})$ across all coupled
     downstreams ($s_j = 1$ on zero-activity channels; default `[s_min, s_max] = [1e-3, 1e3]` guarding `bfloat16`
     overflow) and applies `upstream_scale <- upstream_scale / s` (and `upstream_bias <- upstream_bias / s` if present),
     `W_down <- W_down * s` (broadcast over `C_in`).
  1. **`method="awq"` (`num_grid: int = 20`, multiplicative):** Requires resolved target `QSpec`s from `plan` (or
     single-spec shorthand) and `site.act_abs_mean_valid == True` (`ValueError` otherwise). Searches
     $\gamma \in \{k / (\text{num\_grid} - 1)\}$ with
     $s(\gamma) = \bar{|X|}^\gamma / \operatorname{geomean}(\bar{|X|}^\gamma)$ (using `InputStats.act_abs_mean()`)
     minimizing exact linear-projection reconstruction error
     $\sum_{d \in \text{downstreams}} \operatorname{tr}\!\left(\Delta W_d(s)\, H\, \Delta W_d(s)^\top\right)$ where
     $\Delta W_d(s) = W_d - Q_{\text{spec}_d}(W_d \operatorname{diag}(s))\operatorname{diag}(s)^{-1}$ directly over
     `InputStats.hessian()` via `lignax.calibrate.estimate_scales` (zero block-replay forward sweeps). On
     `Projection -> Projection` multiplicative bridges whose upstream projection is also targeted by `plan`, the grid
     objective adds the propagated upstream quantization error
     $\operatorname{tr}\!\left(\Delta W_{\text{up}}(s^{-1}) H_{\text{up}} \Delta W_{\text{up}}(s^{-1})^\top\right)$
     weighted by downstream column norms, and skips fused-row-slice upstreams (`SwiGluFused.w12`, `Attention.qkv`) when
     the upstream uses `Tensor()` granularity (where scaling a row slice distorts the shared tensor scale).
  1. **`method="repq_ln"` (explicit fail-fast post-LayerNorm affine `(scale, shift)` reparameterization):** Eligible on
     `affine` `LayerNorm` bridges with `allow_shift=True`, `upstream.bias is not None`, every downstream having
     `bias is not None`, no downstream being `MaskedKeyAttention.qkv`, and no downstream being a padded `k > 1` `Conv`.
     Computes per-channel calibration scales and zero-points $(s_c, z_c)$ from observed signed `(act_min, act_max)`
     (`stats=("act_minmax",)`), derives target per-tensor $(\tilde{s}, \tilde{z})$ via geometric/mean alignment
     (`zkkli/RepQ-ViT` Eqs. 5–9), folds $r_1 = s_c / \tilde{s}$ and **$r_2 = s_c(\tilde{z} - z_c)$** via
     `LN.weight <- LN.weight / r_1`, `LN.bias <- (LN.bias - r_2) / r_1`, `b_down <- b_down + W_down @ r_2`, and
     `W_down <- W_down * diag(r_1)`. Raises `ValueError` when 0 bridges in the model qualify (unless
     `allow_empty = True`), preventing silent scale-only fallback on bias-free backbones.
  - **Algebraic `InputStats` pushforward (`transport_input_stats`):**
    ```python
    def transport_input_stats(
        stats: InputStatsBundle,
        transforms: Mapping[str, tuple[jax.Array, jax.Array | None]],
        *,
        new_model_digest: str,
        expected_model_digest: str | None = None,
        allow_stale: bool = False,
    ) -> InputStatsBundle: ...
    ```
    Accepts `transforms` mapping canonical `logical_path -> (scale, shift)` (`scale` positive finite `float32[d_in]`,
    `shift` optional `float32[d_in]` or `None`), verifies `expected_model_digest == stats.model_digest` when provided
    (unless `allow_stale=True`), and transforms every migrated site's stats in closed form with
    $D = \operatorname{diag}(s)$ ($x' = D^{-1}(x - \delta)$):
    - On raw `InputStats` running sums:
      $\text{xxt}' = D^{-1}(\text{xxt} - x_{\text{sum}}\delta^\top - \delta x_{\text{sum}}^\top + N\delta\delta^\top)D^{-1}$
      (equivalently on normalized $H = \frac{1}{N}\text{xxt}$ with $\mu = x_{\text{sum}} / N$:
      $H' = D^{-1}(H - \mu\delta^\top - \delta\mu^\top + \delta\delta^\top)D^{-1}$) and
      $x'_{\text{sum}} = D^{-1}(x_{\text{sum}} - N\delta)$.
    - For pure positive scaling ($\delta = 0$): scales `InputStats.act_abs_sum`, `act_abs_max`, `act_min`, and `act_max`
      by $D^{-1}$ while preserving `act_abs_mean_valid`. For non-zero affine shift ($\delta \neq 0$): keeps non-optional
      `InputStats.act_abs_sum` as a finite zero `jnp.zeros_like(...)` placeholder (preserving `lignax.ptq.InputStats`
      typing), sets `SiteInputStats.act_abs_mean_valid = False` (causing downstream `"awq"` to fail closed with
      `ValueError`) and sets optional `act_abs_max`, `act_min`, and `act_max` to `None`, emits a `loguru` warning, and
      sets `shift_cancellation_warning = True` on `SiteStatsReport` whenever $\|\delta\|_2 > 10\,\operatorname{std}(x)$
      (inside `quantize_ptq`, `InputStats` are collected *after* Phase 1 `"repq_ln"` migration so second-order Hessians
      are not pushed across affine shifts). Stamps `new_model_digest`.
  - **Checkpoint lineage contract:** `MigrationReport` records per-bridge
    `(upstream_path, downstream_paths, status, skip_reason, scale_min, scale_max, scale_p99, num_clamped_channels, shift_folded, shift_cancellation_warning)`.
    Because `migrate_scales` mutates float parameter values while keeping `model_signature` unchanged, migrated models
    form a distinct base-value lineage: existing `PMT` `backbone_digest` (`encoder_array_digest`) caches and float
    `FineTuneBundle` deltas must not be mixed across unmigrated and migrated checkpoints.

### 5. Modality-Agnostic `_BlockBoundaryProxy` Streaming and Windowed Full-Model Fallback

```mermaid
flowchart LR
    IN["Model + fn + batches"] --> CHECK{"eqx.nn.StateIndex present?"}
    CHECK -->|"Yes (e.g. BatchNorm PMT)"| WIN["Windowed full-model fn(model, *batch) probing"]
    CHECK -->|"No"| TRACE["Abstract eqx.filter_make_jaxpr via _BlockBoundaryProxy"]
    TRACE -->|"Single-call contiguous stream (vmap_depth <= 1)"| STREAM["Host-to-device block streaming (Phases 1-4; analytically <= 8 GiB HBM, <= 4 GiB host cache)"]
    TRACE -->|"Inter-block mutation, vmap_depth >= 2, or multi-branch DAG"| WIN
    DEQ["DEQBlock / DEQCell leaves"] --> DEQP["_DEQConvergedProbeWrapper (solve z* probe-free -> 1x prepare + 1x cell(z*))"]
    STREAM --> OUT["QArray leaves + per-leaf execution_mode provenance"]
    WIN --> OUT
    DEQP --> OUT
```

- **Shared host-to-device `_BlockBoundaryProxy` engine across Phases 1–4 (zero modality imports, zero hardcoded block
  signatures):**
  1. Walks the model to find `tuple[eqx.Module, ...]` block stacks (skipping `DEQBlock`/`DEQCell`).
  1. If the model contains `eqx.nn.StateIndex` leaves (such as stateful BatchNorm `PMT`), skips boundary streaming
     immediately: `collect_input_stats`, `calibrate_activations`, and `quantize_weights` route through windowed
     full-model `fn(model, *batch)` probing (preserving frozen-inference `PMT`), while `reconstruct_blocks` fails closed
     with `ValueError` naming `state_index_paths`.
  1. Wraps each `block_k` transiently in `_BlockBoundaryProxy` during the Phase 0 abstract `eqx.filter_make_jaxpr` trace
     of `fn(model, *sample_batch)` to verify: (a) each `block_k` executes once at JAX `BatchTrace` nesting
     `vmap_depth <= 1` (`depth == 0` for unbatched or pre-batched `T0`, `depth == 1` for standard outer batch
     `jax.vmap(model)(batch)`), recording per-slot `in_axes: int | None` and `out_axes` so standalone `block_k` replays
     under `jax.vmap(block_k, in_axes=..., out_axes=...)` when `vmap_depth == 1` while routing `vmap_depth >= 2` (inner
     window/column `vmap` such as `WindowedSequence`, `HATBlock`, `TabPFN`) to windowed fallback; and (b)
     `block_{k-1}`'s output `Var`(s) match `block_k`'s carried input slot(s) verbatim with invariant side inputs
     (handling multi-argument `TextBlock`, `VisionBlock`, `AudioBlock`, `HATBlock(x, carrier_tokens)`,
     `PartialFormerBlock(x, query_attn)`, and `Sam3` `GeometryBlock` uniformly, while detecting inter-block mutations in
     `EoMT` and `Sam3` `ConceptDecoder` and routing them to windowed full-model fallback).
  1. Partitions each block's `(args, kwargs)` via `eqx.partition` into `carried_slots` vs. invariant `side_input_slots`.
     During one initial `fn(proxy_model, *batch)` boundary-capture pass on the input model's resident placement,
     `block_0`'s proxy emits `(args, kwargs)` via `DebugEffect` to the host boundary cache via `_host_array` /
     `np.asarray` after `jax.block_until_ready` (preventing JAX device-backed host memory creep) in the model's compute
     dtype (`bfloat16` when inputs are `bfloat16`) while `block_0..block_{L-1}` short-circuit via zero-compute
     shape/dtype-matched pass-throughs (requiring zero `ClosedJaxpr` prefix/suffix slicing of opaque `fn`), enforcing
     `max_host_cache_bytes = 4 GiB`. Optional `memmap_dir` is validated portably: it must be an existing non-symlink
     directory with sufficient `shutil.disk_usage(memmap_dir).free` bytes (`ValueError` otherwise), allocates an
     exclusive temporary subdirectory via `tempfile.mkdtemp(prefix="meristax_ptq_", dir=memmap_dir)` removed
     unconditionally in `try/finally`, and logs a `loguru` warning (not `ValueError`) if filesystem inspection detects
     `tmpfs`. Trunks whose boundary and per-layer side inputs (`EmbeddingGemma2` `per_layer_inputs`) exceed
     `max_host_cache_bytes` with `memmap_dir is None` fall back deterministically to windowed full-model probing
     (`execution_mode="windowed_full_model"`).
  1. Streams one block at a time onto `device: Placement = None` (for forward PTQ stages, `device` controls transient
     compute staging while returned leaves unconditionally preserve the input model's per-leaf device/sharding
     placement; callers wanting GPU-resident unpacked `QArray` leaves pass a GPU-resident model or call
     `jax.device_put(q_model, gpu)`) across `collect_input_stats`, `migrate_scales`, `score_sensitivity`,
     `quantize_weights`, `reconstruct_blocks`, and `calibrate_activations`: accumulates that block's stats on-device
     across all batches (`~450–470 MiB` HBM on `dinov3_vit7b16`, zero PCIe Hessian transfers), executes the stage
     transform/quantization/calibration (propagating quantized outputs $\tilde{X}_{k+1}$ to block $k+1$ for
     `QEP`/`GPTAQ` or `reconstruct_blocks`), calls `jax.block_until_ready`, frees device stats, and returns the updated
     block to its original per-leaf placement; any targeted projections outside `block_0..block_{L-1}` execute via the
     windowed fallback below.
- **Windowed full-model fallback (DAGs, `EoMT`, `ConceptDecoder`, `WindowedSequence`, stateful `PMT`, custom models):**
  - Partitions remaining unquantized projections into probe windows whose combined `xxt` footprint fits within
    `max_stats_device_bytes = 1 GiB`, runs `fn(partially_quantized_model, *batch)` per window (using
    `call_resolved(..., checkpoint=True)` when `QArray` leaves are present), defaults non-sequential DAG leaves to
    symmetric `GPTQ` (`error_prop_alpha = 0.0`), and records per-leaf `execution_mode`
    (`"block_streamed" | "windowed_full_model" | "dag_symmetric_fallback" | "deq_converged_eval"`) and `fallback_reason`
    in `WeightPTQReport`.

### 6. Closed-Form Weight PTQ (`_ptq.py`) and Block-Streamed Reconstruction (`_adaround_math.py`, `_reconstruct.py`)

- **Closed-form weight PTQ (`quantize_weights` in `_ptq.py`):**
  ```python
  def quantize_weights[M: eqx.Module](
      model: M,
      plan: lignax.QuantPlan,
      *,
      fn: Callable[..., Any] | None = None,
      batches: Sequence[Any] | Callable[[], Iterable[Any]] | None = None,
      stats: InputStatsBundle | None = None,
      config: WeightPTQConfig | None = None,
      device: Placement = None,
      compute_dtype: DTypeLike | None = None,
      allow_stale: bool = False,
      allow_nonconverged_deq: bool = False,
      data_axis: str | None = None,
  ) -> tuple[M, WeightPTQReport]: ...
  ```
  - Transiently detaches `ActQuantized` wrappers via `_paths.py` and resolves all matched projections (`eqx.nn.Linear`
    2D via `lignax.ptq.gptq`, 1D/2D/3D `eqx.nn.Conv` with `groups == 1` via
    `lignax.ptq.quantize_plan(..., conv_out_axis=0)` / `fold_weight_2d`). Any custom-`QuantPlan` `groups > 1` convs
    (excluded by default in `weight_plan`) are pre-split out of `GPTQ` and routed to `"mse"` (when
    `config.method == "mse"`) or `"rtn"` (`fallback_reason="grouped_conv"`); `padding_mode != "ZEROS"` convs under
    `method="gptq"` are pre-split per `unobserved_weights` (`"error"` raises `ValueError`, `"skip"` records in
    `skipped_unobserved_paths`, `"rtn"` quantizes with `fallback_reason="non_zero_padding_conv"`). Passing
    `error_prop_alpha > 0` with `method != "gptq"` raises `ValueError`. When `error_prop_alpha == 0.0 and not magr`,
    delegates to `lignax.ptq.quantize_plan(..., conv_out_axis=0)` (after pre-filtering unobserved logical paths out of
    the active block/sub-tree `QuantPlan` when `unobserved_weights == "skip"`, recording them in
    `WeightPTQReport.skipped_unobserved_paths`) with a lazy group-scoped provider and `stats_groups` from
    `_topology.py`. When `error_prop_alpha > 0` or `magr = True`, executes the per-group 2D-folded path directly
    (`fold_weight_2d -> factor_hessian` when Hessian-based -> `asymmetric_weight_target` only when
    `error_prop_alpha > 0` -> `_apply_magr` only when `magr = True` -> dispatch `gptq` / `rtn` / `mse` with
    `compute_dtype=eff_cd` -> `unfold_qarray_nd`), resolving `eff_cd` from the original unshifted leaf dtype (or
    explicit `compute_dtype` override) so `float32` shifts never flip `QArray.compute_dtype` from `"bfloat16"` to
    `"float32"` or drift `PlanManifest` fingerprints.
  - **`QEP` / `GPTAQ` (`error_prop_alpha` in `[0.0, 1.0]`, default `0.0`):** When `error_prop_alpha > 0` on
    block-streamed trunks, computes paired float activations $X$ and quantized-upstream activations $\tilde{X}$,
    accumulates $\tilde{H} = \frac{1}{N}\tilde{X}^\top \tilde{X}$ and $G = \frac{1}{N}\tilde{X}^\top (X - \tilde{X})$
    on-device, factors `h_tilde_factor = lignax.ptq.factor_hessian(...)`, and forms
    $W_{\text{target}} = \text{lignax.ptq.asymmetric\_weight\_target}(W_{2\text{D}}, G, \text{h\_tilde\_factor}, \alpha)$
    in `float32` before invoking `lignax.ptq.gptq(..., compute_dtype=eff_cd)`.
  - **Experimental `MagR` (`magr: bool = False`):** Routed through one isolated internal adapter (`_apply_magr`) calling
    `Provisional` `lignax.ptq.magr(w_target_2d, h_for_magr, ...)` **after** `asymmetric_weight_target` (when
    `error_prop_alpha > 0`, so `QEP`/`GPTAQ` does not re-introduce magnitude outliers) and **before** `gptq` / `rtn` /
    `mse` (`compute_dtype=eff_cd`), recording `magr_linf_before` and `magr_linf_after` per leaf in `WeightPTQReport`.
  - **Exact existing-leaf `bias_correction` (`bool | Literal["auto"] = "auto"`):** Resolves `"auto"` to `False` when
    `method == "gptq"` and `error_prop_alpha == 0.0` (since uncentered $H = \frac{1}{N} X^\top X$ already penalizes mean
    output shift), on data-free calls (`stats is None and fn is None`), **or** when `stats` lacks `input_stats` (`x_sum`
    unavailable, e.g., `hessian_diag`-only bundles); resolves to `True` under `"rtn"` / `"mse"` whenever data or
    `x_sum`-carrying `stats` are provided. Explicitly passing `bias_correction=True` without data or `x_sum`-carrying
    `stats` raises `ValueError`. Updates existing `.bias` leaves only (recording
    `bias_correction_skip_reason = "no_bias"` when `bias is None`), computes
    $\Delta b = W \bar{x} - \hat{W}\bar{\tilde{x}}$ in `float32`, zeroes the `[dim : 2*dim]` key slice on
    `MaskedKeyAttention.qkv`, reshapes explicitly to `bias.shape` (`(C_out, *([1] * spatial_dims))` on `Conv`), and
    casts once to `bias.dtype`.
  - Honors `unobserved_weights: Literal["error", "skip", "rtn"] = "error"` and runs
    `lignax.hygiene.quantizer_health(q_model, include_qarray=True)` (converting JAX scalar arrays to Python
    `float`/`int` and empty-case non-finite sentinels to `None`) + `lignax.validate_node_integrity` before returning
    `(q_model, WeightPTQReport)` (per-leaf `execution_mode`, `fallback_reason`, `method_effective`,
    `sample_to_dim_ratio`, `damping_applied`, `cholesky_retries`, `error_prop_alpha_effective`, `rtn_proxy_mse`,
    `ptq_proxy_mse`, `bias_correction_applied`, `magr_linf_before`/`after`, `skipped_unobserved_paths`, and
    `health_summary`).
- **Block-streamed soft-rounding reconstruction (`_adaround_math.py`, `_reconstruct.py`):**
  ```python
  def reconstruct_blocks[M: eqx.Module](
      model: M,
      plan: lignax.QuantPlan,
      fn: Callable[..., Any],
      batches: Sequence[Any] | Callable[[], Iterable[Any]],
      *,
      config: ReconstructionConfig | None = None,
      warm_start: M | None = None,
      activation_plan: ActivationPlan | lignax.QSpec | None = None,
      loss_fn: Callable[..., jax.Array] | None = None,
      key: PRNGKeyArray | None = None,
      device: Placement = None,
      compute_dtype: DTypeLike | None = None,
      allow_empty: bool = False,
      allow_nonconverged_deq: bool = False,
      data_axis: str | None = None,
  ) -> tuple[M, ReconstructionReport]: ...
  ```
  - **Private `_adaround_math.py` (`optax`-free, `lignax.ptq` stays optimizer-free):** Implements a ~25-line pure-JAX
    stateless `float32` Adam step (`b1 = 0.9`, `b2 = 0.999`, `eps = 1e-8`) over arbitrary `v_params` PyTrees plus the
    annealed-$\beta$ rounding regularizer
    $R_{\text{round}}(V, t) = \lambda(t) \cdot \operatorname{mean}_{\text{leaves}}\!\left(\operatorname{mean}_i\left(1 - \left|2 h(V_i) - 1\right|^{\beta(t)}\right)\right)$
    ($\lambda(t) = 0$ during the initial 20% warm-up steps matching Nagel et al. / `quic/aimet`, then `reg_weight` while
    $\beta(t)$ anneals linearly from `20.0` to `2.0`, paired with
    `lignax.ptq.{grid_brackets, soft_round, soft_round_init}`).
  - **Scanned micro-batched optimization and optional `warm_start`:** Always takes float `model` (retaining exact float
    teacher outputs $Y_k$). When `warm_start` supplies a pre-quantized `QArray` `q_init` for a leaf, freezes
    `(scale, zero_point, global_scale)` from `q_init`, computes `grid_brackets(W_float, ...)` on float `W_float`
    (preserving non-degenerate `x_lo < x_hi`), and initializes $V_0$ toward `q_init`'s discrete codes via clipped
    fraction
    $h_0 = \operatorname{clip}((q_{\text{init,dequant}} - x_{\text{lo}}) / \max(x_{\text{hi}} - x_{\text{lo}}, \varepsilon), 10^{-3}, 1 - 10^{-3})$
    inverted through `soft_round_init`. Reconstructs one `_BlockBoundaryProxy`-captured block at a time (failing closed
    on `eqx.nn.StateIndex` models and honoring `non_sequential: Literal["rtn", "skip", "error"] = "skip"` for
    partial-sequential models like `Sam3`; raising `ValueError` when 0 blocks match unless `allow_empty = True`). Runs
    `scan_chunk = 50` Adam steps per `jax.lax.scan` invocation over deterministically shuffled (`key`, defaulting to
    `jax.random.key(0)` when `key is None` and `not activation_aware`) `micro_batch_size = 16` slices inside an XLA
    executable cached by `(block_treedef, shape_signature, qspec_signature)` (preventing 40x recompiles on 7B trunks).
  - **Loss modes (`"mse"` and experimental `"fim"`):**
    - `loss="mse"`: minimizes mean post-activation block output error `jnp.mean((Y_k - Y_tilde_k) ** 2)` in `float32`
      (`AdaRound` / `BRECQ`).
    - `loss="fim"` (experimental in `docs/stability.md`, requires `loss_fn(model, *batch) -> jax.Array` returning a
      scalar `float32` loss per micro-batch): installs a private `@jax.custom_vjp` identity tap on each block's primary
      output (slot `0` for tuple block outputs such as `HATBlock`; moving channel axis `0` trailing for `ndim >= 3`
      channels-first spatial blocks such as `ConvNeXtBlock`) whose `fwd` is a no-op (never emitting inside
      rematerialized primals) and whose `bwd` emits terminal-backward cotangents
      $G_k = \partial \mathcal{L} / \partial Y_k \in \mathbb{R}^{M \times D}$ ($M = B \cdot T$) once into an
      order-independent host **Frequent-Directions (`FD`)** rank-$2r$ buffer (`np.linalg.svd` shrinkage
      $\Sigma' = \sqrt{\max(\sigma^2 - \sigma_{r+1}^2, 0)}$, truncated to top-$r$ $U_k \in \mathbb{R}^{D \times r}$,
      default `fim_rank = 16`) alongside exact diagonal $f_{\text{diag}, k} = \frac{1}{N_{\text{tok}}}\sum_t g_t^2$,
      setting residual diagonal $d_k = \max(f_{\text{diag}, k} - \sum_{j=1}^r U_{k,:,j}^2, 0)$ (preventing diagonal
      double-counting and totaling `~10.6 MiB` across 40 `D = 4096` blocks vs. `~15.7–215 GiB` of raw output gradients).
      Each block then minimizes mean `FIMA-Q` DPLR-FIM loss
      $\Delta y^\top \operatorname{diag}(d_k)\Delta y + \|U_k^\top \Delta y\|_2^2$. Full-model backward passes target
      medium models on 16–24 GiB GPUs and require `>= 32–48 GiB` HBM on 7B models.
    - Opt-in `activation_aware: bool = False` requires non-`None` `activation_plan` (automatically wired from Phase 4
      `activations` inside `quantize_ptq`; raw `QSpec` expands via
      `activation_plan(block, spec, allow_conv=True, include_attention_probs=True, include_qkv_inputs=False)`) and
      explicit `key is not None` (`ValueError` otherwise). Normalizes `Fixed`/`Learned` specs to `lignax.AbsMax()` (if
      symmetric) / `lignax.MinMax()` (if asymmetric) for `lignax.DynamicQuantizer`, and installs private
      `_QDropQuantizer(quantizer, keep_quant_mask)` across both `ActQuantized` and `AttentionActQuant` sites on the
      active block (zero edits to `core/layers/_quantize.py`), updating per-example Bernoulli `keep_quant_mask`
      (`p = 0.5`, shape `(micro_batch_size,)`) per scan step via `eqx.tree_at` mapped over the micro-batch axis, then
      stripping all temporary wrappers before returning.
  - **Hard-snapping, rollback guard, and telemetry:** Evaluates hard-snapped block MSE before and after optimization; if
    any loss/update becomes non-finite or `final_hard_loss > initial_hard_loss`, rolls back that block to its
    pre-reconstruction hard-quantized weights (`status="rolled_back"`). Snaps non-rolled-back blocks via
    `encoding.format.encode(jnp.where(h >= 0.5, q_hi, q_lo))` into unaliased `QArray.from_parts(..., packed=False)`
    copies (copying shared scale/zero-point leaves), strips all temporary wrappers in a `try/finally` block, logs
    per-block progress via `loguru`, and returns `ReconstructionReport` (`block_path`, `loss_kind`, `iters`,
    `initial_loss`, `final_soft_loss`, `final_hard_loss`, `hard_rounding_gap`, `fraction_near_binary`, `wall_time_s`,
    `status`).

### 7. Mixed-Precision Sensitivity Scoring (`_sensitivity.py`) and Allocation Integration

```python
def score_sensitivity(
    model: eqx.Module,
    candidates: Mapping[str, lignax.QSpec | None],
    *,
    fn: Callable[..., Any] | None = None,
    batches: Sequence[Any] | Callable[[], Iterable[Any]] | None = None,
    loss_fn: Callable[..., jax.Array] | None = None,
    stats: InputStatsBundle | None = None,
    fisher: Mapping[str, jax.Array] | eqx.Module | None = None,
    metric: Literal["hessian_trace", "fisher_diagonal", "sse"] = "hessian_trace",
    target: TargetSpec | None = None,
    min_in_features: int = 64,
    allow_conv: bool = False,
    include_head: bool = False,
    include_embeddings: bool = False,
    candidate_filter: Callable[[str, eqx.Module, lignax.QSpec | None], bool] | None = None,
    allow_zero_sensitivity: bool = False,
    allow_stale: bool = False,
    tagger: Tagger | None = None,
    device: Placement = None,
    data_axis: str | None = None,
) -> lignax.allocate.SensitivityTable: ...
```

- **Bit-width legality & hybrid `Conv` + `Linear` filtering:**
  - Validates that every non-`None` candidate format has power-of-2 storage bitwidth in `{2, 4, 8, 16, 32}` (matching
    `serialization.py` and `core._quantize._canonical_array_bytes` bit-masking; `None` encodes the `"keep_float"`
    baseline with `damage = 0.0`).
  - Reuses `weight_plan`'s module filters and `_adapt_conv_spec` per `(layer, candidate)` pair so hybrid models
    (`ConvNeXt`, `EmbeddingGemma2`, `Sam3`) keep valid candidates per layer and raise `ValueError` only if a targeted
    layer has 0 surviving candidates.
  - Supports generic `candidate_filter(logical_path, owner_module, adapted_spec) -> bool` (letting callers enforce ONNX
    `"ort_cpu"` rules without importing `meristax.onnx` inside `meristax.quantize`).
- **Additive metrics and exact empirical Fisher:**
  - Evaluates each candidate weight via fast deterministic `lignax.quantize` (`RTN`) per targeted leaf (forming
    multi-member `GroupSensitivity` groups only when coupled by an upstream constraint). Defaults to label-free
    `metric="hessian_trace"` (collecting 2D `hessian_full` by default when `stats is None`, streamed block-by-block on
    host-loaded sequential models when `device` is supplied) and data-free `metric="sse"` (`lignax.allocate.score_sse`).
  - For `metric="hessian_trace"`, row-major flattens `ndim >= 3` `eqx.nn.Conv` weights `(C_out, d_in)` (matching
    `lignax.ptq.fold_weight_2d(..., out_axis=0)`) before calling 2D-only `lignax.allocate.score_hessian_trace` when full
    2D `InputStats` is present; when `stats` provides only 1D `hessian_diag` (`shape == (d_in,)`), evaluates
    `jnp.sum(jnp.sum(delta * delta, axis=0, dtype=jnp.float32) * diag_1d, dtype=jnp.float32)` directly (matching
    `score_hessian_trace` on $\operatorname{diag}(\text{diag\_1d})$ without broadcasting a dense `(d_out, d_in)` tensor
    into shape-strict `score_fisher_diagonal`).
  - For `metric="fisher_diagonal"`, accepts a caller-provided `fisher` mapping (`logical_path -> non-negative float32`
    array matching each leaf's shape) or matching-structure Equinox PyTree, OR computes exact per-example `float32`
    squared gradients via `micro_batch = 1` `jax.lax.scan` with block checkpointing over `loss_fn(model, *batch)`
    (avoiding both $1/B$ batch-averaging attenuation and $B\times$ `vmap(filter_grad)` OOM, fusing with `FIMA-Q`'s
    terminal-backward tap when both run in `quantize_ptq`; full-model backward requires `>= 32–48 GiB` HBM on 7B
    models), passing weight-shaped Fisher arrays to `lignax.allocate.score_fisher_diagonal` and failing closed on
    non-finite gradients or `damage == 0.0` unexercised subnetworks unless `allow_zero_sensitivity = True`.
- **Direct `lignax.allocate` handoff, cost-unit mapping, and rank-safe `allocation_to_quant_plan`:**
  - Always populates `cost_units["storage_bits"] = "bits"` via `lignax.allocate.candidate_storage_bits`. Whenever `fn` +
    `batches` or observed `stats` supply per-layer forward shapes, also populates
    `cost_units["weight_bitops"] = "bitops"` ($M_\ell \cdot b_w$ from observed per-example MAC counts:
    $T_\ell \cdot d_{\text{in}} \cdot d_{\text{out}}$ for `Linear`,
    $|\text{spatial}_{\text{out}}| \cdot C_{\text{out}} \cdot (C_{\text{in}} / g) \cdot \prod k$ for `Conv`, using the
    float leaf bitwidth for `None` `"keep_float"`); data-free `metric="sse"` calls omit `"weight_bitops"`.
  - Returns `lignax.allocate.SensitivityTable` directly (persisted offline in kilobytes via `.to_json()` /
    `.from_json()`). Single-budget allocation uses zero-SciPy `lignax.allocate.allocate_lp_hull` by default;
    multi-budget `MixedPrecisionConfig(allocator="milp")` delegates directly to `lignax.allocate.allocate_milp`, whose
    `ImportError` names upstream `lignax[milp]` and recommends `allocate_lp_hull`.
  - Because `AllocationResult.to_quant_plan(table, choice_specs)` binds one `QSpec` per `choice_id`, Meristax provides
    `mxq.allocation_to_quant_plan(model, alloc, table, candidates) -> lignax.QuantPlan` (used internally by
    `quantize_ptq` Phase 2 and publicly for hybrid `Conv` + `Linear` models). Per member path in `table`, it inspects
    the owning leaf on `model` (applying `_adapt_conv_spec` whenever `ndim >= 3`), skips `None` (`"keep_float"`)
    choices, and emits canonical exact-path rules via `lignax.paths.escape_glob_path`. Pure `Linear` models remain
    compatible with `alloc.to_quant_plan(table, candidates)` directly.

### 8. Shared QLoRA Host-to-Device Streaming (`_qlora_stream.py`) and Closed-Form `apply_cloq` (`_cloq.py`)

- **Shared `_qlora_stream.py` engine:**
  - Extracts `_loftq.py`'s existing ~300 lines of 4-partition streaming (`plan \ target`, `target ∩ plan`,
    `target \ plan`, remaining leaves), `LoRAConfig` / `RsLoRAConfig` validation, fused-QKV `projection_segments`
    masking, `_align_key_to_matrix`, `_truncated_svd`, and `_place_tree` coherent `device` output placement (moving
    output leaves onto `device` when `device is not None` so both `apply_loftq` and `apply_cloq` return a coherent
    fine-tuning-ready model on `device`, preserving input placement when `device is None`) into one internal engine
    parameterized by a per-layer factorizer callback, and wires in `_paths.py`'s `_detach_act_quant_wrappers` /
    `_reattach_act_quant_wrappers` / `_canonicalize_weight_plan`.
- **Closed-form `apply_cloq` (`_cloq.py`):**
  ```python
  def apply_cloq[M: eqx.Module](
      model: M,
      plan: lignax.QuantPlan,
      lora_config: LoRAConfig,
      *,
      fn: Callable[..., Any] | None = None,
      batches: Sequence[Any] | Callable[[], Iterable[Any]] | None = None,
      stats: InputStatsBundle | None = None,
      quantized_base: M | None = None,
      base_method: Literal["gptq", "rtn"] = "gptq",
      percdamp: float = 0.01,
      svd: Literal["lowrank", "full"] = "lowrank",
      compute_dtype: DTypeLike | None = None,
      device: Placement = None,
      key: PRNGKeyArray | None = None,
      tagger: Tagger | None = None,
      allow_stale: bool = False,
      allow_nonconverged_deq: bool = False,
      data_axis: str | None = None,
  ) -> tuple[M, CLoQReport]: ...
  ```
  Matching `apply_loftq`, `svd="lowrank"` requires an explicit `key` (`ValueError` if `key is None`), while `svd="full"`
  runs deterministically with `key=None`.
  - Supports both workflows:
    1. **Float model only (`quantized_base is None`):** Quantizes `plan` layers via `base_method` (`"gptq"` or `"rtn"`)
       using inline block-streamed `InputStats` or `stats`, factoring `lignax.ptq.factor_hessian` once per shared-input
       sibling group so one reversed-Cholesky `HessianFactor` ($U^\top U = H_{p,\text{damped}}^{-1}$) serves both `GPTQ`
       and `CLoQ` without a second $O(d_{\text{in}}^3)$ Cholesky call.
    1. **Pre-quantized PTQ base (`quantized_base is not None`):** Validates PyTree structure, leaf shapes, and `QArray`
       encodings upfront, streams `(W_float, Q_base)` pairs one layer at a time onto `device` so `CLoQ` composes on top
       of any `SmoothQuant` / `AWQ` / `GPTQ` / `QEP` / `MagR` / `AdaRound` checkpoint, and logs a `loguru` warning if
       any layer's relative residual $\|W - \operatorname{dequant}(Q)\|_F / \max(\|W\|_F, 10^{-8}) > 0.5$ (guarding
       against accidentally pairing an unmigrated float `model` with a scale-migrated `quantized_base`; matching
       checkpoint lineage remains an explicit caller contract).
  - **Activation-whitened closed-form SVD via `HessianFactor.u_inv`:** Given
    `HessianFactor(u_inv=U, perm=p, inv_perm=p_inv, dead_mask=...)`
    ($U^\top U = H_{p,\text{damped}}^{-1} \implies H_{p,\text{damped}} = U^{-1} U^{-\top}$, `percdamp >= 0.01`, failing
    closed on missing/zero-count `InputStats` for any targeted layer) and physical base residual
    $R = W_{\text{phys}} - Q_{\text{f32}}$ (where $W_{\text{phys}}$ is the dequantized/float weight oriented as
    `R = R.T` when `lora_config.fan_in_fan_out` is `True` so columns always align with input dimension `d_in`):
    1. Permutes columns $R_p = R[:, p]$, solves $U^\top R_w^\top = R_p^\top$ via
       `jax.scipy.linalg.solve_triangular(u_inv, r_p.T, lower=False, trans="T").T` in `float32` `Precision.HIGHEST` to
       form whitened residual $R_w = R_p U^{-1}$, applies `projection_segments` row masking when fused QKV targets
       subset projections, and computes rank-$r$ SVD $R_w \approx U_r \Sigma_r V_r^\top$ (`svd="lowrank"` QR-stabilized
       subspace iteration or `"full"`).
    1. Sets $B = (U_r \Sigma_r^{1/2}) / \sqrt{\text{scaling}}$ and recovers
       $A_p = ((\Sigma_r^{1/2} V_r^\top) / \sqrt{\text{scaling}}) U$ by one `float32` matmul, zeroes `dead_mask`
       columns, unpermutes $A = A_p[:, p_{\text{inv}}]$, and verifies finiteness and target `compute_dtype`
       representable range before casting so ill-conditioned wide projections never silently overflow `bfloat16`.
  - **Metadata and checkpoint lineage contract:** Stamps `LoRALinear.metadata` under a non-colliding `"cloq_*"`
    namespace (`("method", "cloq")`, `("cloq_base_method", ...)`, `("cloq_percdamp", ...)`, `("cloq_svd", ...)`)—never
    emitting partial `"calibration_*"` keys that would trigger
    [src/meristax/finetune/serialization.py](../../src/meristax/finetune/serialization.py)'s
    `_bundle_calibration_references` EVA parser. Returns `(cloq_model, CLoQReport)` (`damping_applied`,
    `cholesky_diag_min`/`max`, `whitened_residual_norm`, `lora_A_max_abs`, `lora_B_max_abs`, `dtype_overflow_detected`),
    with `strip_lora` + `save_model` + `save_delta` documented and tested as the canonical persistence workflow.

### 9. Two-Tier Public API (`_configs.py`, `_pipeline.py`), Dry-Run `explain_ptq`, Reports, and Stability

```mermaid
flowchart TD
    P0["Phase 0: Preflight and data-free topology resolution (validate batches, cuDNN, dropout, target sites)"]
    P1["Phase 1: Spec-independent scale migration (smoothquant / repq_ln)"]
    P2["Phase 2: Optional mixed-precision sensitivity and allocation (score_sensitivity -> allocate_* -> allocation_to_quant_plan)"]
    P25["Phase 2.5: Optional spec-dependent scale migration (awq over resolved QSpecs + diagonal H reuse or block re-stream)"]
    P3["Phase 3: Weight PTQ or block reconstruction (quantize_weights / reconstruct_blocks + optional bias_correction)"]
    P4["Phase 4: Activation quantizers (dynamic range -> prepare_activations; Fixed/Learned -> calibrate_activations)"]
    P5["Phase 5: Post-PTQ health audit (quantizer_health include_qarray=True + validate_node_integrity + optional drift)"]

    P0 --> P1 --> P2 --> P25 --> P3 --> P4 --> P5
```

- **Frozen stage configs (`_configs.py`) and top-level `mxq.quantize_ptq` (`_pipeline.py`):**
  ```python
  @dataclass(frozen=True)
  class MigrationConfig:
      method: Literal["smoothquant", "awq", "repq_ln"] = "smoothquant"
      alpha: float = 0.5
      num_grid: int = 20
      scale_min: float = 1e-3
      scale_max: float = 1e3
      allow_empty: bool = False

  @dataclass(frozen=True)
  class WeightPTQConfig:
      spec: lignax.QSpec | lignax.QuantPlan | None = None
      method: Literal["rtn", "mse", "gptq"] = "gptq"
      error_prop_alpha: float = 0.0
      actorder: bool = True
      percdamp: float = 0.01
      magr: bool = False  # Experimental (docs/stability.md)
      magr_alpha: float = 1e-4
      magr_iters: int = 200
      bias_correction: bool | Literal["auto"] = "auto"
      unobserved_weights: Literal["error", "skip", "rtn"] = "error"
      allow_conv: bool = False
      min_in_features: int = 64
      include_head: bool = False
      include_embeddings: bool = False

  @dataclass(frozen=True)
  class MixedPrecisionConfig:
      candidates: Mapping[str, lignax.QSpec | None]
      metric: Literal["hessian_trace", "fisher_diagonal", "sse"] = "hessian_trace"
      avg_bits: float | None = None
      max_bytes: int | None = None
      budgets: Mapping[str, float] | None = None
      allocator: Literal["lp_hull", "milp"] = "lp_hull"
      candidate_filter: Callable[[str, eqx.Module, lignax.QSpec | None], bool] | None = None
      allow_zero_sensitivity: bool = False
      weight_config: WeightPTQConfig = WeightPTQConfig()

  @dataclass(frozen=True)
  class ReconstructionConfig:
      loss: Literal["mse", "fim"] = "mse"  # loss="fim" is Experimental (docs/stability.md)
      num_steps: int = 1000
      micro_batch_size: int = 16
      scan_chunk: int = 50
      lr: float = 1e-3
      reg_weight: float = 1e-2
      fim_rank: int = 16
      activation_aware: bool = False
      non_sequential: Literal["rtn", "skip", "error"] = "skip"
      allow_empty: bool = False
      max_host_cache_bytes: int = 4 << 30
      memmap_dir: str | Path | None = None

  @dataclass(frozen=True)
  class ActivationPTQConfig:
      spec: lignax.QSpec | ActivationPlan
      mode: Literal["auto", "dynamic", "static", "learned"] = "auto"
      method: Literal["minmax", "percentile", "mse"] = "mse"
      percentile: float = 99.99
      num_candidates: int = 100
      max_histogram_channels: int = 4096
      asymmetry: AsymmetryPolicy = "auto"
      allow_conv: bool = True
      include_head: bool = False
      include_embeddings: bool = False
      include_attention_probs: bool = True
      include_qkv_inputs: bool = False
      allow_unobserved: bool = False

  def quantize_ptq[M: eqx.Module](
      model: M,
      fn: Callable[..., Any] | None = None,
      batches: Sequence[Any] | Callable[[], Iterable[Any]] | None = None,
      *,
      weights: lignax.QSpec | lignax.QuantPlan | WeightPTQConfig | MixedPrecisionConfig | None = None,
      activations: lignax.QSpec | ActivationPlan | ActivationPTQConfig | None = None,
      migration: Literal["smoothquant", "awq", "repq_ln"] | MigrationConfig | None = None,
      reconstruct: ReconstructionConfig | None = None,
      loss_fn: Callable[..., jax.Array] | None = None,
      fisher: Mapping[str, jax.Array] | eqx.Module | None = None,
      target: TargetSpec | None = None,
      tagger: Tagger | None = None,
      device: Placement = None,
      compute_dtype: DTypeLike | None = None,
      key: PRNGKeyArray | None = None,
      allow_nonconverged_deq: bool = False,
      data_axis: str | None = None,
      measure_stage_drift: bool = False,
  ) -> tuple[M, PTQPipelineReport]: ...
  ```
  - **Phase ordering and stage composition:**
    - Spec-independent migrations (`"smoothquant"`, `"repq_ln"`) execute in **Phase 1**; inside `quantize_ptq`,
      `InputStats` for Phases 2–3 are collected *after* Phase 1 `"repq_ln"` so second-order Hessians are never pushed
      across affine shifts. When `migration="awq"` is paired with `MixedPrecisionConfig`, `AWQ` defers automatically to
      **Phase 2.5** immediately after Phase 2 resolves per-layer `QSpec`s via `allocation_to_quant_plan`: when stats fit
      within `max_stats_device_bytes`, Phase 2.5 reuses the materialized `InputStatsBundle` via diagonal scaling
      $H' = D^{-1} H D^{-1}$ with zero extra calibration passes; on block-streamed runs where Phase 2 discards per-block
      `xxt` to stay within `max_stats_device_bytes`, Phase 2.5 and Phase 3 re-stream per block across replayable
      `batches`.
    - In **Phase 3**, `quantize_ptq` requires `weights` to be non-`None` whenever `reconstruct is not None` (raising
      `ValueError` if `reconstruct is not None and weights is None`). When only `weights` is set, `quantize_weights`
      quantizes all matched leaves. When both `weights` and `reconstruct` are supplied, `weights` supplies the target
      `QuantPlan` and sequential-block initialization (`method="rtn"` passes `warm_start=None` for `RTN`-initialized
      `AdaRound`/`BRECQ`/`FIMA-Q`, while `method="gptq"` / `"mse"` pre-solves block-local `QArray` leaves into
      `warm_start` while keeping float `model` for exact teacher outputs $Y_k$) and non-sequential leaves follow
      `reconstruct.non_sequential` (`"rtn"`, `"skip"`, or `"error"`); combining `reconstruct` with
      `weights.error_prop_alpha > 0`, `weights.magr = True`, or explicit `weights.bias_correction = True` raises
      `ValueError`.
  - **Preset shorthands and fail-fast batch/config guards:** Preset shorthands expand uniformly:
    `weights=QSpec|QuantPlan` -> `WeightPTQConfig(spec=weights)`, `activations=QSpec|ActivationPlan` ->
    `ActivationPTQConfig(spec=activations)`, and `migration="smoothquant"|"awq"|"repq_ln"` ->
    `MigrationConfig(method=migration)`. Passing non-default plan-filter fields (`allow_conv`, `min_in_features`,
    `include_head`, `include_embeddings`, `include_attention_probs`, `include_qkv_inputs`) or `target is not None`
    alongside a pre-built `QuantPlan` / `ActivationPlan` raises `ValueError`, as does setting
    `MixedPrecisionConfig.weight_config.spec is not None` (Phase 2 `score_sensitivity` inherits `allow_conv`,
    `min_in_features`, `include_head`, and `include_embeddings` from `MixedPrecisionConfig.weight_config`).
    `quantize_ptq` rejects single-use `Iterator` objects before Phase 0 whenever >1 pass is needed (directing callers to
    `list(batches)` or a zero-arg factory `lambda: ...`); permits `fn=None, batches=None` when only data-free stages
    (`method="rtn" | "mse"` with `bias_correction="auto"` resolving to `False`, `metric="sse"`, dynamic activations) are
    enabled; enforces exactly one non-`None` budget constraint on `MixedPrecisionConfig` (`avg_bits`, `max_bytes`, or
    `budgets`, where `budgets` accepts `"storage_bits"`, `"bytes"` converted via `lignax.allocate.budget_from_bytes`
    \[rejecting simultaneous `"bytes"` and `"storage_bits"`\], and `"weight_bitops"`, with `"lp_hull"` accepting one
    constraint and `"milp"` accepting one or two); rejects `loss="fim"` without `loss_fn`, `metric="fisher_diagonal"`
    without `loss_fn` or `fisher`, `activation_aware=True` without `activations` or `key`, and `migration="awq"` without
    weight quantization; forwards `allow_nonconverged_deq` and `max_histogram_channels` to underlying stages; and routes
    `ActivationPTQConfig.mode="auto"` from `QSpec.range` (`AbsMax`/`MinMax` -> `prepare_activations` with zero
    calibration sweep; `Fixed` -> `calibrate_activations(..., mode="static")`; `Learned` -> `mode="learned"`).
  - **Dry-run inspector (`mxq.explain_ptq` in `_pipeline.py`):** Accepts
    `(model: eqx.Module, fn: Callable[..., Any] | None = None, sample_batch: Any | None = None, *, weights: lignax.QSpec | lignax.QuantPlan | WeightPTQConfig | MixedPrecisionConfig | None = None, activations: lignax.QSpec | ActivationPlan | ActivationPTQConfig | None = None, migration: Literal["smoothquant", "awq", "repq_ln"] | MigrationConfig | None = None, target: TargetSpec | None = None, tagger: Tagger | None = None) -> PTQTopologyReport`
    (raising `ValueError` if `(fn is None) != (sample_batch is None)`; when both are `None`, returns static-only
    `shared_groups=()`, intra-module `_quant_scale_bridges()` only, syntactic `tuple[eqx.Module, ...]`
    `sequential_trunks`, `deq_paths`, `state_index_paths`, and default site counts) and returns a JSON-serializable
    `PTQTopologyReport` (`.to_dict()`, `.summary()`) listing discovered scale bridges (`"eligible"` and `"skipped"` with
    reasons), trace-time shared-input groups (when `fn` + `sample_batch` are supplied), block-streamed vs.
    windowed/DAG/`DEQBlock` partitions, and logical weight/activation site counts before running any calibration data.
  - **Structured provenance and unchanged checkpoint schema:** Every report class (`PTQPipelineReport`,
    `MigrationReport`, `StatsCollectionReport`, `WeightPTQReport`, `ReconstructionReport`, `CLoQReport`,
    `PTQTopologyReport`, `CalibrationReport`) exposes `.to_dict()` (finite JSON, converting `quantizer_health` JAX
    scalars to Python `float`/`int` and empty-case non-finite sentinels to `None`) and `.summary() -> str`, keyed by
    canonical logical paths. When `measure_stage_drift=True`,
    `PTQPipelineReport.stage_drift: Mapping[str, float] | None` records per-stage relative L2 output drift
    $\|y_{\text{stage}} - y_{\text{float}}\|_2 / \max(\|y_{\text{float}}\|_2, 10^{-8})$ on batch 0.
    `PTQPipelineReport.to_dict()` includes `"topology"` and omits `"schema_version"`, while
    `PTQPipelineReport.to_provenance_dict()` emits compact checkpoint metadata (`"schema_version": 1`, omitting
    `"topology"`) targeting open `save_model(..., provenance=...)`, keeping `config.json["quantization"]` at
    `schema_version = 1`.
  - **Stability and rollout alignment:** Experimental surfaces and the three-repository rollout sequence are specified
    in [Compatibility, Rollout, and Rollback](#compatibility-rollout-and-rollback).

## Alternatives Considered

### Alternative A: `Conv-BN` Weight Folding

- **Pros:** Standard PTQ preprocessing step for Conv-BatchNorm CNN architectures (`ResNet`, `MobileNetV1/V2`) where
  `BatchNorm` immediately follows `Conv2d` and folding eliminates batch-normalization overhead before weight
  quantization.
- **Cons:** Shipped Meristax convolutional backbones (`MobileNetV3`, `SHViT`, `AttNet`, `FasterViT`, `LowFormer`,
  `ConvNeXt`) replace `BatchNorm` with stateless `GroupNorm`, which computes per-sample group statistics and cannot fold
  into static convolution weights. The sole BatchNorm in the repository (`ReferenceBatchNorm` in
  [src/meristax/vision/models/pmd.py](../../src/meristax/vision/models/pmd.py)) sits after a residual addition rather
  than immediately after a convolution. Moreover, folding `eqx.nn.BatchNorm` removes `eqx.nn.StateIndex` leaves,
  mutating `has_state` and `model_signature` and breaking float-to-quantized checkpoint parity.
- **Reason for Rejection:** Zero shipped Meristax convolutions benefit from `Conv-BN` folding, and supporting stateful
  `BatchNorm` structural mutations introduces `model_signature` breakage with no benefit on shipped models.

### Alternative B: Global Residual-Stream Rotations (`QuaRot`, `SpinQuant`, `FlatQuant`) and Runtime Local Hadamard (`MR-GPTQ`) in Design 05

- **Pros:** Orthogonal rotations suppress heavy activation outliers at `W4A4` and `FP4` precision on decoder-only LLMs
  with uniform `RMSNorm -> Linear` residual streams.
- **Cons:** Global residual rotations fail algebraically across operations common across Meristax's five modalities
  (`vision`, `language`, `audio`, `tabular`, and `time-series`, plus `multimodal` compositions): diagonal `LayerScale`,
  2D `RoPE`, `ConvNeXt` `GRN` (`+ x` residual), `ClippableLinear`, and spatial convolutions do not commute with a global
  orthogonal matrix $Q$. Runtime local block-Hadamard transforms (`MR-GPTQ`, `Quartet`) require wrapping forward matmuls
  in runtime transform modules and custom `Q/DQ` lowering that does not exist in Design 04's ONNX surface.
- **Reason for Rejection:** Global rotations are mathematically incompatible with Meristax's multimodal building blocks
  and ONNX `Q/DQ` export; runtime local block-Hadamard compute wrappers belong to `06-low-precision-compute.md`
  alongside `QuantizedLinear`.

### Alternative C: Static Class-Level `_quant_shared_input_groups()` IoC Hook

- **Pros:** Explicit per-class declarations of sibling projections (e.g. `("q", "k", "v")` or `("w1", "w2")`) without
  running an abstract trace.
- **Cons:** Structurally unsound on dynamic call-site wiring: `CrossAttention.__call__`
  ([src/meristax/core/layers/attention.py](../../src/meristax/core/layers/attention.py)) passes `context` to `k` and
  `context if values is None else values` to `v`. In `Sam3` `GeometryBlock`, callers pass distinct `values` tensors
  (keys carry positional encodings while values do not), so a static `("k", "v")` declaration silently feeds `k`'s Gram
  matrix into `v`'s `GPTQ`/`CLoQ` solver. Static hooks also miss `ClippableLinear` siblings with distinct
  `(input_min, input_max)` buffers and require boilerplate maintenance across all six modality packages and third-party
  Equinox modules.
- **Reason for Rejection:** Trace-time `eqx.filter_make_jaxpr` (`ClosedJaxpr`) use-def analysis is conservatively sound
  across dynamic call patterns, verifies norm consumer closure, handles `ClippableLinear` clamp buffers, requires zero
  hooks on built-in or user Equinox modules for grouping or direct affine bridges, and adds one zero-compute abstract
  `ClosedJaxpr` trace.

### Alternative D: Hardcoded Per-Modality Sequential Trunk Runners

- **Pros:** Simple explicit Python loops `for block in model.blocks: x = block(x)` for well-known trunks like standard
  `VisionTransformer`.
- **Cons:** Almost no flagship Meristax trunk has a unary `block(x)` signature: `EmbeddingGemma2` passes
  `(hidden, per_layer_input, key_valid, rotary)` (`TextBlock`), `(hidden, valid, rope, rotary_factors)` (`VisionBlock`),
  and `(hidden, pos_emb, blocked_allowed)` (`AudioBlock`); `HATBlock(x, carrier_tokens)`,
  `PartialFormerBlock(x, query_attn)`, `T0Block`, `WindowedSequence`, `EoMT` (mid-trunk query injection), and `Sam3`
  `ConceptDecoder` (inter-block box refinement) all carry distinct side inputs or mutations. Hardcoding runners inside
  `meristax.quantize` violates the modality import firewall and duplicates forward logic that drifts from model
  implementations.
- **Reason for Rejection:** Generic `_BlockBoundaryProxy` streaming discovers carried vs. invariant side-input slots and
  outer-`vmap` `in_axes` automatically via one abstract trace without modality imports, while windowed full-model
  probing provides a uniform exact fallback for DAGs, inter-block mutations (`EoMT`, `ConceptDecoder`), and stateful
  models.

### Alternative E: Rewriting `lignax.QuantPlan` Glob Strings for `ActQuantized` `.layer` Paths

- **Pros:** Lets `lignax.ptq.quantize_plan` operate directly on an `ActQuantized`-wrapped model tree without detaching
  containers.
- **Cons:** Arbitrary `lignax.QuantPlan` rules combine wildcard globs, regexes, and custom predicates. String-rewriting
  `.layer` suffixes fails on partially wrapped models (where some matched projections sit inside `ActQuantized` and
  others remain bare), breaks predicate rules matching parent attributes, and leaks physical `.layer` segments into
  reports and checkpoint diagnostics, risking bijection drift with `serialization.py`.
- **Reason for Rejection:** Transient `_detach_act_quant_wrappers` / `_reattach_act_quant_wrappers` paired with
  `_canonicalize_weight_plan` (mirroring `_resolve.py:_stash_selected_projections`) guarantees uniform `.layer`-free
  logical paths across every PTQ stage and exact `ActQuantized` structural preservation.

### Alternative F: Whole-Model `process_allgather` for `InputStats.xxt` and `jax.vmap(eqx.filter_grad)` for Empirical Fisher

- **Pros:** Minimal code change extending existing 16-byte `_sync_accumulators_multihost` and computing per-example
  gradients in one vectorized JAX call.
- **Cons:** On `dinov3_vit7b16` (`40 blocks`, `dim = 4096`, `SwiGlu hidden_dim = 8192`), materializing all Hessians
  simultaneously consumes `17.5–18.8 GiB` (`37.6 GiB` dual-stream), and `process_allgather` across `P = 8` hosts
  materializes `(8, 8192, 8192)` in `float32` (`2.00 GiB`) for a single `w3` projection (`~140 GiB` total interconnect
  traffic) while double-counting over tensor-parallel shards. Likewise, `jax.vmap(eqx.filter_grad)` multiplies
  full-model gradient memory by batch size `B` (`> 200 GiB` HBM on 7B at `B >= 8`, `float32`) and caching uncompressed
  per-block output gradients for `FIMA-Q` consumes `~15.7–20.4 GiB` at `224x224` (`N = 128`, `T = 201–261`) and
  `~107–215 GiB` at `518x518` (`N = 128–256`, `T = 1374`).
- **Reason for Rejection:** Host-to-device block streaming, single-site `shard_map` `psum` over an explicit DP axis
  (with 4-element pre-sync consensus check and 16-byte `process_allgather` 64-bit counters), and checkpointed
  `micro_batch = 1` `jax.lax.scan` `float32` Fisher with Frequent-Directions rank-$r$ DPLR compression (`~10.6 MiB` on
  7B) meet the analytical `<= 8 GiB` HBM target on host-loaded block-streamed forward stages while preserving exact
  `InputStats` and diagonal-Fisher moments and approximating block-output curvature for `FIMA-Q`.

### Alternative G: Flat Keyword Arguments on `quantize_ptq` with `error_prop_alpha = 0.5` and `bias_correction = True` Defaults

- **Pros:** Single flat function call without introducing frozen config dataclasses; aggressive defaults aim for high
  low-bit accuracy out of the box.
- **Cons:** Flat keywords collide `method` across migration, weight PTQ, and activation calibration while obscuring
  `device`, `compute_dtype`, and plan filters. Defaulting to `error_prop_alpha = 0.5` doubles calibration HBM/compute
  and couples default `v3.0.0` behavior to an error-propagation path that degrades on non-sequential DAGs; defaulting
  `bias_correction = True` under symmetric `GPTQ` double-adjusts mean shift already penalized by uncentered
  $H = \frac{1}{N} X^\top X$.
- **Reason for Rejection:** Frozen stage configs (`MigrationConfig`, `WeightPTQConfig`, `MixedPrecisionConfig`,
  `ReconstructionConfig`, `ActivationPTQConfig`) with preset shorthands match `meristax.finetune`'s config-object
  pattern, eliminate argument collisions, and keep all `quantize_ptq` `Stable` defaults on `Normative` single-stream
  paths.

### Alternative H: Depending on `optax` or `auxinax` Inside `meristax` for Block Reconstruction

- **Pros:** Reuses an off-the-shelf Adam implementation (`optax.adam`) instead of maintaining an internal update helper.
- **Cons:** `meristax` currently has zero dependency on `optax` or `auxinax` (`pyproject.toml`). Adding `optax` pulls a
  large training dependency tree (`chex`, `absl-py`, `toolz`) into an inference/modeling library solely for ~25 lines of
  `float32` Adam over `v_params`; depending on `auxinax` creates a circular dependency because `auxinax` integrates with
  `meristax` downstream.
- **Reason for Rejection:** A private pure-JAX `float32` Adam + annealed-$\beta$ step inside
  `src/meristax/quantize/_adaround_math.py` preserves `meristax`'s zero-`optax` / zero-`auxinax` firewall with minimal
  maintenance surface.

### Alternative I: Placing a Stateless FP32 Adam Step Helper Inside `lignax.ptq`

- **Pros:** Centralizes all `AdaRound` mathematical primitives (`grid_brackets`, `soft_round`, `soft_round_init`, and
  the Adam step) inside `lignax.ptq`.
- **Cons:** Directly contradicts `lignax` Design 02's explicit Non-Goal against shipping iterative optimizer loops
  inside `lignax`, blurs the boundary between single-tensor math and block-level multi-leaf PyTree optimization, and
  would force `lignax` to version optimizer hyperparameters under its public API contract.
- **Reason for Rejection:** `lignax.ptq` stays free of iterative optimizer loops (holding only stateless
  `grid_brackets`, `soft_round`, `soft_round_init`, and fixed-count single-leaf `magr`), while Meristax owns the private
  multi-projection soft-rounding Adam step in `_adaround_math.py`.

### Alternative J: Silently Degrading `RepQ-ViT` to Scale-Only Migration on Bias-Free Backbones

- **Pros:** Allows callers to pass `migration="repq_ln"` to any model (`dinov3_vit7b16`, `EmbeddingGemma2`, `TabPFN`)
  without raising an error.
- **Cons:** Without biased `LayerNorm -> Linear` pairs (and without non-ONNX $\log_2$ post-Softmax grids), `RepQ-ViT`
  cannot perform its defining mean-shift reparameterization without inserting new `.bias` leaves (which breaks
  `model_signature`). Silently dropping shift folding collapses `"repq_ln"` into an undisclosed scale-only heuristic
  that duplicates `"smoothquant"` while misleading callers about which paper algorithm actually executed.
- **Reason for Rejection:** `migrate_scales` exposes two multiplicative modes applicable to both biased and bias-free
  architectures (`"smoothquant"` and algebraic-$H$ `"awq"`) plus explicit fail-fast `"repq_ln"`, which executes exact
  post-LayerNorm affine `(scale, shift)` folding on eligible biased bridges and raises `ValueError` when zero eligible
  biased bridges exist (unless `allow_empty = True`).

### Alternative K: On-Disk Persistence for Raw `InputStats.xxt` and a Pass-Through `meristax[milp]` Extra

- **Pros:** Lets users cache raw calibration Gram matrices on disk across runs and install `scipy` via `meristax[milp]`.
- **Cons:** Serializing raw `InputStats.xxt` for 7B models writes `17.5–18.8 GiB` per run—creating local disk exhaustion
  hazards—while duplicating schema/compatibility maintenance alongside
  `meristax.finetune.calibration.CalibrationArtifact`. Adding a pass-through `meristax[milp]` extra when `meristax` has
  zero `scipy` imports forces three additional Python-version matrix jobs in `.gitlab-ci.yml` for a dependency owned
  solely by `lignax`.
- **Reason for Rejection:** `InputStats` and `Histogram` stay ephemeral in-memory for `v3.0.0` (compact JSON persistence
  lives on `lignax.allocate.SensitivityTable` and `PTQPipelineReport`), and multi-budget MILP delegates directly to
  upstream `lignax[milp]` with no pass-through `meristax[milp]` extra.

## Risks & Mitigations

- **Non-zero padded-token bias on projection probes:** Because projection-level token-mask propagation is out of scope
  in Design 05 (attention `probs` retains `valid_mask=allowed`), models whose padded tokens stay non-zero after
  `LayerNorm` biases or attention blocks (`EmbeddingGemma2` `TextBlock` and `VisionBlock`) report
  `zero_row_fraction == 0.0` even under heavy padding, leaving passive zero-row warnings silent while padding biases
  `Histogram`, `InputStats`, `bias_correction`, and `repq_ln`. *Mitigation:* Callers on variable-length padded backbones
  should supply unpadded or packed calibration sequences (or trim calibration sequence lengths); both
  `CalibrationReport` and `StatsCollectionReport` surface `valid_mask_active` and `zero_row_fraction` diagnostics and
  warn when unmasked `zero_row_fraction > 0.25`.
- **Chained scale-migration precision drift and `repq_ln` shift cancellation:** Applying multiple migrations across
  shared projections in `bfloat16` can introduce overflow/underflow or degrade upstream quantization error, and pushing
  second-order `InputStats` across a large affine shift $\delta$ risks `float32` catastrophic cancellation.
  *Mitigation:* Execute bridges in deterministic two-phase topological FP32 order (`Norm -> Projection` first,
  intra-module `Projection -> Projection` second), clamp scales to `[scale_min, scale_max]` (default `[1e-3, 1e3]`),
  include upstream quantization error in `AWQ`'s objective on `Projection -> Projection` bridges, invalidate
  non-transportable `act_abs_*`/`act_min`/`act_max` stats on non-zero shifts, emit a warning and
  `shift_cancellation_warning = True` when $\|\delta\|_2 > 10\,\operatorname{std}(x)$, and collect `InputStats` *after*
  Phase 1 `"repq_ln"` inside `quantize_ptq`.
- **Non-converged `DEQBlock` fixed points under low-bit weights:** Quantizing a `DEQCell` can prevent
  `banax.solver.Picard` from converging within `max_steps` (especially during Phase 4 activation calibration), causing
  post-convergence probes to calibrate on unconverged iterates. *Mitigation:* Emit `vmap`-batched scalar convergence
  counters via `DebugEffect`, warn when `non_converged_count > 0`, raise `ValueError` when
  `non_converged_fraction > 0.10` or `~np.isfinite(max_error)` unless `allow_nonconverged_deq = True`, and force
  symmetric `error_prop_alpha = 0.0` inside cyclic `DEQCell`s.
- **`reconstruct_blocks` soft-rounding divergence or `NaN` updates:** Poorly conditioned blocks or aggressive learning
  rates can diverge or produce worse hard-snapped output MSE than pre-reconstruction weights. *Mitigation:* Keep Adam
  moments in `float32`, evaluate hard-snapped block MSE before and after optimization, and automatically roll back to
  the pre-reconstruction hard-quantized weights (`status="rolled_back"`) on any non-finite intermediate or when
  `final_hard_loss > initial_hard_loss`.
- **`memmap_dir` filesystem, symlink, and crash-cleanup hazards:** Disk-spilled boundary caches can hit symlink
  traversal, pre-existing file clobbering, RAM-backed `tmpfs` exhaustion, or orphaned multi-GiB files after interrupts.
  *Mitigation:* Reject symlinks on `memmap_dir`, check `shutil.disk_usage(memmap_dir).free` upfront (`ValueError` if
  insufficient), allocate an exclusive temporary subdirectory via
  `tempfile.mkdtemp(prefix="meristax_ptq_", dir=memmap_dir)` removed unconditionally inside `try/finally`, and emit a
  `loguru` warning if the underlying mount is `tmpfs`.
- **HBM envelope differences across streamed forward stages, device-resident `QArray`, and full-model backward:**
  Keeping all 7B unpacked 4-bit `QArray` leaves (`~6.8 GiB`) on GPU or running full-model `eqx.filter_grad`
  (`>= 32–48 GiB` on 7B) exceeds an 8 GiB device ceiling. *Mitigation:* Scope the analytical `<= 8 GiB` single-GPU 7B
  target to host-resident models streamed block-by-block onto `device=gpu` (preserving host leaf placement on output),
  pass `checkpoint=True` to `call_resolved` on non-streamed quantized `calibrate_activations`, and publish the per-phase
  HBM budget table below.

______________________________________________________________________

## Non-Functional Requirements

### Performance, Memory, and Multi-Host Budgets

- **Analytical per-phase 7B HBM budgets (`dinov3_vit7b16`, `bfloat16`, `40 blocks`, `dim = 4096`,
  `SwiGlu hidden_dim = 8192`, `N = 128`, `B = 4`, `T = 201`):**

| Execution Regime / Phase                                                          | Analytical Peak GPU HBM | Target Hardware Envelope | Notes                                                                                                                                   |
| :-------------------------------------------------------------------------------- | :---------------------- | :----------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- |
| Host-loaded block-streamed Phase 1 (`migrate_scales`), `device=gpu`               | `~0.5–1.0 GiB`          | `<= 8 GiB` target        | 1 active block (`~335 MiB` `bf16`) + 1D channel stats + micro-batch activations; `block_0` captured via zero-pass-through proxy.        |
| Host-loaded block-streamed Phase 2/3 single-stream (`GPTQ` / `score_sensitivity`) | `~1.8–2.5 GiB`          | `<= 8 GiB` target        | Active `SwiGlu.w3` (`8192x8192`) `(H, L_rev, U)` `~768 MiB` + `W_f32/Err` `~256 MiB` + block weights `~335 MiB` + XLA scratch.          |
| Host-loaded block-streamed Phase 3 dual-stream (`QEP` / `GPTAQ`), `device=gpu`    | `~2.5–3.5 GiB`          | `<= 8 GiB` target        | Adds paired `G` cross-covariance (`~256 MiB`) and float/quantized active block copies; freed via `jax.block_until_ready` per block.     |
| Host-loaded block-streamed Phase 4 (`calibrate_activations`), `device=gpu`        | `~0.5–1.0 GiB`          | `<= 8 GiB` target        | 1 active quantized block (`~175 MiB` unpacked `QArray`) + `"log_linear"` histograms; non-trunk projections run via windowed fallback.   |
| Device-resident unpacked 7B `QArray` (GPU-resident model or windowed Phase 4)     | `~7.5–10 GiB`           | `16–24 GiB` GPU          | Unpacked 4-bit `QArray` base (`~6.8 GiB`) + `call_resolved(..., checkpoint=True)` per-layer dequantization (`~0.13 GiB`) + XLA scratch. |
| Full-model `eqx.filter_grad` backward (`fisher_diagonal` or `FIMA-Q` on 7B)       | `>= 32–48 GiB`          | Multi-GPU / 48–80 GiB    | 13.4 GiB float weights + 13.4–26.8 GiB gradients + checkpoints; excluded from the `<= 8 GiB` single-GPU streaming envelope.             |

- **Bounded scratch and materialized collector budgets:**
  - `conv_chunk_bytes <= 64 MiB` caps `im2col` (`lax.conv_general_dilated_patches`) and wide-linear `lax.scan`
    contraction micro-chunks (preventing the `11.39 GiB` `float32` `Sam3` `3x3` conv spike and wide-FFN `float32` upcast
    spikes).
  - `max_stats_device_bytes = 1 GiB` (default) triggers automatic probe wave-splitting whenever standalone
    `collect_input_stats` materializes `hessian_full` across layers exceeding the budget, storing
    `lignax.ptq.InputStats` directly inside `SiteInputStats`.
  - `max_host_cache_bytes = 4 GiB` (default) bounds `_BlockBoundaryProxy` host activation caches in model compute dtype
    (`bfloat16` when inputs are `bfloat16`), materialized via `_host_array` / `np.asarray` after `jax.block_until_ready`
    so JAX device buffers are never pinned indirectly on host. Optional `memmap_dir` validation checks directory
    existence, non-symlink status, and `shutil.disk_usage(memmap_dir).free`, allocates an exclusive subdirectory cleaned
    up in `try/finally`, and warns on `tmpfs`.
  - Online Frequent-Directions rank-$r$ (`fim_rank = 16`) DPLR Fisher compression keeps `FIMA-Q` curvature state to
    `~10.6 MiB` across 40 `D = 4096` blocks on `dinov3_vit7b16` (versus `~15.7–215 GiB` for uncompressed block output
    gradients at `224x224`–`518x518`).
- **Compilation discipline:** `reconstruct_blocks` caches compiled `jax.lax.scan` (`scan_chunk = 50`) step executables
  by `(block_treedef, shape_signature, qspec_signature)` so homogeneous 40-block trunks compile once per distinct block
  signature rather than 40 times.
- **Multi-host and sharding safety:** Multi-host reduction runs a lightweight 4-element pre-sync consensus check over
  `(host_id, batches_processed, error_flag, site_shape_digest)` before entering collectives to prevent NCCL hangs.
  Per-tensor `MinMax` and `Histogram` reducers (`~18 KiB`/site; per-channel capped at `max_histogram_channels = 4096`,
  `<= 72 MiB`/site) use `process_allgather`; $O(d_{\text{in}}^2)$ `InputStats` synchronize one site at a time inside
  `shard_map(..., axis_name=data_axis)` (`lax.psum` for `float32` sums, `lax.pmax`/`lax.pmin` for extrema, and 16-byte
  `process_allgather` + exact 64-bit host integer addition for split counters), failing closed on TP-sharded contracting
  `d_in` inputs or non-addressable multi-host shards without `data_axis`.

### Validation, Determinism, and Artifact Integrity

- **Numerical precision and overflow guards:** All Gram accumulations (`preferred_element_type=jnp.float32`),
  Cholesky/triangular solves (`jax.lax.Precision.HIGHEST`), `CLoQ` whitened SVD, `bias_correction` deltas, empirical
  Fisher squares, and `_adaround_math.py` Adam updates run in `float32` and cast once to target dtype after finiteness
  and range checks. Batcher sample counters use 64-bit split-`uint32` `(lo, hi)` carries to eliminate silent 32-bit
  saturation on large vision/audio token counts.
- **Determinism and PRNG-free inference:** `reconstruct_blocks` defaults `key=None` to `jax.random.key(0)` for
  micro-batch shuffling (requiring explicit `key` when `activation_aware=True`), while `apply_cloq(..., svd="lowrank")`
  requires an explicit `key` matching `apply_loftq` (`svd="full"` is deterministic with `key=None`); quantized models
  returned by all Design 05 entry points remain PRNG-free under `inference = True`.
- **Fail-closed integrity and provenance:** Every materialized `InputStatsBundle` carries a cross-device deterministic
  associative `uint32` bit-hash `compute_model_value_digest` checked by downstream stages (`allow_stale = False`
  default). Every quantized model passes `lignax.hygiene.quantizer_health(q_model, include_qarray=True)` and
  `lignax.validate_node_integrity` before returning; temporary `_BlockBoundaryProxy`, `ActQuantized` detach, and
  soft-rounding wrappers strip inside `try/finally` blocks. Mixed-precision candidates are restricted to power-of-2
  bitwidths `{2, 4, 8, 16, 32}` (plus `None` for `"keep_float"`) matching `core._quantize._canonical_array_bytes`
  padding-bit masking.
- **Zero checkpoint schema churn:** `config.json["quantization"]` stays locked at `schema_version = 1` with its 4-key
  allowlist (`schema_version`, `weights`, `activations`, `fingerprint`), and `lignax v0.2.0` pins byte-identical
  `v0.1.x` `QSpec` / `Encoding` / `PlanManifest` `to_dict()` JSON. `PTQPipelineReport.to_provenance_dict()` writes to
  open `config.json["provenance"]`, and every report `.to_dict()` rejects `NaN`/`Inf` for finite JSON serialization.

### Compatibility, Rollout, and Rollback

- **Three-repository rollout order:**
  1. Release `lignax v0.2.0` with byte-identical `v0.1.x` `to_dict()` JSON, new public validators
     (`paths.validate_node_integrity` re-exported as `lignax.validate_node_integrity`, and
     `StaticQuantizer.validate_scale_structure`) alongside existing public
     `paths.{escape_glob_path, split_unescaped_dots, key_path_to_str}` and `spec.normalize_float_dtype_name`,
     `Normative` `asymmetric_weight_target`, and `Provisional` `magr`.
  1. Widen `auxinax`'s development dependency cap from `lignax<0.2.0` to `lignax<0.3.0` (zero runtime or API edits in
     `auxinax`).
  1. Bump `meristax` (`pyproject.toml`) to `lignax>=0.2.0,<0.3.0`, remove the temporary `[tool.uv.sources]` editable
     `lignax` path override from `pyproject.toml`, update `.gitlab-ci.yml`'s `test:minimum-dependencies` assertion from
     `lignax == "0.1.2"` to `"0.2.0"`, add a frozen `v0.1.x` quantized checkpoint load fixture in CI, and relock via
     `.devenv/profile/bin/uv lock`.
- **Stability classification:** All default `mxq.quantize_ptq` paths execute `Normative` `lignax` APIs.
  `WeightPTQConfig(magr=True)` and `ReconstructionConfig(loss="fim")` are documented under
  `## Explicitly experimental surface` in [docs/stability.md](../stability.md) (matching `implementation="cudnn"`), with
  `lignax.ptq.magr` isolated behind one internal Meristax adapter (`_apply_magr`).
- **Rollback safety:** Because `meristax v3.0.0` is unreleased, float `model_signature` is preserved, and
  `config.json["quantization"]` stays at `schema_version = 1`, reverting any Design 05 stage or falling back to Design
  03 `quantize_plan` + Design 04 `calibrate_activations(..., method="minmax")` leaves existing checkpoints, ONNX `Q/DQ`
  exports, and `FineTuneBundle` workflows unaffected.

______________________________________________________________________

## Additional Resources

- **Internal specifications and contracts:**
  - [docs/designs/SITEMAP.md](SITEMAP.md), [docs/designs/03-core-qat-and-qlora.md](03-core-qat-and-qlora.md),
    [docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md)
  - [docs/stability.md](../stability.md), [docs/testing.md](../testing.md), [docs/performance.md](../performance.md)
  - [src/meristax/EGM.md](../../src/meristax/EGM.md),
    [src/meristax/quantize/EGM.md](../../src/meristax/quantize/EGM.md),
    [src/meristax/core/layers/EGM.md](../../src/meristax/core/layers/EGM.md),
    [src/meristax/core/implicit/EGM.md](../../src/meristax/core/implicit/EGM.md)
  - Sibling `lignax` Design 02 (`docs/designs/02-calibration-and-ptq.md` in `lignax`)
- **Primary papers and reference implementations:**
  - **GPTQ:** Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR
    2023, `arXiv:2210.17323`, `IST-DASLab/gptq`).
  - **GPTAQ / QEP:** Li et al., *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration* (ICML 2025,
    `arXiv:2504.02692`); Arai & Ichikawa, *Quantization Error Propagation: Revisiting Layer-Wise Post-Training
    Quantization* (NeurIPS 2025, `arXiv:2504.09629`, `FujitsuResearch/qep`).
  - **SmoothQuant:** Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language
    Models* (ICML 2023, `arXiv:2211.10438`, `mit-han-lab/smoothquant`).
  - **AWQ:** Lin et al., *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*
    (MLSys 2024, `arXiv:2306.00978`, `mit-han-lab/llm-awq`).
  - **RepQ-ViT:** Li et al., *RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers*
    (ICCV 2023, `arXiv:2212.08254`, `zkkli/RepQ-ViT`).
  - **AdaRound / BRECQ / QDrop:** Nagel et al., *Up or Down? Adaptive Rounding for Post-Training Quantization* (ICML
    2020, `arXiv:2004.10568`, `quic/aimet`); Li et al., *BRECQ: Pushing the Limit of Post-Training Quantization by Block
    Reconstruction* (ICLR 2021, `arXiv:2102.05426`); Wei et al., *QDrop: Randomly Dropping Quantization for Extremely
    Low-Bit Post-Training Quantization* (ICLR 2022, `arXiv:2203.05740`).
  - **FIMA-Q:** Wu et al., *FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix
    Approximation* (CVPR 2025, `arXiv:2506.11543`, `ShiheWang/FIMA-Q`).
  - **MagR:** Zhang et al., *MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization* (NeurIPS 2024,
    `arXiv:2406.00800`, `AozhongZhang/MagR`).
  - **CLoQ:** Deng et al., *CLoQ: Enhancing Fine-Tuning of Quantized LLMs via Calibrated LoRA Initialization* (TMLR
    2025, `arXiv:2501.18475`).
  - **Mixed-Precision Allocation:** Dong et al., *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks*
    (NeurIPS 2020, `arXiv:1911.03852`); Yao et al., *HAWQ-V3: Dyadic Neural Network Quantization* (ICML 2021,
    `arXiv:2011.10680`, `Zhen-Dong/HAWQ`); Sinha & Zoltners, *The Multiple-Choice Knapsack Problem* (*Operations
    Research* 27(3), 1979, `DOI:10.1287/opre.27.3.503`).

## Future Improvements

- **Runtime local block-Hadamard compute (`06-low-precision-compute.md`):** Pair `QuantizedLinear` with local
  block-Hadamard `MR-GPTQ` / `Quartet` activation transforms for native `MXFP4` / `NVFP4` / `FP8` kernels once runtime
  fused matmuls land.
- **Non-power-of-2 sub-byte storage (`int3`, `int6`):** Extend `core._quantize._canonical_array_bytes` padding-bit
  masking, `serialization.py` sub-byte packing, and `score_sensitivity` bit-width filters when `lignax` adds packed
  3-bit/6-bit codecs.
- **Autoregressive KV-cache PTQ:** Add per-channel key and per-token value cache calibration once Meristax ships
  KV-cached autoregressive decoders.
- **Opt-in disk-backed `InputStats` cache:** Add an explicit versioned archive format only if multi-session offline
  Hessian reuse across repeated experiments becomes a concrete user workflow.

______________________________________________________________________

## Detailed Implementation Plan

The implementation lands in eight ordered incremental sections respecting the three-repository rollout sequence
(`../lignax` -> `../auxinax` -> `meristax`) and the acyclic `meristax.quantize` module DAG. Each section ends with an
executable exit checkpoint before starting the next section.

### 1. Upstream `lignax v0.2.0` Public Validators, PTQ Promotions, and Wire Lock (`../lignax` — Implemented Locally; PyPI Publish Pending)

#### 1. `../lignax/pyproject.toml` (Modify)

- **Type / Scope:** Sibling `lignax` package version metadata.
- **Proposed Changes & Rationale:**
  - Bump `[project].version` from `"0.1.2"` to `"0.2.0"` so downstream `auxinax` and `meristax` dependency pins and
    `lowest-direct` CI gates resolve against the new minor release.

#### 2. `../lignax/src/lignax/ptq.py` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` single-tensor PTQ math module.
- **Proposed Changes & Rationale:**
  - Promote `asymmetric_weight_target` from `Provisional` to `Normative` once reference `GPTAQ`/`QEP` numerical parity
    tests pass so Meristax `v3.0.0`'s error-propagated weight PTQ rests on a versioned upstream contract.
  - Add `Provisional` single-leaf
    `magr(weight: Array, hessian: Array | InputStats, *, alpha: float = 1e-4, num_iters: int = 200, ridge: float = 1e-4) -> Array`
    and add `"magr"` to `ptq.__all__`:
    - Validate `alpha >= 0.0`, `isinstance(num_iters, int)` with `num_iters >= 1`, `ridge >= 0.0`, and 2D `weight`.
    - Symmetrize $H_{\text{reg}} = \frac{1}{2}(H + H^\top) + \text{ridge}\cdot I$ in `float32`, run 15-step `float32`
      (`jax.lax.Precision.HIGHEST`) power iteration on $H_{\text{reg}}$ from a non-uniform deterministic unit seed
      floored by $\|H_{\text{reg}} v_{\text{top}}\|_2$ and $\max(\operatorname{diag}(H_{\text{reg}}))$ (avoiding
      zero-row-sum constant-vector nullspaces), and set $\eta = 0.95 / \max(\lambda_{\max}(H_{\text{reg}}), 10^{-8})$.
    - Run fixed-count `jax.lax.fori_loop` iterations in displacement coordinates $\Delta_t = W_t - W_0$ with telescoping
      water-filling Moreau $\ell_1$-ball projection of radius $\tau = \eta \alpha$
      ($Z_t = W_0 + \Delta_t - \eta \Delta_t H_{\text{reg}}$, $W_{t+1} = Z_t - \Pi_{\|\cdot\|_1 \le \eta\alpha}(Z_t)$)
      and transient GSPMD TP column-to-row resharding.
    - Return unmutated `weight` in `weight.dtype` if `alpha == 0.0` or any input/intermediate is non-finite.
  - Maintain zero Equinox dependency and zero optimizer state, keeping `lignax.ptq` free of iterative optimizer loops.

#### 3. `../lignax/src/lignax/paths.py` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` Tier-8 node-integrity validator alongside existing path utilities.
- **Proposed Changes & Rationale:**
  - Retain existing public `key_path_to_str`, `escape_glob_path`, and `split_unescaped_dots` in `lignax.paths.__all__`
    without adding new aliases.
  - Add public `validate_node_integrity(node: Any, *, path: str = "") -> None` at Tier 8 (which already imports all five
    `ATOMIC_NODE_TYPES`, preserving `../lignax/tests/test_export_ops.py:_IMPORT_TIERS`'s prohibition against same-tier
    imports between Tier-7 siblings `qarray.py` and `quantizer.py`) and append `"validate_node_integrity"` to
    `lignax.paths.__all__`.
  - Dispatch node integrity (`_check_integrity(path=path)`) across `QArray`, `StaticQuantizer`, `DynamicQuantizer`,
    `LearnedQuantizer`, and `FakeQuantized`, and raise `TypeError` for any non-atomic object, replacing Meristax calls
    to private `node._check_integrity()`.

#### 4. `../lignax/src/lignax/quantizer.py` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` public static-scale structure validator.
- **Proposed Changes & Rationale:**
  - Expose public classmethod
    `StaticQuantizer.validate_scale_structure(cls, encoding: Encoding, scale_shape: tuple[int, ...], zero_point: Array | None = None, global_scale: Array | None = None) -> None`
    replacing internal `lignax.quantizer._validate_static_scale_structure`.

#### 5. `../lignax/src/lignax/__init__.py` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` top-level public exports.
- **Proposed Changes & Rationale:**
  - Re-export `validate_node_integrity` (alongside `numerics`, `paths`, and `spec`) in `lignax.__all__` (Meristax reuses
    already-public `lignax.paths.key_path_to_str` and `lignax.spec.normalize_float_dtype_name` directly without
    modifying `spec.py`).

#### 6. `../lignax/tests/test_ptq.py`, `../lignax/tests/test_quantizer.py`, `../lignax/tests/test_calibrate.py`, and `../lignax/tests/test_plans_and_lifecycle.py` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` unit, parity, and wire-regression test suites.
- **Proposed Changes & Rationale:**
  - Add reference `GPTAQ`/`QEP` parity and `float32` output tests gating `asymmetric_weight_target` promotion and Zhang
    et al. (NeurIPS 2024) `magr` $\ell_\infty$-reduction, KKT optimality, centered-feature nullspace stability, and
    `alpha == 0.0` / non-finite fallback tests in `test_ptq.py`.
  - Add public validator coverage (`validate_node_integrity` across all five `ATOMIC_NODE_TYPES` plus `TypeError` on
    non-atomic inputs in `test_plans_and_lifecycle.py`, `StaticQuantizer.validate_scale_structure` in
    `test_quantizer.py`) and a regression test in `test_calibrate.py` verifying `CalibratedParams.to_static_quantizer`
    normalizes `spec.range = lignax.fixed`.
  - Add a frozen `v0.1.2` `QSpec` / `Encoding` / `RangeEstimator` / `PlanManifest` `to_dict()` byte-identity regression
    fixture (`tests/data/v0_1_wire_reference.json`) and test in `test_plans_and_lifecycle.py` so Meristax
    `config.json["quantization"]["fingerprint"]` hashes stay invariant across the `lignax` upgrade.

#### 7. `../lignax/src/lignax/EGM.md` and `../lignax/docs/designs/02-calibration-and-ptq.md` (Modify)

- **Type / Scope:** Sibling `lignax v0.2.0` directory contract and design specification.
- **Proposed Changes & Rationale:**
  - Synchronize `Normative` `asymmetric_weight_target`, `Provisional` `magr`, public validators
    (`validate_node_integrity`, `StaticQuantizer.validate_scale_structure`), and `v0.1.x` `to_dict()` wire guarantees
    while keeping `lignax.ptq` free of iterative optimizer loops.

#### Section 1 Exit Checkpoint

- In `../lignax`:
  - `devenv shell -- uv run pytest -q`
  - `devenv shell -- uv run ruff check src tests`
  - `devenv shell -- uv run ruff format --check src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md docs src tests`
  - Build and publish `lignax v0.2.0` (so downstream Sections 2 and 3 can lock against the published wheel and pass
    `--no-sources` / `--resolution lowest-direct` gates).

### 2. Companion `auxinax` Dependency Cap Widening (`../auxinax`)

#### 8. `../auxinax/pyproject.toml` and `../auxinax/uv.lock` (Modify)

- **Type / Scope:** Sibling `auxinax v3.0.0` dependency constraint and lockfile.
- **Proposed Changes & Rationale:**
  - Widen `[dependency-groups].dev` (and the commented `[project.optional-dependencies].lignax` template) from
    `lignax>=0.1.2,<0.2.0` to `lignax>=0.1.2,<0.3.0` and relock after `lignax v0.2.0` publishes so combined
    `meristax + auxinax + lignax` environments resolve without conflict. Zero changes under `../auxinax/src/`.

#### Section 2 Exit Checkpoint

- In `../auxinax`:
  - `.devenv/profile/bin/uv lock`
  - `devenv shell -- uv run pytest -q`

### 3. Meristax Frozen Wire Fixture Capture, `lignax v0.2.0` Upgrade, Canonical `_paths.py`, and `_configs.py`

#### 9. `tests/data/quantized_checkpoint_v0_1_reference.json` (Create), [tests/data/README.md](../../tests/data/README.md) (Modify), and [tests/quantize/test_quantized_checkpoints.py](../../tests/quantize/test_quantized_checkpoints.py) (Modify)

- **Type / Scope:** Frozen `lignax==0.1.2` packed quantized checkpoint wire-compatibility fixture and load test
  (captured **before** upgrading `pyproject.toml` to `lignax>=0.2.0`).
- **Proposed Changes & Rationale:**
  - Generate and commit `tests/data/quantized_checkpoint_v0_1_reference.json` (following
    `tests/data/loftq_peft_reference.json`, keeping top-level `tests/data/*.npz` untouched for
    `models/validate_references.py`) using pinned fixture inputs:
    - Model: `_TinyMLP(in_dim=32, hidden_dim=32, out_dim=10, key=jr.key(0))` wrapped with `ActQuantized`.
    - Weight spec: `lignax.presets.w4_per_channel`; activation spec: `lignax.presets.a8_static_per_tensor`; 2
      calibration batches `jr.normal(jr.key(1), (2, 4, 32))`.
    - Payload: `metadata` (`lignax_version: "0.1.2"`), exact `config_json` (`config.json["quantization"]`
      `schema_version = 1` + `fingerprint`), base64-encoded `model.safetensors`, and expected dequantized outputs.
  - Document the fixture schema and an isolated regeneration command
    (`uv run --isolated --no-project --with "lignax==0.1.2" ...`) in `tests/data/README.md`.
  - Assert byte-identical `fingerprint` and `load_weights` numerical parity in `test_quantized_checkpoints.py`.

#### 10. [pyproject.toml](../../pyproject.toml), `uv.lock`, and [.gitlab-ci.yml](../../.gitlab-ci.yml) (Modify)

- **Type / Scope:** Meristax packaging metadata, lockfile, and CI lowest-dependency gate.
- **Proposed Changes & Rationale:**
  - Bump `[project.dependencies]` from `"lignax>=0.1.2,<0.2.0"` to `"lignax>=0.2.0,<0.3.0"` while adding zero
    dependencies on `optax`, `auxinax`, or `scipy` and omitting any pass-through `meristax[milp]` extra.
  - Delete the temporary `[tool.uv.sources]` `lignax = { path = "../lignax", editable = true }` override in
    `pyproject.toml` before relocking via `.devenv/profile/bin/uv lock`.
  - Update `.gitlab-ci.yml`'s `test:minimum-dependencies` assertion from `m.version("lignax") == "0.1.2"` to `"0.2.0"`.

#### 11. [src/meristax/core/\_quantize.py](../../src/meristax/core/_quantize.py), [src/meristax/serialization.py](../../src/meristax/serialization.py), [src/meristax/quantize/\_fixed.py](../../src/meristax/quantize/_fixed.py), [src/meristax/quantize/\_plan.py](../../src/meristax/quantize/_plan.py), [src/meristax/quantize/\_resolve.py](../../src/meristax/quantize/_resolve.py), and [src/meristax/quantize/\_loftq.py](../../src/meristax/quantize/_loftq.py) (Modify)

- **Type / Scope:** Core quantization predicates, checkpoint serialization, and planning/resolution/LoftQ internals.
- **Proposed Changes & Rationale:**
  - Extend `meristax.core._quantize.strip_act_quant_layer_path` to also strip `.layer` immediately beneath
    `_ResolvedLayer` (`is_resolution_wrapper(node)`).
  - Replace private/internal `lignax` calls with public `lignax v0.2.0` APIs:
    - `node._check_integrity(...)` -> `lignax.validate_node_integrity(node, path=...)` across `core/_quantize.py`,
      `quantize/_fixed.py`, and `serialization.py`.
    - `lignax.quantizer._validate_static_scale_structure` -> `lignax.StaticQuantizer.validate_scale_structure` in
      `serialization.py`.
    - `lignax.errors.format_key_path` -> existing `lignax.paths.key_path_to_str` across `core/_quantize.py`,
      `_resolve.py`, and `_plan.py`, and remove the unused `import lignax.errors` in `_loftq.py:15`.
    - Replace local `_plan.py:_escape_lignax_path` (removing its `split_unescaped_dots` call at `_plan.py:120` and
      unused `import glob` at `_plan.py:6`) with `lignax.paths.escape_glob_path`.
  - Preserve `config.json["quantization"]` `schema_version = 1` and pure-float lazy-`lignax` import isolation.

#### 12. `src/meristax/quantize/_paths.py` (Create)

- **Type / Scope:** Internal path reconciliation, `ActQuantized` wrapper detachment, and model-value digesting.
- **Proposed Changes & Rationale:**
  - Centralize canonical logical-vs.-physical `.layer` path normalization across all PTQ stages and reports.
  - Implement `_detach_act_quant_wrappers(model)`, `_reattach_act_quant_wrappers(stripped_model, stash)`, and
    `_canonicalize_weight_plan(model, stripped_model, plan) -> lignax.QuantPlan`:
    - Evaluate `plan` against `stripped_model` and (whenever `ActQuantized` or `_ResolvedLayer` wrappers were detached)
      against wrapped `model`, normalizing wrapped physical paths via `strip_act_quant_layer_path`.
    - Raise `ValueError` if both match the same logical leaf with conflicting `QSpec`s, and emit canonical exact-path
      rules via `lignax.paths.escape_glob_path` so plans built either before or after `prepare_activations` match all
      targeted leaves on `stripped_model`.
  - Implement `compute_model_value_digest(model) -> str` with zero `meristax.finetune` import:
    - Canonicalize `-0.0 -> +0.0` and all `NaN` bit patterns to canonical quiet `NaN`, mask sub-byte padding bits
      matching `_canonical_array_bytes`, and unwrap typed PRNG keys via `jax.random.key_data` if encountered.
    - Convert each leaf per exact bitwidth to `uint32` words: `bool_` via `x.astype(jnp.uint32)`, 2-bit (`int2`,
      `uint2`) via `jax.lax.bitcast_convert_type(x, jnp.uint2).astype(jnp.uint32)`, 4-bit (`int4`, `uint4`,
      `float4_e2m1fn`) via `jax.lax.bitcast_convert_type(x, jnp.uint4).astype(jnp.uint32)`, 8-bit (`int8`, `uint8`,
      `float8_*` including `float8_e8m0fnu`) via `jnp.uint8` -> `jnp.uint32`, 16-bit (including `bfloat16`) via
      `jnp.uint16` -> `jnp.uint32`, 32-bit via `jnp.uint32`, and 64-bit via
      `jax.lax.bitcast_convert_type(x, jnp.uint32).reshape(-1)`.
    - Apply the pinned 3-op SplitMix32 `uint32` finalizer
      (`x = v + idx * 0x9E3779B9; x ^= x >> 16; x *= 0x85EBCA6B; x ^= x >> 13; x *= 0xC2B2AE35; x ^= x >> 16`), reduce
      exact associative `(u32_sum, u32_xor)`, and transfer 8 bytes/leaf (`< 100 KiB` D2H on 7B) in one batched
      `jax.device_get`.

#### 13. `src/meristax/quantize/_configs.py` (Create)

- **Type / Scope:** Frozen PTQ stage configuration dataclasses (`QBASE` layer in the §1 DAG, created before Sections 5–7
  consume them).
- **Proposed Changes & Rationale:**
  - Define frozen `MigrationConfig`, `WeightPTQConfig`, `MixedPrecisionConfig`, `ReconstructionConfig`, and
    `ActivationPTQConfig` (including `max_histogram_channels: int = 4096`):
    - `MixedPrecisionConfig` accepts `budgets: Mapping[str, float] | None`, maps `"bytes"` via
      `lignax.allocate.budget_from_bytes` into `"storage_bits"` (rejecting simultaneous `"bytes"` and `"storage_bits"`),
      forwards `"storage_bits"` / `"weight_bitops"`, and rejects `weight_config.spec is not None` with `ValueError`.
    - Validate parameter bounds eagerly in `__post_init__` (`percentile` in `(50.0, 100.0]`,
      `max_histogram_channels >= 1`, `error_prop_alpha > 0` requiring `method == "gptq"`, `percdamp > 0`).

#### Section 3 Exit Checkpoint

- `devenv shell -- uv run pytest tests/quantize -n 0 -q`
- `devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -n 0 -q`
- `devenv shell -- uv run ruff check src tests && devenv shell -- uv run ty check src`
- `devenv shell -- uv run --isolated --no-dev --resolution lowest-direct python -c 'import importlib.metadata as m; assert m.version("lignax") == "0.2.0"'`

### 4. Collector Runtime, Intra-Module Scale-Bridge Descriptors, and `ClosedJaxpr` Topology

#### 14. `src/meristax/quantize/_collector_rt.py` (Create)

- **Type / Scope:** Shared public-API `DebugEffect` collector runtime, `DEQBlock` wrapper, preflight validator, and
  multi-host synchronization.
- **Proposed Changes & Rationale:**
  - Factor out `_make_reduce_primitive` with 64-bit split-`uint32` `(lo, hi)` `vmap` batcher carries composing across
    nested `vmap`s (`WindowedSequence`, `TabPFN`, `Sam3`) without `jax._src` imports.
  - Implement `_DEQConvergedProbeWrapper` (solving `DEQBlock` probe-free, then executing one probed `cell.prepare` plus
    one probed `cell(z_star, x_ctx)`) and frozen dataclass:
    ```python
    @dataclass(frozen=True)
    class DEQConvergenceStats:
        total_examples: int
        non_converged_count: int
        mean_depth: float
        max_depth: int
        max_residual_error: float
        non_converged_fraction: float
    ```
    - Emit a `loguru` warning when `non_converged_count > 0`, and raise `ValueError` when
      `non_converged_fraction > 0.10` or `~np.isfinite(max_residual_error)` unless `allow_nonconverged_deq=True`.
  - Implement `_validate_probe_preconditions(..., require_replayable: bool = False)`:
    - Reject `implementation == "cudnn"`, active `Dropout`/`DropPath`/`DropPathAdd`, unfinalized `GenericGhostModule` /
      `GhostBottleneck`, and packed `QArray` leaves when `require_unpacked_qarray=True`.
    - Gate replayable-`batches` validation behind `require_replayable=True` (enabled for multi-wave
      `collect_input_stats`, block-streaming, `reconstruct_blocks`, and multi-pass `quantize_ptq`; disabled on
      single-pass `calibrate_activations(..., device=None)` so single-use `Iterable` streams remain supported).
    - Log preflight host/HBM estimates and probe counts (`eqx.nn.StateIndex` routing lives in `_topology.py`).
  - Implement multi-host and multi-device synchronization:
    - Run 4-element consensus `process_allgather` over `(host_id, batches_processed, error_flag, site_shape_digest)`.
    - Gather `MinMax` / `Histogram` (`max_histogram_channels = 4096`) via `process_allgather`.
    - Reduce `InputStats` via single-site `jax.experimental.shard_map.shard_map(..., axis_name=data_axis)` (`lax.psum`
      for `float32` sums, `lax.pmax`/`lax.pmin` for extrema, and 16-byte `process_allgather` + exact 64-bit host integer
      addition for split `uint32` counters—never `lax.psum` on `uint32` halves).
    - Fail closed with `ValueError` on contracting `d_in` row-parallel TP sharding or non-addressable multi-host shards
      with `data_axis=None`.

#### 15. [src/meristax/core/layers/attention.py](../../src/meristax/core/layers/attention.py) and [src/meristax/core/layers/ffn.py](../../src/meristax/core/layers/ffn.py) (Modify)

- **Type / Scope:** Core `lignax`-free intra-module multiplicative scale-bridge descriptors.
- **Proposed Changes & Rationale:**
  - Add zero-field, zero-import
    `_quant_scale_bridges(self) -> tuple[tuple[Literal["multiplicative"], str, tuple[str, ...], tuple[int, int] | None], ...]`
    methods on:
    - `Attention`: `("multiplicative", "qkv", ("proj",), (2 * D, 3 * D))` gated on `act_quant` having no active `v` or
      `probs` quantizer.
    - `CrossAttention`: `("multiplicative", "v", ("proj",), None)` gated on `act_quant` having no active `v` or `probs`
      quantizer.
    - `SwiGlu`: `("multiplicative", "w2", ("w3",), None)` and `SwiGluFused`:
      `("multiplicative", "w12", ("w3",), (H, 2 * H))`.
  - Keep `model_signature` byte-identical; `mamba.py`, `AttentionBlock`, and `Mlp` require no hooks because
    `ClosedJaxpr` discovers direct `Norm -> Projection` bridges directly.

#### 16. [src/meristax/vision/layers/attention.py](../../src/meristax/vision/layers/attention.py) and [src/meristax/vision/models/pmd.py](../../src/meristax/vision/models/pmd.py) (Modify)

- **Type / Scope:** Vision zero-field masked-bias and `PMDAttention` scale-bridge override descriptors.
- **Proposed Changes & Rationale:**
  - Add `_quant_masked_bias_slices(self) -> tuple[tuple[str, int, int], ...]` on `MaskedKeyAttention` returning
    `(("qkv", self.dim, 2 * self.dim),)` so `"repq_ln"` skips downstreams with masked bias slices and `bias_correction`
    zeroes the key slice without `meristax.quantize` importing `meristax.vision`.
  - Override `_quant_scale_bridges(self) -> tuple[()]` on `PMDAttention` returning `()` so inherited `Attention`
    `qkv[2*D : 3*D] -> proj` scaling never leaves external `self.value_bias` unscaled (direct `Norm -> qkv` bridges
    remain discovered by `ClosedJaxpr`).

#### 17. [src/meristax/multimodal/models/embeddinggemma2/text.py](../../src/meristax/multimodal/models/embeddinggemma2/text.py) and [src/meristax/multimodal/models/embeddinggemma2/vision.py](../../src/meristax/multimodal/models/embeddinggemma2/vision.py) (Modify)

- **Type / Scope:** Multimodal zero-field intra-module multiplicative FFN descriptors.
- **Proposed Changes & Rationale:**
  - Add `_quant_scale_bridges(self)` returning `(("multiplicative", "up", ("down",), None),)` on `TextMLP` and
    `VisionMLP`. `TextAttention` and `VisionAttention` define no `_quant_scale_bridges()` because unscaled `self.v_norm`
    sits unconditionally on `v`, and `TextBlock` / `VisionBlock` require no hooks because `ClosedJaxpr` discovers their
    direct `Norm -> Projection` bridges.

#### 18. `src/meristax/quantize/_topology.py` (Create)

- **Type / Scope:** `ClosedJaxpr` dataflow grouping, consumer-closure bridge discovery, `_BlockBoundaryProxy` streaming,
  `BridgeMigrationEntry`, and `PTQTopologyReport`.
- **Proposed Changes & Rationale:**
  - Build a zero-compute abstract `eqx.filter_make_jaxpr` (`ClosedJaxpr`) use-def DAG analyzer with identity marker
    primitives around norms and targeted projections:
    - Discover shared-input sibling groups (including `ClippableLinear` equal-clamp checks and
      `CrossAttention(values != context)` separation) and direct `Norm -> Projection` affine bridges with sound consumer
      closure (excluding `GRN`, `Lateral.norm`, terminal readout norms, and marking `Mamba2Mixer`'s
      `LayerNorm(y) * z -> out_proj` as `allow_shift=False`).
    - Combine `ClosedJaxpr` direct bridges with intra-module `_quant_scale_bridges()` descriptors using the norm adapter
      table: `eqx.nn.LayerNorm` / `LayerNorm2d` / `eqx.nn.RMSNorm` -> `("weight", "bias")` (skipping bias updates when
      `.bias is None`), `RMSNorm2d` / `SimpleNorm` / `SimpleNorm2d` -> `("weight", None)`, `RMSNormGated` ->
      `("w", None)`, `eqx.nn.GroupNorm(groups == channels)` -> `("weight", "bias")`, and `eqx.nn.Linear` ->
      `("weight", "bias")`.
  - Implement generic `_BlockBoundaryProxy`:
    - Route `eqx.nn.StateIndex` models, `vmap_depth >= 2` (`WindowedSequence`, `TabPFN`), multi-branch DAGs, and
      inter-block mutations (`EoMT`, `ConceptDecoder`) to windowed full-model probing.
    - Capture `block_0`'s `(args, kwargs)` via `DebugEffect` during one initial `fn(proxy_model, *batch)` pass where
      `block_0..block_{L-1}` short-circuit via zero-compute shape/dtype-matched pass-throughs, storing NumPy-detached
      compute-dtype caches (`_host_array` / `np.asarray` after `jax.block_until_ready`, capped at
      `max_host_cache_bytes = 4 GiB`).
    - Stage active blocks transiently onto `device: Placement = None` and preserve the input model's per-leaf
      device/sharding placement on output.
    - Validate optional `memmap_dir` portably: existing non-symlink directory (`is_dir()` and not `is_symlink()`),
      `shutil.disk_usage(memmap_dir).free` capacity check (`ValueError` if insufficient), exclusive temporary
      subdirectory via `tempfile.mkdtemp(prefix="meristax_ptq_", dir=memmap_dir)` removed unconditionally in
      `try/finally`, and Linux `/proc/mounts` `tmpfs` inspection emitting a `loguru` warning (no-op fallback on
      non-Linux).
  - Define frozen `BridgeMigrationEntry` (imported one-way by `_migrate.py`, eliminating any import cycle) and
    `PTQTopologyReport`, both supporting finite-JSON `.to_dict()` (rejecting `NaN`/`Inf` via `allow_nan=False`) and
    `.summary() -> str`:
    ```python
    @dataclass(frozen=True)
    class BridgeMigrationEntry:
        upstream_path: str
        downstream_paths: tuple[str, ...]
        physical_path: str | None
        kind: Literal["affine", "multiplicative"]
        status: Literal["eligible", "migrated", "skipped"]
        skip_reason: str | None
        scale_min: float | None = None
        scale_max: float | None = None
        scale_p99: float | None = None
        num_clamped_channels: int = 0
        shift_folded: bool = False
        shift_cancellation_warning: bool = False

    @dataclass(frozen=True)
    class PTQTopologyReport:
        shared_groups: tuple[tuple[str, ...], ...]
        bridges: tuple[BridgeMigrationEntry, ...]
        sequential_trunks: tuple[tuple[str, ...], ...]
        windowed_paths: tuple[str, ...]
        deq_paths: tuple[str, ...]
        state_index_paths: tuple[str, ...]
        weight_site_count: int
        activation_site_count: int
    ```
    Dry-run `"eligible"` and `"skipped"` entries retain default metric fields (`scale_min=None`, `scale_max=None`,
    `scale_p99=None`, `num_clamped_channels=0`, `shift_folded=False`, `shift_cancellation_warning=False`, with
    `skip_reason=None` for `"eligible"`). (`explain_ptq` lives in `_pipeline.py` and delegates analysis to
    `_topology.py`.)

#### Section 4 Exit Checkpoint

- `devenv shell -- uv run pytest tests/test_registry.py tests/quantize/test_calibration.py -n 0 -q`
- `devenv shell -- uv run ruff check src tests && devenv shell -- uv run ty check src`
- `devenv shell -- uv run python -c 'import meristax.quantize._collector_rt, meristax.quantize._topology'`

### 5. Activation Calibration, Ephemeral `InputStats`, and Scale Migration

#### 19. [src/meristax/quantize/\_calibrate.py](../../src/meristax/quantize/_calibrate.py) (Modify)

- **Type / Scope:** Multi-method activation calibration and ephemeral streaming `InputStats` collection (consuming
  `_collector_rt.py` and `_topology.py`).
- **Proposed Changes & Rationale:**
  - Widen `type CalibrationMethod = Literal["minmax", "percentile", "mse"]` and refactor `calibrate_activations` onto
    `_collector_rt.py` + `_topology.py` with exact signature:
    `calibrate_activations(model, plan, fn, batches, *, mode="static", method="minmax", percentile=99.99, num_candidates=100, max_histogram_channels=4096, allow_unobserved=False, allow_nonconverged_deq=False, device=None, data_axis=None) -> tuple[M, CalibrationReport]`.
    - Use single-pass `lignax.calibrate.Histogram(layout="log_linear")`, validate `50.0 < percentile <= 100.0` and
      `max_histogram_channels >= 1`, delegate to `lignax.calibrate.{minmax, percentile, mse}` and
      `CalibratedParams.{to_static_quantizer, to_learned_quantizer}`, and retire `_compute_eps_clamped`.
    - Preserve `dataclasses.replace(site.spec, range=lignax.Learned(init="absmax" if symmetric else "minmax"))`
      normalization under `mode="learned"` whenever `not isinstance(site.spec.range, lignax.Learned)` before calling
      `CalibratedParams.to_learned_quantizer`.
    - Pass `call_resolved(..., checkpoint=True)` on non-streamed `QArray` paths.
    - Extend `SiteCalibrationStats` and `CalibrationReport` while preserving existing `minmax` `.to_dict()` keys:
      ```python
      @dataclass(frozen=True)
      class SiteCalibrationStats:
          # existing Design 04 fields preserved in order ...
          clip_min: float | list[float] | None = None
          clip_max: float | list[float] | None = None
          clipping_fraction: float | None = None
          valid_mask_active: bool = False
          zero_row_fraction: float | None = None
          physical_path: str | None = None

      @dataclass(frozen=True)
      class CalibrationReport:
          # existing Design 04 fields preserved ...
          deq_stats: Mapping[str, DEQConvergenceStats] = field(default_factory=dict)
      ```
      Under `observed=False`, numeric additions are `None` and `valid_mask_active=False`; under `method="minmax"`,
      `clip_min=min_val`, `clip_max=max_val`, and `clipping_fraction=0.0`. Serialize `"deq_stats"` in finite-JSON
      `CalibrationReport.to_dict()` (`allow_nan=False`) and expose `.summary() -> str`.
  - Implement
    `collect_input_stats(model, fn, batches, *, plan=None, stats=("hessian_full",), max_stats_device_bytes=1 << 30, conv_chunk_bytes=64 << 20, allow_unobserved=False, allow_nonconverged_deq=False, device=None, data_axis=None) -> InputStatsBundle`
    and frozen dataclasses (`StatsCollectionReport` exposing finite-JSON `.to_dict()` and `.summary() -> str`):
    ```python
    @dataclass(frozen=True)
    class SiteInputStats:
        input_stats: lignax.ptq.InputStats | None
        hessian_diag: jax.Array | None
        act_abs_max: jax.Array | None
        act_min: jax.Array | None
        act_max: jax.Array | None
        act_abs_mean_valid: bool = True

    @dataclass(frozen=True)
    class SiteStatsReport:
        logical_path: str
        physical_path: str | None
        sample_count: int
        nonfinite_count: int
        valid_mask_active: bool
        zero_row_fraction: float
        skip_reason: str | None
        macs_per_example: float | None = None
        shift_cancellation_warning: bool = False

    @dataclass(frozen=True)
    class StatsCollectionReport:
        sites: Mapping[str, SiteStatsReport]
        deq_stats: Mapping[str, DEQConvergenceStats]
        num_waves: int

    @dataclass(frozen=True)
    class InputStatsBundle:
        model_digest: str
        stats_requested: frozenset[str]
        shared_groups: tuple[tuple[str, ...], ...]
        sites: Mapping[str, SiteInputStats]
        deq_stats: Mapping[str, DEQConvergenceStats]
        report: StatsCollectionReport
    ```
    - Populate `SiteStatsReport.macs_per_example` from observed per-example token/spatial shapes
      ($T_\ell \cdot d_{\text{in}} \cdot d_{\text{out}}$ for `Linear`,
      $|\text{spatial}_{\text{out}}| \cdot C_{\text{out}} \cdot (C_{\text{in}} / g) \cdot \prod k$ for `Conv`).
    - Wire `_topology.py` `shared_groups` and `_BlockBoundaryProxy` streaming, store `lignax.ptq.InputStats` directly on
      `SiteInputStats.input_stats`, and split waves at `max_stats_device_bytes = 1 GiB`.
    - Use the channel-trailing `jnp.moveaxis(x, -len(spatial) - 1, -1)` fast path for `1x1` stride-1 unpadded
      `groups == 1` `Conv`, tile `k > 1` or padded/strided conv patches (`lax.conv_general_dilated_patches`) and
      wide-linear contractions inside `<= 64 MiB` `jax.lax.scan` micro-chunks (`preferred_element_type=jnp.float32`),
      skip `groups > 1` convs with `skip_reason="grouped_conv"`, reject `padding_mode != "ZEROS"` from
      `conv_general_dilated_patches`, and unwrap `_act_quant_target_attr` (`ClippableLinear`).

#### 20. `src/meristax/quantize/_migrate.py` (Create)

- **Type / Scope:** Cross-layer affine scale migration and algebraic `InputStats` pushforward.
- **Proposed Changes & Rationale:**
  - Import `BridgeMigrationEntry` one-way from `_topology.py` and define frozen `MigrationReport` (exposing finite-JSON
    `.to_dict()` and `.summary() -> str`):
    ```python
    @dataclass(frozen=True)
    class MigrationReport:
        method: str
        bridges: tuple[BridgeMigrationEntry, ...]
        model_digest_before: str
        model_digest_after: str
    ```
  - Implement `migrate_scales`:
    - Execute direct `Norm -> Projection` bridges first in forward topological FP32 order and intra-module
      `Projection -> Projection` multiplicative bridges second, broadcasting N-D `Conv` scales to
      `(1, C_in, *([1] * len(spatial)))` and folding affine shifts via
      `jnp.einsum("oi...,i->o", w_f32.sum(axis=spatial_axes), r_2).reshape(bias.shape)`.
    - Implement `"smoothquant"`, algebraic-$H$ `"awq"` (1D $\gamma$-grid over `InputStats.hessian()` via
      `lignax.calibrate.estimate_scales`, checking `site.act_abs_mean_valid` and raising `ValueError` when `False`,
      adding weighted upstream quantization error on targeted `Projection -> Projection` bridges, and skipping
      fused-slice upstreams under `Tensor()` granularity), and fail-fast `"repq_ln"` (biased `LayerNorm -> Projection`
      bridges with `allow_shift=True`, excluding downstreams with `_quant_masked_bias_slices` and padded `k > 1` `Conv`,
      raising `ValueError` when 0 bridges qualify unless `allow_empty=True`).
  - Implement public `Stable` `transport_input_stats` with exact typed signature:
    ```python
    def transport_input_stats(
        stats: InputStatsBundle,
        transforms: Mapping[str, tuple[jax.Array, jax.Array | None]],
        *,
        new_model_digest: str,
        expected_model_digest: str | None = None,
        allow_stale: bool = False,
    ) -> InputStatsBundle: ...
    ```
    - Map canonical `logical_path -> (scale, shift)` (`scale` positive finite `float32[d_in]`, optional `shift`
      `float32[d_in]` or `None` for $x' = D^{-1}(x - \delta)$), validating `expected_model_digest == stats.model_digest`
      when `expected_model_digest is not None and not allow_stale` (`ValueError` otherwise) and rejecting shape
      mismatches or non-positive/non-finite scales.
    - When $\delta \neq 0$, keep `InputStats.act_abs_sum` as a finite `jnp.zeros_like(...)` array, set
      `SiteInputStats.act_abs_mean_valid = False`, set `act_abs_max = act_min = act_max = None`, log a `loguru` warning,
      set `SiteStatsReport.shift_cancellation_warning = True` when $\|\delta\|_2 > 10\,\operatorname{std}(x)$, and stamp
      `new_model_digest` on the returned `InputStatsBundle`.

#### 21. [tests/quantize/test_calibration.py](../../tests/quantize/test_calibration.py) (Modify), `tests/quantize/test_input_stats.py` (Create), and `tests/quantize/test_topology_and_migration.py` (Create)

- **Type / Scope:** Unit, edge-case, multi-device, and inline mathematical reference-equation tests for calibration,
  `InputStats`, `ClosedJaxpr` topology, and scale migration.
- **Proposed Changes & Rationale:**
  - Update `test_calibration.py`:
    - Migrate white-box assertions from retired `_saturating_u32_*` to 64-bit split-`uint32` carry helpers past
      $2^{32}$, relocate `_SiteAccumulator` / `_CalibrationProbe` / `_sync_accumulators_multihost` mocks (updating the
      mock `process_allgather` sequence for the 4-element consensus gather and 1 converged `DEQBlock` callback) to
      `_collector_rt.py`, and extend `test_calibrate_module_has_zero_jax_src_imports` to AST-check both
      `_collector_rt.py` and `_calibrate.py`.
    - Add coverage for `"percentile"` / `"mse"` single-pass `"log_linear"` histograms, `percentile` `(50, 100]`
      validation, `max_histogram_channels` overflow `ValueError`, `mode="learned"` `Learned(init=...)` normalization,
      `range = lignax.fixed` normalization, `valid_mask_active` / `zero_row_fraction` warnings, `deq_stats` /
      `.summary()`, and `minmax` `CalibrationReport.to_dict()` compatibility.
  - Create `test_input_stats.py`:
    - Cover `Linear`, channel-trailing `1x1` `jnp.moveaxis` `Conv` parity vs. dense `Conv`, `k > 1` or padded/strided
      `Conv1d`/`Conv2d`/`Conv3d` (`<= 64 MiB` tiled `im2col` parity vs. dense `fold_weight_2d`), `groups > 1`
      (`skip_reason="grouped_conv"`), non-`ZEROS` `padding_mode`, `macs_per_example` population, nested `vmap`
      (`WindowedSequence`, `TabPFN`, `Sam3`), `_DEQConvergedProbeWrapper` (`non_converged_fraction > 0.10` `ValueError`
      \+ `allow_nonconverged_deq=True`), `ClippableLinear` unwrap, `max_stats_device_bytes` wave-splitting, 4-CPU
      `XLA_FLAGS` DP `shard_map` parity, and monkeypatched multi-host consensus-mismatch rejection.
  - Create `test_topology_and_migration.py`:
    - Cover `ClosedJaxpr` shared-input grouping and direct `Norm -> Projection` discovery (`SwiGlu`, `TextAttention`,
      `Sam3` `GeometryBlock` `CrossAttention(values != context)`, distinct `ClippableLinear` clamps, `Mamba2Mixer`
      `allow_shift=False`, `eqx.nn.RMSNorm(use_bias=True)` bias scaling, `PMDAttention` `value_bias` preservation via
      `_quant_scale_bridges() == ()`, `PrefixAttention` `peft_wrapped` skip, consumer-closure exclusions).
    - Cover portable `memmap_dir` validation (symlink rejection, `shutil.disk_usage(memmap_dir).free` insufficiency
      `ValueError`, `tmpfs` `loguru` warning, `try/finally` temp-subdir cleanup).
    - Verify FP32 unquantized output equivalence (`rtol=1e-5`, `atol=1e-5`) before vs. after `"smoothquant"` and
      `"repq_ln"`, inline reference-equation parity for SmoothQuant (Xiao et al.), AWQ (Lin et al., including upstream
      error, `Tensor()` fused-slice skip, and `act_abs_mean_valid=False` `ValueError`), and RepQ-ViT Eqs. 5–9 (Li et
      al., plus bias-free `ValueError` and `MaskedKeyAttention` skip), `transport_input_stats` parity ($\delta = 0$,
      $\delta \neq 0$ `act_abs_mean_valid=False` + finite zero `act_abs_sum`, `shift_cancellation_warning`), and
      `model_digest` stale-stats rejection.

#### Section 5 Exit Checkpoint

- `devenv shell -- uv run pytest tests/quantize/test_calibration.py tests/quantize/test_input_stats.py tests/quantize/test_topology_and_migration.py -n 0 -q`
- `XLA_FLAGS=--xla_force_host_platform_device_count=4 devenv shell -- uv run pytest tests/quantize/test_input_stats.py -k "multidevice" -n 0 -q`

### 6. Closed-Form Weight PTQ and Block-Streamed Soft-Rounding Reconstruction

#### 22. `src/meristax/quantize/_ptq.py` (Create)

- **Type / Scope:** Closed-form weight PTQ, `QEP`/`GPTAQ`, experimental `MagR` adapter, and `bias_correction`.
- **Proposed Changes & Rationale:**
  - Implement `quantize_weights` and frozen dataclasses (`WeightPTQReport` exposing finite-JSON `.to_dict()` and
    `.summary() -> str`):
    ```python
    @dataclass(frozen=True)
    class LeafWeightPTQEntry:
        logical_path: str
        physical_path: str | None
        execution_mode: Literal["block_streamed", "windowed_full_model", "dag_symmetric_fallback", "deq_converged_eval"]
        fallback_reason: str | None
        method_effective: str
        sample_to_dim_ratio: float | None
        damping_applied: float | None
        cholesky_retries: int
        error_prop_alpha_effective: float
        rtn_proxy_mse: float | None
        ptq_proxy_mse: float | None
        bias_correction_applied: bool
        bias_correction_skip_reason: str | None
        magr_linf_before: float | None
        magr_linf_after: float | None

    @dataclass(frozen=True)
    class WeightPTQReport:
        leaves: Mapping[str, LeafWeightPTQEntry]
        skipped_unobserved_paths: tuple[str, ...]
        deq_stats: Mapping[str, DEQConvergenceStats]
        health_summary: Mapping[str, Any]
    ```
  - Transiently detach `ActQuantized` wrappers and canonicalize `plan` via `_paths.py:_canonicalize_weight_plan`.
  - Keep `weight_plan(..., allow_conv=True)` excluding `groups != 1` convs; when a caller supplies a custom `QuantPlan`
    matching `groups > 1` or `padding_mode != "ZEROS"` convs, pre-split those leaves out of the `GPTQ` plan before
    calling `lignax.ptq.quantize_plan` or the direct 2D-folded loop:
    - Route `groups > 1` convs to `"mse"` when `config.method == "mse"` and `"rtn"` otherwise
      (`fallback_reason="grouped_conv"`).
    - Route `padding_mode != "ZEROS"` convs under `method="gptq"` according to `unobserved_weights` (`"error"` raises
      `ValueError`, `"skip"` records in `skipped_unobserved_paths`, `"rtn"` quantizes via `"rtn"` with
      `fallback_reason="non_zero_padding_conv"`), and directly via `config.method` under `"rtn"` / `"mse"`.
  - Pre-filter unobserved logical paths out of the active plan into `WeightPTQReport.skipped_unobserved_paths` when
    `unobserved_weights == "skip"`.
  - Dispatch quantization path:
    - Raise `ValueError` when `error_prop_alpha > 0` and `config.method != "gptq"`.
    - When `error_prop_alpha == 0.0 and not magr`, delegate directly to
      `lignax.ptq.quantize_plan(..., conv_out_axis=0, stats_groups=...)` over block-streamed inline or windowed
      full-model providers.
    - When `error_prop_alpha > 0 or magr`, execute per-group `fold_weight_2d -> factor_hessian`, running
      `asymmetric_weight_target` only when `error_prop_alpha > 0`, running `_apply_magr` only when `magr=True`,
      dispatching final quantization by `config.method` (`gptq`, `rtn`, or `mse`) with `compute_dtype=eff_cd` (resolved
      from the original unshifted leaf dtype or explicit `compute_dtype`), and calling `unfold_qarray_nd`.
  - Apply existing-leaf `bias_correction`:
    - `"auto"` resolves to `False` under symmetric `GPTQ`, data-free calls, or when `SiteInputStats.input_stats is None`
      (`x_sum` absent); explicit `bias_correction=True` raises `ValueError` when neither data nor `x_sum` is available.
    - Reshape corrections to explicit `bias.shape` on `Conv` and zero `_quant_masked_bias_slices` key slices.
  - Preserve input per-leaf device/sharding placement when staging onto `device`, convert
    `lignax.hygiene.quantizer_health(..., include_qarray=True)` JAX scalar arrays via a shared host-scalar helper
    (mapping empty-case `inf`/`-inf` sentinels to `None`), and run `lignax.validate_node_integrity` before returning.

#### 23. `src/meristax/quantize/_adaround_math.py` and `src/meristax/quantize/_reconstruct.py` (Create)

- **Type / Scope:** Private pure-JAX FP32 Adam helper and block-streamed soft-rounding reconstruction.
- **Proposed Changes & Rationale:**
  - Implement a private ~25-line stateless FP32 Adam update (`b1 = 0.9`, `b2 = 0.999`, `eps = 1e-8`) over arbitrary
    `v_params` PyTrees plus the annealed-$\beta$ rounding regularizer in `_adaround_math.py` (`optax`-free,
    `auxinax`-free, paired with `lignax.ptq.{grid_brackets, soft_round, soft_round_init}`):
    - Minimize `jnp.mean((y - y_tilde) ** 2)` in `float32`.
    - Set `reg_weight = 0.0` during the initial 20% warm-up steps, then add
      `reg_weight * mean_over_leaves(mean(1 - |2 h(V) - 1|^beta(t)))`.
  - Implement `reconstruct_blocks(..., warm_start: M | None = None)` and frozen dataclasses (`ReconstructionReport`
    exposing finite-JSON `.to_dict()` and `.summary() -> str`) in `_reconstruct.py`:
    ```python
    @dataclass(frozen=True)
    class BlockReconstructionEntry:
        block_path: str
        physical_path: str | None
        loss_kind: Literal["mse", "fim"]
        iters: int
        initial_loss: float
        final_soft_loss: float
        final_hard_loss: float
        hard_rounding_gap: float
        fraction_near_binary: float
        wall_time_s: float
        status: Literal["reconstructed", "rolled_back", "skipped"]

    @dataclass(frozen=True)
    class ReconstructionReport:
        blocks: tuple[BlockReconstructionEntry, ...]
        non_sequential_mode: str
        non_sequential_paths: tuple[str, ...]
    ```
    - **Micro-batching & PRNG:** Cache `(block_treedef, shape_signature, qspec_signature)` compiled `scan_chunk = 50`
      steps over `micro_batch_size = 16` slices; default `key=None` to `jax.random.key(0)` for micro-batch shuffling
      (requiring explicit `key is not None` when `activation_aware=True`).
    - **`loss="fim"`:** Capture checkpointed `micro_batch = 1` block-output cotangents via a private `@jax.custom_vjp`
      identity tap emitting cotangents inside `bwd` only (slot `0` on tuple block outputs; moving channel axis `0`
      trailing on `ndim >= 3` spatial blocks) into an order-independent host Frequent-Directions rank-$2r$
      `np.linalg.svd` shrinkage buffer plus residual diagonal
      $d_k = \max(f_{\text{diag}, k} - \sum_{j=1}^r U_{k,:,j}^2, 0)$.
    - **QDrop (`activation_aware=True`):** Require non-`None` `activation_plan` and explicit `key is not None`
      (`ValueError` otherwise); expand a raw `lignax.QSpec` via
      `activation_plan(block, spec, allow_conv=True, include_attention_probs=True, include_qkv_inputs=False)`; normalize
      `Fixed`/`Learned` `QSpec.range` to dynamic `lignax.AbsMax()` (symmetric) or `lignax.MinMax()` (asymmetric) before
      constructing `lignax.DynamicQuantizer`; install private
      `_QDropQuantizer(quantizer: lignax.DynamicQuantizer, keep_quant_mask: jax.Array)` inside both `ActQuantized` and
      `AttentionActQuant` on the active block (zero edits to `core/layers/_quantize.py`); sample per-example Bernoulli
      `keep_quant_mask` (`p = 0.5`, shape `(micro_batch_size,)`) per scan step via `eqx.tree_at` mapped across the
      `vmap` micro-batch axis (`jnp.where(keep_quant_mask, self.quantizer(x), x)`).
    - **Warm-start (`warm_start: M | None = None`):** Keep `model` float so teacher outputs $Y_k$ stay exact; when
      `warm_start` supplies `q_init: QArray` for a leaf, freeze `(scale, zero_point, global_scale)` from `q_init`,
      compute
      `lignax.ptq.grid_brackets(W_float, spec, scale=q_init.scale, zero_point=q_init.zero_point, global_scale=q_init.global_scale)`
      on float `W_float`, and initialize $V_0$ from clipped
      $h_0 = \operatorname{clip}((q_{\text{init,dequant}} - x_{\text{lo}}) / \max(x_{\text{hi}} - x_{\text{lo}}, \varepsilon), 10^{-3}, 1 - 10^{-3})$
      via `soft_round_init`.
    - **Guards & completion:** Support `non_sequential: Literal["rtn", "skip", "error"] = "skip"`, `allow_empty`,
      fail-closed `eqx.nn.StateIndex` `ValueError`, monotonic hard-loss / finiteness rollback guard
      (`status="rolled_back"`), snap non-rolled-back blocks to discrete `QArray(packed=False)` codes via
      `encoding.format.encode(jnp.where(h >= 0.5, q_hi, q_lo))` into unaliased `QArray.from_parts(..., packed=False)`
      copies, strip temporary wrappers unconditionally in `try/finally`, and emit `loguru` per-block progress logs.

#### 24. `tests/quantize/test_ptq_weights.py` and `tests/quantize/test_reconstruct_blocks.py` (Create)

- **Type / Scope:** Unit, streaming, GSPMD, and inline mathematical reference-equation tests for `quantize_weights` and
  `reconstruct_blocks`.
- **Proposed Changes & Rationale:**
  - In `test_ptq_weights.py`:
    - Verify inline reference-equation parity for GPTQ (Frantar et al., `Linear` + `Conv`), `GPTAQ`/`QEP`, and Zhang et
      al. `MagR`, plus conditional direct 2D-folded dispatch (`error_prop_alpha > 0` with `method != "gptq"`
      `ValueError`, `magr=True` with `method="rtn"|"mse"`).
    - Verify custom-`QuantPlan` pre-splitting of `groups > 1` (`fallback_reason="grouped_conv"`) and
      `padding_mode != "ZEROS"` (`unobserved_weights` dispatch), `unobserved_weights="skip"`, `bias_correction` (`Conv`
      `(C_out, 1, 1)` reshape, `MaskedKeyAttention` key-slice zeroing, `"auto"` default `False`, explicit
      `bias_correction=True` `ValueError` on data-free or mean-less `stats`).
    - Verify `_BlockBoundaryProxy` streaming vs. windowed fallback (`EoMT`, `WindowedSequence`, BatchNorm `PMT` with
      `StateIndex`), `_canonicalize_weight_plan` round-trip on plans built both before and after `prepare_activations`,
      host-scalar `health_summary` JSON finiteness, and 4-CPU-device GSPMD non-contracting output-axis TP + DP parity
      plus fail-closed `ValueError` on contracting `d_in` row-parallel TP.
  - In `test_reconstruct_blocks.py`:
    - Verify inline reference-equation parity for AdaRound MSE (Nagel et al.) and FIMA-Q Frequent-Directions DPLR-FIM
      vs. dense block-output Fisher (including `@jax.custom_vjp` `bwd`-only tap on tuple outputs and `ndim >= 3` spatial
      blocks).
    - Verify single-compile XLA cache hit across homogeneous stacks, `warm_start` on float `W_float`, QDrop
      (`activation_aware=True` across `ActQuantized` + `AttentionActQuant`, `Fixed`/`Learned` normalization,
      `activation_plan=None` / `key=None` `ValueError`), rollback guard (`status="rolled_back"`), unaliased discrete
      `QArray(packed=False)` snapping, `non_sequential` modes, `StateIndex` fail-closed `ValueError`, and `try/finally`
      wrapper cleanup on error.

#### Section 6 Exit Checkpoint

- `devenv shell -- uv run pytest tests/quantize/test_ptq_weights.py tests/quantize/test_reconstruct_blocks.py -n 0 -q`
- `XLA_FLAGS=--xla_force_host_platform_device_count=4 devenv shell -- uv run pytest tests/quantize/test_ptq_weights.py -k "gspmd" -n 0 -q`

### 7. Mixed-Precision Allocation, Shared QLoRA Streaming / `CLoQ`, and `quantize_ptq` Orchestrator

#### 25. `src/meristax/quantize/_sensitivity.py` (Create)

- **Type / Scope:** Mixed-precision sensitivity scoring, `cost_units` mapping, and rank-safe `allocation_to_quant_plan`.
- **Proposed Changes & Rationale:**
  - Implement `score_sensitivity`:
    - Validate power-of-2 `{2, 4, 8, 16, 32}` + `None` (`"keep_float"`) candidate bitwidths (matching
      `core._quantize._canonical_array_bytes` padding-bit masking), apply per-`(layer, candidate)` `_adapt_conv_spec`
      and generic `candidate_filter`.
    - Compute additive `"hessian_trace"` (2D `InputStats` and 1D `hessian_diag` fast path), `"sse"`, and checkpointed
      `micro_batch = 1` `jax.lax.scan` FP32 `"fisher_diagonal"` scores (fusing with `FIMA-Q`'s backward tap when
      co-enabled), failing closed on non-finite or zero-sensitivity leaves unless `allow_zero_sensitivity = True`.
    - Populate `cost_units["storage_bits"] = "bits"` (`lignax.allocate.candidate_storage_bits`) unconditionally and
      `cost_units["weight_bitops"] = "bitops"` ($M_\ell \cdot b_w$ read from `SiteStatsReport.macs_per_example`)
      whenever `fn`+`batches` or observed `stats` supply activation shapes, returning `lignax.allocate.SensitivityTable`
      directly.
  - Implement public
    `allocation_to_quant_plan(model: eqx.Module, alloc: lignax.allocate.AllocationResult, table: lignax.allocate.SensitivityTable, candidates: Mapping[str, lignax.QSpec | None]) -> lignax.QuantPlan`:
    inspect each member path's owning leaf on `model` (applying `_adapt_conv_spec` whenever `ndim >= 3`), omit `None`
    (`"keep_float"`) assignments, and emit canonical exact-path rules via `lignax.paths.escape_glob_path`.

#### 26. `src/meristax/quantize/_qlora_stream.py` (Create), [src/meristax/quantize/\_loftq.py](../../src/meristax/quantize/_loftq.py) (Modify), and `src/meristax/quantize/_cloq.py` (Create)

- **Type / Scope:** Shared 4-partition QLoRA host-to-device streaming engine and closed-form `apply_cloq`.
- **Proposed Changes & Rationale:**
  - Extract existing `_loftq.py` helpers (`_place_tree`, `_align_key_to_matrix`, `_truncated_svd`,
    `_target_projection_segments`, `LoRAConfig`/`RsLoRAConfig` validation, and the 4-partition streaming loop) into
    `_qlora_stream.py`, import `_paths.py`'s `_detach_act_quant_wrappers`, `_reattach_act_quant_wrappers`, and
    `_canonicalize_weight_plan` (using existing `lignax.spec.normalize_float_dtype_name`), and refactor `_loftq.py` onto
    `_qlora_stream.py`.
  - Keep coherent `_place_tree(updated, device)` output placement (moving output leaves onto `device` when
    `device is not None`, preserving input placement when `device is None`) for both `apply_loftq` and `apply_cloq`.
  - Implement `apply_cloq(..., allow_nonconverged_deq: bool = False)` and frozen dataclasses (`CLoQReport` exposing
    finite-JSON `.to_dict()` and `.summary() -> str`) in `_cloq.py`:
    ```python
    @dataclass(frozen=True)
    class LeafCLoQEntry:
        logical_path: str
        physical_path: str | None
        damping_applied: float
        cholesky_diag_min: float
        cholesky_diag_max: float
        whitened_residual_norm: float
        relative_base_residual: float
        lora_A_max_abs: float
        lora_B_max_abs: float
        dtype_overflow_detected: bool

    @dataclass(frozen=True)
    class CLoQReport:
        leaves: Mapping[str, LeafCLoQEntry]
        base_mode: Literal["float_quantized", "quantized_base"]
        deq_stats: Mapping[str, DEQConvergenceStats]
    ```
    - Support float-only (`base_method="gptq" | "rtn"`, reusing one `lignax.ptq.factor_hessian` `HessianFactor` `u_inv`
      per shared-input sibling group) and pre-quantized `quantized_base` streaming (logging a `loguru` warning when
      relative residual `> 0.5`).
    - Enforce `percdamp >= 0.01`, require explicit `key is not None` when `svd="lowrank"` (`ValueError` otherwise,
      matching `apply_loftq`; `svd="full"` works with `key=None`), forward `allow_nonconverged_deq`, and fail closed on
      missing/zero-count `InputStats`.
    - Run `float32` `Precision.HIGHEST` `solve_triangular(u_inv, r_p.T, lower=False, trans="T").T` whitened SVD with
      `dead_mask` zeroing, `fan_in_fan_out` orientation, and `compute_dtype` range checks, stamping non-colliding
      `"cloq_*"` `LoRALinear.metadata`.

#### 27. `src/meristax/quantize/_pipeline.py` (Create) and [src/meristax/quantize/__init__.py](../../src/meristax/quantize/__init__.py) (Modify)

- **Type / Scope:** Acyclic 7-stage `quantize_ptq` orchestrator, `explain_ptq`, `PTQPipelineReport`, and public exports.
- **Proposed Changes & Rationale:**
  - Implement
    `quantize_ptq(..., fisher: Mapping[str, jax.Array] | eqx.Module | None = None, allow_nonconverged_deq: bool = False)`,
    `explain_ptq`, and frozen `PTQPipelineReport` in `_pipeline.py`:
    ```python
    @dataclass(frozen=True)
    class PTQPipelineReport:
        stages_executed: tuple[str, ...]
        topology: PTQTopologyReport
        migration: MigrationReport | None
        allocation: lignax.allocate.AllocationReport | None
        weight_ptq: WeightPTQReport | None
        reconstruction: ReconstructionReport | None
        activation_calibration: CalibrationReport | None
        health_summary: Mapping[str, Any]
        stage_drift: Mapping[str, float] | None
    ```
    - `PTQPipelineReport.to_dict()` emits finite JSON (`allow_nan=False`) containing `"topology"` and all report fields
      (delegating `AllocationReport.to_dict()` and converting `health_summary` scalars via the shared host-scalar
      helper), omitting `"schema_version"`, and `.summary() -> str` formats a concise multi-line report.
    - `PTQPipelineReport.to_provenance_dict()` emits finite JSON routed to open `config.json["provenance"]` with exact
      top-level key set
      `{"schema_version", "stages_executed", "migration", "allocation", "weight_ptq", "reconstruction", "activation_calibration", "health_summary", "stage_drift"}`
      (with `"schema_version": 1`, omitting `"topology"`).
  - Enforce acyclic 7-stage runtime `Phase 0 -> Phase 1 -> Phase 2 -> Phase 2.5 -> Phase 3 -> Phase 4 -> Phase 5` order:
    - Expand preset shorthands (`weights=QSpec|QuantPlan` -> `WeightPTQConfig(spec=weights)`,
      `activations=QSpec|ActivationPlan` -> `ActivationPTQConfig(spec=activations)`, `migration=str` ->
      `MigrationConfig(method=migration)`), rejecting non-default plan-filter fields or `target` alongside a pre-built
      `QuantPlan` / `ActivationPlan` with `ValueError`.
    - Forward `fisher` to Phase 2 `"fisher_diagonal"` scoring, inherit Phase 2 `score_sensitivity` filters from
      `MixedPrecisionConfig.weight_config`, and forward `allow_nonconverged_deq` to all DEQ-guarded stages.
    - Run post-Phase-1 stat collection after `"repq_ln"`, and run Phase 2.5 `AWQ` deferral reusing materialized
      `InputStatsBundle` via $H' = D^{-1} H D^{-1}$ when within `max_stats_device_bytes` or re-streaming per block
      across replayable `batches` on block-streamed runs where per-block `xxt` is discarded to stay within
      `max_stats_device_bytes`.
    - In Phase 3, reject `reconstruct is not None and weights is None` (or pairing `reconstruct` with
      `error_prop_alpha > 0`, `magr=True`, or `bias_correction=True`) with `ValueError`; when pairing `reconstruct` with
      `weights.method in {"gptq", "mse"}`, compute block-local `QArray` initializations into `warm_start` while keeping
      `model` float for exact teacher targets.
    - Enforce data-free `fn=None, batches=None` rules, single-use `Iterator` rejection on multi-pass runs, dynamic-vs.-
      static activation dispatch, and optional `measure_stage_drift`.
  - Expose `explain_ptq` delegating graph analysis to `_topology.py`:
    `explain_ptq(model: eqx.Module, fn: Callable[..., Any] | None = None, sample_batch: Any | None = None, *, weights: lignax.QSpec | lignax.QuantPlan | WeightPTQConfig | MixedPrecisionConfig | None = None, activations: lignax.QSpec | ActivationPlan | ActivationPTQConfig | None = None, migration: Literal["smoothquant", "awq", "repq_ln"] | MigrationConfig | None = None, target: TargetSpec | None = None, tagger: Tagger | None = None) -> PTQTopologyReport`
    - Raise `ValueError` if `(fn is None) != (sample_batch is None)`.
    - When both are `None`, return a static-only `PTQTopologyReport` (`shared_groups=()`, `bridges` containing only
      static intra-module `_quant_scale_bridges()` with `status="eligible"`, `sequential_trunks=()`,
      `windowed_paths=()`, static `deq_paths` and `state_index_paths`, static `weight_site_count` and
      `activation_site_count`).
  - Update `src/meristax/quantize/__init__.py:__all__` to export existing Design 03–04 exports plus the exact Design 05
    public surface: `ActivationPTQConfig`, `BlockReconstructionEntry`, `BridgeMigrationEntry`, `CLoQReport`,
    `DEQConvergenceStats`, `InputStatsBundle`, `LeafCLoQEntry`, `LeafWeightPTQEntry`, `MigrationConfig`,
    `MigrationReport`, `MixedPrecisionConfig`, `PTQPipelineReport`, `PTQTopologyReport`, `ReconstructionConfig`,
    `ReconstructionReport`, `SiteInputStats`, `SiteStatsReport`, `StatsCollectionReport`, `WeightPTQConfig`,
    `WeightPTQReport`, `allocation_to_quant_plan`, `apply_cloq`, `collect_input_stats`, `explain_ptq`, `migrate_scales`,
    `quantize_ptq`, `quantize_weights`, `reconstruct_blocks`, `score_sensitivity`, and `transport_input_stats`, keeping
    `import meristax` free of `lignax`.

#### 28. `tests/quantize/test_sensitivity_and_pipeline.py` (Create), `tests/quantize/test_cloq.py` (Create), and [tests/quantize/test_loftq.py](../../tests/quantize/test_loftq.py) (Modify)

- **Type / Scope:** Mixed-precision allocation, `CLoQ`, `LoftQ` wrapper reconciliation, and end-to-end pipeline tests
  across all five modalities plus multimodal.
- **Proposed Changes & Rationale:**
  - In `test_sensitivity_and_pipeline.py`:
    - Verify `score_sensitivity` (`"hessian_trace"` 2D and 1D `hessian_diag`, `"sse"`, checkpointed `micro_batch = 1`
      `"fisher_diagonal"` exact match vs. per-sample `jax.grad`, `allow_zero_sensitivity=False` error, power-of-2
      `{2, 4, 8, 16, 32}` + `"keep_float"` enforcement, hybrid `_adapt_conv_spec`, `candidate_filter` for ONNX
      `"ort_cpu"`, `"storage_bits"` and observed `"weight_bitops"` `cost_units` from `SiteStatsReport.macs_per_example`,
      `allocate_lp_hull` + live `scipy.optimize.milp` via `lignax[milp]`) and `allocation_to_quant_plan` on hybrid
      `Conv` + `Linear` + `"keep_float"` models.
    - Verify `explain_ptq` (full traced + static-only + `(fn is None) != (sample_batch is None)` `ValueError`),
      `MixedPrecisionConfig.budgets` (`"bytes"`, `"storage_bits"`, `"weight_bitops"`, `weight_config.spec is not None`
      `ValueError`, data-free `"weight_bitops"` `ValueError`), `fisher` & `allow_nonconverged_deq` forwarding, pre-built
      plan filter conflict `ValueError`, single-use `Iterator` rejection, Phase 2.5 `AWQ + MixedPrecisionConfig`,
      post-`repq_ln` stat collection, Phase 3 `warm_start` + incompatibility guards, `.to_dict()` vs.
      `.to_provenance_dict()` key contracts, and end-to-end `quantize_ptq` across all five modalities plus multimodal
      (`save_model(..., provenance=...)`, `load_weights`, `export_onnx`, `verify_onnx`).
    - Assert explicit offline memory-bound invariants: `max_stats_device_bytes` wave count, `max_host_cache_bytes`
      windowed fallback, `conv_chunk_bytes` chunk cap, and Frequent-Directions sketch rank/buffer ceiling.
  - In `test_cloq.py` and `test_loftq.py`:
    - Verify `_qlora_stream.py` non-regression on `test_loftq.py` (including `tests/data/loftq_peft_reference.json` and
      `_place_tree` `device=` placement) and test both `apply_loftq` and `apply_cloq` on `ActQuantized`-wrapped models
      for `QuantPlan`s built both before and after `prepare_activations`, confirming preserved
      `ActQuantized(layer=LoRALinear(...))` structure.
    - Verify inline Deng et al. (TMLR 2025, `arXiv:2501.18475`) whitened reconstruction error
      $\|(W - Q)_{:, p} U^{-1} - s B (A_{:, p} U^{-1})\|_F < \|(W - Q_{\text{loftq}} - s B_{\text{loftq}} A_{\text{loftq}})_{:, p} U^{-1}\|_F$
      on non-isotropic $H$, float + `quantized_base` streaming, `percdamp >= 0.01`, `svd="lowrank", key=None`
      `ValueError` vs. `svd="full", key=None`, `allow_nonconverged_deq`, `dtype_overflow_detected`, `> 0.5` residual
      `loguru` warning, `fan_in_fan_out=True`, `projection_segments`, `"cloq_*"` metadata non-collision with
      `_bundle_calibration_references`, and `strip_lora` + `save_model` + `save_delta` round-trip.

#### Section 7 Exit Checkpoint

- `devenv shell -- uv run pytest tests/quantize tests/interop/test_onnx_export.py tests/interop/test_onnx_quantized.py -n 0 -q`
- Subprocess lazy-import firewall checks verifying `"lignax" not in sys.modules` after `import meristax`,
  `"optax" not in sys.modules` and `"meristax.onnx" not in sys.modules` after `import meristax.quantize`, and
  `"meristax.finetune" not in sys.modules` on `target=None` PTQ calls.

### 8. Per-Directory `EGM.md` Contracts and Design / User Documentation

#### 29. Per-Directory `EGM.md` Contracts (Modify)

- **Type / Scope:** Architecture contracts (`src/meristax/EGM.md`, `src/meristax/quantize/EGM.md`,
  `src/meristax/core/EGM.md`, `src/meristax/core/layers/EGM.md`, `src/meristax/vision/layers/EGM.md`,
  `src/meristax/vision/models/EGM.md`, and `src/meristax/multimodal/models/embeddinggemma2/EGM.md`).
- **Proposed Changes & Rationale:**
  - Document the new `meristax.quantize` modules, import firewalls, `ClosedJaxpr` topology discovery, zero-field
    intra-module `_quant_scale_bridges()` / `_quant_masked_bias_slices()` protocols (including `PMDAttention`'s `()`
    override), and updated `## Verification` commands.

#### 30. [docs/designs/05-calibration-and-ptq.md](05-calibration-and-ptq.md), [docs/designs/SITEMAP.md](SITEMAP.md), [docs/designs/04-activation-quantization-and-onnx.md](04-activation-quantization-and-onnx.md), [docs/stability.md](../stability.md), [docs/quantization.md](../quantization.md), [docs/checkpoints.md](../checkpoints.md), and [README.md](../../README.md) (Modify)

- **Type / Scope:** Design index, stability policy, and executable user documentation.
- **Proposed Changes & Rationale:**
  - Update `05-calibration-and-ptq.md` and `docs/designs/SITEMAP.md` status from `Draft` to `Implemented`, and remove
    dropped `Conv-BN` folding from Design 04's `Future Improvements` note (with prior approval for `docs/designs/`).
  - List `WeightPTQConfig(magr=True)` and `ReconstructionConfig(loss="fim")` under `## Explicitly experimental surface`
    in `docs/stability.md`.
  - Document `mxq.quantize_ptq`, researcher stage primitives, migrated base-value checkpoint lineage
    (`PMT.backbone_digest` and `save_delta`), and `strip_lora` + `save_model` + `save_delta` `CLoQ` workflows in
    `docs/quantization.md`, `docs/checkpoints.md`, and `README.md` with offline executable `python` blocks verified by
    `tests/test_docs_snippets.py`.

#### Section 8 Exit Checkpoint

- Full `### Verification Plan` below.

### Verification Plan

- **Coordinated Sibling Repository Checks (`../lignax` `v0.2.0` and `../auxinax` `v3.0.0`, run before bumping
  `meristax`):**
  - In `../lignax`: `devenv shell -- uv run pytest -q`, `ruff check src tests`, `ruff format --check src tests`,
    `ty check src`, and `mdformat --check --wrap 120 ./*.md docs src tests` verifying `Normative`
    `asymmetric_weight_target`, `Provisional` `magr`, public validators (`validate_node_integrity`,
    `StaticQuantizer.validate_scale_structure`), and frozen `v0.1.x` `to_dict()` byte-identity.
  - In `../auxinax`: relock with `lignax>=0.1.2,<0.3.0` and run `devenv shell -- uv run pytest -q`.
- **Focused Unit & Reference Parity Suite (`meristax`):**
  - `devenv shell -- uv run pytest tests/quantize/test_calibration.py tests/quantize/test_input_stats.py tests/quantize/test_topology_and_migration.py tests/quantize/test_ptq_weights.py tests/quantize/test_reconstruct_blocks.py tests/quantize/test_sensitivity_and_pipeline.py tests/quantize/test_cloq.py tests/quantize/test_loftq.py tests/quantize/test_quantized_checkpoints.py -n 0 -q`
  - Verifies offline numerical parity via (a) inline mathematical reference tests implementing the published paper
    equations for `GPTQ`, `GPTAQ`/`QEP`, `SmoothQuant`, `AWQ`, `RepQ-ViT`, `AdaRound`, `FIMA-Q`, `MagR`, and `CLoQ`
    (plus live `scipy.optimize.milp` via
    `devenv shell -- uv run --with scipy pytest tests/quantize/test_sensitivity_and_pipeline.py -k milp -n 0 -q`), and
    (b) checked-in fixtures (`tests/data/loftq_peft_reference.json` for `LoftQ` non-regression and
    `tests/data/quantized_checkpoint_v0_1_reference.json` for `lignax==0.1.2` wire compatibility).
- **Multi-Device GSPMD/DP, Checkpoint Wire, Import Firewall & ONNX Interop:**
  - `XLA_FLAGS=--xla_force_host_platform_device_count=4 devenv shell -- uv run pytest tests/quantize/test_input_stats.py tests/quantize/test_ptq_weights.py -k "multidevice or gspmd" -n 0 -q`
  - `devenv shell -- uv run pytest tests/interop/test_onnx_export.py tests/interop/test_onnx_quantized.py -n 0 -q`
  - Subprocess lazy-import firewall assertions verifying `"lignax" not in sys.modules` after `import meristax`,
    `"optax" not in sys.modules` and `"meristax.onnx" not in sys.modules` after `import meristax.quantize`, and
    `"meristax.finetune" not in sys.modules` on `target=None` PTQ calls.
- **Static Analysis, Formatting, Packaging, Executable Docs & CI Shards:**
  - `devenv shell -- uv run ruff check src tests examples models`
  - `devenv shell -- uv run ruff format --check src tests examples models`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run python tests/ci_shards.py validate`
  - `devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check`
  - `devenv shell -- uv run pytest tests/test_docs_snippets.py -n 0 -q`
  - `devenv shell -- uv build --clear --no-sources && devenv shell -- uv run pytest tests/test_distribution.py -n 0 -q`
  - `devenv shell -- uv run --isolated --no-dev --resolution lowest-direct python -c 'import importlib.metadata as m; assert m.version("lignax") == "0.2.0"'`
  - `devenv shell -- uv run pytest -q`
- **CUDA Hardware & Peak HBM Pre-Release Gate:**
  - `devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; JAX_DEFAULT_MATMUL_PRECISION=highest uv run --with "jax[cuda12]==0.11.2" pytest tests/quantize -n 0 -q'`
  - Profile host-loaded `bfloat16` block-streamed forward stages (staging transiently onto `device=gpu` while preserving
    host leaf placement) verifying `<= 8 GiB` peak single-GPU HBM, materialized device stats within
    `max_stats_device_bytes`, and flat host RSS across repeated blocks on `dinov3_vit7b16` (40 blocks) and
    `EmbeddingGemma2` (24 text layers), plus a `Sam3` `3x3` pyramid conv workload verifying patch-contraction scratch
    HBM within `conv_chunk_bytes` (`<= 64 MiB`).

______________________________________________________________________

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
