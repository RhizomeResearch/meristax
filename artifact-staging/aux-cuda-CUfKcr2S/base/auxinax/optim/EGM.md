# `auxinax.optim`

## Overview

Experimental and structured JAX/Optax gradient transformations and full optimizer wrappers, including first-order
(`adam`, `adam8`, `adafactor`), subspace-projected (`galore`, `apollo`), spectral/orthogonalized matrix (`dion`, `muon`,
`normuon`, `trasmuon`, `pion`, `prism`, `aurora`, `rmnp`, `orthogonalization`), tensor-preconditioned (`psgd`, `soap`,
`shampoo`), norm-constrained (`hyperball`), initialization-anchored (`soda`), sharpness-aware (`sam`), and
momentum-masked (`magma`) optimizers.

## Interface

- Exported Submodule Namespaces (`[__init__.py:__all__]`):

  - `adafactor`, `dion`, `adam`, `adam8`, `apollo`, `aurora`, `codecs`, `convolution`, `dimension_numbers`, `galore`,
    `hyperball`, `magma`, `muon`, `normuon`, `orthogonalization`, `pion`, `prism`, `psgd`, `rmnp`, `sam`, `shampoo`,
    `soap`, `cautious`, `soda`, `trasmuon`.

- State Codecs & Flat Encoded Storage (`[codecs.py]`):

  - `CodecRole`, `CodecLeafPlan`, `EncodedStateLeaf`, `StateCodec`, `PairedStateCodec`, `CompandedCodec`, `SplitCodec`,
    `Blockwise8Codec`, `MomentStorage`, `DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`,
    `SYMMETRIC_INT8_CODEBOOK_ID`, `tree_state_nbytes` (`[codecs.py:__all__]`).
  - `EncodedStateLeaf` stores flat JAX array buffers (`buffers: tuple[jax.Array, ...]`) with static PyTree aux metadata
    (`codec_id`, `role`, `logical_shape`, sorted `metadata_items`, JSON-canonical `metadata()`, `nbytes`), registered
    via `jax.tree_util.register_pytree_with_keys` and deliberately omitting `.shape`/`.dtype` so array-assuming code
    never mistakes an encoded leaf for a plain tensor. `nbytes` and `tree_state_nbytes` use logical dtype itemsize. Use
    the training summary for device buffer sizes.
  - `CompandedCodec(group_size=32, scale_dtype=jnp.bfloat16, min_size=4096, fallback_dtype=None, forbidden_axes=())`
    stores 8-bit EMA moments (signed softsign `int8` `mu`, pre-absmax `sqrt` `uint8` `nu`) along the rightmost
    non-forbidden logical axis divisible by `group_size` using shape-cached `@jax.jit` inner kernels
    (`_companded_encode_kernel`, `_companded_decode_kernel`), preserving ND GSPMD shardings (`_scale_sharding_like`) and
    Explicit-mesh halo compatibility (`_reshard_for_grouping`) outside `@jax.jit`, widening BF16/FP16 scales via
    `_widen_scale_f32` to prevent XLA GPU downcast elision.
  - `SplitCodec(stochastic_rounding=False, min_size=0, fallback_dtype=None)` stores 24-bit half-shifted ULP
    `(bf16_hi, int8_lo)` moments for any accumulator (EMA or heavy-ball) via shape-cached `@jax.jit` encode/decode
    kernels (`_split_codec_decode_kernel`, `split_bf16_int8_encode`).
  - `Blockwise8Codec(block_size=2048, min_size=4096, scale_dtype=jnp.float32, fallback_dtype=None, stochastic_rounding=False, quantizer="dynamic")`
    stores flat blockwise 8-bit moments via shape-cached `@jax.jit` encode/decode kernels (`_blockwise8_encode_kernel`,
    `_blockwise8_decode_kernel`) using a zero-gather, zero-transcendental FP32-exponent algebraic encoder
    (`_encode_dynamic_codebook`, keeping clamped upper-bin index arithmetic in `int32` before the final `uint8` cast to
    avoid XLA GPU `uint8` comparison miscompilation) instead of `jnp.searchsorted` (falling back on 0-element leaves via
    `below_min_size`), with bit-exact checkpoint decoding via `_dynamic_codebook`, zero-gather
    `_decode_dynamic_codebook_fast`, and elementwise 12-round Threefry-2x32-12 sampling
    (`_storage._uniform_f32_from_words_impl`) for stochastic rounding probabilities.
  - `PairedStateCodec(mu=..., nu=...)` routes `mu` and `nu` to distinct codecs (`ema_only` is `True` when either side is
    EMA-only; passing bare 2-tuples to `mu_dtype` raises `TypeError`).
  - Direct and fallback moment dtypes must represent zero and negative values. E8M0 is a scale format only. Concrete
    explicit meshes need the actual parameter device order at eager initialization. Under tracing use the abstract mesh
    and reshard explicit axes before the first update.

- Dimension Routing & Orthogonalization (`[dimension_numbers.py]`, `[convolution.py]`, `[orthogonalization.py]`):

  - `ConvLayout` describes the channel axes and group packing of a 1D, 2D or 3D kernel. `equinox_convolution_spec` reads
    Conv and ConvTranspose metadata, including grouped and depthwise layers. It delegates bias and, by default,
    pointwise kernels. Both `equinox_convolution_spec` and `_make_equinox_matrix_spec` (`get_equinox_prism_spec`,
    `get_equinox_aurora_spec`) also recognize non-`type` instances exposing the zero-import structural attribute
    `_auxinax_layer_kind in ("linear", "conv", "conv_transpose")` (requiring a `.weight` attribute, treating
    `weight is None` as a partitioned/frozen leaf like `eqx.nn.Linear`, and validating non-`None` static metadata
    `kernel_size`/`groups` or `groups`/`in_channels` eagerly with `ValueError` before `skip_depthwise_conv`). For bare
    arrays, supply layouts explicitly.
  - Fourier Muon applies the polar iteration to each group's channel matrix at each spatial frequency and rescales the
    real kernel direction to `target_rms`. Fourier NorMuon uses a variance per output filter. Original PRISM includes
    the innovation in the frequency block. Kernels of up to 27 taps use cached DFT matrices and larger kernels use a
    real FFT on the stored spatial support.
    [Convolution modes and optimizer coverage](../../../docs/research/profiles.md#convolution-kernels)
  - Flatten mode forms one `(outputs_per_group, inputs_per_group * taps)` matrix per group. `grouped_convolution` adapts
    a keyed matrix optimizer to this view with independent group state and keys. `partition_convolutions` combines these
    kernels, ordinary matrices and a caller-supplied fallback in one transform.
  - `MatrixDimensionNumbers(reduction_axis=0, output_axis=1)` (`[dimension_numbers.py:MatrixDimensionNumbers]`),
    `DimNumsTree`, `WeightDimNumOrFn`, `MaskOrFn`, `ReshapeFn`.
  - `MUON_NS_COEFFS`, `DION_NS_COEFFS`, `NS_COEFFS_PRESETS`, `MuonPreconditioning`, `NsCoeffTriple`, `NsCoeffs`,
    `MuonNsCoeffs`, `OrthogonalizeFn`, `polar_express_coeffs`, `resolve_ns_coeffs`, `quintic_newton_schulz`,
    `orthogonalize_via_newton_schulz` (`[orthogonalization.py]`).

- First-Order, Quantized & Subspace-Projected Optimizers (`[adafactor.py]`, `[adam.py]`, `[adam8.py]`, `[galore.py]`,
  `[apollo.py]`):

  - `adafactor` uses FP32 factored or dense second moments in `optax.FactoredState`. The two largest eligible axes
    determine the factors and their sharding. Apply the averaging weight before squaring and take row roots separately
    to avoid overflow and zero-row underflow. With no learning rate override it uses `min(0.01, 1/sqrt(t))` starting at
    `t=1`. Its weight decay is a per-step fraction of the parameter.
  - `ScaleByAdamState`, `scale_by_adam`, `adamw` (`[adam.py]`). `adamw` accepts keyword-only `caution=False` (`C-AdamW`,
    wrapping `scale_by_adam` in `cautious_preconditioner` prior to decoupled decay while leaving `ScaleByAdamState`
    unchanged) and `partition_axis_names=None` (requires `caution=True`); `caution=True` rejects `use_magma=True`,
    `axis_name is not None`, and complex parameters/`mu_dtype` (`ValueError`).
  - `DYNAMIC_SIGNED_CODEBOOK_ID`, `DYNAMIC_UNSIGNED_CODEBOOK_ID`, `SYMMETRIC_INT8_CODEBOOK_ID`, `tree_state_nbytes`,
    `scale_by_adam8`, `adamw8` (`[adam8.py]`). `scale_by_adam8` and `adamw8` delegate to `scale_by_adam` / `adamw` with
    `mu_dtype=Blockwise8Codec(...)` (supporting `caution=True` and `partition_axis_names`).
  - `GaLoreLeafState`, `ScaleByGaLoreState`, `galore_adamw`, `projected_state_nbytes` (`[galore.py:__all__]`), plus
    module type aliases `Projection` and `StateOnRefresh` (`[galore.py:Projection]`, `[galore.py:StateOnRefresh]`).
  - `APOLLOLeafState`, `ScaleByAPOLLOState`, `apollo_adamw`, `apollo_state_nbytes` (`[apollo.py:__all__]`), plus module
    aliases/constants `Scaling`, `Orientation`, `REFERENCE_EPS`, and `SCALING_FACTOR_EPS` (`[apollo.py:Scaling]`,
    `[apollo.py:Orientation]`, `[apollo.py:REFERENCE_EPS]`, `[apollo.py:SCALING_FACTOR_EPS]`).
  - GaLore, APOLLO and SOAP share FP32 Adam moment arithmetic in `[_projected_adam.py]`.

- Matrix, Spectral & Preconditioned Optimizers (`[muon.py]`, `[normuon.py]`, `[trasmuon.py]`, `[pion.py]`, `[prism.py]`,
  `[aurora.py]`, `[rmnp.py]`, `[psgd.py]`):

  - `dion` tracks a residual and a right basis. `dion2` and `dion3` share selected-slice feedback. Their
    `selection_shards` setting gives each contiguous partition its own top-k quota. On a global mesh, each ranking sees
    a complete quota of scores. Dion3 also tracks a variance per row and updates it on selection (`[dion.py]`).
    `[_dion_polar.py]` implements the five-step Gram polynomial with a restart after two iterations, direct
    square-matrix iterations and FP32 accumulation. The triangular kernel loads `jax.experimental.pallas.triton` on
    demand for eligible local CUDA matrices. Without that backend, Dion3 uses dense XLA products. Global model-parallel
    contractions remain partitionable.
  - `MomentumAccumulator`, `MuonState`, `MuonDimensionNumbers`, `MuonNsCoeffs`, `scale_by_muon`, `scale_by_muon_shape`
    (`scale_by_shape`), `muon`, plus re-exported `orthogonalize_via_newton_schulz`, `polar_express_coeffs`, and
    `resolve_ns_coeffs` (`[muon.py:__all__]`). Muon, SODA Muon and Muon Hyperball configure momentum with `beta1` and
    the polynomial iteration count with `ns_iters`.
  - `NorMuonNormalizationAxis`, `NorMuonRescale`, `ScaleByNorMuonState`, `scale_by_normuon`, `scale_by_normuon_shape`,
    `normuon`, `contramuon`, `contranormuon` (`[normuon.py:__all__]`). `ScaleByNorMuonState.nu` is `None` when
    `beta2=None`. Track 3 uses uncorrected EMA lookahead, a 1e-7 polar norm offset, aspect scaling before the short-axis
    variance estimate and a variance floor before inverse-square-root scaling.
  - `ScaleByTrasMuonState`, `scale_by_trasmuon`, `trasmuon` (`[trasmuon.py:__all__]`). Calibrate the row-normalized
    direction to RMS 0.2. The reference is the EMA of the lower median of column energy, stored as its equivalent RMS.
    Allocate gates only for eligible widths. Refresh on step one and absolute period multiples outside warmup.
    Reconstruct the previously applied multiplier from the EMA and the average before including it in history with
    squared learning-rate weights. `mix=0` omits the average buffer.
  - `ScaleByPionState`, `scale_by_pion`, `pion` (`[pion.py]`). Restore the skew or symmetric part of rounded slots
    before updating the two Lie generators. Normalize the action on the weight in scaled FP32 units and return an FP32
    delta. The quadratic exponential approximates an orthogonal matrix. Alternating mode first uses the input side.
  - `PrismDimensionNumbers`, `ScaleByPrismState`, `get_equinox_prism_spec`, `scale_by_prism`, `prism` (`[prism.py]`).
    Use the post-update raw momentum in the innovation even when shaping a Nesterov lookahead. Both modes rescale before
    forming the weighted innovation. Bidirectional shaping keeps the joint norm in scaled units, then adds a separate
    ridge to each Gram and solver. In `_double_sided_inv_fourth_root`, apply the squared polynomial on both sides of
    each Gram and symmetrize the result to limit rounding drift in nearly null directions.
  - `AuroraDimensionNumbers`, `AuroraWeightDimNumOrFn`, `ScaleByAuroraState`, `get_equinox_aurora_spec`,
    `scale_by_aurora`, `scale_by_riemannian_aurora`, `aurora`, `riemannian_aurora` (`[aurora.py]`).
  - `ScaleByRmnpState`, `scale_by_rmnp`, `scale_by_rmnp_shape`, `rmnp` (`[rmnp.py:__all__]`).
  - `PreconditionerMode`, `GradClipMode`, `KronState`, `precond_update_prob_schedule`, `scale_by_kron`, `kron`
    (`[psgd.py]`).

- Wrappers & Perturbation Utilities (`[hyperball.py]`, `[soda.py]`, `[sam.py]`, `[magma.py]`):

  - `HyperballState`, `apply_hyperball` (`scale_by_hyperball`), `adamw_hyperball`, `muon_hyperball`, `rmnp_hyperball`,
    `kron_hyperball`, `prism_hyperball`, `aurora_hyperball`, `riemannian_aurora_hyperball`
    (`hyperball_riemannian_aurora`), `track3_hyperball` and `validate_hyperball_radii` (`[hyperball.py]`). Static
    auxiliary leaves own no radius. Each selected matrix or convolution group owns its FP32 initial radius. Wrappers
    pass the original gradient to cautious masking, whose counts reduce over that same matrix. Projected deltas stay
    FP32 until parameter application. A zero trial point keeps the previous weights.
  - `SodaState`, `soda`, `soda_adam`, `soda_prism`, `soda_kron`, `soda_muon`, `soda_rmnp` (`[soda.py:__all__]`).
  - `global_l2_norm`, `sam_perturbation`, `add_perturbation` (`[sam.py:__all__]`). ASAM uses an inclusion mask and an
    optional adaptive scaling mask. Absent gradient leaves preserve the corresponding parameters during perturbation.
  - `validate_magma_args`, `apply_magma_internal` (`[magma.py]`).

- `soap` and `shampoo` maintain FP32 per-mode statistics (`[soap.py]`, `[shampoo.py]`). SOAP refreshes its projected
  Adam basis by QR. Shampoo batches full and ragged blocks by shape and refreshes inverse roots with EIGH. Its scalable
  profile tests native shape eligibility before merging or allocating factors. Skipped tensors use grafting with one
  momentum buffer. Both use `_tensor_factors.py:gram_inputs` to apply a power-of-two part of the averaging weight before
  forming a Gram. EIGH reads one triangle directly because even adding a finite symmetric Gram to its transpose can
  overflow. Shampoo floors inverse-root eigenvalues at the per-block FP32 resolution and respects the remaining diagonal
  prior after statistics decay.

- `cautious_preconditioner(inner, *, partition_axis_names=None, mask=None)` retains entries where the gradient and
  preconditioned direction have matching sign bits, then divides by the retained fraction across the parameter's shards.
  Optional `mask` supports prefix subtrees: static `False`/`None`/`MaskedNode` leaves pass `direction` through at trace
  time with zero collectives, static `True` masks the subtree, traced 0-D `jnp.bool_` selects via `jnp.where`, and a
  callable `mask(params)` requires `params` at `update`. Rejects complex trees at both `init` and `update` (both
  `updates` and `direction`). Chain weight decay and the negative learning-rate scale after the mask (`[cautious.py]`).

## Invariants

- Matrix routing, `.weight`-wrapper discovery, and standalone trainable-tree guards
  (`[dimension_numbers.py:_is_weight_wrapper]`, `[dimension_numbers.py:_unwrap_weight_path]`,
  `[dimension_numbers.py:_assign_layer_weight_spec]`, `[dimension_numbers.py:_map_default_matrix_leaf]`,
  `[dimension_numbers.py:_get_dimension_numbers]`, `[dimension_numbers.py:_make_matrix_labels]`,
  `[convolution.py:equinox_convolution_spec]`, `[hyperball.py:_default_rank2_hyperball_mask]`, `[dion.py:dion]`):
  Dimension-number wrappers select real rank-2 leaves by default. Duck-typed `.weight`-wrapper detection
  (`{GetAttrKey("weight"), GetAttrKey("quantizer")}` anywhere, or non-callable containers under a `.weight` slot)
  unwraps wrapped weights and excludes sibling quantizer leaves across `_get_dimension_numbers`,
  `equinox_convolution_spec`, `get_equinox_prism_spec`, `get_equinox_aurora_spec`, `_default_rank2_hyperball_mask`, and
  `dion`/`dion2`/`dion3` default routing—while preserving `None`/`optax.MaskedNode` (including scale-only `weight=None`
  wrappers) and traversing composite callable modules normally without importing `lignax`. Every standalone optimizer
  and wrapper `init` boundary calls `_require_trainable_tree` before state allocation to reject active non-inexact
  leaves (`TypeError`) and active `"quant.frozen"` leaves when `lignax` is loaded (`ValueError`). A bare
  `MatrixDimensionNumbers` or `ConvLayout` applies to a single array. For a PyTree, pass a matching spec tree or a
  resolver callable. The callable requires parameters at update time. An explicit matrix spec selects disjoint reduction
  and output axes and treats the remaining axes as independent batches. Direct matrix transforms require real operands.
  Complex parameters can use the Adam fallback in partitioned matrix wrappers. AdamW8, APOLLO, GaLore, Hyperball and
  SODA reject complex trees.

- Derived state placement (`[_tensor_factors.py:factor_sharding]`, `[_tensor_factors.py:auto_partition_matrix_update]`).
  Factors inherit the mesh axes of the parameter dimensions they index. The helpers read placement from concrete arrays
  or traced types during compiled initialization. An empty abstract mesh on a traced parameter supplies no placement
  constraint, even alongside explicitly partitioned parameters. Explicit-mesh updates can use automatic partitioning for
  intermediate contractions and restore the gradient and state layouts at the boundary.

- CUDA-graph-safe control flow (`[galore.py:_refresh_projected_leaves]`, `[apollo.py:_refresh_projections]`,
  `[pion.py:_alternate_sides]`, `[psgd.py:scale_by_kron]`, `[aurora.py:_solve_row_norm_multipliers]`): Update paths
  avoid top-level `jax.lax.cond`, using `jnp.where` for cheap elementwise selections, shared `_run_if` zero-or-one-trip
  `while_loop` gates for periodic refreshes (`galore`, `apollo`), alternating sides (`pion`), and probabilistic
  preconditioner updates (`scale_by_kron`), and keeping `lax.cond` inside unrolled-false `fori_loop` bodies (`aurora`).

- Working precision, `StateCodec` routing, and low-precision state (`[codecs.py:_resolve_moment_storage]`,
  `[codecs.py:_widen_scale_f32]`, `[_matrix_runtime.py]`, `[adam.py:scale_by_adam]`, `[adam8.py:scale_by_adam8]`,
  `[psgd.py:scale_by_kron]`, `[pion.py:scale_by_pion]`, `[galore.py:galore_adamw]`, `[apollo.py:apollo_adamw]`,
  `[orthogonalization.py:quintic_newton_schulz]`, `[aurora.py:_polar]`): Reductions, norms, moment updates and bias
  correction for low-precision real parameters use `float32`. The quintic iteration uses `float32` for real matrices and
  `complex64` for Fourier channel matrices. The first iteration can reuse the normalization Gram. Ordered schedules up
  to five triples unroll, and longer schedules scan their tail. Aurora defaults to FP32 CANS-12. For a fixed number of
  quintic iterations, normalize in FP32 before casting. Practical Aurora balances rows of tall matrices and takes the
  ordinary polar factor for wide and square matrices. Adam stores both moments in FP32 by default for real parameters,
  and widens `mu_dtype: MomentStorage` to accept dtypes or `StateCodec` instances (`CompandedCodec`, `SplitCodec`,
  `Blockwise8Codec`, `PairedStateCodec`, or custom codecs) with fused decode -> shape-cached `@jax.jit` FP32 EMA
  (`_adam_step`) -> encode and zero PRNG splits for deterministic codecs. Complex Adam keeps a real squared-magnitude
  moment from initialization and rejects `StateCodec`. Matrix optimizers (`muon`, `normuon`, `contramuon`,
  `contranormuon`, `trasmuon`, `aurora`, `riemannian_aurora`, `prism`, `rmnp`), `kron` (forwarding `forbidden_axes=(0,)`
  for `scanned_layers` and rejecting complex leaves with a `StateCodec`), `hyperball`, and `soda` accept `StateCodec` on
  `mu_dtype` (while `soda` rejects `StateCodec` on `state_dtype`); heavy-ball accumulators reject `ema_only` codecs
  (`CompandedCodec`, `Blockwise8Codec`, `LignaxQSpecCodec`), and `use_magma=True` rejects `StateCodec` across all
  optimizers. `pion` accepts `SplitCodec` (deterministic or stochastic); `galore_adamw` and `apollo_adamw` accept
  deterministic `SplitCodec` (rejecting `ema_only` and stochastic codecs, using buffer-level `jnp.where` for `"reset"`
  and decode -> rotate -> encode for `"transport"`). For encoded or sub-FP32 second moments, `_supported_momentum`
  discards finite stale first moments where the decoded second moment vanishes and `b2 > 0`. Keep the fresh gradient,
  bias-correction clock and nonfinite failures. Apply the same rule to GaLore before transport, APOLLO, and Pion after
  symmetry restoration when its second moments are enabled. Check the three-step spike in `tests/test_adam.py` and the
  [codec replay](../../../benchmarks/optimizer_state/adamw8.py). `CompandedCodec` and `Blockwise8Codec` widen stored
  BF16/FP16 scales via `_widen_scale_f32` (`_widen_bf16_exact` for BF16, `optimization_barrier` for FP16) so XLA GPU
  cannot elide intermediate scale rounding before code assignment. Setting `mu_dtype` to BF16 enables stochastic moment
  storage via `_storage._store_float_leaf`; GaLore and APOLLO cast plain float moments deterministically. `adamw8` owns
  its rounding key in `ScaleByAdamState.key` when `stochastic_rounding=True`.

- Raw global clipping (`[_matrix_runtime.py:_with_global_clip]`) precedes partitioning. Retain the raw dtype after
  scaling in working precision. On a forbidden spike or a nonfinite norm, zero all deltas and keep state, including the
  fallback, random streams and schedule clocks. The public Kron wrappers permit a clipped step when a refit is certain.
  Post-shaping RMS clipping applies to each logical tensor independently.

- Weight-decay, `params`, and terminal-wrapper ownership (`[adam.py:adamw]`, `[muon.py:scale_by_muon]`,
  `[muon.py:_build_unscaled_muon_branch]`, `[prism.py:_build_unscaled_prism_branch]`,
  `[aurora.py:_build_unscaled_aurora_branch]`, `[psgd.py:kron]`, `[pion.py:scale_by_pion]`, `[pion.py:pion]`,
  `[galore.py:galore_adamw]`, `[apollo.py:apollo_adamw]`, `[hyperball.py:apply_hyperball]`,
  `[hyperball.py:_partitioned_matrix_hyperball]`, `[soda.py:soda]`, `[sam.py:sam_perturbation]`): When `use_magma=True`,
  weight decay is fused inside `scale_by_*` prior to Magma masking (`adamw8` raises `ValueError` for `use_magma=True`
  when `quantize=True`, via `scale_by_adam`'s `StateCodec` guard); when `use_magma=False`, `scale_by_muon` rejects
  nonzero/scheduled `weight_decay` (`ValueError`) and outer wrappers chain `[../utils.py:_add_decayed_weights]` once
  after any cautious masking. Use an explicit FP32 decay rate even with low-precision parameters. Kron applies decay
  inside `scale_by_kron` with prefix and per-leaf masks. `galore_adamw` and `apollo_adamw` fuse weight decay and
  `-learning_rate` per leaf (`params` required whenever weight decay is nonzero/scheduled). `scale_by_pion.update`,
  `apply_hyperball.update` (and all `*_hyperball` wrappers), `soda.update`, and `sam_perturbation(adaptive=True)` always
  require `params is not None`. `apply_hyperball` and `scale_by_pion` are terminal transforms returning scaled parameter
  deltas; `pion` omits weight decay on the Pion branch; `*_hyperball` wrappers disable inner branch weight decay so
  `apply_hyperball` owns sphere-projected decay; `soda_*` wrappers take `(learning_rate, total_steps, ...)` to build
  internal WSD schedules and force `weight_decay=0.0` and `use_magma=False`.

- Wrapper signatures (`[hyperball.py]`, `[soda.py]`, `[../schedules/schedulefree.py]`): a wrapper takes every argument
  of the optimizer it wraps except the ones its method replaces, and keeps the base defaults. The allowed exclusions and
  changed defaults are listed in `tests/compat/test_optimizer_signatures.py`; a new base argument must be forwarded or
  added to that list.

- Optional Equinox specs & PSGD tensor rank (`[aurora.py:get_equinox_aurora_spec]`, `[prism.py:get_equinox_prism_spec]`,
  `[psgd.py:_init_factors]`): The Aurora and PRISM spec helpers import Equinox on demand and raise `ImportError` with
  installation instructions if the package is missing. PSGD Kron requires nonempty parameters with at most 13 logical
  axes. It removes singleton axes after separating an optional leading scan axis, then restores the original shape for
  updates. `Q0.5EQ1.5`, `EQ` and `QUAD` follow Li's `KronWhiten`. `[psgd.py:_resolve_preconditioner_mode]` maps the
  upstream spelling `Q0p5EQ1p5` to the same default in standalone and plan APIs. Fit on damped gradients or momentum.
  Apply the result to momentum whenever present. A fixed scale in `[2**-63, 2**63]` bypasses the initial fourth-moment
  estimate. Factors use FP32 or stochastically rounded BF16 storage, with complex64 for complex leaves. For `QUAD`,
  mirror the rounded lower triangle on the last two axes of a dense BF16 factor. Leave diagonal factors unchanged even
  with a leading scan axis [psgd.py:\_mirror_quad_rounding]. Keep FP32 Lipschitz estimates per logical layer and factor
  when tracking is enabled. All Kron wrappers use `"highest"` precision for both refits and gradient application by
  default. Reducing either precision can break agreement between sharded and local updates on GPUs. Scale the signal,
  target and bound together during large spikes. Saturate the saved bound when it exceeds FP32. Limit initial gain to
  `2**63`. For tiny damping or large explicit initialization, also bound the product of peak factor components at refit.
  Apply the rate before the dense product and apply a single diagonal to the gradient before multiplying by the adjoint.
  Restore units only for unclipped directions. The spike guard surrounds the entire optimizer chain.

- SOAP, Shampoo, GaLore and APOLLO emit FP32 deltas for BF16 and FP16 gradients, including the dense fallback leaves.
  Callers can apply these to masters before rounding the visible weights. APOLLO batches equal-shaped Threefry draws
  with the original per-leaf, per-refresh folded keys and uses scalar draws for RBG. Save the typed root key in
  `ScaleByAPOLLOState` only when redraws are enabled and a projection exists.

## Side Effects

- Eager submodule imports, schedule closures & PyTree/cache registration (`[__init__.py:__all__]`,
  `[codecs.py:EncodedStateLeaf]`, `[apollo.py:APOLLOLeafState]`, `[galore.py:GaLoreLeafState]`,
  `[psgd.py:_DEFAULT_KRON_SCHEDULE]`): Importing `auxinax.optim` imports the submodules in `__all__`, creates the shared
  Kron refit schedule and registers the three state types in JAX's PyTree registry. Blockwise8 dynamic codebooks and
  small-kernel DFT matrices are cached on demand (`[codecs.py:_dynamic_codebook_values]`,
  `[codecs.py:_dynamic_zero_code]`, `[convolution.py:_small_dft]`).

- Distributed SPMD collectives (`[../utils.py:_scaled_l2_norm]`, `[magma.py:apply_magma_internal]`,
  `[psgd.py:scale_by_kron]`, `[hyperball.py:_sphere_norm]`, `[sam.py:global_l2_norm]`): Emits cross-device reductions
  (`dist_reduce` / `jax.lax.psum` / `jax.lax.pmean` / `jax.lax.pmax` / `jax.lax.pmin`) across `axis_name` or
  partition/replicated axes when configured. Magma reduces cosine statistics across shards of a block and shares replica
  zero's entire typed key for a single Bernoulli draw. Kron uses the same `[../utils.py:_shared_prng_key]` helper so all
  replicas enter collective refits together. Draw one independent 1% balancing decision per logical tensor, including
  each scanned layer, in a single vector. Use direct selection for one multi-axis factor set. For multiple sets, gate
  the reductions together with one `_run_if`. Masked and single-axis leaves keep their slots in the random stream and
  cannot trigger the branch. Preserve the individual masks inside the branch and keep single-axis factors unchanged.
  Clocks and schedules must agree.

- Console logging (`[psgd.py:scale_by_kron]`, `[psgd.py:kron]`): Prints learning-rate guidance and
  preconditioner/momentum byte summaries to `stdout` on `jax.process_index() == 0` when `verbose=True`.

## Verification

- The top-level suites cover optimizer families, reference updates, complex policies, convolution layouts and compiled
  factor placement. Run them from the repository root with a 2-by-2 CPU mesh available.

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run pytest tests/test_*.py
  ```
