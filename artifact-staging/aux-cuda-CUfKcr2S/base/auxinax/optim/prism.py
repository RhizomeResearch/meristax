"""PRISM matrix optimizers.

PRISM routes rank-2 leaves to the matrix branch by default and sends other
leaves to AdamW. ``mode="original"`` uses the shared Muon-family
Newton-Schulz coefficient plumbing; ``mode="bidirectional"`` keeps its separate
inverse-root coefficients.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._matrix_runtime import (
    _matrix_moment_storage,
    _with_global_clip,
    apply_matrix_post_shape_lookahead,
    finish_matrix_runtime_step,
    init_matrix_magma_state,
    init_matrix_momentum_state,
    prepare_matrix_runtime_step,
)
from auxinax.optim._tensor_factors import (
    auto_partition_matrix_update,
    validate_dimension,
)
from auxinax.optim.adam import adamw
from auxinax.optim.codecs import MomentStorage
from auxinax.optim.convolution import ConvLayout, calibrate_kernel, fourier_direction
from auxinax.optim.dimension_numbers import (
    DimNumsTree,
    MatrixDimensionNumbers,
    WeightDimNumOrFn,
    _compute_matrix_reshape,
    _is_dimension_numbers_leaf,
    _is_standard_2d_spec,
    _make_equinox_matrix_spec,
    _make_matrix_partition_fns,
    _resolve_update_dimension_numbers,
    _validate_matrix_operand,
)
from auxinax.optim.magma import validate_magma_args
from auxinax.optim.orthogonalization import (
    MUON_NS_COEFFS,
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
    _norm_prescale,
    _require_trainable_tree,
    _validate_beta_static_scalar,
    _validate_grad_clip_max_amps,
    _validate_nonnegative_static_scalar,
    _validate_positive_static_scalar,
)

_INV_FOURTH_ROOT_COEFFS = (
    (3.85003, -10.8539, 8.61893),
    (1.80992, -0.587778, 0.0647852),
    (1.50394, -0.594516, 0.121161),
    (45 / 32, -9 / 16, 5 / 32),
)


PrismDimensionNumbers = MatrixDimensionNumbers
_is_prism_leaf = _is_dimension_numbers_leaf
_compute_prism_reshape = _compute_matrix_reshape


def get_equinox_prism_spec(
    model: Any,
    skip_depthwise_conv: bool = True,
) -> DimNumsTree:
    """
    Generates a PRISM dimension spec tree for an Equinox model.

    Features:
    - Robust: Uses structural replacement (eqx.tree_at) instead of object identity.
    - Comprehensive: Handles Linear, Conv, and ConvTranspose.
    - Smart: Optionally skips Depthwise Convolutions (groups == in_channels).

    Args:
        model: The Equinox model to generate specs for.
        skip_depthwise_conv: If True (default), depthwise convolutions are handled
            by Adam instead of PRISM. Set to False to apply PRISM to all convolutions.
    """
    return _make_equinox_matrix_spec(model, skip_depthwise_conv=skip_depthwise_conv)


def _prism_components(g, m_raw, target, gamma):
    # A common factor leaves the polar direction unchanged. Apply it before
    # subtracting opposite large gradients or damping the innovation.
    scale = 0.25 / jnp.maximum(1.0, gamma)
    return target * scale, (g * scale - m_raw * scale) * gamma, scale


def _apply_prism_math(
    g,
    m_raw,
    m_target,
    gamma,
    ns_iters,
    ns_coeffs,
    preconditioning: MuonPreconditioning,
):
    """Use the top block of the polar factor of [M_target; γ (G - M_raw)]."""
    target, innovation, scale = _prism_components(g, m_raw, m_target, gamma)
    # AOL and Schatten regularize the Gram matrix, not the input.
    floor = scale**2 if preconditioning in ("aol", "schatten") else scale
    shaped = quintic_newton_schulz(
        jnp.concatenate((target, innovation), axis=-2),
        ns_coeffs,
        ns_steps=ns_iters,
        preconditioning=preconditioning,
        eps=1e-8 * floor,
    )
    return shaped[..., : m_raw.shape[-2], :]


def _sym(matrix: jax.Array) -> jax.Array:
    """Suppress asymmetric rounding drift in Gram iterations."""
    return 0.5 * (matrix + matrix.mT)


def _double_sided_inv_fourth_root(
    left: jax.Array,
    target: jax.Array,
    right: jax.Array,
    steps: int,
    eps: float,
    scale: float,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
    """Approximate left^(-1/4) @ target @ right^(-1/4) with scaled polynomials."""
    mm = partial(jnp.matmul, precision=precision)

    def normalize(gram):
        identity = jnp.eye(gram.shape[-1], dtype=gram.dtype)
        # Each Gram comes from unit-Frobenius inputs plus a diagonal ridge.
        norm = jnp.maximum(jnp.linalg.norm(gram), 1e-30) * 1.05
        return gram / norm + eps * identity, identity, norm

    def advance(gram, identity, coeffs):
        a, b, c = coeffs
        factor = _sym(a * identity + b * gram + c * _sym(mm(gram, gram)))
        square = _sym(mm(factor, factor))
        # The polynomial commutes with the Gram in exact arithmetic. Applying
        # its square on both sides limits roundoff in nearly null directions.
        return _sym(mm(mm(square, gram), square)), factor

    left, eye_l, norm_l = normalize(left)
    right, eye_r, norm_r = normalize(right)
    for i in range(steps):
        a, b, c = _INV_FOURTH_ROOT_COEFFS[min(i, len(_INV_FOURTH_ROOT_COEFFS) - 1)]
        coeffs = a / scale, b / scale**5, c / scale**9
        left, factor_l = advance(left, eye_l, coeffs)
        right, factor_r = advance(right, eye_r, coeffs)
        target = mm(mm(factor_l, target), factor_r)

    return target * norm_l**-0.25 * norm_r**-0.25


def _shampoo_prism_math(
    m_target: jax.Array,
    m_raw: jax.Array,
    g: jax.Array,
    gamma_l: float,
    gamma_r: float,
    inv_steps: int,
    inv_eps: float,
    inv_scale: float,
    eps_gram: float,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> jax.Array:
    """Shape the momentum on both sides using Grams of signal and innovation."""
    gamma = jnp.maximum(gamma_l, gamma_r)
    signal, noise, _ = _prism_components(
        g.astype(jnp.float32),
        m_raw.astype(jnp.float32),
        m_target.astype(jnp.float32),
        gamma,
    )
    # Stay in scaled units. The joint norm itself can exceed FP32 even
    # when the normalized direction and every entry are representable.
    peak = jnp.maximum(jnp.max(jnp.abs(signal)), jnp.max(jnp.abs(noise)))
    scale = _norm_prescale(peak)
    signal, noise = signal * scale, noise * scale
    energy = jnp.sum(signal**2) + jnp.sum(noise**2)
    gain = jax.lax.rsqrt(jnp.where(energy == 0, 1, energy))
    signal, noise = signal * gain, noise * gain
    denom = jnp.where(gamma == 0, 1, gamma)

    def gram(x, d, damping):
        mm = partial(jnp.matmul, precision=precision)
        matrix = mm(x, x.mT) + (damping / denom) ** 2 * mm(d, d.mT)
        return _sym(matrix) + eps_gram * jnp.eye(x.shape[-2], dtype=x.dtype)

    return _double_sided_inv_fourth_root(
        gram(signal, noise, gamma_l),
        signal,
        gram(signal.mT, noise.mT, gamma_r),
        steps=inv_steps,
        eps=inv_eps,
        scale=inv_scale,
        precision=precision,
    )


def _prism_ortho_step(
    updates: jax.Array,
    mu_raw: jax.Array,
    gamma: float,
    ns_iters: int,
    ns_coeffs: jax.Array | None,
    mu_nest: jax.Array | None = None,
    dim_nums: PrismDimensionNumbers | ConvLayout | None = None,
    mode: str = "original",
    preconditioning: MuonPreconditioning = "frobenius",
    inv_steps: int = 6,
    inv_eps: float = 1e-5,
    inv_scale: float = 1.001,
    eps_gram: float = 1e-6,
    gamma_l: float | None = None,
    gamma_r: float | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> jax.Array:
    """Orchestrates PRISM spectral shaping with mode selection.

    Modes:
        'original':      Newton-Schulz on augmented [M; γD].  Uses `ns_iters`.
        'bidirectional': H_L^{-1/4} M H_R^{-1/4} (Shampoo-style).  Uses `inv_steps`.
                         Shapes both left and right singular-vector spaces.
    """
    # Passthrough (partitioned-away or non-matrix leaves)
    if dim_nums is None or isinstance(dim_nums, optax.MaskedNode):
        return mu_nest if mu_nest is not None else mu_raw
    _validate_matrix_operand(updates, dim_nums, "scale_by_prism")

    m_target_eff = mu_nest if mu_nest is not None else mu_raw
    if isinstance(dim_nums, ConvLayout) and dim_nums.mode == "fourier":
        if mode != "original" or ns_coeffs is None:
            raise ValueError(
                "Bidirectional PRISM requires a flatten convolution layout."
            )
        direction = fourier_direction(
            dim_nums,
            m_target_eff,
            lambda block, coeffs: quintic_newton_schulz(
                block, coeffs, ns_steps=ns_iters, preconditioning=preconditioning
            ),
            gamma * (updates - mu_raw),
            polar_args=(ns_coeffs,),
        )
        return calibrate_kernel(direction, dim_nums.target_rms, 1e-8)
    if mode == "original":
        assert ns_coeffs is not None
        shape = lambda g, m, t: _apply_prism_math(
            g, m, t, gamma, ns_iters, ns_coeffs, preconditioning
        )
    else:
        shape = lambda g, m, t: _shampoo_prism_math(
            t,
            m,
            g,
            gamma if gamma_l is None else gamma_l,
            gamma if gamma_r is None else gamma_r,
            inv_steps,
            inv_eps,
            inv_scale,
            eps_gram,
            precision,
        )

    if updates.ndim == 2 and _is_standard_2d_spec(dim_nums):
        return shape(updates, mu_raw, m_target_eff)
    reshape, restore = _compute_prism_reshape(updates, dim_nums)
    return restore(
        jax.vmap(shape)(reshape(updates), reshape(mu_raw), reshape(m_target_eff))
    )


class ScaleByPrismState(NamedTuple):
    """State for the PRISM gradient transformation."""

    count: jax.Array
    mu: optax.Updates
    magma_s: Any
    key: jax.Array | None


def scale_by_prism(
    b1: float = 0.95,
    gamma: float = 1.0,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    mode: str = "original",
    preconditioning: MuonPreconditioning = "frobenius",
    inv_steps: int = 6,
    inv_eps: float = 1e-5,
    inv_scale: float = 1.001,
    eps_gram: float = 1e-6,
    gamma_l: float | None = None,
    gamma_r: float | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    weight_dimension_numbers: WeightDimNumOrFn | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable | None = None,
    axis_name: str | None = None,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """The core PRISM gradient transformation.

    Implements the core logic of momentum accumulation, innovation computation,
    and spectral shaping via Newton-Schulz orthogonalization.

    Args:
        b1: Exponential decay rate for the first moment (momentum).
        gamma: Damping coefficient for the innovation term. Controls the "anisotropy"
            of the spectral shaping.
        ns_iters: Number of Newton-Schulz iterations for orthogonalization.
        ns_coeffs: Newton-Schulz coefficient preset or coefficients for
            ``mode='original'``. Supports ``"standard"``, ``"dion"``,
            ``"polar_express"``, a single ``(a, b, c)`` tuple, or an ordered
            per-step ``(n, 3)`` schedule.
        mode: Spectral shaping algorithm. 'original' uses Newton-Schulz on the
            augmented matrix. 'bidirectional' applies Shampoo-style bilateral shaping.
        preconditioning: Newton-Schulz input preconditioning for ``mode='original'``.
            Ignored by ``mode='bidirectional'``.
        inv_steps: Iteration count for the matmul-invroot polynomial (mode bidirectional).
        inv_eps: Regularization epsilon inside the iterative inverse root.
        inv_scale: Coefficient scaling factor (>1.0 for conservative convergence).
        eps_gram: Regularization added to gram matrices before inversion.
        gamma_l: Left-side innovation damping (bidirectional only). Defaults to `gamma`.
        gamma_r: Right-side innovation damping (bidirectional only). Defaults to `gamma`.
        precision: Numerical precision for bidirectional matmuls. Defaults to HIGHEST for
            eigenvalue-sensitive iterations.
        nesterov: Whether to use Nesterov momentum.
        shape_nesterov: If True, applies spectral shaping to the Nesterov-accelerated
            momentum. If False, shapes the raw momentum.
        bias_correction: Whether to apply bias correction to the momentum.
        momentum_accumulator: ``"ema"`` for exponential moving average momentum,
            or ``"heavy_ball"`` for heavy-ball accumulation.
        mu_dtype: Data type for the momentum accumulator.
        raw_global_grad_clip: Threshold for global gradient norm clipping *before*
            momentum update.
        permissive_spike_protection: If False, completely skips updates when
            `raw_global_grad_clip` is triggered. If True, clips and proceeds.
        grad_clip_max_amps: Configuration for post-shaping clipping. Can be a float
            (max RMS) or a tuple (max RMS, max Abs).
        weight_dimension_numbers: Specification for reshaping tensors. If provided,
            `params` must be passed to `update`.
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        weight_decay: Weight decay applied to PRISM.
        weight_decay_mask: A mask for weight decay.
        axis_name: Axis name for distributed (SPMD) global norm reduction.
        key: Initial PRNG key.

    Returns:
        An `optax.GradientTransformation`.

    References:
        Yang, Y. (2026). PRISM: Structured Optimization via Anisotropic Spectral Shaping.
        arXiv preprint arXiv:2602.03096.

        Cesista, F. L. (2026). Bidirectional-PRISM: Kronecker-Factored Optimization
        via Anisotropic Spectral Shaping.
        URL: https://leloykun.github.io/ponder/shampoo-prism/
    """
    _validate_beta_static_scalar("b1", b1)
    _validate_nonnegative_static_scalar("gamma", gamma)
    if mode == "original":
        validate_dimension("ns_iters", ns_iters)
    elif mode == "bidirectional":
        validate_dimension("inv_steps", inv_steps)
        _validate_positive_static_scalar("inv_scale", inv_scale)
        _validate_nonnegative_static_scalar("inv_eps", inv_eps)
        _validate_nonnegative_static_scalar("eps_gram", eps_gram)
        _validate_nonnegative_static_scalar("gamma_l", gamma_l)
        _validate_nonnegative_static_scalar("gamma_r", gamma_r)
    else:
        raise ValueError(
            f"Unknown PRISM mode: {mode!r}. Expected 'original' or 'bidirectional'."
        )
    if use_magma:
        validate_magma_args(magma_p, magma_tau)

    _validate_grad_clip_max_amps(grad_clip_max_amps)
    resolved_mu_storage = _matrix_moment_storage(
        mu_dtype,
        momentum_accumulator=momentum_accumulator,
        use_magma=use_magma,
        caller="scale_by_prism",
    )

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_prism")
        state_key = _fresh_prng_key(key)
        return ScaleByPrismState(
            count=jnp.zeros([], jnp.int32),
            mu=init_matrix_momentum_state(params, resolved_mu_storage),
            magma_s=init_matrix_magma_state(params, use_magma),
            key=state_key,
        )

    @auto_partition_matrix_update
    def update_fn(updates, state, params=None):
        resolved_dim_nums = _resolve_update_dimension_numbers(
            weight_dimension_numbers,
            params=params,
            updates=updates,
            transform_name="scale_by_prism",
        )
        jax.tree.map(
            lambda u, d: _validate_matrix_operand(u, d, "scale_by_prism"),
            updates,
            resolved_dim_nums,
            is_leaf=_is_prism_leaf,
        )

        runtime = prepare_matrix_runtime_step(
            updates,
            count=state.count,
            mu=state.mu,
            key=state.key,
            beta=b1,
            nesterov=nesterov,
            shape_nesterov=shape_nesterov,
            bias_correction=bias_correction,
            momentum_accumulator=momentum_accumulator,
            mu_dtype=resolved_mu_storage,
            use_magma=use_magma,
            keep_mu_f32=True,
        )

        resolved_ns_coeffs = (
            resolve_ns_coeffs(ns_coeffs, ns_iters) if mode == "original" else None
        )
        prism_out = jax.tree.map(
            lambda g, m, target, dims: _prism_ortho_step(
                g,
                m,
                gamma,
                ns_iters,
                resolved_ns_coeffs,
                mu_nest=target,
                dim_nums=dims,
                mode=mode,
                preconditioning=preconditioning,
                inv_steps=inv_steps,
                inv_eps=inv_eps,
                inv_scale=inv_scale,
                eps_gram=eps_gram,
                gamma_l=gamma_l,
                gamma_r=gamma_r,
                precision=precision,
            ),
            runtime.gradients,
            runtime.mu_f32,
            runtime.target_for_shape,
            resolved_dim_nums,
            is_leaf=_is_prism_leaf,
        )
        prism_out = apply_matrix_post_shape_lookahead(
            prism_out,
            runtime,
            beta=b1,
            nesterov=nesterov,
            shape_nesterov=shape_nesterov,
            momentum_accumulator=momentum_accumulator,
        )
        final_updates, new_magma_s = finish_matrix_runtime_step(
            prism_out,
            runtime,
            params=params,
            magma_s=state.magma_s,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            grad_clip_max_amps=grad_clip_max_amps,
            axis_name=axis_name,
        )

        return final_updates, ScaleByPrismState(
            count=runtime.count,
            mu=runtime.mu_cast,
            magma_s=new_magma_s,
            key=runtime.next_key,
        )

    tx = optax.GradientTransformation(init_fn, update_fn)
    return _with_global_clip(
        tx, raw_global_grad_clip, axis_name, permissive_spike_protection
    )


def _build_unscaled_prism_branch(
    *,
    b1: float,
    gamma: float,
    ns_iters: int,
    ns_coeffs: MuonNsCoeffs,
    mode: str,
    preconditioning: MuonPreconditioning,
    inv_steps: int,
    inv_eps: float,
    inv_scale: float,
    eps_gram: float,
    gamma_l: float | None,
    gamma_r: float | None,
    precision: jax.lax.PrecisionLike,
    nesterov: bool,
    shape_nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    mu_dtype: MomentStorage,
    grad_clip_max_amps: float | tuple[float, float] | None,
    weight_dimension_numbers: WeightDimNumOrFn | None,
    use_magma: bool,
    magma_p: float,
    magma_tau: float,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: Any | Callable | None,
    axis_name: str | None,
    key: jax.Array,
) -> optax.GradientTransformation:
    """Build the unscaled PRISM direction branch shared by wrappers."""
    components = [
        scale_by_prism(
            b1=b1,
            gamma=gamma,
            ns_iters=ns_iters,
            ns_coeffs=ns_coeffs,
            mode=mode,
            preconditioning=preconditioning,
            inv_steps=inv_steps,
            inv_eps=inv_eps,
            inv_scale=inv_scale,
            eps_gram=eps_gram,
            gamma_l=gamma_l,
            gamma_r=gamma_r,
            precision=precision,
            nesterov=nesterov,
            shape_nesterov=shape_nesterov,
            bias_correction=bias_correction,
            momentum_accumulator=momentum_accumulator,
            mu_dtype=mu_dtype,
            grad_clip_max_amps=grad_clip_max_amps,
            weight_dimension_numbers=weight_dimension_numbers,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            weight_decay=weight_decay if use_magma else 0.0,
            weight_decay_mask=weight_decay_mask if use_magma else None,
            axis_name=axis_name,
            key=key,
        ),
    ]

    if _has_nonzero_or_scheduled(weight_decay) and not use_magma:
        components.append(_add_decayed_weights(weight_decay, weight_decay_mask))

    return optax.chain(*components)


def prism(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    gamma: float = 1.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    ns_iters: int = 5,
    ns_coeffs: MuonNsCoeffs = MUON_NS_COEFFS,
    mode: str = "original",
    preconditioning: MuonPreconditioning = "frobenius",
    inv_steps: int = 6,
    inv_eps: float = 1e-5,
    inv_scale: float = 1.001,
    eps_gram: float = 1e-6,
    gamma_l: float | None = None,
    gamma_r: float | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    mu_dtype: MomentStorage = None,
    axis_name: str | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    key: jax.Array | None = None,
    # Partitioning Arguments
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    prism_weight_dimension_numbers: WeightDimNumOrFn | None = None,
    adam_nesterov: bool | None = None,
) -> optax.GradientTransformation:
    """PRISM optimizer with automatic matrix/AdamW partitioning.

    This function creates a composite optimizer that partitions parameters into two groups:
    1. 'prism': Matrices (or tensors with explicit specs) optimized via Spectral Shaping.
    2. 'adam': Vectors, Scalars, and other parameters optimized via standard AdamW.

    Args:
        learning_rate: The global learning rate for the PRISM branch.
        b1: Momentum coefficient for PRISM.
        gamma: Innovation damping coefficient for PRISM.
        weight_decay: Weight decay applied to both PRISM and Adam branches.
        weight_decay_mask: Optional mask for weight decay.
        ns_iters: Number of Newton-Schulz iterations for PRISM.
        ns_coeffs: Newton-Schulz coefficient preset or coefficients for
            ``mode='original'``. Supports ``"standard"``, ``"dion"``,
            ``"polar_express"``, a single ``(a, b, c)`` tuple, or an ordered
            per-step ``(n, 3)`` schedule.
        mode: Spectral shaping algorithm for the PRISM branch.
            'original': Newton-Schulz on augmented [M; γD] (default, uses `ns_iters`).
            'bidirectional': Shampoo-style bilateral shaping (uses `inv_steps`).
        preconditioning: Newton-Schulz input preconditioning for original mode.
            Ignored by bidirectional mode.
        inv_steps: Polynomial iterations for mode 'bidirectional'.
        inv_eps: Regularization for the iterative inverse root solver.
        inv_scale: Convergence scaling (>1.0). Default 1.001.
        eps_gram: Gram matrix regularization epsilon. Default 1e-6.
        gamma_l: Left innovation damping (bidirectional only). Defaults to `gamma`.
        gamma_r: Right innovation damping (bidirectional only). Defaults to `gamma`.
        precision: Numerical precision for bidirectional matmuls. Defaults to HIGHEST for
            eigenvalue-sensitive iterations.
        nesterov: Whether to use Nesterov acceleration in PRISM.
        shape_nesterov: Whether to shape the Nesterov momentum or raw momentum.
        bias_correction: Whether to enable bias correction in PRISM.
        momentum_accumulator: ``"ema"`` for exponential moving average momentum,
            or ``"heavy_ball"`` for heavy-ball accumulation.
        grad_clip_max_amps: Post-shaping clipping configuration (RMS, Abs).
        raw_global_grad_clip: Global gradient norm clipping threshold.
        permissive_spike_protection: Behavior when global clip is triggered (Clip vs Skip).
        mu_dtype: Dtype for momentum accumulators.
        axis_name: Axis name for distributed (SPMD) global norm reduction.
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
            The conditional expected multiplier on the proposed update is magma_p
            times the current alignment score.
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        key: Initial PRNG key for Magma's Bernoulli sampling.
        adam_learning_rate: Learning rate for the Adam branch. Defaults to `learning_rate`.
        adam_b1: Beta1 for Adam.
        adam_b2: Beta2 for Adam.
        adam_eps: Epsilon for Adam.
        prism_weight_dimension_numbers: Optional PyTree of `PrismDimensionNumbers`.
            - If None (default): Automatically selects all 2D parameters for PRISM.
            - If provided: Uses the spec to select PRISM parameters. Leaves set to None
              fall back to Adam.

    Returns:
        A `optax.GradientTransformation` that handles the partitioned optimization.

    References:
        Yang, Y. (2026). PRISM: Structured Optimization via Anisotropic Spectral Shaping.
        arXiv preprint arXiv:2602.03096.

        Cesista, F. L. (2026). Bidirectional-PRISM: Kronecker-Factored Optimization
        via Anisotropic Spectral Shaping.
        URL: https://leloykun.github.io/ponder/shampoo-prism/
    """
    key_prism, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    partition = _make_matrix_partition_fns(prism_weight_dimension_numbers, "prism")

    prism_branch = _build_unscaled_prism_branch(
        b1=b1,
        gamma=gamma,
        ns_iters=ns_iters,
        ns_coeffs=ns_coeffs,
        mode=mode,
        preconditioning=preconditioning,
        inv_steps=inv_steps,
        inv_eps=inv_eps,
        inv_scale=inv_scale,
        eps_gram=eps_gram,
        gamma_l=gamma_l,
        gamma_r=gamma_r,
        precision=precision,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        grad_clip_max_amps=grad_clip_max_amps,
        weight_dimension_numbers=partition.masked_specs,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        axis_name=axis_name,
        key=key_prism,
    )

    tx = optax.partition(
        transforms={
            "prism": optax.chain(
                prism_branch,
                optax.scale_by_learning_rate(learning_rate),
            ),
            "adam": adamw(
                learning_rate=adam_learning_rate,
                b1=adam_b1,
                b2=adam_b2,
                eps=adam_eps,
                weight_decay=weight_decay,
                weight_decay_mask=weight_decay_mask,
                mu_dtype=mu_dtype,
                nesterov=nesterov if adam_nesterov is None else adam_nesterov,
                use_magma=use_magma,
                magma_p=magma_p,
                magma_tau=magma_tau,
                axis_name=axis_name,
                key=key_adam,
            ),
        },
        param_labels=partition.labels,
    )
    return _with_global_clip(
        tx, raw_global_grad_clip, axis_name, permissive_spike_protection
    )
