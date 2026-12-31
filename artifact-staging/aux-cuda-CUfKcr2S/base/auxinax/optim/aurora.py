"""Aurora optimizers for Auxinax.

This module implements the Aurora and Riemannian-Aurora matrix update rules from
Tilde Research's reference PyTorch release in Optax/Auxinax style.

The core transforms return positive, unscaled gradient-like updates. The public
`aurora` and `riemannian_aurora` helpers add decoupled weight decay and learning
rate scaling in the same style as `auxinax.optim.adam.adamw` and
`auxinax.optim.prism.prism`.

Aurora uses the release's FP32 CANS-12 schedule by default. Passing a positive
integer for ``polar_ns_iters`` selects that many simple quintic steps.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._matrix_runtime import (
    _matrix_moment_storage,
    _normalize_rows,
    _with_global_clip,
    apply_matrix_post_shape_lookahead,
    finish_matrix_runtime_step,
    init_matrix_magma_state,
    init_matrix_momentum_state,
    prepare_matrix_runtime_step,
)
from auxinax.optim._tensor_factors import auto_partition_matrix_update
from auxinax.optim.adam import adamw
from auxinax.optim.codecs import MomentStorage
from auxinax.optim.dimension_numbers import (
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
from auxinax.utils import (
    MomentumAccumulator,
    _add_decayed_weights,
    _fresh_prng_key,
    _has_nonzero_or_scheduled,
    _is_aux_leaf,
    _max_component,
    _require_trainable_tree,
    _scaled_array_l2_norm,
    _validate_grad_clip_max_amps,
    _validate_positive_static_scalar,
)

AuroraDimensionNumbers = MatrixDimensionNumbers
AuroraWeightDimNumOrFn = WeightDimNumOrFn

AuroraPolarSteps = int | Literal["cans12"]

# The release's Chebyshev-optimized cubic schedule, followed by three
# ordinary Newton–Schulz steps (tilde-research/aurora-release, src/polar.py).
_CANS12 = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
    (1.5, -0.5),
    (1.5, -0.5),
)


def get_equinox_aurora_spec(
    model: Any,
    skip_depthwise_conv: bool = True,
) -> optax.Params:
    """Generates an Aurora dimension spec tree for an Equinox model.

    This is the Aurora analogue of `get_equinox_prism_spec`.

    Features:
    - Uses structural replacement via `eqx.tree_at`, so it does not rely on
      object identity or fragile path matching.
    - Handles Equinox Linear, Conv, and ConvTranspose layers.
    - Optionally skips depthwise convolutions, routing them to the Adam branch.

    Args:
        model: Equinox model to generate specs for.
        skip_depthwise_conv: If True, depthwise convolutions are assigned `None`
            and therefore handled by the Adam fallback branch. Set to False to
            apply Aurora to all convolution kernels.

    Returns:
        A PyTree matching `model`, with `AuroraDimensionNumbers` on selected
        weight leaves and `None` elsewhere.
    """
    return _make_equinox_matrix_spec(model, skip_depthwise_conv=skip_depthwise_conv)


class ScaleByAuroraState(NamedTuple):
    """State for Aurora-style gradient transformations."""

    count: jax.Array
    mu: optax.Updates
    magma_s: Any
    key: jax.Array | None


def _guard_nonfinite_leaf(u: jax.Array) -> jax.Array:
    return jnp.where(jnp.all(jnp.isfinite(u)), u, jnp.zeros_like(u))


def _polar(
    G: jax.Array,
    *,
    iters: AuroraPolarSteps,
    eps: float,
    compute_dtype: jax.typing.DTypeLike,
    output_dtype: jax.typing.DTypeLike,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
    """Approximate the polar factor with CANS-12 or fixed quintic steps."""
    transposed = G.shape[-2] > G.shape[-1]
    matrix = G.mT if transposed else G
    # Normalize before casting. A finite FP32 momentum can exceed FP16 range.
    norm, scale = _scaled_array_l2_norm(matrix, axis=(-2, -1), keepdims=True)
    x = (matrix * scale / (norm + eps * scale)).astype(compute_dtype)

    def product(a, b):
        return jnp.matmul(a, b, precision=precision)

    if iters == "cans12":

        def step(value, coeffs):
            a, b = coeffs
            gram = product(value, value.mT)
            return a * value + product(b * gram, value), None

        x, _ = jax.lax.scan(step, x, jnp.asarray(_CANS12, jnp.float32))
    else:

        def quintic(_, value):
            gram = product(value, value.mT)
            b = -1.5 * gram + 0.5 * product(gram, gram)
            return 2.0 * value + product(b, value)

        x = jax.lax.fori_loop(0, iters, quintic, x)
    return (x.mT if transposed else x).astype(output_dtype)


def _aspect_scale_for_matrix(x: jax.Array) -> jax.Array:
    m, n = x.shape[-2], x.shape[-1]
    return jnp.asarray(max(1.0, float(m) / float(n)) ** 0.5, dtype=jnp.float32)


def _aurora_balanced_polar_matrix(
    update: jax.Array,
    *,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    eps: float = 1e-7,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> jax.Array:
    """Aurora's practical diagonal-preconditioned polar update for one matrix."""
    if update.ndim != 2:
        raise ValueError(
            f"Aurora matrix update expects rank-2 leaves, got {update.ndim=}"
        )

    m, n = update.shape
    if m <= n:
        return _polar(
            update,
            iters=polar_ns_iters,
            eps=eps,
            compute_dtype=polar_compute_dtype,
            output_dtype=polar_output_dtype,
            precision=precision,
        ).astype(jnp.float32)
    target_row_sq = jnp.float32(n / m)
    balanced = _normalize_rows(update.astype(jnp.float32), eps)
    for k in range(pp_iterations):
        U = _polar(
            balanced,
            iters=polar_ns_iters,
            eps=eps,
            compute_dtype=polar_compute_dtype,
            output_dtype=polar_output_dtype,
            precision=precision,
        ).astype(jnp.float32)
        if k < pp_iterations - 1:
            row_sq = jnp.maximum(
                jnp.sum(jnp.square(U), axis=-1, keepdims=True), eps * eps
            )
            balanced = balanced * jnp.power(target_row_sq / row_sq, pp_beta)

    return U * _aspect_scale_for_matrix(update)


def _solve_row_norm_multipliers(
    U: jax.Array,
    r: jax.Array,
    b: jax.Array,
    *,
    max_iter: int = 20,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> jax.Array:
    """Approximate solve of (r I - (P ∘ P)) λ = b, P=UU^T.

    The matvec avoids materializing P. This mirrors the reference CG solver but
    uses a fixed-length JAX loop with a carried convergence flag.
    """
    U = U.astype(jnp.float32)
    b = b.astype(jnp.float32)
    h_sq = jnp.square(jnp.sum(jnp.square(U), axis=-1))
    reg = jnp.maximum(jnp.max(h_sq) - r + 1e-3, 0.0)
    r_eff = r + reg

    def matvec(v):
        T = jnp.matmul(U.mT, v[:, None] * U, precision=precision)
        return r_eff * v - jnp.sum(jnp.matmul(U, T, precision=precision) * U, axis=-1)

    x0 = jnp.zeros_like(b)
    res0 = b
    p0 = res0
    rs0 = jnp.sum(jnp.square(res0))
    b_norm = jnp.maximum(jnp.linalg.norm(b), 1e-12)
    done0 = jnp.array(False, dtype=jnp.bool_)

    def active_body(state):
        x, res, p, rs_old, done = state
        Ap = matvec(p)
        denom = jnp.sum(p * Ap)
        active = jnp.logical_and(~done, denom >= 1e-30)
        alpha = rs_old / jnp.where(active, denom, 1.0)

        x_new = x + alpha * p
        res_new = res - alpha * Ap
        rs_new = jnp.sum(jnp.square(res_new))
        finite_rs = jnp.isfinite(rs_new)
        converged = jnp.sqrt(jnp.maximum(rs_new, 0.0)) < 1e-8 * b_norm
        done_new = done | (~active) | (~finite_rs) | converged

        beta = rs_new / jnp.maximum(rs_old, 1e-30)
        p_new = res_new + beta * p

        x = jnp.where(active, x_new, x)
        res = jnp.where(active, res_new, res)
        p = jnp.where(active & finite_rs & (~converged), p_new, p)
        rs_old = jnp.where(active & finite_rs, rs_new, rs_old)
        return x, res, p, rs_old, done_new

    def body_fn(_, state):
        return jax.lax.cond(state[4], lambda: state, lambda: active_body(state))

    x, _, _, _, _ = jax.lax.fori_loop(
        0, max_iter, body_fn, (x0, res0, p0, rs0, done0), unroll=False
    )
    return jnp.where(jnp.all(jnp.isfinite(x)), x, jnp.zeros_like(b))


def _riemannian_balanced_polar_matrix(
    G: jax.Array,
    *,
    outer_steps: int = 3,
    cg_steps: int = 20,
    riemannian_eta: float = 0.1,
    retraction_steps: int = 2,
    eps: float = 1e-7,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
) -> jax.Array:
    """Riemannian-Aurora balanced Stiefel update for one matrix."""
    # Loops stay rolled: unrolling the nested retraction and CG iterations made one
    # update take ~48 s and 90 s to compile on H100 GPUs, against 26 ms and 2.5 s.
    if G.ndim != 2:
        raise ValueError(
            f"Riemannian-Aurora matrix update expects rank-2 leaves, got {G.ndim=}"
        )

    G32 = G.astype(jnp.float32)
    m, n = G.shape
    r = jnp.asarray(n / m, dtype=jnp.float32)
    target_row_norm = jnp.sqrt(r)

    U0 = _polar(
        G32,
        iters=polar_ns_iters,
        eps=eps,
        compute_dtype=polar_compute_dtype,
        output_dtype=polar_output_dtype,
        precision=precision,
    ).astype(jnp.float32)

    if m <= n:
        return U0

    # The tangent solve is linear in G. Scale both terms of the trial
    # point together so its first row projection has the same direction.
    divisor = jnp.maximum(1, _max_component(G32) / 2.0**28)
    G32 = G32 / divisor

    def retract(Y):
        for i in range(retraction_steps):
            floor = eps / divisor if i == 0 else eps
            Y = _normalize_rows(Y, floor) * target_row_norm
            Y = _polar(
                Y,
                iters=polar_ns_iters,
                eps=eps,
                compute_dtype=polar_compute_dtype,
                output_dtype=polar_output_dtype,
                precision=precision,
            ).astype(jnp.float32)
        return Y

    def outer_body(_, U):
        UtG = jnp.matmul(U.mT, G32, precision=precision)
        B = 0.5 * (UtG + jnp.swapaxes(UtG, -1, -2))
        q = jnp.sum(G32 * U, axis=-1) - jnp.sum(
            jnp.matmul(U, B, precision=precision) * U, axis=-1
        )
        q = q - jnp.mean(q)

        lam = _solve_row_norm_multipliers(
            U, r, q, max_iter=cg_steps, precision=precision
        )
        lam = lam - jnp.mean(lam)

        S = B - jnp.matmul(U.mT, lam[:, None] * U, precision=precision)
        Z = G32 - jnp.matmul(U, S, precision=precision) - lam[:, None] * U
        finite = jnp.all(jnp.isfinite(Z))
        Y = retract(U / divisor + riemannian_eta * Z)
        return jnp.where(finite, Y, U)

    U = jax.lax.fori_loop(0, outer_steps, outer_body, U0, unroll=False)
    return U * _aspect_scale_for_matrix(G)


def _apply_matrix_rule(
    target: jax.Array,
    *,
    dim_nums: MatrixDimensionNumbers,
    riemannian: bool,
    pp_iterations: int,
    pp_beta: float,
    outer_steps: int,
    cg_steps: int,
    riemannian_eta: float,
    retraction_steps: int,
    eps: float,
    polar_ns_iters: AuroraPolarSteps,
    polar_compute_dtype: jax.typing.DTypeLike,
    polar_output_dtype: jax.typing.DTypeLike,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
    """Apply Aurora/Riemannian-Aurora to a leaf with optional reshape spec."""
    if _is_aux_leaf(target):
        return target

    def matrix_fn(x):
        if riemannian:
            return _riemannian_balanced_polar_matrix(
                x,
                outer_steps=outer_steps,
                cg_steps=cg_steps,
                riemannian_eta=riemannian_eta,
                retraction_steps=retraction_steps,
                eps=eps,
                polar_ns_iters=polar_ns_iters,
                polar_compute_dtype=polar_compute_dtype,
                polar_output_dtype=polar_output_dtype,
                precision=precision,
            )
        return _aurora_balanced_polar_matrix(
            x,
            pp_iterations=pp_iterations,
            pp_beta=pp_beta,
            eps=eps,
            polar_ns_iters=polar_ns_iters,
            polar_compute_dtype=polar_compute_dtype,
            polar_output_dtype=polar_output_dtype,
            precision=precision,
        )

    if target.ndim == 2 and _is_standard_2d_spec(dim_nums):
        return matrix_fn(target)

    reshape_fn, inverse_fn = _compute_matrix_reshape(target, dim_nums)
    target_flat = reshape_fn(target)
    out_flat = jax.vmap(matrix_fn)(target_flat)
    return inverse_fn(out_flat)


def _scale_by_aurora_impl(
    *,
    riemannian: bool,
    b1: float = 0.95,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    outer_steps: int = 3,
    cg_steps: int = 20,
    riemannian_eta: float = 0.1,
    retraction_steps: int = 2,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable | None = None,
    axis_name: str | None = None,
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    if not (0.0 <= b1 < 1.0):
        raise ValueError(f"b1 must be in [0, 1), got {b1}")
    if pp_iterations < 1:
        raise ValueError(f"pp_iterations must be >= 1, got {pp_iterations}")
    _validate_positive_static_scalar("pp_beta", pp_beta)
    _validate_positive_static_scalar("riemannian_eta", riemannian_eta)
    if outer_steps < 1:
        raise ValueError(f"outer_steps must be >= 1, got {outer_steps}")
    if cg_steps < 1:
        raise ValueError(f"cg_steps must be >= 1, got {cg_steps}")
    if retraction_steps < 1:
        raise ValueError(f"retraction_steps must be >= 1, got {retraction_steps}")
    if polar_ns_iters != "cans12" and (
        not isinstance(polar_ns_iters, int)
        or isinstance(polar_ns_iters, bool)
        or polar_ns_iters < 1
    ):
        raise ValueError("polar_ns_iters must be 'cans12' or a positive integer.")
    _validate_positive_static_scalar("eps", eps)

    if use_magma:
        validate_magma_args(magma_p, magma_tau)

    caller_name = "scale_by_riemannian_aurora" if riemannian else "scale_by_aurora"
    _validate_grad_clip_max_amps(grad_clip_max_amps)
    resolved_mu_storage = _matrix_moment_storage(
        mu_dtype,
        momentum_accumulator=momentum_accumulator,
        use_magma=use_magma,
        caller=caller_name,
    )
    polar_compute_dtype = jax.dtypes.canonicalize_dtype(polar_compute_dtype)
    polar_output_dtype = jax.dtypes.canonicalize_dtype(polar_output_dtype)
    if polar_ns_iters == "cans12" and polar_compute_dtype != jnp.float32:
        raise ValueError(
            "CANS-12 requires FP32 coefficients. Choose an integer polar_ns_iters for reduced precision."
        )
    for dtype in (polar_compute_dtype, polar_output_dtype):
        if dtype not in (jnp.float32, jnp.bfloat16, jnp.float16):
            raise ValueError(
                "Aurora polar dtypes must be float32, bfloat16 or float16."
            )

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_aurora")
        state_key = _fresh_prng_key(key)
        return ScaleByAuroraState(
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
            transform_name="scale_by_aurora",
        )
        jax.tree.map(
            lambda u, d: _validate_matrix_operand(u, d, "scale_by_aurora"),
            updates,
            resolved_dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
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
            keep_mu_f32=use_magma,
        )

        aurora_out = jax.tree.map(
            lambda target, dims: _apply_matrix_rule(
                target,
                dim_nums=dims,
                riemannian=riemannian,
                pp_iterations=pp_iterations,
                pp_beta=pp_beta,
                outer_steps=outer_steps,
                cg_steps=cg_steps,
                riemannian_eta=riemannian_eta,
                retraction_steps=retraction_steps,
                eps=eps,
                polar_ns_iters=polar_ns_iters,
                polar_compute_dtype=polar_compute_dtype,
                polar_output_dtype=polar_output_dtype,
                precision=precision,
            ),
            runtime.target_for_shape,
            resolved_dim_nums,
            is_leaf=_is_dimension_numbers_leaf,
        )
        aurora_out = apply_matrix_post_shape_lookahead(
            aurora_out,
            runtime,
            beta=b1,
            nesterov=nesterov,
            shape_nesterov=shape_nesterov,
            momentum_accumulator=momentum_accumulator,
        )
        final_updates, new_magma_s = finish_matrix_runtime_step(
            aurora_out,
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
            guard_fn=_guard_nonfinite_leaf if guard_nonfinite else None,
        )

        return final_updates, ScaleByAuroraState(
            count=runtime.count,
            mu=runtime.mu_cast,
            magma_s=new_magma_s,
            key=runtime.next_key,
        )

    tx = optax.GradientTransformation(init_fn, update_fn)
    return _with_global_clip(
        tx, raw_global_grad_clip, axis_name, permissive_spike_protection
    )


def scale_by_aurora(
    b1: float = 0.95,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable | None = None,
    axis_name: str | None = None,
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """Core practical Aurora transform.

    Returns unscaled, positive updates. Chain with
    `transform.scale_by_learning_rate` or use `aurora` below.
    """
    return _scale_by_aurora_impl(
        riemannian=False,
        b1=b1,
        pp_iterations=pp_iterations,
        pp_beta=pp_beta,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        grad_clip_max_amps=grad_clip_max_amps,
        weight_dimension_numbers=weight_dimension_numbers,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        axis_name=axis_name,
        guard_nonfinite=guard_nonfinite,
        key=key,
    )


def scale_by_riemannian_aurora(
    b1: float = 0.95,
    outer_steps: int = 3,
    cg_steps: int = 20,
    riemannian_eta: float = 0.1,
    retraction_steps: int = 2,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
    nesterov: bool = True,
    shape_nesterov: bool = True,
    bias_correction: bool = False,
    momentum_accumulator: MomentumAccumulator = "ema",
    mu_dtype: MomentStorage = None,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    grad_clip_max_amps: float | tuple[float, float] | None = (2.0, 10.0),
    weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable | None = None,
    axis_name: str | None = None,
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
) -> optax.GradientTransformation:
    """Core Riemannian-Aurora transform.

    This is much more expensive than practical Aurora and is mostly useful as a
    reference-quality balanced-Stiefel solver on moderate matrices.
    """
    return _scale_by_aurora_impl(
        riemannian=True,
        b1=b1,
        outer_steps=outer_steps,
        cg_steps=cg_steps,
        riemannian_eta=riemannian_eta,
        retraction_steps=retraction_steps,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        mu_dtype=mu_dtype,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        grad_clip_max_amps=grad_clip_max_amps,
        weight_dimension_numbers=weight_dimension_numbers,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        axis_name=axis_name,
        guard_nonfinite=guard_nonfinite,
        key=key,
    )


def _build_unscaled_aurora_branch(
    *,
    riemannian: bool,
    b1: float,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None,
    pp_iterations: int,
    pp_beta: float,
    outer_steps: int,
    cg_steps: int,
    riemannian_eta: float,
    retraction_steps: int,
    polar_ns_iters: AuroraPolarSteps,
    polar_compute_dtype: jax.typing.DTypeLike,
    polar_output_dtype: jax.typing.DTypeLike,
    precision: jax.lax.PrecisionLike,
    eps: float,
    nesterov: bool,
    shape_nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    grad_clip_max_amps: float | tuple[float, float] | None,
    mu_dtype: MomentStorage,
    axis_name: str | None,
    use_magma: bool,
    magma_p: float,
    magma_tau: float,
    guard_nonfinite: bool,
    key: jax.Array | None,
    weight_dimension_numbers: AuroraWeightDimNumOrFn | None,
) -> optax.GradientTransformation:
    """Build the unscaled Aurora direction branch shared by wrappers."""
    if riemannian:
        aurora_scale = scale_by_riemannian_aurora(
            b1=b1,
            outer_steps=outer_steps,
            cg_steps=cg_steps,
            riemannian_eta=riemannian_eta,
            retraction_steps=retraction_steps,
            polar_ns_iters=polar_ns_iters,
            polar_compute_dtype=polar_compute_dtype,
            polar_output_dtype=polar_output_dtype,
            precision=precision,
            eps=eps,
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
            guard_nonfinite=guard_nonfinite,
            key=key,
        )
    else:
        aurora_scale = scale_by_aurora(
            b1=b1,
            pp_iterations=pp_iterations,
            pp_beta=pp_beta,
            polar_ns_iters=polar_ns_iters,
            polar_compute_dtype=polar_compute_dtype,
            polar_output_dtype=polar_output_dtype,
            precision=precision,
            eps=eps,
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
            guard_nonfinite=guard_nonfinite,
            key=key,
        )

    components = [aurora_scale]
    if _has_nonzero_or_scheduled(weight_decay) and not use_magma:
        components.append(_add_decayed_weights(weight_decay, weight_decay_mask))

    return optax.chain(*components)


def _partitioned_aurora(
    *,
    riemannian: bool,
    learning_rate: optax.ScalarOrSchedule,
    b1: float,
    weight_decay: optax.ScalarOrSchedule,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None,
    pp_iterations: int,
    pp_beta: float,
    outer_steps: int,
    cg_steps: int,
    riemannian_eta: float,
    retraction_steps: int,
    polar_ns_iters: AuroraPolarSteps,
    polar_compute_dtype: jax.typing.DTypeLike,
    polar_output_dtype: jax.typing.DTypeLike,
    precision: jax.lax.PrecisionLike,
    eps: float,
    nesterov: bool,
    shape_nesterov: bool,
    bias_correction: bool,
    momentum_accumulator: MomentumAccumulator,
    grad_clip_max_amps: float | tuple[float, float] | None,
    raw_global_grad_clip: float | None,
    permissive_spike_protection: bool,
    mu_dtype: MomentStorage,
    axis_name: str | None,
    use_magma: bool,
    magma_p: float,
    magma_tau: float,
    guard_nonfinite: bool,
    key: jax.Array | None,
    adam_learning_rate: optax.ScalarOrSchedule | None,
    adam_b1: float,
    adam_b2: float,
    adam_eps: float,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None,
) -> optax.GradientTransformation:
    key_aurora, key_adam = jax.random.split(_fresh_prng_key(key), 2)

    if adam_learning_rate is None:
        adam_learning_rate = learning_rate

    partition = _make_matrix_partition_fns(
        aurora_weight_dimension_numbers,
        "aurora",
    )

    aurora_branch = _build_unscaled_aurora_branch(
        riemannian=riemannian,
        b1=b1,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        pp_iterations=pp_iterations,
        pp_beta=pp_beta,
        outer_steps=outer_steps,
        cg_steps=cg_steps,
        riemannian_eta=riemannian_eta,
        retraction_steps=retraction_steps,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key_aurora,
        weight_dimension_numbers=partition.masked_specs,
    )

    tx = optax.partition(
        transforms={
            "aurora": optax.chain(
                aurora_branch,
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
                nesterov=nesterov,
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


def aurora(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    weight_decay: optax.ScalarOrSchedule = 0.025,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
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
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
) -> optax.GradientTransformation:
    """Aurora optimizer with automatic matrix/Adam partitioning.

    Matrix leaves are optimized by Aurora. Non-matrix leaves are optimized by
    AdamW. By default, all 2D leaves are Aurora leaves; pass
    `aurora_weight_dimension_numbers` to opt in convolution kernels or to change
    which axes form the Aurora matrix. Only tall matrices need row balancing.
    The default ``polar_ns_iters="cans12"`` uses the release's FP32 polar
    schedule. Pass a positive integer for fixed quintic steps.
    """
    return _partitioned_aurora(
        riemannian=False,
        learning_rate=learning_rate,
        b1=b1,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        pp_iterations=pp_iterations,
        pp_beta=pp_beta,
        outer_steps=3,
        cg_steps=20,
        riemannian_eta=0.1,
        retraction_steps=2,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key,
        adam_learning_rate=adam_learning_rate,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        aurora_weight_dimension_numbers=aurora_weight_dimension_numbers,
    )


def riemannian_aurora(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.95,
    weight_decay: optax.ScalarOrSchedule = 0.025,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    outer_steps: int = 3,
    cg_steps: int = 20,
    riemannian_eta: float = 0.1,
    retraction_steps: int = 2,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    polar_compute_dtype: jax.typing.DTypeLike = jnp.float32,
    polar_output_dtype: jax.typing.DTypeLike = jnp.float32,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.HIGHEST,
    eps: float = 1e-7,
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
    guard_nonfinite: bool = True,
    key: jax.Array | None = None,
    adam_learning_rate: optax.ScalarOrSchedule | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    aurora_weight_dimension_numbers: AuroraWeightDimNumOrFn | None = None,
) -> optax.GradientTransformation:
    """Riemannian-Aurora optimizer with automatic matrix/Adam partitioning."""
    return _partitioned_aurora(
        riemannian=True,
        learning_rate=learning_rate,
        b1=b1,
        weight_decay=weight_decay,
        weight_decay_mask=weight_decay_mask,
        pp_iterations=2,
        pp_beta=0.5,
        outer_steps=outer_steps,
        cg_steps=cg_steps,
        riemannian_eta=riemannian_eta,
        retraction_steps=retraction_steps,
        polar_ns_iters=polar_ns_iters,
        polar_compute_dtype=polar_compute_dtype,
        polar_output_dtype=polar_output_dtype,
        precision=precision,
        eps=eps,
        nesterov=nesterov,
        shape_nesterov=shape_nesterov,
        bias_correction=bias_correction,
        momentum_accumulator=momentum_accumulator,
        grad_clip_max_amps=grad_clip_max_amps,
        raw_global_grad_clip=raw_global_grad_clip,
        permissive_spike_protection=permissive_spike_protection,
        mu_dtype=mu_dtype,
        axis_name=axis_name,
        use_magma=use_magma,
        magma_p=magma_p,
        magma_tau=magma_tau,
        guard_nonfinite=guard_nonfinite,
        key=key,
        adam_learning_rate=adam_learning_rate,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        aurora_weight_dimension_numbers=aurora_weight_dimension_numbers,
    )
