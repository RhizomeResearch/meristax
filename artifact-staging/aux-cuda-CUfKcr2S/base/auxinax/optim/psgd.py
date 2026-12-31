import math
import string
from collections.abc import Callable
from enum import Enum
from functools import partial
from numbers import Real
from typing import Any, NamedTuple, cast

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import optax
from jax import vmap

from auxinax.optim._matrix_runtime import (
    _clip_per_tensor_rms,
    _matrix_moment_storage,
    _tree_where_scalar,
    _with_global_clip,
)
from auxinax.optim._tensor_factors import (
    auto_partition_matrix_update,
    factor_sharding,
    normal_draws,
    place_factor,
)
from auxinax.optim.codecs import (
    MomentStorage,
    StateCodec,
    tree_state_nbytes,
)
from auxinax.optim.magma import apply_magma_internal, validate_magma_args
from auxinax.utils import (
    _apply_weight_decay_tree,
    _fresh_prng_key,
    _global_clip,
    _has_nonzero_or_scheduled,
    _init_first_moment_tree,
    _init_magma_state,
    _is_aux_leaf,
    _map_with_keys,
    _max_component,
    _prepare_first_moment_runtime,
    _reject_complex_tree,
    _require_trainable_tree,
    _resolve_mask,
    _resolve_scalar,
    _run_if,
    _safe_increment,
    _shared_prng_key,
    _squared_magnitude_f32,
    _store_moment_tree,
    _validate_beta_static_scalar,
    _validate_grad_clip_max_amps,
    _validate_nonnegative_static_scalar,
    add_tiny,
    dist_reduce,
)


class PreconditionerMode(str, Enum):
    """Whitening geometries from Li's PSGD Kron.

    Q0P5EQ1P5 fits Q with an online Procrustes rotation. EQ keeps Q upper
    triangular and uses triangular solves. QUAD applies a two-sided
    quadratic update and restores Hermitian symmetry.
    """

    EQ = "EQ"
    Q0P5EQ1P5 = "Q0.5EQ1.5"
    QUAD = "QUAD"


def _resolve_preconditioner_mode(mode: str | PreconditionerMode) -> PreconditionerMode:
    if mode == "Q0p5EQ1p5":
        return PreconditionerMode.Q0P5EQ1P5
    try:
        return PreconditionerMode(mode)
    except ValueError as error:
        raise ValueError(f"Invalid preconditioner_mode: {mode!r}.") from error


class GradClipMode(str, Enum):
    """Supported gradient clipping modes."""

    PER_TENSOR_RMS = "per_tensor_rms"
    GLOBAL_RMS = "global_rms"


class KronState(NamedTuple):
    """State for the Kronecker-factored preconditioner optimizer.

    Attributes:
        count: Step counter (int32).
        mu: Momentum accumulator (first moment). None if b1=0.
        Qs_preconditioners: PyTree of lists of preconditioner factors (Q matrices).
        Ls_lipschitz: PyTree of lists of Lipschitz constants (scalars) for Q factors.
        needs_scale_init: Boolean flag, True if Q needs to be scaled by first grad.
        key: PRNGKey for stochastic elements (Procrustes, norm estimation).
    """

    count: jax.Array
    mu: Any | None
    Qs_preconditioners: Any
    Ls_lipschitz: Any | None
    needs_scale_init: jax.Array
    magma_s: Any
    key: jax.Array


def _with_kron_clip(
    tx: optax.GradientTransformation,
    max_norm: float | None,
    axis_name: str | None,
    permissive: bool,
    probability: optax.ScalarOrSchedule,
    count: Callable[[Any], jax.Array],
) -> optax.GradientTransformationExtraArgs:
    """Kron accepts clipped steps only while it refits at every update."""

    def allow_spike(state):
        return (
            jnp.asarray(_resolve_scalar(probability, _safe_increment(count(state))))
            >= 1
        )

    return _with_global_clip(
        tx, max_norm, axis_name, allow_spike if permissive else False
    )


# Reserve headroom for applying QᴴQ in FP32, even with no damping.
_MAX_FACTOR_GAIN = 2.0**63


def _initial_scale(
    gradients: list[jax.Array],
    scanned: list[bool],
    damping: float,
    axis_name: str | None,
) -> jax.Array:
    """Li's (max_layer mean(|g|^4) + damping^4)^(-1/8), in FP32."""
    # Normalize before taking fourth powers, including the damping term. A single
    # scale across shards lets us reduce the moments before choosing the layer.
    leaves = [
        (g, s)
        for g, s in zip(gradients, scanned, strict=True)
        if not _is_aux_leaf(g) and g.size
    ]
    if not leaves:
        return jnp.float32(1)
    peak = jnp.max(jnp.stack([_max_component(g) for g, _ in leaves]))
    peak = jnp.maximum(dist_reduce(peak, axis_name, "max"), jnp.float32(damping))
    divisor = jnp.clip(peak, 2.0**-120, 2.0**120)
    moments = []
    for grad, is_scanned in leaves:
        square = _squared_magnitude_f32(grad / divisor)
        axes = tuple(range(1, grad.ndim)) if is_scanned else None
        moments.append(jnp.atleast_1d(jnp.mean(jnp.square(square), axis=axes)))
    fourth = dist_reduce(jnp.concatenate(moments), axis_name, "mean")
    value = jnp.max(fourth) + jnp.square(jnp.square(damping / divisor))
    # With no signal and no damping, retain the identity.
    gain = jax.lax.rsqrt(divisor) * jnp.power(jnp.where(peak == 0, 1, value), -0.125)
    return jnp.where(peak == 0, 1, jnp.minimum(gain, _MAX_FACTOR_GAIN))


def precond_update_prob_schedule(
    max_prob=1.0, min_prob=0.03, decay=0.001, flat_start=500
):
    """Decay the refit probability from max_prob to min_prob after flat_start.

    Updates are expensive. It is often useful to update Q frequently early on
    to capture rapid curvature changes, then reduce frequency to save compute.
    """

    if not 0 <= min_prob <= max_prob <= 1:
        raise ValueError("Expected 0 <= min_prob <= max_prob <= 1.")
    _validate_nonnegative_static_scalar("decay", decay)
    _validate_nonnegative_static_scalar("flat_start", flat_start)

    def _schedule(n):
        elapsed = jnp.maximum(jnp.asarray(n, jnp.float32) - flat_start, 0)
        return jnp.maximum(max_prob * jnp.exp(-decay * elapsed), min_prob)

    return _schedule


def _norm_lower_bound_spd(
    A: jax.Array,
    key: jax.Array | None = None,
    k: int = 32,
    half_iters: int = 2,
    *,
    seed: jax.Array | None = None,
) -> jax.Array:
    """Returns a cheap lower bound for spectral norm of SPD matrix A.

    Uses subspace iteration (Power Method on multiple vectors) starting
    from random Gaussian noise + the heaviest row.
    """
    smallest_normal = jnp.finfo(A.dtype).smallest_normal
    normalizing_factor = jnp.max(jnp.real(jnp.diag(A))) + smallest_normal
    A = A / normalizing_factor

    return normalizing_factor * _subspace_norm_lower_bound(
        A, key, k, half_iters, smallest_normal, seed
    )


def _norm_lower_bound_skh(
    A: jax.Array,
    key: jax.Array | None = None,
    k: int = 32,
    half_iters: int = 2,
    *,
    seed: jax.Array | None = None,
) -> jax.Array:
    """Returns a cheap lower bound for spectral norm of Skew-Hermitian matrix A."""
    smallest_normal = jnp.finfo(A.dtype).smallest_normal
    normalizing_factor = jnp.max(jnp.abs(A)) + smallest_normal
    A = A / normalizing_factor

    return normalizing_factor * _subspace_norm_lower_bound(
        A, key, k, half_iters, smallest_normal, seed
    )


def _subspace_norm_lower_bound(
    A: jax.Array,
    key: jax.Array | None,
    k: int,
    half_iters: int,
    smallest_normal: jax.typing.ArrayLike,
    seed: jax.Array | None = None,
) -> jax.Array:
    """Estimate the spectral norm of a normalized matrix by seeded iteration."""
    # Heuristic initialization: pick row with max norm
    row_norms = jnp.linalg.norm(A, axis=1)
    j = jnp.argmax(row_norms)
    Aj = A[j]

    # Combine heuristic with random noise
    if seed is None:
        seed = jax.random.normal(
            cast(jax.Array, key), shape=(k, A.shape[1]), dtype=A.dtype
        )
    V = seed
    dots = jnp.sum(Aj * jnp.conj(V), axis=1, keepdims=True)
    V = Aj + jnp.sign(dots) * V

    def iteration_body(V, _):
        V = V @ A
        V = V / (jnp.linalg.norm(V, axis=1, keepdims=True) + smallest_normal)
        # TF32 can round a unit vector up enough to exceed the spectral bound.
        V = jnp.matmul(V, A, precision=jax.lax.Precision.HIGHEST)
        return V, None

    V, _ = jax.lax.scan(iteration_body, V, None, length=half_iters)

    return jnp.max(jnp.linalg.norm(V, axis=1))


def _procrustes_step2(
    Q: jax.Array, seed: jax.Array, max_step_size: float = 1 / 8
) -> jax.Array:
    """Online solver for the orthogonal Procrustes problem via rotation.

    Used in Q0.5EQ1.5 mode to update Q while maintaining stability without
    expensive inversions.
    """
    R = jnp.conj(Q.T) - Q
    R_norm = _norm_lower_bound_skh(R, seed=seed) + jnp.finfo(R.dtype).smallest_normal
    R = R / R_norm

    RQ = R @ Q
    RRQ = R @ RQ

    tr_RQ = jnp.real(jnp.sum(jnp.diag(RQ)))
    tr_RRQ = jnp.real(jnp.sum(jnp.diag(RRQ)))

    a = jnp.where(
        tr_RRQ < 0,
        jnp.minimum(tr_RQ / jnp.where(tr_RRQ < 0, -tr_RRQ, 1.0), max_step_size),
        max_step_size,
    )

    return Q + a * (RQ + 0.5 * a * RRQ)


def _init_factors(
    param: jax.Array,
    scanned: bool,
    scale: float,
    max_size: int,
    max_skew: float,
    min_ndim: int,
    memory_save_mode: str | None,
    dtype: jax.typing.DTypeLike,
) -> list[jax.Array]:
    """Allocate one diagonal or dense factor per logical axis."""
    if scanned and param.ndim == 0:
        raise ValueError("A scanned Kron parameter requires a leading layer axis.")
    if param.size == 0:
        raise ValueError("Kron requires nonempty parameters.")
    # KronWhiten fits squeezed tensors. Keep the original axis numbers for
    # sharding and never squeeze the leading layer axis shared with vmap.
    source_axes = tuple(
        i for i in range(int(scanned), param.ndim) if param.shape[i] != 1
    )
    shape = tuple(param.shape[i] for i in source_axes)
    if len(shape) > 13:
        raise ValueError(f"Kron supports tensor rank <= 13, got {len(shape)}.")
    if jnp.iscomplexobj(param):
        dtype = jnp.complex64
    if not shape:
        scalar = jnp.full(param.shape[: int(scanned)], scale, dtype=dtype)
        return [place_factor(scalar, param, *range(int(scanned)))]

    largest = max(range(len(shape)), key=lambda i: (shape[i], i))
    elements = math.prod(shape)
    value = scale ** (1 / len(shape))
    factors = []
    for i, size in enumerate(shape):
        diagonal = (
            size > max_size
            or size**2 > max_skew * elements
            or len(shape) < min_ndim
            or memory_save_mode == "all_diag"
            or (memory_save_mode == "one_diag" and i == largest)
        )
        q = (
            jnp.full((size,), value, dtype=dtype)
            if diagonal
            else jnp.asarray(value, dtype) * jnp.eye(size, dtype=dtype)
        )
        if scanned:
            q = jnp.broadcast_to(q, (param.shape[0], *q.shape))
        axes = (0, source_axes[i]) if scanned else (source_axes[i],)
        factors.append(place_factor(q, param, *(axes if diagonal else (*axes, None))))
    return factors


def _kron_expressions(
    factors: list[jax.Array],
    scanned: bool,
) -> tuple[str, tuple[str, ...], str]:
    """Contractions for Qg, each mode's Gram matrix and QᴴQg."""
    offset = int(scanned)
    if factors[0].ndim == offset:
        return ",->", (",->",), ",,->"
    n = len(factors)
    output = string.ascii_letters[:n]
    inputs = []
    direct = []
    left, right = [], []
    grams = []
    for i, q in enumerate(factors):
        a, b, k = (string.ascii_letters[j] for j in (i, i + n, i + 2 * n))
        if q.ndim - offset == 1:
            inputs.append(a)
            direct.append(a)
            left.append(a)
            right.append(a)
            grams.append(f"{output},{output}->{a}")
        else:
            inputs.append(b)
            direct.append(a + b)
            left.append(k + a)
            right.append(k + b)
            other = output[:i] + b + output[i + 1 :]
            grams.append(f"{output},{other}->{a + b}")
    suffix = f",{''.join(inputs)}->{output}"
    return ",".join(direct) + suffix, tuple(grams), ",".join(left + right) + suffix


def _solve_triangular_right(X: jax.Array, A: jax.Array) -> jax.Array:
    """Computes X @ inv(A) via triangular solve.

    A must be triangular. Equivalent to solving A^T Y = X^T for Y^T.
    """
    X_ndim = X.ndim
    if X_ndim < 2:
        X = X[None, :]

    dtype_in = jnp.result_type(A, X, jnp.float32)
    A, X = A.astype(dtype_in), X.astype(dtype_in)

    leading_dims = max(0, X.ndim - 2)
    solve_fn = partial(jax.lax.linalg.triangular_solve, left_side=False, lower=False)
    for _ in range(leading_dims):
        solve_fn = vmap(solve_fn, in_axes=(None, 0))
    solution = solve_fn(A, X)

    if X_ndim < 2:
        return solution[0]
    return solution


def _conjB(Q: list[jax.Array], V: jax.Array) -> jax.Array:
    """Computes conjB = V @ inv(Q) for EQ mode.

    Needed for the A^T A - B^T B update rule in EQ mode.
    """
    order = V.ndim
    p = list(range(order))
    conjB = jnp.transpose(V.conj(), p[1:] + p[:1])

    for i, q in enumerate(Q):
        if q.ndim < 2:
            conjB = conjB / q
        else:
            conjB = _solve_triangular_right(conjB, q)
        if i < order - 1:
            conjB = jnp.swapaxes(conjB, i, order - 1)

    return conjB


class _FactorSeeds(NamedTuple):
    """Pre-drawn subspace-iteration noise for one preconditioner factor."""

    lipschitz: jax.Array
    geometry: jax.Array | None


def _batched_factor_seeds(
    layer_keys: jax.Array,
    Qs: list[Any],
    scanned_layers: list[bool],
    mode: str,
    k: int = 32,
) -> list[list[_FactorSeeds | None] | None]:
    """Draw every factor's norm-estimator noise with shared RNG programs.

    Threefry dominates XLA compile time when it is expanded separately for each
    factor. Group the key splits by factor count and the noise draws by
    shape and dtype while preserving independent per-factor streams.
    """
    seeds: list[list[_FactorSeeds | None] | None] = [None] * len(Qs)
    by_count: dict[int, list[int]] = {}
    for i, factors in enumerate(Qs):
        if not _is_aux_leaf(factors):
            seeds[i] = [None] * len(factors)
            by_count.setdefault(len(factors), []).append(i)

    keys = []
    locations = []
    specs = []
    for count, indices in by_count.items():
        splits = _map_with_keys(
            partial(jax.random.split, num=count), layer_keys[jnp.asarray(indices)]
        )
        for i, split in zip(indices, splits, strict=True):
            for f, q in enumerate(Qs[i]):
                if q.ndim - int(scanned_layers[i]) < 2:
                    continue
                locations.append((i, f))
                keys.append(split[f])
                specs.append(
                    (
                        (*q.shape[:-2], k, q.shape[-1]),
                        jnp.promote_types(q.dtype, jnp.float32),
                    )
                )

    if not keys:
        return seeds
    streams = jnp.stack(keys)
    geometry = mode == "Q0.5EQ1.5"
    if mode != "EQ":
        pairs = _map_with_keys(jax.random.split, streams)
        streams = pairs[:, 0]
        if geometry:
            streams = jnp.concatenate((streams, pairs[:, 1]))
            specs *= 2

    values = normal_draws(streams, specs)
    for position, (i, f) in enumerate(locations):
        leaf = seeds[i]
        assert leaf is not None
        leaf[f] = _FactorSeeds(
            values[position], values[position + len(locations)] if geometry else None
        )
    return seeds


def _working_precision(x: jax.Array) -> jax.Array:
    return x.astype(jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32)


# Reserve 48 bits of exponent headroom for QᴴQ after near-zero gradients.
_FACTOR_SHIFT = 24


def _update_precond_generic(
    Q: list[jax.Array],
    L: list[jax.Array] | None,
    X: jax.Array,
    Y: jax.Array | None,
    total_numel: int,
    exprs: tuple[str, tuple[str, ...], str],
    precond_lr: float,
    seeds: list[_FactorSeeds | None],
    input_scale: jax.Array,
    *,
    mode: str,
    beta_l: float,
    axis_name: str | None,
) -> tuple[list[jax.Array], list[jax.Array] | None]:
    """Fit one logical tensor. EQ uses Qg and Q⁻ᴴv, dense modes use QᴴQg."""
    # A finite preconditioned gradient can still overflow its Gram matrix
    # after a large change of scale. Scale both terms and the running bound
    # by the same factor. The relative step is unchanged.
    peak = _max_component(X)
    if Y is not None:
        peak = jnp.maximum(peak, _max_component(Y))
    peak = dist_reduce(peak, axis_name, "max")
    scale = jnp.reciprocal(jnp.maximum(1, peak * 2.0**-12))
    if Y is not None:
        # In EQ both projections can be tiny, leaving no representable
        # curvature. Only enlarge them if the saved bounds also have room.
        small = peak < 2.0**-40
        if L is not None:
            small &= jnp.max(jnp.stack(L)) < 2.0**40
        scale = jnp.where(small, 2.0**40, scale)
    X = _working_precision(X) * scale
    if Y is not None:
        Y = _working_precision(Y) * scale

    scale = scale * input_scale
    new_Qs = []
    new_Ls = [] if L is not None else None
    for i, (q, gram) in enumerate(zip(Q, exprs[1], strict=True)):
        q = _working_precision(q)
        covariance = dist_reduce(jnp.einsum(gram, X, X.conj()), axis_name, "mean")
        diagonal = q.ndim < 2
        if Y is None:
            # Scalar multiple of the identity, not an elementwise offset.
            target = (
                (total_numel / (q.size if diagonal else q.shape[0])) * scale * scale
            )
            curvature = covariance
            offset = target
        else:
            target = dist_reduce(jnp.einsum(gram, Y.conj(), Y), axis_name, "mean")
            curvature = covariance + target
            offset = 0

        seed = cast(_FactorSeeds, seeds[i])
        if diagonal:
            ell = jnp.max(curvature.real)
        else:
            ell = _norm_lower_bound_spd(curvature, seed=seed.lipschitz)
        ell = dist_reduce(ell + offset, axis_name, "max")
        if new_Ls is not None and L is not None:
            previous = L[i] * scale * scale
            ell = jnp.maximum(beta_l * previous + (1 - beta_l) * ell, ell)
            # A bound beyond the range of the FP32 slot still gives a
            # well-defined relative step. Saturate only the stored estimate.
            maximum = jnp.finfo(jnp.float32).max
            threshold = jnp.minimum(scale, 1)
            saturated = ell >= maximum * threshold * threshold
            divisor = jnp.where(saturated, 1, scale)
            new_Ls.append(jnp.where(saturated, maximum, ell / divisor / divisor))
        rate = precond_lr / add_tiny(ell)

        if diagonal:
            diff = (covariance - target).real
            if mode == "QUAD":
                new_q = q * jnp.square(1 - 0.5 * rate * diff)
            else:
                new_q = q - rate * diff * q
        elif Y is not None:
            new_q = q - (rate * jnp.triu(covariance - target)) @ q
        else:
            # At large input scales the Gram and Q can both be tiny. Apply
            # the relative rate before the contraction to avoid flushing it.
            covariance = rate * covariance
            target = rate * target
            step = covariance @ q - target * q
            if mode == "QUAD":
                p = q - 0.5 * step
                p = p - 0.5 * (p @ covariance - target * p)
                new_q = 0.5 * (p + p.T.conj())
            else:
                assert seed.geometry is not None
                new_q = _procrustes_step2(q - step, seed.geometry)
        new_Qs.append(new_q)
    return new_Qs, new_Ls


def _precond_grad(
    Q: list[jax.Array],
    G: jax.Array,
    exprs: tuple[str, tuple[str, ...], str],
) -> jax.Array:
    """Preconditions gradient G with preconditioner Q: P @ G = Q^H @ Q @ G."""
    g = _working_precision(G.squeeze())
    if len(Q) == 1 and Q[0].ndim < 2:
        # Contract the gradient first. A valid diagonal can square to zero.
        result = (g * Q[0]) * Q[0].conj()
    else:
        result = jnp.einsum(exprs[-1], *[q.conj() for q in Q], *Q, g)
    return result.reshape(G.shape)


def _balance_Q(Q: list[jax.Array], axis_name: str | None = None) -> list[jax.Array]:
    """Balances the dynamic ranges of Q factors to avoid overflow/underflow.

    Rescales factors so their norms are approximately equal, without changing
    the product of the factors.
    """
    norms = jnp.array([jnp.max(jnp.abs(q)) for q in Q], dtype=jnp.float32)
    norms = dist_reduce(norms, axis_name, op="max")

    safe = jnp.where(norms > 0, norms, 1)
    gmean = jnp.exp(jnp.mean(jnp.log(safe)))
    return [(q / norm) * gmean for q, norm in zip(Q, safe, strict=True)]


def _preconditioner_dtype(value: jax.typing.DTypeLike | None) -> jnp.dtype:
    """Kron stores real factors in FP32 or BF16 to retain the exponent range."""
    dtype = jnp.dtype(jnp.float32 if value is None else value)
    if dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError(f"precond_dtype must be float32 or bfloat16, got {dtype}.")
    return dtype


def _mirror_quad_rounding(scanned: bool, factors):
    """Keep QUAD symmetric by sharing one BF16 rounding draw per mirrored pair."""
    if _is_aux_leaf(factors):
        return factors
    return [
        jnp.where(jnp.tri(q.shape[-1], dtype=bool), q, q.mT)
        if q.dtype == jnp.bfloat16 and q.ndim - int(scanned) == 2
        else q
        for q in factors
    ]


_DEFAULT_KRON_SCHEDULE = precond_update_prob_schedule()


def scale_by_kron(
    b1: float = 0.9,
    preconditioner_update_probability: optax.ScalarOrSchedule = _DEFAULT_KRON_SCHEDULE,
    max_size_triangular: int = 8192,
    max_skew_triangular: float = 1.0,
    min_ndim_triangular: int = 2,
    memory_save_mode: str | None = None,
    whiten_grad: bool = True,
    preconditioner_lr: float = 0.1,
    preconditioner_init_scale: float | None = None,
    update_preconditioner_first: bool = True,
    mu_dtype: MomentStorage = None,
    precond_dtype: jax.typing.DTypeLike | None = None,
    precond_update_precision: str | None = "highest",
    precond_grads_precision: str | None = "highest",
    scanned_layers: optax.Params | None = None,
    lax_map_scanned_layers: bool = False,
    lax_map_batch_size: int = 8,
    preconditioner_mode: str | PreconditionerMode = PreconditionerMode.Q0P5EQ1P5,
    beta_lipschitz: float = 0.9,
    track_lipschitz: bool = True,
    damping: float = 1e-9,
    grad_clip_max_amps: float | tuple[float, float] = (2.0, 10.0),
    grad_clip_mode: str | GradClipMode = GradClipMode.PER_TENSOR_RMS,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    axis_name: str | None = None,
    verbose: bool = False,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Implements PSGD Kron (Preconditioned SGD with Kronecker factorization).

    Args:
        b1: Momentum parameter.
        preconditioner_update_probability: Probability (or schedule) of updating
            the preconditioner matrix Q at each step.
        max_size_triangular: Max size for a dimension to be considered for
            dense/triangular preconditioning. Larger dims become diagonal.
        max_skew_triangular: Max aspect ratio skew for dense factors.
        min_ndim_triangular: Minimum tensor rank required for dense preconditioning.
        memory_save_mode: Strategy to force diagonal approximations to save RAM.
            Values: [None, 'one_diag', 'all_diag'].
        whiten_grad: Fit on gradients if True, or momentum if False (requires
            b1 > 0). The fitted operator acts on momentum whenever b1 > 0.
        preconditioner_lr: Learning rate for the preconditioner matrix Q.
        preconditioner_init_scale: Initial scale for Q in [2**-63, 2**63]. If None,
            estimate it from the first accepted step.
        update_preconditioner_first: Update Q before applying it to the gradient.
        mu_dtype: Dtype for momentum accumulator.
        precond_dtype: FP32 by default, or BF16 for rounded real factors.
            Complex factors use complex64.
        precond_update_precision: JAX precision for Q update matmuls.
        precond_grads_precision: JAX precision for gradient application matmuls.
        scanned_layers: PyTree mask indicating layers that are vmapped/scanned.
        lax_map_scanned_layers: Use lax.map for scanning (saves memory vs vmap).
        lax_map_batch_size: Batch size for lax.map.
        preconditioner_mode: Update rule for Q. See PreconditionerMode enum.
        beta_lipschitz: EMA factor for Lipschitz constant estimation.
        track_lipschitz: Enable adaptive step size for Q based on Lipschitz.
        damping: Numerical damping for stability.
        grad_clip_max_amps: (max_rms, max_val) for gradient clipping.
        grad_clip_mode: Strategy for clipping ('per_tensor_rms' or 'global_rms').
        raw_global_grad_clip: Threshold for global gradient norm clipping.
            When configured, a nonfinite norm always rejects the full step.
        permissive_spike_protection: If True, allows updates during spikes if prob=1.0.
        use_magma: If True, applies Momentum-aligned gradient masking (Magma).
        magma_p: Survival probability for the block-wise Bernoulli masking.
            Dictates the likelihood (0.0 <= p <= 1.0) that a parameter block's update
            survives at a given step. A value of 1.0 effectively bypasses stochastic
            dropping (though Magma EMA damping still applies). The paper uses 0.5.
        magma_tau: Temperature parameter for the alignment sigmoid. Default is 2.0.
        weight_decay: Weight decay to apply.
        weight_decay_mask: Optional mask for weight decay.
        axis_name: Axis name for distributed (SPMD) reduction.
        key: PRNG key for stochastic elements.

    Returns:
        optax.GradientTransformationExtraArgs

    References:
        Li, X. PSGD KronWhiten, psgd.py.
        https://github.com/lixilinx/psgd_torch

        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.
    """
    if use_magma and b1 <= 0:
        raise ValueError(
            "Magma requires momentum (b1 > 0) to compute gradient-momentum alignment."
        )
    if use_magma:
        validate_magma_args(magma_p, magma_tau)
    if (
        preconditioner_init_scale is not None
        and not isinstance(preconditioner_init_scale, jax.core.Tracer)
        and not 1 / _MAX_FACTOR_GAIN <= preconditioner_init_scale <= _MAX_FACTOR_GAIN
    ):
        raise ValueError("preconditioner_init_scale must be in [2**-63, 2**63].")

    _validate_grad_clip_max_amps(grad_clip_max_amps)
    resolved_mu_storage = _matrix_moment_storage(
        mu_dtype,
        momentum_accumulator="ema",
        use_magma=use_magma,
        caller="scale_by_kron",
    )
    precond_dtype = _preconditioner_dtype(precond_dtype)
    for name, value in (
        ("max_size_triangular", max_size_triangular),
        ("max_skew_triangular", max_skew_triangular),
    ):
        if not value >= 0:
            raise ValueError(f"{name} must be nonnegative, got {value!r}.")
    if min_ndim_triangular < 0:
        raise ValueError("min_ndim_triangular must be nonnegative.")
    if lax_map_scanned_layers and lax_map_batch_size < 1:
        raise ValueError("lax_map_batch_size must be positive.")
    _validate_beta_static_scalar("b1", b1)
    _validate_beta_static_scalar("beta_lipschitz", beta_lipschitz)
    _validate_nonnegative_static_scalar("damping", damping)
    _validate_beta_static_scalar("preconditioner_lr", preconditioner_lr)
    if (
        isinstance(preconditioner_update_probability, Real)
        and not 0 <= float(preconditioner_update_probability) <= 1
    ):
        raise ValueError("preconditioner_update_probability must be in [0, 1].")

    if not whiten_grad and b1 <= 0:
        raise ValueError(
            "Cannot whiten momentum (whiten_grad=False) when momentum is disabled (b1 <= 0)."
        )
    if not whiten_grad and verbose and jax.process_index() == 0:
        lr_reduction = int(((1 + b1) / (1 - b1)) ** 0.5)
        print(
            f"whiten_grad=False: Recommend reducing learning_rate by ~{lr_reduction}x"
        )

    if memory_save_mode not in (None, "all_diag", "one_diag"):
        raise ValueError(f"Invalid memory_save_mode: {memory_save_mode!r}.")
    preconditioner_mode = _resolve_preconditioner_mode(preconditioner_mode)
    clip_mode = GradClipMode(grad_clip_mode)
    max_rms, max_val = (
        grad_clip_max_amps
        if isinstance(grad_clip_max_amps, tuple)
        else (grad_clip_max_amps, 10.0)
    )
    lazy_init = preconditioner_init_scale is None
    _init_scale = (
        preconditioner_init_scale if preconditioner_init_scale is not None else 1.0
    )

    # Tiny damping can give QᴴQ nearly the entire FP32 exponent range.
    # Check factor magnitudes only in that case, or with a large explicit Q.
    large_gain_possible = (
        not isinstance(damping, Real)
        or damping < 2.0**-40
        or not isinstance(_init_scale, Real)
        or _init_scale > 2.0**20
    )

    def factor_gain(qs):
        return math.prod(_max_component(q) for q in qs)

    def projection_scale(peak, factors):
        peak = dist_reduce(peak, axis_name, "max")
        scale = jnp.where(peak > 2.0**72, 2.0 ** (-2 * _FACTOR_SHIFT), 1.0).astype(
            jnp.float32
        )
        if large_gain_possible:
            gains = [factor_gain(qs) for qs in factors if not _is_aux_leaf(qs)]
            if gains:
                gain = dist_reduce(jnp.max(jnp.stack(gains)), axis_name, "max")
                scale = jnp.where(
                    gain > 2.0**20, 1 / jnp.clip(peak, 1, 2.0**126), scale
                )
        return scale

    def scan_flags(tree):
        if scanned_layers is not None:
            return scanned_layers
        return jax.tree.map(lambda _: False, tree, is_leaf=_is_aux_leaf)

    def map_fn(scanned, fn, *args):
        if not scanned:
            return fn(*args)
        if not lax_map_scanned_layers:
            return vmap(fn)(*args)
        return jax.lax.map(
            lambda xs: fn(*xs),
            xs=args,
            batch_size=lax_map_batch_size if lax_map_batch_size > 1 else None,
        )

    def maybe_balance(factors, scanned, key):
        eligible = [not _is_aux_leaf(qs) and len(qs) > 1 for qs in factors]
        groups = sum(eligible)
        if groups == 0:
            return factors

        # KronWhiten samples once per logical tensor. Keep the draw order
        # across single-axis and scanned leaves, but share one branch so
        # most refits can skip the reductions and collectives.
        sizes = [
            qs[0].shape[0] if scan and not _is_aux_leaf(qs) else 1
            for qs, scan in zip(factors, scanned, strict=True)
        ]
        draws = jax.random.uniform(key, (sum(sizes),), dtype=jnp.float32)
        selected = draws < 0.01
        if 1 < groups < len(factors):
            selected &= np.repeat(eligible, sizes)

        def balance_layer(qs, active):
            return _tree_where_scalar(active, _balance_Q(qs, axis_name), qs)

        def balance(tree):
            masks = jax.lax.split(selected, sizes)
            return [
                map_fn(scan, balance_layer, qs, mask if scan else mask[0])
                if use
                else qs
                for qs, scan, mask, use in zip(
                    tree, scanned, masks, eligible, strict=True
                )
            ]

        # For a single set, a separate loop can cost more than the reductions.
        if groups == 1:
            return balance(factors)
        return _run_if(jnp.any(selected), balance, factors)

    def init_fn(params):
        _require_trainable_tree(params, caller="scale_by_kron")
        if isinstance(resolved_mu_storage, StateCodec):
            _reject_complex_tree(params, "scale_by_kron with a StateCodec")
        state_key = _fresh_prng_key(key)
        scanned = scan_flags(params)
        mu = None
        if b1 > 0:
            if isinstance(resolved_mu_storage, StateCodec):
                mu = jax.tree.map(
                    lambda x, s: (
                        x
                        if _is_aux_leaf(x)
                        else resolved_mu_storage.init_leaf(
                            x, role="mu", forbidden_axes=(0,) if s else ()
                        )
                    ),
                    params,
                    scanned,
                    is_leaf=_is_aux_leaf,
                )
            else:
                mu = _init_first_moment_tree(params, resolved_mu_storage)

        leaves, structure = jax.tree.flatten(params, is_leaf=_is_aux_leaf)
        factors = []
        estimates = []
        for p, s in zip(leaves, structure.flatten_up_to(scanned), strict=True):
            if _is_aux_leaf(p):
                factors.append(p)
                estimates.append(p)
                continue
            qs = _init_factors(
                p,
                s,
                _init_scale,
                max_size_triangular,
                max_skew_triangular,
                min_ndim_triangular,
                memory_save_mode,
                precond_dtype,
            )
            factors.append(qs)
            if track_lipschitz:
                estimates.append(
                    [
                        jnp.zeros(
                            p.shape[:1] if s else (),
                            dtype=jnp.float32,
                            device=factor_sharding(p, 0) if s else None,
                        )
                        for _ in qs
                    ]
                )

        Qs = structure.unflatten(factors)
        Ls = structure.unflatten(estimates) if track_lipschitz else None

        if verbose and jax.process_index() == 0:
            elements = sum(q.size for q in jax.tree.leaves(Qs))
            size = tree_state_nbytes(Qs) / 2**20
            init_msg = "on-the-fly" if lazy_init else f"{_init_scale}"
            mode = preconditioner_mode.value
            print(
                f"PSGD Preconditioners ({mode}, init_scale={init_msg}): {elements} elements, {size:.2f} MiB"
            )
            if mu is not None:
                elements = sum(p.size for p in jax.tree.leaves(params))
                size = tree_state_nbytes(mu) / 2**20
                print(f"PSGD Momentum size: {elements} elements, {size:.2f} MiB")

        magma_s = _init_magma_state(params) if use_magma else ()

        return KronState(
            count=jnp.zeros([], jnp.int32),
            mu=mu,
            Qs_preconditioners=Qs,
            Ls_lipschitz=Ls,
            needs_scale_init=jnp.array(lazy_init, dtype=jnp.bool_),
            magma_s=magma_s,
            key=state_key,
        )

    @auto_partition_matrix_update
    def update_fn(updates, state, params=None):
        raw_gradients_for_magma = updates
        count_inc = _safe_increment(state.count)

        if use_magma:
            key, key_next, magma_key = jax.random.split(state.key, 3)
        else:
            key, key_next = jax.random.split(state.key, 2)
            magma_key = None

        scanned = scan_flags(updates)
        update_prob = jnp.asarray(
            _resolve_scalar(preconditioner_update_probability, count_inc),
            dtype=jnp.float32,
        )

        mu_to_save = None
        momentum_updates = updates
        if state.mu is not None:
            t = state.count.astype(jnp.float32)
            beta = jnp.minimum(t / (1.0 + t), b1)
            if isinstance(resolved_mu_storage, StateCodec):
                _reject_complex_tree(updates, "scale_by_kron with a StateCodec")
            moment = _prepare_first_moment_runtime(
                updates,
                state.mu,
                state.count,
                key,
                beta,
                resolved_mu_storage,
                nesterov=False,
                bias_correction=False,
                momentum_accumulator="ema",
                reserve_sr_key=not isinstance(resolved_mu_storage, StateCodec),
            )
            key = cast(jax.Array, moment.key)
            momentum_updates = moment.direction
            mu_to_save = moment.mu_stored

        updates_flat, grads_structure = jax.tree.flatten(updates, is_leaf=_is_aux_leaf)
        momentum_updates_flat = grads_structure.flatten_up_to(momentum_updates)
        Qs_flat = grads_structure.flatten_up_to(state.Qs_preconditioners)
        scanned_layers_flat = grads_structure.flatten_up_to(scanned)
        Ls_flat = (
            grads_structure.flatten_up_to(state.Ls_lipschitz)
            if track_lipschitz
            else None
        )

        def apply_init_scale(factors):
            scale = _initial_scale(
                updates_flat, scanned_layers_flat, damping, axis_name
            )

            def scaled(qs):
                if _is_aux_leaf(qs):
                    return qs
                per_factor = scale if len(qs) == 1 else scale ** (1 / len(qs))
                return [(q * per_factor).astype(q.dtype) for q in qs]

            return [scaled(qs) for qs in factors]

        if lazy_init:
            Qs_flat = _run_if(state.needs_scale_init, apply_init_scale, Qs_flat)

        expressions = [
            None if _is_aux_leaf(qs) else _kron_expressions(qs, s)
            for qs, s in zip(Qs_flat, scanned_layers_flat, strict=True)
        ]

        def precondition(factors, gradients):
            global_scale = None
            if clip_mode == GradClipMode.GLOBAL_RMS:
                peaks = [_max_component(g) for g in gradients if not _is_aux_leaf(g)]
                peak = jnp.max(jnp.stack(peaks)) if peaks else jnp.float32(0)
                global_scale = projection_scale(peak, factors)

            def apply(qs, g, *, exprs):
                scale = (
                    global_scale
                    if global_scale is not None
                    else projection_scale(_max_component(g), [qs])
                )
                if len(qs) == 1 or large_gain_possible:
                    # A scalar or vector factor can have a square near FP32 tiny.
                    direction = _precond_grad(qs, _working_precision(g) * scale, exprs)
                else:
                    # Spread the shift over Q. Scaling g itself would materialize
                    # a second full FP32 gradient before the contraction.
                    shift, extra = divmod(_FACTOR_SHIFT, len(qs))
                    factors = [
                        q
                        * jnp.where(
                            scale == 1, 1, 2.0 ** (-shift - int(i < extra))
                        ).astype(jnp.float32)
                        for i, q in enumerate(qs)
                    ]
                    direction = _precond_grad(factors, g, exprs)
                if global_scale is not None:
                    return direction
                return _clip_per_tensor_rms(
                    direction, max_rms, max_val, axis_name, input_scale=scale
                )

            directions = [
                g if exprs is None else map_fn(s, partial(apply, exprs=exprs), qs, g)
                for s, exprs, qs, g in zip(
                    scanned_layers_flat, expressions, factors, gradients, strict=True
                )
            ]
            if global_scale is None:
                return directions
            directions, _, _ = _global_clip(
                directions, max_rms, axis_name, rms=True, input_scale=global_scale
            )
            return directions

        def update_preconditioner(key, Qs, Ls):
            with jax.default_matmul_precision(precond_update_precision):
                gradients = updates_flat if whiten_grad else momentum_updates_flat
                key, key_noise = jax.random.split(key)
                key, key_updates = jax.random.split(key)
                layer_keys = jax.random.split(key_updates, len(Qs))
                leaf_seeds = _batched_factor_seeds(
                    layer_keys, Qs, scanned_layers_flat, preconditioner_mode.value
                )

                def fit_layer(qs, lipschitz, g, noise, seeds, *, exprs, eps):
                    # Fit each layer separately. The scan axis contributes neither
                    # to the Gram matrices nor to their isotropic target.
                    g = _working_precision(g.squeeze())
                    v = _working_precision(noise.squeeze())
                    scale = projection_scale(_max_component(g), [qs])
                    g = g * scale
                    perturbed = g + (damping * scale + eps * jnp.abs(g)) * v
                    if preconditioner_mode == PreconditionerMode.EQ:
                        signal = jnp.einsum(exprs[0], *qs, perturbed)
                        inverse_noise = _conjB(qs, v * scale)
                    else:
                        if large_gain_possible:
                            # At the smallest normal input scale a maximum FP32
                            # gradient still reaches four. Leave room for the
                            # perturbation and QᴴQ before forming the Gram.
                            shift = jnp.where(scale < 2.0**-96, 2.0**-24, 1.0)
                            perturbed = perturbed * shift
                            scale = scale * shift
                        signal = _precond_grad(qs, perturbed, exprs)
                        inverse_noise = None
                    fitted, estimates = _update_precond_generic(
                        qs,
                        lipschitz,
                        signal,
                        inverse_noise,
                        g.size,
                        exprs,
                        preconditioner_lr,
                        seeds,
                        scale,
                        mode=preconditioner_mode.value,
                        beta_l=beta_lipschitz,
                        axis_name=axis_name,
                    )
                    if large_gain_possible:
                        # Without damping the whitening objective has no finite
                        # optimum in a null space. Keep QᴴQ in range even after
                        # many refits on zero gradients.
                        gain = dist_reduce(factor_gain(fitted), axis_name, "max")
                        excess = jnp.maximum(gain / _MAX_FACTOR_GAIN, 1)
                        shrink = jnp.power(excess, -1 / len(fitted))
                        fitted = [q * shrink for q in fitted]
                    return fitted, estimates

                keys = jax.random.split(key_noise, len(gradients))
                noises = normal_draws(
                    keys,
                    [
                        None if _is_aux_leaf(g) else (g.shape, g.dtype)
                        for g in gradients
                    ],
                )
                results = []
                for i, g in enumerate(gradients):
                    ls = None if Ls is None else Ls[i]
                    if _is_aux_leaf(g):
                        results.append((Qs[i], ls))
                        continue
                    fit = partial(
                        fit_layer,
                        exprs=expressions[i],
                        eps=jnp.finfo(g.dtype).eps,
                    )
                    results.append(
                        map_fn(
                            scanned_layers_flat[i],
                            fit,
                            Qs[i],
                            ls,
                            g,
                            noises[i],
                            leaf_seeds[i],
                        )
                    )

                new_Qs = [r[0] for r in results]
                new_Ls = [r[1] for r in results] if track_lipschitz else None

                _, key_balance, key_sr_q = jax.random.split(key, 3)
                new_Qs = maybe_balance(new_Qs, scanned_layers_flat, key_balance)
                stored, _ = _store_moment_tree(
                    new_Qs, precond_dtype, None, sr_key=key_sr_q
                )
                if preconditioner_mode == PreconditionerMode.QUAD:
                    stored = jax.tree.map(
                        _mirror_quad_rounding,
                        scanned_layers_flat,
                        stored,
                        is_leaf=_is_aux_leaf,
                    )
                return stored, new_Ls

        # Refits contain collectives. Every replica must enter the same branch
        # and fit the same factors, even with independent local optimizer keys.
        _, key_dec, key_upd = jax.random.split(_shared_prng_key(key, axis_name), 3)
        if (
            isinstance(preconditioner_update_probability, Real)
            and preconditioner_update_probability == 0
        ):
            Qs_next, Ls_next = Qs_flat, Ls_flat
        elif (
            isinstance(preconditioner_update_probability, Real)
            and preconditioner_update_probability == 1
        ):
            Qs_next, Ls_next = update_preconditioner(key_upd, Qs_flat, Ls_flat)
        else:
            Qs_next, Ls_next = _run_if(
                jax.random.uniform(key_dec) < update_prob,
                lambda factors: update_preconditioner(key_upd, *factors),
                (Qs_flat, Ls_flat),
            )

        Qs_for_grad = Qs_next if update_preconditioner_first else Qs_flat
        with jax.default_matmul_precision(precond_grads_precision):
            precond_gs = precondition(Qs_for_grad, momentum_updates_flat)

        updates = grads_structure.unflatten(precond_gs)

        if _has_nonzero_or_scheduled(weight_decay):
            if params is None:
                raise ValueError(
                    "`params` must be provided to `scale_by_kron.update` when "
                    "`weight_decay` is nonzero or scheduled."
                )
            wd_step = _resolve_scalar(weight_decay, state.count)
            updates = _apply_weight_decay_tree(
                updates,
                params,
                wd_step,
                _resolve_mask(weight_decay_mask, params),
                is_leaf=_is_aux_leaf,
            )

        if use_magma:
            final_updates, new_magma_s = apply_magma_internal(
                raw_gradients=raw_gradients_for_magma,
                first_moments=momentum_updates,
                base_updates=updates,
                magma_s_prev=state.magma_s,
                key=magma_key,
                p=magma_p,
                tau=magma_tau,
                axis_name=axis_name,
            )
        else:
            final_updates = updates
            new_magma_s = state.magma_s

        Qs_to_save = grads_structure.unflatten(Qs_next)
        Ls_to_save = grads_structure.unflatten(Ls_next) if Ls_next is not None else None

        candidate_state = KronState(
            count=count_inc,
            mu=mu_to_save,
            Qs_preconditioners=Qs_to_save,
            Ls_lipschitz=Ls_to_save,
            needs_scale_init=jnp.array(False),
            magma_s=new_magma_s,
            key=key_next,
        )
        return final_updates, candidate_state

    tx = optax.GradientTransformation(init_fn, update_fn)
    return _with_kron_clip(
        tx,
        raw_global_grad_clip,
        axis_name,
        permissive_spike_protection,
        preconditioner_update_probability,
        lambda state: state.count,
    )


def kron(
    learning_rate: optax.ScalarOrSchedule = 0.001,
    b1: float = 0.9,
    weight_decay: optax.ScalarOrSchedule = 0.0,
    weight_decay_mask: Any | Callable[[optax.Params], Any] | None = None,
    preconditioner_update_probability: optax.ScalarOrSchedule = _DEFAULT_KRON_SCHEDULE,
    max_size_triangular: int = 8192,
    max_skew_triangular: float = 1.0,
    min_ndim_triangular: int = 2,
    memory_save_mode: str | None = None,
    whiten_grad: bool = True,
    update_preconditioner_first: bool = True,
    preconditioner_lr: float = 0.1,
    preconditioner_init_scale: float | None = None,
    mu_dtype: MomentStorage = None,
    precond_dtype: str | jnp.dtype | None = None,
    precond_update_precision: str | None = "highest",
    precond_grads_precision: str | None = "highest",
    scanned_layers: optax.Params | None = None,
    lax_map_scanned_layers: bool = False,
    lax_map_batch_size: int = 8,
    preconditioner_mode: str | PreconditionerMode = PreconditionerMode.Q0P5EQ1P5,
    beta_lipschitz: float = 0.9,
    track_lipschitz: bool = True,
    damping: float = 1e-9,
    grad_clip_max_amps: float | tuple[float, float] = (2.0, 10.0),
    grad_clip_mode: str | GradClipMode = GradClipMode.PER_TENSOR_RMS,
    raw_global_grad_clip: float | None = None,
    permissive_spike_protection: bool = True,
    use_magma: bool = False,
    magma_p: float = 0.5,
    magma_tau: float = 2.0,
    axis_name: str | None = None,
    verbose: bool = False,
    key: jax.Array | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Implements PSGD Kron from https://github.com/lixilinx/psgd_torch.

    See `scale_by_kron` for detailed argument descriptions.
    This wrapper composes the preconditioner with learning rate scaling and decay.

    References:
        Li, X. PSGD KronWhiten, psgd.py.
        URL: https://github.com/lixilinx/psgd_torch

        Joo, T., Xia, W., Kim, C., Zhang, M., & Ie, E. (2026).
        On Surprising Effectiveness of Masking Updates in Adaptive Optimizers.
        arXiv preprint arXiv:2602.15322.
    """
    tx = optax.chain(
        scale_by_kron(
            b1=b1,
            preconditioner_update_probability=preconditioner_update_probability,
            max_size_triangular=max_size_triangular,
            max_skew_triangular=max_skew_triangular,
            min_ndim_triangular=min_ndim_triangular,
            memory_save_mode=memory_save_mode,
            whiten_grad=whiten_grad,
            update_preconditioner_first=update_preconditioner_first,
            preconditioner_lr=preconditioner_lr,
            preconditioner_init_scale=preconditioner_init_scale,
            mu_dtype=mu_dtype,
            precond_dtype=precond_dtype,
            precond_update_precision=precond_update_precision,
            precond_grads_precision=precond_grads_precision,
            scanned_layers=scanned_layers,
            lax_map_scanned_layers=lax_map_scanned_layers,
            lax_map_batch_size=lax_map_batch_size,
            preconditioner_mode=preconditioner_mode,
            beta_lipschitz=beta_lipschitz,
            track_lipschitz=track_lipschitz,
            damping=damping,
            grad_clip_max_amps=grad_clip_max_amps,
            grad_clip_mode=grad_clip_mode,
            use_magma=use_magma,
            magma_p=magma_p,
            magma_tau=magma_tau,
            weight_decay=weight_decay,
            weight_decay_mask=weight_decay_mask,
            axis_name=axis_name,
            verbose=verbose,
            key=key,
        ),
        optax.scale_by_learning_rate(learning_rate),
    )
    return _with_kron_clip(
        tx,
        raw_global_grad_clip,
        axis_name,
        permissive_spike_protection,
        preconditioner_update_probability,
        lambda state: state[0].count,
    )
