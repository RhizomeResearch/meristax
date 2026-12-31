"""Shared Newton-Schulz coefficient and orthogonalization utilities.

Muon-family optimizers and PRISM ``mode="original"`` use the coefficient
presets and ordered schedules defined here. PRISM ``mode="bidirectional"``
uses separate inverse-root coefficients, while Aurora intentionally keeps its
reference simple-quintic polar implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from auxinax.optim.convolution import ConvLayout, fourier_direction
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    _compute_matrix_reshape,
)
from auxinax.utils import (
    _is_aux_leaf,
    _max_component,
    _norm_prescale,
    _scaled_array_l2_norm,
)

# Keep runtime typing objects for callers that inspect the public aliases.
MuonPreconditioning = Literal["frobenius", "spectral", "aol", "schatten"]
NsCoeffTriple = tuple[jax.typing.ArrayLike, jax.typing.ArrayLike, jax.typing.ArrayLike]
NsCoeffs = NsCoeffTriple | tuple[NsCoeffTriple, ...] | str
MuonNsCoeffs = NsCoeffs
OrthogonalizeFn = Callable[
    [
        jax.Array,
        jax.Array,
        jax.typing.ArrayLike,
        MuonPreconditioning,
        jax.typing.ArrayLike,
        MatrixDimensionNumbers | ConvLayout | None,
    ],
    jax.Array,
]

MUON_NS_COEFFS = (3.4445, -4.7750, 2.0315)
DION_NS_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
NS_COEFFS_PRESETS = {
    "standard": MUON_NS_COEFFS,
    "dion": DION_NS_COEFFS,
}

_PRECONDITIONINGS = ("frobenius", "spectral", "aol", "schatten")


def _optimal_quintic(l: float, u: float) -> tuple[float, float, float]:
    if not 0 < l <= u:
        raise ValueError(f"l must satisfy 0 < l <= u, got l={l}, u={u}.")
    if l / u >= 1 - 1e-5:
        return (15 / 8) / u, (-10 / 8) / (u**3), (3 / 8) / (u**5)

    q = (3 * l + u) / 4
    r = (l + 3 * u) / 4
    err = np.inf
    old_err = None
    for _ in range(1000):
        if old_err is not None and abs(old_err - err) <= 1e-15:
            break
        old_err = err
        lhs = np.array(
            [
                [l, l**3, l**5, 1],
                [q, q**3, q**5, -1],
                [r, r**3, r**5, 1],
                [u, u**3, u**5, -1],
            ]
        )
        a, b, c, err = np.linalg.solve(lhs, np.ones(4))
        q, r = np.sqrt(
            (-3 * b + np.array([-1, 1]) * np.sqrt(9 * b**2 - 20 * a * c)) / (10 * c)
        )
    return float(a), float(b), float(c)


def polar_express_coeffs(
    l: float = 1e-3,
    num_iters: int = 8,
    *,
    safety_factor_eps: float = 2e-2,
    cushion: float = 0.02407327424182761,
) -> list[tuple[float, float, float]]:
    """Compute PolarExpress per-step quintic Newton-Schulz coefficients."""
    u = 1.0
    if not 0 < l <= u:
        raise ValueError(f"l must satisfy 0 < l <= 1, got {l}.")
    if num_iters < 1:
        raise ValueError(f"num_iters must be >= 1, got {num_iters}.")

    safety_factor = 1 + safety_factor_eps
    coefficients = []
    for i in range(num_iters):
        a, b, c = _optimal_quintic(max(l, cushion * u), u)
        if cushion * u > l:
            pl = a * l + b * l**3 + c * l**5
            pu = a * u + b * u**3 + c * u**5
            rescaler = 2 / (pl + pu)
            a *= rescaler
            b *= rescaler
            c *= rescaler
        if i < num_iters - 1:
            a /= safety_factor
            b /= safety_factor**3
            c /= safety_factor**5
        coefficients.append((a, b, c))
        l = a * l + b * l**3 + c * l**5
        u = 2 - l
    return coefficients


def resolve_ns_coeffs(
    ns_coeffs: NsCoeffs,
    ns_steps: jax.typing.ArrayLike,
) -> jax.Array:
    """Resolve a preset, triple, or ordered schedule into a coefficient array."""
    ns_steps_int = int(cast(Any, ns_steps))
    if isinstance(ns_coeffs, str):
        if ns_coeffs == "polar_express":
            coeffs = polar_express_coeffs(num_iters=ns_steps_int)
        elif ns_coeffs in NS_COEFFS_PRESETS:
            coeffs = NS_COEFFS_PRESETS[ns_coeffs]
        else:
            raise ValueError(f"Unknown ns_coeff preset string: {ns_coeffs}")
    else:
        coeffs = ns_coeffs

    coeffs_array = jnp.asarray(coeffs)
    if coeffs_array.ndim not in (1, 2) or coeffs_array.shape[-1] != 3:
        raise ValueError(
            f"ns_coeffs must have shape (3,) or (n, 3), got {coeffs_array.shape}"
        )
    if coeffs_array.ndim == 2:
        if coeffs_array.shape[0] < ns_steps_int:
            raise ValueError(f"Not enough coeffs to perform {ns_steps} steps")
        coeffs_array = coeffs_array[:ns_steps_int]
    return coeffs_array


def _gram_normalize(
    x: jax.Array, mode: MuonPreconditioning, eps: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Normalize once and reuse the Gram product in the first iteration."""
    # Keep each dot input below 256. AOL needs a separate scale per row so
    # a large row cannot erase small orthogonal rows in the same matrix.
    axes = -1 if mode == "aol" else (-2, -1)
    scale = jnp.maximum(_max_component(x, axis=axes, keepdims=True) / 256, 1)
    scaled = x / scale
    gram = scaled @ scaled.mT.conj()
    if mode == "aol":
        # For row i of the scaled matrix the divisor squared is
        # sum_j |gram_ij| scale_j / scale_i. Center the weights in the
        # FP32 exponent range before reducing, even for BF16 extremes.
        weights = scale * 2.0**-60
        row_sum = jnp.sum(jnp.abs(gram) * weights.mT, axis=-1, keepdims=True)
        floor = eps * 2.0**-60 / scale
        gain = jnp.sqrt(weights) * jax.lax.rsqrt(jnp.maximum(row_sum, floor))
    else:
        norm = jnp.linalg.norm(gram, ord="fro", axis=(-2, -1), keepdims=True)
        gain = jax.lax.rsqrt(jnp.maximum(norm, eps / scale / scale))
    return scaled * gain, gram * gain * gain.mT


def _quintic_iteration(
    x: jax.Array, coeffs: jax.Array, gram: jax.Array | None = None
) -> jax.Array:
    if gram is None:
        gram = x @ x.mT.conj()
    b = coeffs[1] * gram + coeffs[2] * gram @ gram
    return coeffs[0] * x + b @ x


def quintic_newton_schulz(
    x: jax.Array,
    ns_coeffs: jax.Array,
    ns_steps: jax.typing.ArrayLike = 5,
    preconditioning: MuonPreconditioning = "frobenius",
    eps: jax.typing.ArrayLike = 1e-8,
) -> jax.Array:
    """Apply quintic Newton-Schulz orthogonalization over the last two axes."""
    axes = jax.sharding.get_abstract_mesh().explicit_axes
    if axes:
        # A Gram product contracts a possibly partitioned channel axis.
        return jax.sharding.auto_axes(
            lambda matrix, coeffs, epsilon: quintic_newton_schulz(
                matrix, coeffs, ns_steps, preconditioning, epsilon
            ),
            axes=axes,
            out_sharding=jax.typeof(x).sharding.spec,
        )(x, ns_coeffs, eps)
    if ns_coeffs.ndim not in (1, 2) or ns_coeffs.shape[-1] != 3:
        raise ValueError(
            "Newton-Schulz coefficients must have shape (3,) or "
            f"(n, 3), got {ns_coeffs.shape}."
        )
    if x.ndim < 2:
        raise ValueError(f"Input must have rank >= 2, got shape={x.shape}.")

    matrix = x.astype(jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32)
    transposed = False
    if matrix.shape[-2] > matrix.shape[-1]:
        matrix = jnp.swapaxes(matrix, -1, -2)
        transposed = True

    if preconditioning not in _PRECONDITIONINGS:
        raise ValueError(f"Unknown preconditioning {preconditioning!r}.")
    epsilon = jnp.asarray(eps, jnp.float32)
    gram = None
    if preconditioning == "frobenius":
        norm, scale = _scaled_array_l2_norm(matrix, axis=(-2, -1), keepdims=True)
        matrix = (matrix * scale) / (norm + epsilon * scale)
    elif preconditioning == "spectral":
        scale = _norm_prescale(_max_component(matrix, axis=(-2, -1), keepdims=True))
        matrix = matrix * scale
        norm = jnp.linalg.norm(matrix, ord=2, axis=(-2, -1), keepdims=True)
        matrix = matrix / (norm + epsilon * scale)
    else:
        matrix, gram = _gram_normalize(matrix, preconditioning, epsilon)

    # Keep the first Gram product out of the loop. A conditional inside
    # the loop can stall captured CUDA graphs on H100 (driver 595).
    coeffs = ns_coeffs.astype(jnp.float32)
    if coeffs.ndim == 1:
        # The unrolled loop already requires a concrete step count.
        steps = int(cast(int, ns_steps))
        if steps > 0:
            matrix = _quintic_iteration(matrix, coeffs, gram)
            matrix = jax.lax.fori_loop(
                1,
                steps,
                lambda _, matrix_: _quintic_iteration(matrix_, coeffs),
                matrix,
                unroll=True,
            )
    elif coeffs.shape[0] > 0:
        matrix = _quintic_iteration(matrix, coeffs[0], gram)
        matrix, _ = jax.lax.scan(
            lambda matrix_, coeffs_step: (
                _quintic_iteration(matrix_, coeffs_step),
                None,
            ),
            matrix,
            coeffs[1:],
            # Avoid a loop buffer for the five-step Dion schedule, but
            # bound executable size for longer research schedules.
            unroll=coeffs.shape[0] <= len(DION_NS_COEFFS),
        )

    if transposed:
        matrix = jnp.swapaxes(matrix, -1, -2)
    return matrix


def orthogonalize_via_newton_schulz(
    x: jax.Array,
    ns_coeffs: jax.Array,
    ns_steps: jax.typing.ArrayLike = 5,
    preconditioning: MuonPreconditioning = "frobenius",
    eps: jax.typing.ArrayLike = 1e-8,
    dimension_numbers: MatrixDimensionNumbers | ConvLayout | None = None,
) -> jax.Array:
    """Orthogonalize a matrix or matrix-shaped tensor via Newton-Schulz."""
    if _is_aux_leaf(x):
        return x
    if (
        isinstance(dimension_numbers, ConvLayout)
        and dimension_numbers.mode == "fourier"
    ):
        return fourier_direction(
            dimension_numbers,
            x,
            lambda blocks, coeffs, epsilon: quintic_newton_schulz(
                blocks, coeffs, ns_steps, preconditioning, epsilon
            ),
            polar_args=(ns_coeffs, eps),
        )
    if x.ndim != 2 and not isinstance(
        dimension_numbers, (MatrixDimensionNumbers, ConvLayout)
    ):
        raise ValueError(
            "Input must have shape (m, n) or weight dimension numbers must be "
            f"provided. Got shape={x.shape} and {dimension_numbers=}."
        )
    if dimension_numbers is None:
        dimension_numbers = MatrixDimensionNumbers(reduction_axis=0, output_axis=1)
    assert dimension_numbers is not None

    reshape_fn, inverse_fn = _compute_matrix_reshape(x, dimension_numbers)
    matrix = reshape_fn(x)
    ortho = quintic_newton_schulz(
        matrix,
        ns_coeffs,
        ns_steps=ns_steps,
        preconditioning=preconditioning,
        eps=eps,
    )
    return inverse_fn(ortho)


__all__ = [
    "DION_NS_COEFFS",
    "MUON_NS_COEFFS",
    "NS_COEFFS_PRESETS",
    "MuonNsCoeffs",
    "MuonPreconditioning",
    "NsCoeffTriple",
    "NsCoeffs",
    "OrthogonalizeFn",
    "orthogonalize_via_newton_schulz",
    "polar_express_coeffs",
    "quintic_newton_schulz",
    "resolve_ns_coeffs",
]
