"""Learned rounding: its regularizer, its optimizer, and the error of block outputs."""

from __future__ import annotations

import threading
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from lignax.ptq import rectified_sigmoid

_WARMUP_FRACTION = 0.2
_FIRST_BETA, _LAST_BETA = 20.0, 2.0
_ADAM_B1, _ADAM_B2, _ADAM_EPS = 0.9, 0.999, 1e-8


# --- Rounding variables -----------------------------------------------------------


def regularizer_schedule(
    step: jax.Array, num_steps: jax.Array, reg_weight: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return the weight and the exponent of the regularizer at *step*, counted from 0.

    BRECQ counts iterations from one. The penalty starts at the warmup boundary,
    then its exponent falls linearly to 2 on the last update.
    """
    iteration = step + 1
    warmup = _WARMUP_FRACTION * num_steps
    remaining = jnp.minimum((num_steps - iteration) / (num_steps - warmup), 1.0)
    beta = _LAST_BETA + (_FIRST_BETA - _LAST_BETA) * remaining
    return jnp.where(iteration < warmup, 0.0, reg_weight), beta


def rounding_regularizer(variables: Any, beta: jax.Array) -> jax.Array:
    """Return the mean over leaves of ``mean(1 - |2 h(V) - 1|**beta)``.

    It is 0 when every weight sits on one of its grid neighbors.
    """
    penalties = [
        jnp.mean(1 - jnp.abs(2 * rectified_sigmoid(v) - 1) ** beta)
        for v in jax.tree.leaves(variables)
    ]
    return jnp.mean(jnp.stack(penalties))


# --- Optimizer ----------------------------------------------------------------------


class AdamState(NamedTuple):
    """Moving averages of the gradients and of their squares."""

    mean: Any
    square: Any


def adam_init(params: Any) -> AdamState:
    """Return the state before the first step."""
    return AdamState(
        jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params)
    )


def adam_step[P](
    params: P, grads: P, state: AdamState, *, step: jax.Array, lr: jax.Array
) -> tuple[P, AdamState]:
    """Apply step number *step* of Adam (Kingma and Ba, 2015), counted from 0."""
    mean = jax.tree.map(
        lambda m, g: _ADAM_B1 * m + (1 - _ADAM_B1) * g, state.mean, grads
    )
    square = jax.tree.map(
        lambda s, g: _ADAM_B2 * s + (1 - _ADAM_B2) * g * g, state.square, grads
    )
    mean_correction = 1 - _ADAM_B1 ** (step + 1)
    square_correction = 1 - _ADAM_B2 ** (step + 1)

    def _update(p: jax.Array, m: jax.Array, s: jax.Array) -> jax.Array:
        return p - lr * (m / mean_correction) / (
            jnp.sqrt(s / square_correction) + _ADAM_EPS
        )

    return jax.tree.map(_update, params, mean, square), AdamState(mean, square)


# --- Output error --------------------------------------------------------------------


class OutputFisher(eqx.Module):
    """Fisher information of one output vector, as ``diag(diagonal) + factor @ factor.T``.

    ``channels_first`` tells which axis of the output holds the components of a vector.
    """

    diagonal: jax.Array
    factor: jax.Array
    channels_first: bool = eqx.field(static=True)


def channels_last(output: jax.Array, *, channels_first: bool) -> jax.Array:
    """Move the channels of one example to the last axis."""
    return jnp.moveaxis(output, 0, -1) if channels_first else output


def output_error(
    outputs: list[jax.Array],
    targets: list[jax.Array],
    fisher: OutputFisher | None,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Return the ``float32`` error of the outputs of a block for one example.

    Without *fisher*, it is the mean squared error over all outputs. Otherwise, it is the
    mean over the vectors of the first output of ``d.T @ F @ d / len(d)``, where ``d`` is
    the error of a vector, which equals the mean squared error for an identity ``F``.
    Masked values contribute zero. The caller corrects the denominator across the
    whole calibration group so that a short example does not outweigh a long one.
    """

    def _delta(output: jax.Array, target: jax.Array) -> jax.Array:
        if valid_mask is not None:
            output = jnp.where(valid_mask, output, 0)
            target = jnp.where(valid_mask, target, 0)
        return output.astype(jnp.float32) - target.astype(jnp.float32)

    if fisher is not None:
        delta = channels_last(
            _delta(outputs[0], targets[0]), channels_first=fisher.channels_first
        )
        projected = jnp.matmul(
            delta, fisher.factor, precision=jax.lax.Precision.HIGHEST
        )
        total = jnp.sum(fisher.diagonal * jnp.square(delta)) + jnp.sum(
            jnp.square(projected)
        )
        return total / delta.size

    deltas = [_delta(out, target) for out, target in zip(outputs, targets, strict=True)]
    totals = jnp.stack([jnp.sum(jnp.square(delta)) for delta in deltas])
    return jnp.sum(totals) / sum(delta.size for delta in deltas)


class FisherSketch:
    """Running low-rank and diagonal summary of ``G.T @ G`` for rows ``G`` of gradients.

    Frequent Directions (Ghashami et al., 2016) keeps *rank* rows ``S`` with
    ``S.T @ S <= G.T @ G``, however many gradients arrive. The diagonal is exact.
    """

    def __init__(self, dim: int, rank: int) -> None:
        self._rank = min(rank, dim)
        self._rows = np.zeros((0, dim), np.float64)
        self._squares = np.zeros(dim, np.float64)
        # Callbacks of several devices may run at the same time.
        self._lock = threading.Lock()

    def update(self, gradients: Any) -> None:
        """Add gradients of shape ``(..., dim)``."""
        # The callback owns these rows only until it returns. The persistent
        # sketch gets its own storage in _absorb.
        rows = np.asarray(gradients, np.float32).reshape(-1, len(self._squares))
        # Padding must not move nonzero rows across sketch shrinkage boundaries.
        nonzero = rows.any(axis=1)
        if not nonzero.all():
            rows = rows[nonzero]
        with self._lock:
            self._squares += np.einsum("ij,ij->j", rows, rows, dtype=np.float64)
            if not np.all(np.isfinite(self._squares)):
                return
            for start in range(0, len(rows), self._rank):
                self._absorb(rows[start : start + self._rank])

    def _absorb(self, rows: np.ndarray) -> None:
        stacked = np.concatenate([self._rows, rows])
        if len(stacked) <= self._rank:
            self._rows = stacked
            return
        # For B = U Σ Vᵀ, Uᵀ B already equals Σ Vᵀ. Diagonalize the
        # small row Gram matrix (at most 2r rows) and shrink those rows.
        # FP64 keeps squared singular values of tiny or large FP32 gradients.
        squares, left = np.linalg.eigh(stacked @ stacked.T)
        removed = max(squares[-self._rank - 1], 0.0)
        kept = squares[-self._rank :]
        ratios = np.divide(
            np.maximum(kept - removed, 0.0),
            kept,
            out=np.zeros_like(kept),
            where=kept > 0.0,
        )
        self._rows = (left[:, -self._rank :] * np.sqrt(ratios)).T @ stacked

    def fisher(self, *, channels_first: bool) -> OutputFisher:
        """Return the summary, scaled so that the diagonal of the whole has mean 1.

        The scale of the task loss then has no influence.

        Raises:
            ValueError: If the gradients were not finite, or all zero.
        """
        mean_square = np.mean(self._squares)
        if not np.isfinite(mean_square) or mean_square == 0:
            problem = "are not finite" if mean_square else "are all zero"
            raise ValueError(f"The gradients of loss_fn {problem}")
        factor = self._rows.T / np.sqrt(mean_square)
        diagonal = self._squares / mean_square - np.sum(np.square(factor), axis=1)
        return OutputFisher(
            jnp.asarray(np.maximum(diagonal, 0.0), jnp.float32),
            jnp.asarray(factor, jnp.float32),
            channels_first,
        )


__all__ = [
    "AdamState",
    "FisherSketch",
    "OutputFisher",
    "adam_init",
    "adam_step",
    "channels_last",
    "output_error",
    "rectified_sigmoid",
    "regularizer_schedule",
    "rounding_regularizer",
]
