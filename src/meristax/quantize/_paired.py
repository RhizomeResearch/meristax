"""Paired degradation estimates for independent evaluation units."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._report import Report


@dataclass(frozen=True)
class PTQBatch:
    """One batch. Each ID identifies an independent unit across all splits."""

    ids: Sequence[str]
    inputs: Any
    targets: Any = None


def snapshot_batches(
    batches: Sequence[PTQBatch], used: set[str]
) -> tuple[tuple[PTQBatch, ...], tuple[str, ...]]:
    """Keep the validated order and IDs across replays without copying arrays."""
    if jax.process_count() > 1:
        raise ValueError(
            "compare_ptq and score_fitted check split IDs locally. Run in a single "
            "JAX process, which may use multiple local devices."
        )
    if not isinstance(batches, Sequence):
        raise ValueError(
            "Provide a replayable sequence of PTQBatch objects for each split."
        )
    snapshot = []
    ids = []
    for batch in batches:
        if (
            not isinstance(batch, PTQBatch)
            or not isinstance(batch.ids, Sequence)
            or isinstance(batch.ids, str)
            or not (names := tuple(batch.ids))
        ):
            raise ValueError(
                "Provide PTQBatch with an ordered sequence of independent IDs."
            )
        if not any(
            getattr(x, "shape", ()) and x.shape[0] == len(names)
            for x in jax.tree.leaves(batch.inputs)
        ):
            raise ValueError("A batched input must have one row per independent ID.")
        for name in names:
            if not isinstance(name, str) or not name or name in used:
                raise ValueError(f"Invalid, duplicate or overlapping unit ID {name!r}.")
            used.add(name)
            ids.append(name)
        snapshot.append(PTQBatch(names, batch.inputs, batch.targets))
    return tuple(snapshot), tuple(ids)


def tango_limits(gains: int, losses: int, n: int, *, z: float) -> tuple[float, float]:
    """Invert Tango's matched-pair score for loss minus gain (PMID 9595618).

    The R PropCIs scoreci.mp convention is b=gains, c=losses. Use a positive
    one-sided critical value for each tail, including simultaneous comparisons.
    """
    if (
        any(type(x) is not int or x < 0 for x in (n, gains, losses))
        or n == 0
        or gains + losses > n
    ):
        raise ValueError(
            "Expected nonnegative paired counts with gains + losses <= n and n > 0."
        )
    if not math.isfinite(z) or z <= 0:
        raise ValueError("A positive finite critical value is required.")
    total, diff = gains + losses, losses - gains
    if not total:
        limit = z * z / (n + z * z)
        return -limit, limit
    if abs(diff) == n:
        limit = (n - z * z) / (n + z * z)
        return (limit, 1.0) if losses else (-1.0, -limit)

    center = diff / n

    def endpoint(side: int) -> float:
        inner, outer = center, float(side)
        for _ in range(60):
            delta = (inner + outer) / 2
            # The larger root is the constrained MLE of total discordance.
            disc = (diff + (total - 2 * n) * delta) ** 2 + 4 * gains * losses * (
                1 - delta**2
            )
            discordance = (total + diff * delta + math.sqrt(disc)) / (2 * n)
            variance = max(0.0, discordance - delta**2)
            if math.sqrt(n) * side * (delta - center) <= z * math.sqrt(variance):
                inner = delta
            else:
                outer = delta
        return (inner + outer) / 2

    return endpoint(-1), endpoint(1)


@dataclass(frozen=True)
class PairedScore(Report):
    """Mean degradation, with separate one-sided bounds and absolute scores."""

    count: int
    reference: float
    candidate: float
    drop: float
    gains: int
    losses: int
    standard_error: float | None
    lower: float | None
    upper: float | None
    uncertainty_reason: str | None = None

    def decision(self, margin: float) -> str:
        if self.upper is not None and self.upper <= margin:
            return "pass"
        if self.lower is not None and self.lower > margin:
            return "fail"
        return "inconclusive"


def metric_vector(values: Any, *, binary: bool, copy: bool = False) -> np.ndarray:
    """Validate before conversion can discard masks or imaginary components."""
    if np.ma.is_masked(values):
        raise ValueError("Metric values must be unmasked. Filter invalid IDs first.")
    raw = np.asarray(values)
    if raw.dtype.kind not in "biu" and not jnp.issubdtype(raw.dtype, jnp.floating):
        raise ValueError("Metric values must be real numbers or booleans.")
    with np.errstate(over="ignore"):
        scores = raw.astype(np.float64, copy=copy)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty vector of finite metric values.")
    # Losing a unit before subtraction can reverse the paired decision.
    if raw.itemsize >= 8 and raw.dtype != np.float64:
        with np.errstate(invalid="ignore"):
            exact = np.array_equal(scores.astype(raw.dtype), raw)
        if not exact:
            raise ValueError(
                "Metric values must be exactly representable in float64. "
                "Subtract a common offset before returning large scores."
            )
    if binary and not ((scores == 0) | (scores == 1)).all():
        raise ValueError("Binary outcomes must be zeros or ones.")
    return scores


def paired_score(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    binary: bool,
    higher_is_better: bool,
    alpha: float,
    seed: int,
) -> PairedScore:
    """Compare one value per independent unit, paired in identical order."""
    ref, new = (metric_vector(x, binary=binary) for x in (reference, candidate))
    if new.shape != ref.shape:
        raise ValueError("Paired scores need the same number of observations.")
    if not 0 < alpha < 0.5:
        raise ValueError("One-sided alpha must be between zero and one half.")
    n = len(ref)
    try:
        with np.errstate(over="raise", invalid="raise"):
            delta = ref - new if higher_is_better else new - ref
            ref_mean, new_mean = float(ref.mean()), float(new.mean())
            drop = float(delta.mean())
            se = float(delta.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    except FloatingPointError as exc:
        raise ValueError(
            "Paired scores overflow float64. Rescale the metric and margin."
        ) from exc
    b, c = int((delta < 0).sum()), int((delta > 0).sum())
    lower = upper = None
    reason = None
    if binary:
        lower, upper = tango_limits(b, c, n, z=-NormalDist().inv_cdf(alpha))
    elif n < 20:
        reason = "fewer than 20 independent bootstrap units"
    elif alpha * 10_000 < 10:
        reason = "fewer than 10 bootstrap draws expected in the adjusted tail"
    elif not se:
        reason = "constant paired differences"
    else:
        # Resample units together. Chunk the indices so temporary space stays
        # bounded even for a large test set.
        rng = np.random.default_rng(seed)
        draws = np.empty(10_000)
        chunk = max(1, (1 << 18) // n)
        for start in range(0, draws.size, chunk):
            out = draws[start : start + chunk]
            out[:] = delta[rng.integers(n, size=(len(out), n))].mean(axis=1)
        lo, hi = np.quantile(draws, (alpha, 1 - alpha))
        if lo < hi:
            lower, upper = float(lo), float(hi)
        else:
            reason = "degenerate paired bootstrap"
    return PairedScore(n, ref_mean, new_mean, drop, b, c, se, lower, upper, reason)
