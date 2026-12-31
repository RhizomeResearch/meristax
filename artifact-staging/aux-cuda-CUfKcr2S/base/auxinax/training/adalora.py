"""Optimizer-side AdaLoRA budget and rank-mask controller."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from auxinax.utils import _run_if

from .config import SCHEMA_VERSION, AdaLoRAControllerConfig

_DEFAULT_CONFIG = AdaLoRAControllerConfig()


class AdaLoRAState(NamedTuple):
    """JAX PyTree state for fixed-shape AdaLoRA rank allocation."""

    sensitivity_ema: jax.Array
    uncertainty_ema: jax.Array
    current_support: jax.Array
    current_budget: jax.Array
    last_allocation_step: jax.Array

    @property
    def ranks(self) -> jax.Array:
        """Return active rank counts per AdaLoRA group."""

        return jnp.sum(self.current_support, axis=1)


class AdaLoRATriplet(NamedTuple):
    """SVD adapter factors in output × rank, rank, and rank × input layout."""

    p: jax.Array
    singular: jax.Array
    q: jax.Array


class AdaLoRAFactorState(NamedTuple):
    sensitivity: dict[str, AdaLoRATriplet]
    uncertainty: dict[str, AdaLoRATriplet]
    current_support: jax.Array
    current_budget: jax.Array
    successful_update: jax.Array
    mask_due: jax.Array

    @property
    def ranks(self):
        return self.current_support.sum(axis=1)


@dataclass(frozen=True)
class AdaLoRAController:
    """Fixed-group AdaLoRA controller.

    ``group_names`` are static Python metadata. The mutable state is a PyTree of
    fixed-shape JAX arrays so it can be carried through JIT-compiled training
    loops. The controller emits support masks; Meristax or user code owns applying
    them to SVD-triplet AdaLoRA modules.
    """

    group_names: tuple[str, ...]
    max_ranks: tuple[int, ...]
    total_steps: int
    config: AdaLoRAControllerConfig = _DEFAULT_CONFIG

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive.")
        if not self.group_names:
            raise ValueError("AdaLoRAController requires at least one rank group.")
        if len(self.group_names) != len(self.max_ranks):
            raise ValueError("group_names and max_ranks must have equal length.")
        if any(rank < 1 for rank in self.max_ranks):
            raise ValueError("max_ranks must all be positive.")
        if self.config.min_rank > min(self.max_ranks):
            raise ValueError("AdaLoRA min_rank cannot exceed any max_rank.")

    @property
    def group_count(self) -> int:
        return len(self.group_names)

    @property
    def max_rank(self) -> int:
        return max(self.max_ranks)

    @property
    def t_init(self) -> int:
        return self.config.t_init

    @property
    def t_final(self) -> int:
        return self.config.t_final

    @property
    def allocation_interval(self) -> int:
        return self.config.resolved_interval(self.total_steps)

    def init(self, factors: Mapping[str, AdaLoRATriplet] | None = None):
        """Initialize elementwise EMAs from factors, or the compact external-score controller."""
        if factors is not None:
            self._validate_factors(factors)
            if (
                self.config.initial_budget not in (None, sum(self.max_ranks))
                or self.config.min_rank
            ):
                raise ValueError(
                    "Factor-level AdaLoRA starts with all ranks and requires min_rank=0."
                )
            if not self.config.final_support_frozen:
                raise ValueError(
                    "Factor-level AdaLoRA freezes final importance statistics."
                )
            if self.config.target_budget > sum(self.max_ranks):
                raise ValueError("AdaLoRA target_budget exceeds the available rank.")
            if self.t_init + self.t_final >= self.total_steps:
                raise ValueError("AdaLoRA requires at least one budget decay step.")
            zeros = jax.tree.map(
                lambda x: jnp.zeros_like(x, dtype=jnp.float32), dict(factors)
            )
            valid = _valid_mask(self.max_ranks, self.max_rank)
            return AdaLoRAFactorState(
                zeros,
                jax.tree.map(jnp.zeros_like, zeros),
                valid,
                valid.sum(),
                jnp.zeros((), jnp.int32),
                jnp.asarray(False),
            )
        budget = jnp.asarray(
            _clipped_budget(
                self.config.initial_budget,
                self.max_ranks,
                self.config.min_rank,
            ),
            dtype=jnp.int32,
        )
        zeros = jnp.zeros((self.group_count, self.max_rank), dtype=jnp.float32)
        support = allocate_rank_mask(
            jnp.ones_like(zeros),
            max_ranks=self.max_ranks,
            budget=budget,
            min_rank=self.config.min_rank,
        )
        return AdaLoRAState(
            sensitivity_ema=zeros,
            uncertainty_ema=jnp.zeros_like(zeros),
            current_support=support,
            current_budget=budget,
            last_allocation_step=jnp.zeros([], jnp.int32),
        )

    def budget_at(self, step: int | jax.Array) -> jax.Array:
        """Return the monotonic global rank budget at an optimizer step."""

        step = jnp.asarray(step, dtype=jnp.int32)
        init_budget = _clipped_budget(
            self.config.initial_budget,
            self.max_ranks,
            self.config.min_rank,
        )
        target_budget = _clipped_budget(
            self.config.target_budget,
            self.max_ranks,
            self.config.min_rank,
        )
        decay_start = jnp.asarray(self.t_init, dtype=jnp.int32)
        decay_end = jnp.asarray(
            max(self.t_init + 1, self.total_steps - self.t_final),
            dtype=jnp.int32,
        )
        span = jnp.maximum(decay_end - decay_start, 1)
        progress = jnp.clip((step - decay_start) / span, 0.0, 1.0)
        decayed = target_budget + (init_budget - target_budget) * (1.0 - progress) ** 3
        before = jnp.asarray(step < decay_start)
        after = jnp.asarray(step >= decay_end)
        budget = jnp.where(before, init_budget, decayed.astype(jnp.int32))
        budget = jnp.where(after, target_budget, budget)
        return jnp.clip(budget, target_budget, init_budget).astype(jnp.int32)

    def update(
        self,
        state: AdaLoRAState | AdaLoRAFactorState,
        importance: Any,
        grads: Mapping[str, AdaLoRATriplet] | None = None,
        *,
        applied: bool | jax.Array = True,
    ):
        """Advance EMAs and rank masks after one applied optimizer step."""

        applied = jnp.asarray(applied, dtype=jnp.bool_)
        if isinstance(state, AdaLoRAFactorState):
            if grads is None:
                raise ValueError("Factor-level AdaLoRA requires parameter gradients.")
            return self._update_factors(state, importance, grads, applied)
        if grads is not None:
            raise ValueError(
                "Initialize AdaLoRA with factor triplets for factor gradients."
            )
        importance = self._padded_scores(importance)
        sensitivity = self.config.beta_sensitivity * state.sensitivity_ema + (
            1.0 - self.config.beta_sensitivity
        ) * jnp.abs(importance)
        uncertainty = self.config.beta_uncertainty * state.uncertainty_ema + (
            1.0 - self.config.beta_uncertainty
        ) * jnp.abs(jnp.abs(importance) - sensitivity)
        next_step = state.last_allocation_step + applied.astype(jnp.int32)
        budget = self.budget_at(next_step)
        periodic_allocate = jnp.logical_and(
            next_step >= self.t_init,
            (next_step - self.t_init) % self.allocation_interval == 0,
        )
        if self.config.final_support_frozen:
            final_start = jnp.asarray(
                max(0, self.total_steps - self.t_final),
                dtype=jnp.int32,
            )
            already_final = state.last_allocation_step >= final_start
            entering_final = jnp.logical_and(
                state.last_allocation_step < final_start,
                next_step >= final_start,
            )
            should_allocate = jnp.logical_and(
                applied,
                jnp.logical_or(
                    jnp.logical_and(periodic_allocate, jnp.logical_not(already_final)),
                    entering_final,
                ),
            )
        else:
            should_allocate = jnp.logical_and(applied, periodic_allocate)
        scores = sensitivity * (uncertainty + self.config.score_eps)
        # Allocate only at cadence boundaries without a lax.cond, which stalls
        # H100 GPUs (driver 595) when XLA captures it into a CUDA graph.
        support = _run_if(
            should_allocate,
            lambda _: allocate_rank_mask(
                scores,
                max_ranks=self.max_ranks,
                budget=budget,
                min_rank=self.config.min_rank,
            ),
            state.current_support,
        )
        current_budget = jnp.where(should_allocate, budget, state.current_budget)
        return AdaLoRAState(
            sensitivity_ema=jnp.where(applied, sensitivity, state.sensitivity_ema),
            uncertainty_ema=jnp.where(applied, uncertainty, state.uncertainty_ema),
            current_support=support,
            current_budget=current_budget,
            last_allocation_step=next_step,
        )

    def _validate_factors(self, factors):
        if set(factors) != set(self.group_names):
            raise ValueError("AdaLoRA factor groups must match the controller.")
        for name, rank in zip(self.group_names, self.max_ranks, strict=True):
            p, singular, q = factors[name]
            if (
                p.ndim != 2
                or q.ndim != 2
                or p.shape[1] != rank
                or q.shape[0] != rank
                or singular.shape != (rank,)
            ):
                raise ValueError(f"Invalid AdaLoRA triplet shapes for {name!r}.")

    def _update_factors(self, state, factors, grads, applied):
        self._validate_factors(factors)
        self._validate_factors(grads)
        if any(
            p.shape != g.shape
            for p, g in zip(
                jax.tree.leaves(factors), jax.tree.leaves(grads), strict=True
            )
        ):
            raise ValueError("AdaLoRA factor and gradient shapes must agree.")
        step = state.successful_update + applied.astype(jnp.int32)
        final = self.total_steps - self.t_final
        observe = applied & (step < final)
        signal = jax.tree.map(
            lambda p, g: jnp.abs(p.astype(jnp.float32) * g.astype(jnp.float32)),
            factors,
            grads,
        )

        def ema(old, value, beta):
            return jax.tree.map(
                lambda o, v: jnp.where(observe, beta * o + (1.0 - beta) * v, o),
                old,
                value,
            )

        sensitivity = ema(state.sensitivity, signal, self.config.beta_sensitivity)
        uncertainty = ema(
            state.uncertainty,
            jax.tree.map(lambda x, y: jnp.abs(x - y), signal, sensitivity),
            self.config.beta_uncertainty,
        )
        valid = _valid_mask(self.max_ranks, self.max_rank)
        total = sum(self.max_ranks)
        budget = self.budget_at(step)
        allocate = (
            applied
            & (step > self.t_init)
            & ((step % self.allocation_interval == 0) | (step > final))
        )

        def mask(_):
            scores = jax.tree.map(lambda x, y: x * y, sensitivity, uncertainty)
            rows = []
            for name in self.group_names:
                p, sv, q = scores[name]
                rank_scores = p.mean(axis=0) + sv + q.mean(axis=1)
                rows.append(jnp.pad(rank_scores, (0, self.max_rank - rank_scores.size)))
            scores = jnp.stack(rows)
            ordered = jnp.sort(jnp.where(valid, scores, jnp.inf).ravel())
            threshold = ordered[jnp.maximum(total - budget - 1, 0)]
            return valid & ((budget == total) | (scores > threshold))

        # Importance freezes before the terminal budget. Cache the first mask
        # computed from both, then reapply it on each subsequent allocation.
        first_frozen_mask = final + int(final % self.allocation_interval != 0)
        support = _run_if(
            allocate & (step <= first_frozen_mask), mask, state.current_support
        )
        return AdaLoRAFactorState(
            sensitivity,
            uncertainty,
            support,
            budget,
            step,
            allocate,
        )

    def rank_pattern(
        self, state: AdaLoRAState | AdaLoRAFactorState
    ) -> dict[str, jax.Array]:
        """Return a mapping from static group name to fixed-shape rank mask."""

        return {
            name: state.current_support[index, : self.max_ranks[index]]
            for index, name in enumerate(self.group_names)
        }

    def rank_report(
        self, state: AdaLoRAState | AdaLoRAFactorState
    ) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "group": name,
                "rank": int(jnp.sum(state.current_support[index])),
                "max_rank": self.max_ranks[index],
            }
            for index, name in enumerate(self.group_names)
        )

    def report(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "group_names": self.group_names,
            "max_ranks": self.max_ranks,
            "total_steps": self.total_steps,
            "t_init": self.t_init,
            "t_final": self.t_final,
            "allocation_interval": self.allocation_interval,
            "orthogonal_reg_weight": self.config.orthogonal_reg_weight,
            "config": self.config.to_dict(),
        }

    def _padded_scores(self, scores: jax.Array) -> jax.Array:
        scores = jnp.asarray(scores, dtype=jnp.float32)
        if scores.shape != (self.group_count, self.max_rank):
            raise ValueError(
                "AdaLoRA importance scores must have shape "
                f"{(self.group_count, self.max_rank)}, got {scores.shape}."
            )
        valid = _valid_mask(self.max_ranks, self.max_rank)
        return jnp.where(valid, scores, 0.0)


def make_adalora_controller(
    rank_groups: Mapping[str, int],
    *,
    total_steps: int,
    config: AdaLoRAControllerConfig | None = None,
) -> AdaLoRAController:
    """Build a deterministic fixed-group AdaLoRA controller."""

    if not rank_groups:
        raise ValueError("rank_groups must not be empty.")
    group_names = tuple(sorted(rank_groups))
    max_ranks = tuple(int(rank_groups[name]) for name in group_names)
    return AdaLoRAController(
        group_names=group_names,
        max_ranks=max_ranks,
        total_steps=total_steps,
        config=AdaLoRAControllerConfig() if config is None else config,
    )


def adalora_triplet_importance(
    p: jax.Array,
    lambda_: jax.Array,
    q: jax.Array,
    grad_p: jax.Array,
    grad_lambda: jax.Array,
    grad_q: jax.Array,
) -> jax.Array:
    """Return AdaLoRA per-rank instantaneous importance for one SVD triplet."""

    p_signal = jnp.mean(
        jnp.abs(p.astype(jnp.float32) * grad_p.astype(jnp.float32)), axis=0
    )
    lambda_signal = jnp.abs(
        lambda_.astype(jnp.float32) * grad_lambda.astype(jnp.float32)
    )
    q_signal = jnp.mean(
        jnp.abs(q.astype(jnp.float32) * grad_q.astype(jnp.float32)), axis=-1
    )
    if p_signal.shape != lambda_signal.shape or q_signal.shape != lambda_signal.shape:
        raise ValueError(
            "AdaLoRA triplet factors must agree on rank dimension; got "
            f"P {p_signal.shape}, lambda {lambda_signal.shape}, Q {q_signal.shape}."
        )
    return p_signal + lambda_signal + q_signal


def allocate_rank_mask(
    scores: jax.Array,
    *,
    max_ranks: tuple[int, ...],
    budget: int | jax.Array,
    min_rank: int = 1,
) -> jax.Array:
    """Allocate a fixed-shape rank mask from per-slot scores."""

    scores = jnp.asarray(scores, dtype=jnp.float32)
    group_count, max_rank = scores.shape
    valid = _valid_mask(max_ranks, max_rank)
    mandatory = jnp.arange(max_rank)[None, :] < min_rank
    mandatory = jnp.logical_and(mandatory, valid)
    min_budget = int(sum(min(max_rank_, min_rank) for max_rank_ in max_ranks))
    max_budget = int(sum(max_ranks))
    budget = jnp.clip(jnp.asarray(budget, dtype=jnp.int32), min_budget, max_budget)
    remaining = budget - jnp.sum(mandatory.astype(jnp.int32))
    candidate = jnp.logical_and(valid, jnp.logical_not(mandatory))
    flat_scores = jnp.reshape(scores, (-1,))
    flat_candidate = jnp.reshape(candidate, (-1,))
    adjusted = jnp.where(flat_candidate, flat_scores, -jnp.inf)
    order = jnp.argsort(-adjusted, stable=True)
    selected_flat = jnp.arange(flat_scores.size) < remaining
    selected = (
        jnp.zeros(flat_scores.shape, dtype=jnp.bool_).at[order].set(selected_flat)
    )
    selected = jnp.reshape(selected, (group_count, max_rank))
    return jnp.logical_or(mandatory, jnp.logical_and(selected, candidate))


def _valid_mask(max_ranks: tuple[int, ...], max_rank: int) -> jax.Array:
    ranks = jnp.asarray(max_ranks, dtype=jnp.int32)
    return jnp.arange(max_rank)[None, :] < ranks[:, None]


def _clipped_budget(
    requested_budget: int | None,
    max_ranks: tuple[int, ...],
    min_rank: int,
) -> jax.Array:
    min_budget = sum(min(max_rank, min_rank) for max_rank in max_ranks)
    max_budget = sum(max_ranks)
    if requested_budget is None:
        requested_budget = max_budget
    return jnp.asarray(
        max(min_budget, min(max_budget, requested_budget)),
        dtype=jnp.int32,
    )


__all__ = (
    "AdaLoRAController",
    "AdaLoRAFactorState",
    "AdaLoRAState",
    "AdaLoRATriplet",
    "adalora_triplet_importance",
    "allocate_rank_mask",
    "make_adalora_controller",
)
