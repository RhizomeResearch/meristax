"""Choice of a format for each weight within a budget, as a stage of the pipeline."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import lignax
from lignax.allocate import (
    AllocationReport,
    CandidateScore,
    GroupSensitivity,
    SensitivityTable,
    allocate_lp_hull,
    allocate_milp,
)

from ._collector_rt import Batches
from ._configs import MigrationConfig, MixedPrecisionConfig
from ._input_stats import InputStatsBundle, observe_weights
from ._migrate import MigrationReport, rescale_channels
from ._paths import detach_act_quant, node_at, planned_specs
from ._sensitivity import (
    Choices,
    allocation_to_quant_plan,
    score_choices,
    select_choices,
    weight_costs,
)
from ._topology import TracedTopology


def plan_choices(
    model: eqx.Module,
    paths: Iterable[str],
    config: MixedPrecisionConfig,
) -> Choices:
    """Return the specs that each of the weights at *paths* can take.

    Rejects candidates that leave a weight without a choice, and an unusable allocator.
    """
    if config.allocator == "milp" and importlib.util.find_spec("scipy") is None:
        raise ImportError(
            "allocator='milp' needs SciPy. Install 'lignax[milp]', or use "
            "allocator='lp_hull' for a single budget."
        )
    return select_choices(model, paths, config.candidates, config.candidate_filter)


@dataclass(frozen=True)
class ScoringSources:
    """What the metric and the budgets read, as arguments of :func:`score_choices`.

    Sources that they have no use for are ``None``.
    """

    fn: Callable[..., Any] | None = None
    batches: Batches | None = None
    loss_fn: Callable[..., jax.Array] | None = None
    fisher: Mapping[str, jax.Array] | eqx.Module | None = None
    stats: InputStatsBundle | None = None


def reads_batches(config: MixedPrecisionConfig, *, fisher: Any) -> bool:
    """Return whether the metric or a budget needs to run the model."""
    return (
        config.metric == "hessian_trace"
        or (config.metric == "fisher_diagonal" and fisher is None)
        or "weight_bitops" in (config.budgets or {})
    )


def scoring_sources(
    config: MixedPrecisionConfig,
    fn: Callable[..., Any] | None,
    batches: Batches | None,
    *,
    loss_fn: Callable[..., jax.Array] | None,
    fisher: Mapping[str, jax.Array] | eqx.Module | None,
) -> ScoringSources:
    """Pick what *config* reads from the arguments of the pipeline."""
    if config.metric == "fisher_diagonal" and fisher is None:
        return ScoringSources(batches=batches, loss_fn=loss_fn)
    if not reads_batches(config, fisher=fisher):
        fn = batches = None
    if config.metric != "fisher_diagonal":
        fisher = None
    return ScoringSources(fn=fn, batches=batches, fisher=fisher)


def _add_unscored(
    table: SensitivityTable, model: Any, choices: Choices, macs: Mapping[str, float]
) -> SensitivityTable:
    """Add the weights that *table* lacks, so that a budget covers them as well.

    Nothing tells how they compare to the others, so the only choice of each one is its
    most precise quantized format.
    """
    has_macs = "weight_bitops" in table.cost_units
    scored = {group.group_id for group in table.groups}
    groups = list(table.groups)
    for path, specs in choices.items():
        if path in scored:
            continue
        name, spec = max(
            specs.items(),
            key=lambda item: 0 if item[1] is None else item[1].encoding.format.bits,
        )
        costs = weight_costs(
            node_at(model, path), spec, macs.get(path, 0.0) if has_macs else None
        )
        choice = CandidateScore(name, 0.0, costs)
        groups.append(GroupSensitivity(path, (path,), (choice,)))
    return dataclasses.replace(table, groups=tuple(groups))


def allocate(
    model: eqx.Module,
    config: MixedPrecisionConfig,
    choices: Choices,
    sources: ScoringSources,
    topology: TracedTopology,
    **options: Any,
) -> tuple[dict[str, lignax.QSpec], AllocationReport]:
    """Choose the format of each weight. *options* go to :func:`score_choices`.

    The budget covers all weights in *choices*, and *topology* is the one that the pipeline
    found for them.
    """
    table = score_choices(
        model,
        choices,
        fn=sources.fn,
        batches=sources.batches,
        loss_fn=sources.loss_fn,
        stats=sources.stats,
        fisher=sources.fisher,
        # The loss runs the model in its own way.
        topology=None if sources.fn is None else topology,
        metric=config.metric,
        allow_zero_sensitivity=config.allow_zero_sensitivity,
        # No need to compare digests: the statistics were just collected on *model*.
        allow_stale=True,
        **options,
    )
    clean_model, _ = detach_act_quant(model)
    table = _add_unscored(table, clean_model, choices, topology.macs_per_example)
    num_weights = sum(node_at(clean_model, path).size for path in choices)
    budgets = config.cost_budgets(num_weights)
    if config.allocator == "lp_hull":
        [(unit, budget)] = budgets.items()
        allocation = allocate_lp_hull(table, budget=budget, cost_key=unit)
    else:
        allocation = allocate_milp(table, budgets=budgets)
    report = allocation.report
    if report.status == "infeasible":
        lowest = report.min_achievable_costs
        message = (
            f"No choice of candidates meets the budget {budgets} "
            f"({report.stop_reason}). Costs can be as low as {lowest}, each on its own."
        )
        if config.avg_bits is not None:
            # Rounded up, so that the number shown is enough.
            average = math.ceil(1000 * lowest["storage_bits"] / num_weights) / 1000
            message += f" The least possible avg_bits is {average}."
        raise ValueError(message)
    plan = allocation_to_quant_plan(model, allocation, table, config.candidates)
    if not plan.rules:
        raise ValueError(
            f"The budget {budgets} lets every weight stay in float. Lower it, or leave "
            "out the candidate None."
        )
    return planned_specs(model, clean_model, plan), report


def allocate_then_migrate[M: eqx.Module](
    model: M,
    fn: Callable[..., Any],
    batches: Batches,
    selection: Mapping[str, lignax.QSpec],
    migration: MigrationConfig,
    config: MixedPrecisionConfig,
    choices: Choices,
    sources: ScoringSources,
    topology: TracedTopology,
    **options: Any,
) -> tuple[M, dict[str, lignax.QSpec], AllocationReport, MigrationReport]:
    """Choose formats for the weights in *selection*, and rescale channels to suit them.

    Both steps can read the same Hessians, which the migration keeps in host memory anyway.
    """
    stats = None
    if config.metric == "hessian_trace":
        stats = observe_weights(
            model,
            fn,
            batches,
            selection,
            topology=topology,
            stats=frozenset({"hessian_full"}),
            allow_unobserved=True,
            **options,
        )
        sources = ScoringSources(stats=stats)
    specs, allocation = allocate(model, config, choices, sources, topology, **options)
    migrated, _, report = rescale_channels(
        model,
        specs,
        migration,
        fn=fn,
        batches=batches,
        topology=topology,
        stats=stats,
        **options,
    )
    return migrated, specs, allocation, report


__all__ = [
    "allocate",
    "allocate_then_migrate",
    "plan_choices",
    "reads_batches",
    "scoring_sources",
]
