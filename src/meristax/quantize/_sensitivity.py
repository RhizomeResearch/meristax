"""Scores of candidate weight formats, as input for mixed-precision allocation."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from lignax.allocate import (
    AllocationResult,
    CandidateScore,
    GroupSensitivity,
    SensitivityTable,
    candidate_storage_bits,
    score_fisher_diagonal,
    score_sse,
)
from loguru import logger

from meristax.core._quantize import require_no_compute_layers
from meristax.core.paths import get_at_path, str_to_path
from meristax.core.tags import Tagger

from ._collector_rt import (
    Batches,
    run_batches,
    split_examples,
    sync_input_stats,
    u64_to_int,
)
from ._configs import (
    CandidateFilter,
    SensitivityMetric,
    WeightPTQConfig,
    is_int,
    validate_candidates,
)
from ._dataflow import ModuleProxy, wrap_modules
from ._input_stats import (
    _DEFAULT_STATS_DEVICE_BYTES,
    InputStatsBundle,
    ObservedSite,
    SiteInputStats,
    group_by_input,
    require_matching_model,
    trace_first_batch,
    visit_input_stats,
)
from ._paired import PTQBatch, snapshot_batches
from ._paths import (
    detach_act_quant,
    lignax_paths,
    node_at,
    plan_from_specs,
    planned_specs,
)
from ._placement import (
    Placement,
    place_like,
    place_tree,
    require_own_copies,
    solver_mesh,
    stage,
)
from ._plan import (
    ANY_SHAPE_SPEC,
    CONV_TYPES,
    adapt_conv_spec,
    as_rows,
    decoded_weight_f32,
    dequantize,
    round_to_nearest,
    weight_plan,
)
from ._ptq import (
    _output_error,
    _quantize_alone,
    factor_hessian,
    input_moments,
    solve_gptq,
)
from ._topology import (
    TracedTopology,
    static_topology,
    unsupported_reason,
    weight_projections,
)

if TYPE_CHECKING:
    from lignax.ptq import HessianFactor

    from meristax.training.config import TargetSpec

# The specs that each weight can take, by weight path and then by candidate name. ``None``
# keeps the weight in float.
type Choices = Mapping[str, Mapping[str, lignax.QSpec | None]]
# Takes a weight, its rounded values, and what is known about the loss around it.
type _Scorer = Callable[[jax.Array, jax.Array, Any], jax.Array]
type _Damages = dict[str, dict[str, float]]


# --- Damage of one weight -------------------------------------------------------------


def _score_sse(weight: jax.Array, rounded: jax.Array, _: None) -> jax.Array:
    return score_sse(weight, rounded)


def _score_diagonal_hessian(
    weight: jax.Array, rounded: jax.Array, diagonal: jax.Array
) -> jax.Array:
    weight = as_rows(weight)
    curvature = jnp.broadcast_to(diagonal, weight.shape)
    return score_fisher_diagonal(weight, as_rows(rounded), curvature)


@functools.partial(jax.jit, static_argnames=("specs", "scorer"))
def _damages(
    weight: jax.Array,
    curvature: jax.Array | None,
    specs: tuple[lignax.QSpec, ...],
    scorer: _Scorer,
) -> jax.Array:
    """Return the damage of rounding *weight* to each of *specs*."""

    def _damage(spec: lignax.QSpec) -> jax.Array:
        quantized = round_to_nearest(weight, spec)
        return scorer(weight, decoded_weight_f32(quantized), curvature)

    return jnp.stack([_damage(spec) for spec in specs])


@dataclass(frozen=True)
class _Target:
    """A weight and the specs it can take, as in :data:`Choices`."""

    weight: jax.Array
    specs: Mapping[str, lignax.QSpec | None]

    def damages(
        self, scorer: _Scorer, curvature: Any, device: Placement | None
    ) -> dict[str, float]:
        """Score every candidate on *device*."""
        damages = dict.fromkeys(self.specs, 0.0)
        specs = {name: spec for name, spec in self.specs.items() if spec is not None}
        if specs:
            weight = place_tree(self.weight, device)
            scores = _damages(
                weight, place_like(curvature, weight), tuple(specs.values()), scorer
            )
            damages |= zip(specs, jax.device_get(scores).tolist(), strict=True)
        return damages

    def fitted_damages(
        self,
        path: str,
        factor: HessianFactor | None,
        hessian: jax.Array,
        device: Placement | None,
    ) -> tuple[dict[str, float], list[str]]:
        """Fit each choice with GPTQ or, without a factor, weight MSE."""
        weight = stage(self.weight, device).astype(jnp.float32)
        dtype = self.weight.dtype
        costs = dict.fromkeys(self.specs, 0.0)
        fallbacks = []
        for name, spec in self.specs.items():
            if spec is None:
                continue
            if factor is None:
                quantized = _quantize_alone(
                    path, weight, spec, method="mse", compute_dtype=dtype
                )
            else:
                quantized, fallback = solve_gptq(
                    path, weight, factor, spec, compute_dtype=dtype
                )
                if fallback:
                    fallbacks.append(name)
            costs[name] = float(_output_error(weight, dequantize(quantized), hessian))
        return costs, fallbacks


# --- Choices --------------------------------------------------------------------------


def _owner_and_weight(model: Any, path: str) -> tuple[Any, jax.Array]:
    """Return the weight at *path* and the layer that holds it."""
    *owner_path, name = str_to_path(path)
    owner = get_at_path(model, tuple(owner_path))
    return owner, get_at_path(owner, (name,))


def _spec_for_weight(
    spec: lignax.QSpec, owner: Any, weight: jax.Array
) -> lignax.QSpec | None:
    """Adapt *spec* to the layout of *weight*, or return ``None`` if it does not fit."""
    adapted: lignax.QSpec | None = spec
    if isinstance(owner, CONV_TYPES):
        adapted = adapt_conv_spec(spec, owner)
        if adapted is None:
            return None
    try:
        adapted.encoding.layout(tuple(weight.shape), weight.dtype)
    except (TypeError, ValueError):
        return None
    return adapted


def select_choices(
    model: eqx.Module,
    paths: Iterable[str],
    candidates: Mapping[str, lignax.QSpec | None],
    candidate_filter: CandidateFilter | None,
) -> dict[str, dict[str, lignax.QSpec | None]]:
    """Return the candidates that each of the weights at *paths* can take."""
    choices = {}
    for path in paths:
        owner, weight = _owner_and_weight(model, path)
        specs: dict[str, lignax.QSpec | None] = {}
        for name, spec in candidates.items():
            adapted = None if spec is None else _spec_for_weight(spec, owner, weight)
            if spec is not None and adapted is None:
                continue
            if candidate_filter is None or candidate_filter(path, owner, adapted):
                specs[name] = adapted
        if not specs:
            raise ValueError(
                f"No candidate fits {path!r} of shape {weight.shape}: each one has an "
                "incompatible scale layout or was rejected by candidate_filter. Add a "
                "candidate (None keeps a weight in float), or exclude the layer with "
                "target, allow_conv or min_in_features."
            )
        choices[path] = specs
    return choices


# --- Fisher information ----------------------------------------------------------------


class _CheckpointedBlock(ModuleProxy):
    """Block that keeps only its inputs for the backward pass, and then runs again."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return eqx.filter_checkpoint(self._proxied)(*args, **kwargs)


@eqx.filter_jit(donate="all-except-first")
def _add_fisher_squares(
    inputs: tuple[Any, Callable[..., jax.Array], Any, Any],
    sums: list[jax.Array],
    *,
    paths: tuple[str, ...],
    block_paths: frozenset[str],
) -> list[jax.Array]:
    """Reuse the running sums, keeping all model and example buffers intact."""
    model, loss_fn, per_example, shared = inputs

    def _weights(tree: Any) -> list[jax.Array]:
        return [node_at(tree, path) for path in paths]

    def _loss(weights: list[jax.Array], example: Any) -> jax.Array:
        filled = wrap_modules(
            eqx.tree_at(_weights, model, weights),
            lambda path, module: (
                _CheckpointedBlock(module) if path in block_paths else module
            ),
        )
        return loss_fn(filled, *eqx.combine(example, shared))

    def _add_example(
        sums: list[jax.Array], example: Any
    ) -> tuple[list[jax.Array], None]:
        gradients = jax.grad(_loss)(_weights(model), example)
        return [
            total + jnp.square(gradient.astype(jnp.float32))
            for total, gradient in zip(sums, gradients, strict=True)
        ], None

    return jax.lax.scan(_add_example, sums, per_example)[0]


def _empirical_fisher(
    model: eqx.Module,
    loss_fn: Callable[..., jax.Array],
    batches: Batches,
    paths: Collection[str],
) -> tuple[dict[str, jax.Array], int]:
    """Mean squared per-example gradients. Averaging gradients first cancels opposing examples."""
    paths = tuple(paths)
    stacks = static_topology(model, weight_paths=paths).stacks
    block_paths = frozenset(path for stack in stacks for path in stack)
    sums = [jnp.zeros_like(node_at(model, p), dtype=jnp.float32) for p in paths]
    count = 0

    def _run(model: Any, *batch: Any) -> list[jax.Array]:
        nonlocal sums, count
        per_example, shared, num_examples = split_examples(batch)
        sums = _add_fisher_squares(
            (model, loss_fn, per_example, shared),
            sums,
            paths=paths,
            block_paths=block_paths,
        )
        count += num_examples
        return sums

    run_batches(_run, model, batches)
    by_path = dict(zip(paths, sums, strict=True))
    reductions: dict[str, Any] = dict.fromkeys(by_path, "sum")
    high, low = divmod(count, 1 << 32)
    by_path, counter = sync_input_stats(
        "fisher", by_path, reductions, np.array([low, high], dtype=np.uint32)
    )
    total = int(u64_to_int(counter))
    if not total:
        raise ValueError("Fisher scoring needs at least one example.")
    return {path: value / float(total) for path, value in by_path.items()}, total


def _provided_fisher(
    fisher: Mapping[str, jax.Array] | eqx.Module, targets: Mapping[str, _Target]
) -> dict[str, jax.Array]:
    """Read the Fisher diagonal of each target from a mapping by path or a model-like tree."""
    values: dict[str, Any]
    if isinstance(fisher, Mapping):
        values = {path: fisher.get(path) for path in targets}
    else:
        tree, _ = detach_act_quant(fisher)
        values = {path: node_at(tree, path) for path in targets}
    for path, target in targets.items():
        value = values[path]
        if value is None:
            raise ValueError(f"fisher holds no array for {path!r}.")
        if value.shape != target.weight.shape:
            raise ValueError(
                f"fisher for {path!r} has shape {value.shape}, but the weight has shape "
                f"{target.weight.shape}."
            )
    return values


def _require_valid_fisher(fisher: Mapping[str, jax.Array]) -> None:
    for path, value in fisher.items():
        if not bool(jnp.all(jnp.isfinite(value) & (value >= 0))):
            raise ValueError(
                f"The Fisher diagonal of {path!r} must be finite and non-negative. If it "
                "comes from loss_fn, some gradients are NaN, infinite or too large."
            )


# --- Input Hessians ----------------------------------------------------------------------


def _score_with_inputs(
    target: _Target, stats: SiteInputStats, device: Placement | None
) -> dict[str, float]:
    if stats.input_stats is not None:
        hessian = stats.input_stats.hessian()
        return target.damages(_output_error, hessian, device)
    return target.damages(_score_diagonal_hessian, stats.hessian_diag, device)


def _score_from_bundle(
    stats: InputStatsBundle, targets: Mapping[str, _Target], device: Placement | None
) -> tuple[_Damages, dict[str, int]]:
    """Score the weights that *stats* observed, and return their numbers of inputs."""
    if stats.stats_requested.isdisjoint({"hessian_full", "hessian_diag"}):
        raise ValueError(
            "metric='hessian_trace' needs stats collected with 'hessian_full' or "
            f"'hessian_diag', got {sorted(stats.stats_requested)}."
        )
    damages, counts = {}, {}
    for path, target in targets.items():
        if path in stats.sites:
            site = stats.sites[path]
            if site.input_stats is None and site.hessian_diag is None:
                raise ValueError(
                    f"The inputs of {path!r} were shifted, so their 'hessian_diag' is no "
                    "longer known. Collect 'hessian_full', which a shift preserves, or new "
                    "statistics on the migrated model."
                )
            damages[path] = _score_with_inputs(target, site, device)
            counts[path] = stats.report.sites[path].sample_count
    return damages, counts


def _score_from_batches(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Batches,
    targets: Mapping[str, _Target],
    topology: TracedTopology,
    device: Placement | None,
    *,
    allow_nonconverged_deq: bool,
) -> tuple[_Damages, dict[str, int]]:
    """Like :func:`_score_from_bundle`, but each Hessian is freed once it was used."""
    damages, counts = {}, {}

    def _score(sites: Mapping[str, ObservedSite]) -> Mapping[str, Any]:
        for path, site in sites.items():
            damages[path] = _score_with_inputs(targets[path], site.stats, device)
            counts[path] = site.sample_count
        return {}

    visit_input_stats(
        model,
        fn,
        batches,
        _score,
        paths=targets,
        topology=topology,
        read_only=True,
        stream_blocks=device is not None,
        device=device,
        allow_nonconverged_deq=allow_nonconverged_deq,
    )
    return damages, counts


# --- Entry points -------------------------------------------------------------------------


def _validate_sources(
    metric: SensitivityMetric,
    *,
    fn: Callable[..., Any] | None,
    batches: Any,
    loss_fn: Callable[..., jax.Array] | None,
    stats: InputStatsBundle | None,
    fisher: Any,
) -> None:
    """Reject inputs that *metric* lacks or would ignore."""
    metrics = get_args(SensitivityMetric.__value__)
    if metric not in metrics:
        raise ValueError(f"metric must be one of {metrics}, got {metric!r}.")
    if (batches is None) != (fn is None and loss_fn is None):
        raise ValueError(
            "Pass batches together with the fn or loss_fn that reads them."
        )
    if stats is not None and fn is not None:
        raise ValueError(
            "stats already describes the inputs of the model; pass either stats or fn."
        )
    if metric == "fisher_diagonal":
        if (loss_fn is None) == (fisher is None):
            raise ValueError(
                "metric='fisher_diagonal' needs exactly one of loss_fn and fisher."
            )
    elif loss_fn is not None or fisher is not None:
        raise ValueError(f"metric={metric!r} uses neither loss_fn nor fisher.")
    if metric == "hessian_trace" and stats is None and fn is None:
        raise ValueError("metric='hessian_trace' needs fn and batches, or stats.")


def score_fitted(
    model: eqx.Module,
    candidates: Mapping[str, lignax.QSpec | None],
    fn: Callable[..., Any],
    fit_batches: Sequence[PTQBatch],
    *,
    score_batches: Sequence[PTQBatch] | None = None,
    method: Literal["gptq", "mse"] = "gptq",
    min_in_features: int = 64,
    target: TargetSpec | None = None,
    device: Placement | None = None,
    max_stats_device_bytes: int = _DEFAULT_STATS_DEVICE_BYTES,
) -> SensitivityTable:
    """Rank fitted linear weights by local output error on a floating prefix.

    Fit on every supplied row. Without separate scoring data, the result is
    explicitly in-sample. Scores use the same second moments and GPTQ settings
    as the default weight solver. This estimates local damage before any
    sequential prefix changes or bias correction. Re-evaluate the combined
    artifact on independent task data. Split IDs are checked in one JAX
    process, which can use multiple local devices.

    ``max_stats_device_bytes`` budgets the live input statistics across both
    splits. One shared-input group always runs, even if it exceeds the budget.
    """
    require_no_compute_layers(model, "score_fitted")
    validate_candidates(candidates)
    if method not in ("gptq", "mse"):
        raise ValueError("method must be 'gptq' or 'mse'.")
    if not is_int(max_stats_device_bytes, 1):
        raise ValueError("max_stats_device_bytes must be a positive integer.")
    used: set[str] = set()
    fit_batches, fit_ids = snapshot_batches(fit_batches, used)
    score_ids = fit_ids
    if score_batches is not None:
        score_batches, score_ids = snapshot_batches(score_batches, used)
    if not fit_ids or not score_ids:
        raise ValueError("Fitting and scoring require nonempty batches.")
    clean, _ = detach_act_quant(model)
    plan = weight_plan(
        clean, ANY_SHAPE_SPEC, min_in_features=min_in_features, target=target
    )
    specs = planned_specs(clean, clean, plan)
    choices = select_choices(clean, specs, candidates, None)
    targets = {p: _Target(node_at(clean, p), options) for p, options in choices.items()}

    if not targets:
        raise ValueError("No matching linear weights to score.")
    require_own_copies({p: target.weight for p, target in targets.items()})
    fit = [b.inputs for b in fit_batches]
    independent = [] if score_batches is None else [b.inputs for b in score_batches]
    topology, _ = trace_first_batch(clean, fn, fit, weight_paths=targets)
    scoring = topology
    if independent:
        scoring, _ = trace_first_batch(clean, fn, independent, weight_paths=targets)
        # Reuse a factor across sites only if the held-out trace also shares
        # their inputs. Different batch shapes can change the model graph.
        topology = topology.common_inputs(scoring)

    damages: _Damages = {}
    fallbacks: dict[str, list[str]] = {}
    fit_counts: dict[str, int] = {}
    fit_excluded: dict[str, int] = {}
    counts: dict[str, int] = {}
    excluded: dict[str, int] = {}

    config = WeightPTQConfig(method=method)

    def record_fit(sites: Mapping[str, ObservedSite]) -> dict[str, Any]:
        for path, site in sites.items():
            fit_counts[path] = site.sample_count
            fit_excluded[path] = site.excluded_rows
        return {}

    @solver_mesh
    def score(sites: Mapping[str, ObservedSite]) -> dict[str, Any]:
        if method == "gptq" or not independent:
            record_fit(sites)
        for group in group_by_input({p: s.stats for p, s in sites.items()}):
            site = sites[group[0]]
            held = site.scoring or site
            assert site.stats.input_stats is not None
            h, _ = input_moments(site.stats.input_stats)
            factor = (
                factor_hessian(h, percdamp=config.percdamp, actorder=config.actorder)
                if method == "gptq"
                else None
            )
            if held is not site:
                assert held.stats.input_stats is not None
                h, _ = input_moments(held.stats.input_stats)
            for path in group:
                counts[path] = held.sample_count
                excluded[path] = held.excluded_rows
                damages[path], degraded = targets[path].fitted_damages(
                    path, factor, h, device
                )
                if degraded:
                    fallbacks[path] = degraded
        return {}

    observe = functools.partial(
        visit_input_stats,
        clean,
        fn,
        paths=targets,
        read_only=True,
        stream_blocks=device is not None,
        device=device,
        max_stats_device_bytes=max_stats_device_bytes,
    )
    if independent and method == "mse":
        # MSE fits the weight alone. Check coverage and counts on the fit
        # split without forming an unused dense Gram matrix.
        observe(fit, record_fit, topology=topology, stats=("hessian_diag",))
        observe(independent, score, topology=scoring)
    else:
        observe(fit, score, topology=topology, score_batches=independent)

    if fit_counts.keys() != targets.keys() or counts.keys() != targets.keys():
        raise ValueError("Every selected weight must be observed in both splits.")
    _require_sensitive(targets, damages, allow_zero=True)
    table = _build_table(
        f"{method}_hessian_trace",
        targets,
        damages,
        counts=counts,
        macs={p: scoring.macs_per_example.get(p, 0.0) for p in targets},
        skipped={},
    )
    fixed = lignax.tree_nbytes(model, packed=True) - sum(
        t.weight.nbytes for t in targets.values()
    )
    return replace(
        table,
        metadata={
            "fit_ids": list(fit_ids),
            "score_ids": list(score_ids),
            "scoring": "independent" if independent else "in_sample",
            "fit_count": fit_counts,
            "fit_excluded_rows": fit_excluded,
            "score_excluded_rows": excluded,
            "fit_sample_to_dim": {
                p: fit_counts[p] / t.weight.shape[-1] for p, t in targets.items()
            },
            "rtn_fallbacks": fallbacks,
            "fixed_storage_bits": fixed * 8,
        },
    )


def score_sensitivity(
    model: eqx.Module,
    candidates: Mapping[str, lignax.QSpec | None],
    *,
    fn: Callable[..., Any] | None = None,
    batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    loss_fn: Callable[..., jax.Array] | None = None,
    stats: InputStatsBundle | None = None,
    fisher: Mapping[str, jax.Array] | eqx.Module | None = None,
    metric: SensitivityMetric = "hessian_trace",
    target: TargetSpec | None = None,
    min_in_features: int = 64,
    min_filter_fan_in: int | None = None,
    allow_conv: bool = False,
    include_head: bool = False,
    include_embeddings: bool = False,
    candidate_filter: CandidateFilter | None = None,
    allow_zero_sensitivity: bool = False,
    allow_stale: bool = False,
    allow_nonconverged_deq: bool = False,
    tagger: Tagger | None = None,
    device: Placement | None = None,
) -> SensitivityTable:
    """Score how much each weight suffers from each of the formats in *candidates*.

    *candidates* maps names to specs, where ``None`` keeps a weight in float at no damage.
    Weights are selected as in :func:`meristax.quantize.weight_plan`. Every weight is a
    group of its own in the table, scored on the candidates that fit its shape and that
    ``candidate_filter(path, layer, spec)`` accepts. With the rounding error ``E`` of a
    weight, *metric* is one of:

    - ``"hessian_trace"``: the mean squared error of the outputs of the layer,
      ``tr(E H Eᵀ)``. The input second moments ``H`` come from *stats*, full or diagonal,
      or are collected with ``fn(model, *batch)``.
    - ``"fisher_diagonal"``: ``sum(F * E²)``, with the mean squared gradient ``F`` of the
      loss of one example. ``loss_fn(model, *batch)`` must return a scalar, and is called on
      batches of one example, cut from the first axis of every array in a batch; scalars
      are shared. It is also traced, but not run, on a whole batch. This needs a backward
      pass through the whole model, where it is. *fisher* gives ``F`` instead, by weight
      path or as a tree like the model.
    - ``"sse"``: ``sum(E²)``, without any data.

    The table holds the cost ``"storage_bits"``. Given *stats* or *batches*, it also holds
    ``"weight_bitops"``: multiply-accumulate operations per example, as counted on the first
    batch, times the bits of the weight.

    Weights are scored on *device*, one at a time. It also runs stacks of blocks there to
    collect ``H``, so a model in host memory may be larger than the device. Layers without
    second-order statistics, such as grouped convolutions, are left out of a
    ``"hessian_trace"`` table, with a warning and a ``"skipped"`` entry in its metadata.

    Raises:
        ValueError: If no candidate fits a selected weight, *stats* come from other
            parameter values (unless *allow_stale* is set), a score is not finite, or all
            scores of a weight are zero, as for a layer that never runs (unless
            *allow_zero_sensitivity* is set).
    """
    require_no_compute_layers(model, "score_sensitivity")
    validate_candidates(candidates)
    _validate_sources(
        metric, fn=fn, batches=batches, loss_fn=loss_fn, stats=stats, fisher=fisher
    )
    clean_model, _ = detach_act_quant(model)
    plan = weight_plan(
        clean_model,
        ANY_SHAPE_SPEC,
        target=target,
        min_in_features=min_in_features,
        min_filter_fan_in=min_filter_fan_in,
        allow_conv=allow_conv,
        include_head=include_head,
        include_embeddings=include_embeddings,
        tagger=tagger,
    )
    paths = planned_specs(clean_model, clean_model, plan)
    choices = select_choices(clean_model, paths, candidates, candidate_filter)
    return score_choices(
        model,
        choices,
        fn=fn,
        batches=batches,
        loss_fn=loss_fn,
        stats=stats,
        fisher=fisher,
        metric=metric,
        allow_zero_sensitivity=allow_zero_sensitivity,
        allow_stale=allow_stale,
        allow_nonconverged_deq=allow_nonconverged_deq,
        device=device,
    )


def score_choices(
    model: eqx.Module,
    choices: Choices,
    *,
    fn: Callable[..., Any] | None,
    batches: Batches | None,
    loss_fn: Callable[..., jax.Array] | None,
    stats: InputStatsBundle | None,
    fisher: Mapping[str, jax.Array] | eqx.Module | None,
    topology: TracedTopology | None = None,
    metric: SensitivityMetric,
    allow_zero_sensitivity: bool,
    allow_stale: bool,
    allow_nonconverged_deq: bool,
    device: Placement | None,
) -> SensitivityTable:
    """Score each weight with the specs that *choices* leaves it.

    The other arguments are those of :func:`score_sensitivity`, which checks them.
    *topology* saves a trace. It is that of *fn*, for at least the weights in *choices* and
    for the structure of *model*, and *batches* then come from :func:`trace_first_batch` too.
    """
    clean_model, _ = detach_act_quant(model)
    targets = {
        path: _Target(node_at(clean_model, path), specs)
        for path, specs in choices.items()
    }
    skipped: dict[str, str] = {}
    if metric == "hessian_trace":
        projections = weight_projections(clean_model)
        for path in targets:
            if reason := unsupported_reason(projections.get(path)):
                skipped[path] = reason
        targets = {p: target for p, target in targets.items() if p not in skipped}
        if not targets:
            raise ValueError(f"No selected weight has input statistics: {skipped}.")
        if skipped:
            logger.warning(
                f"Weights without input statistics are not scored: {skipped}"
            )

    macs: dict[str, float] | None = None
    forward = fn or loss_fn
    if stats is not None:
        require_matching_model(stats, model, allow_stale=allow_stale, device=device)
        reports = stats.report.sites
        if missing := [path for path in targets if path not in reports]:
            raise ValueError(
                f"stats does not cover {', '.join(missing)}. Collect it with a plan that "
                "selects these weights, or with plan=None."
            )
        macs = {path: reports[path].macs_per_example or 0.0 for path in targets}
    elif forward is not None and batches is not None:
        if metric != "sse" and fisher is None:
            require_own_copies({p: target.weight for p, target in targets.items()})
        if topology is None:
            topology, batches = trace_first_batch(
                clean_model,
                forward,
                batches,
                weight_paths=targets,
                check_routing=metric == "hessian_trace",
            )
        macs = {path: topology.macs_per_example.get(path, 0.0) for path in targets}

    counts: dict[str, int] = {}
    if metric == "sse":
        damages = {
            path: target.damages(_score_sse, None, device)
            for path, target in targets.items()
        }
    elif metric == "fisher_diagonal":
        if fisher is not None:
            diagonals = _provided_fisher(fisher, targets)
        else:
            assert loss_fn is not None and batches is not None
            diagonals, num_examples = _empirical_fisher(
                clean_model, loss_fn, batches, targets
            )
            counts = dict.fromkeys(targets, num_examples)
        _require_valid_fisher(diagonals)
        damages = {
            path: target.damages(score_fisher_diagonal, diagonals[path], device)
            for path, target in targets.items()
        }
    elif stats is not None:
        damages, counts = _score_from_bundle(stats, targets, device)
    else:
        assert fn is not None and batches is not None and topology is not None
        damages, counts = _score_from_batches(
            clean_model,
            fn,
            batches,
            targets,
            topology,
            device,
            allow_nonconverged_deq=allow_nonconverged_deq,
        )
    # Rounding a weight that never receives an input changes nothing.
    for path in targets.keys() - damages.keys():
        damages[path] = dict.fromkeys(targets[path].specs, 0.0)

    _require_sensitive(targets, damages, allow_zero=allow_zero_sensitivity)
    return _build_table(
        metric, targets, damages, counts=counts, macs=macs, skipped=skipped
    )


def _require_sensitive(
    targets: Mapping[str, _Target],
    damages: _Damages,
    *,
    allow_zero: bool,
) -> None:
    insensitive = []
    for path, target in targets.items():
        rounded = [damages[path][n] for n, spec in target.specs.items() if spec]
        if not all(map(math.isfinite, rounded)):
            raise ValueError(
                f"The scores of {path!r} are not finite: {damages[path]}. Check its "
                "weight for NaN, infinite or very large values."
            )
        if rounded and not any(rounded):
            insensitive.append(path)
    if insensitive and not allow_zero:
        raise ValueError(
            f"No candidate damages {', '.join(insensitive)}, so an allocation would give "
            "them the fewest bits. Either the data never reaches these layers, or their "
            "weights (such as all zeros) are exact in every format. Use batches that "
            "reach them, or pass allow_zero_sensitivity=True."
        )


def weight_costs(
    weight: jax.Array, spec: lignax.QSpec | None, macs: float | None
) -> dict[str, float]:
    """Return what *weight* costs with *spec*, if it takes part in *macs* operations."""
    encoding = None if spec is None else spec.encoding
    storage = candidate_storage_bits([(tuple(weight.shape), weight.dtype)], encoding)
    costs: dict[str, float] = {"storage_bits": storage}
    if macs is not None:
        bits = 8 * weight.dtype.itemsize if encoding is None else encoding.format.bits
        costs["weight_bitops"] = macs * bits
    return costs


def _weight_layout(weight: jax.Array, spec: lignax.QSpec | None) -> dict[str, Any]:
    # A custom estimator may not have a JSON description. Keep the physical
    # grid and scale floor in that case, and leave the callable to the caller.
    if spec is None:
        policy = None
    elif isinstance(
        spec.range, (lignax.AbsMax, lignax.MinMax, lignax.Fixed, lignax.Learned)
    ) and (
        spec.estimator is lignax.ste_clipped or spec.estimator is lignax.ste_identity
    ):
        policy = spec.to_dict()
    else:
        policy = {
            "encoding": spec.encoding.to_dict(),
            "rounding": spec.rounding,
            "eps": spec.eps,
        }
    return {"shape": list(weight.shape), "dtype": str(weight.dtype), "spec": policy}


def _build_table(
    metric: str,
    targets: Mapping[str, _Target],
    damages: _Damages,
    *,
    counts: Mapping[str, int],
    macs: Mapping[str, float] | None,
    skipped: Mapping[str, str],
) -> SensitivityTable:
    units = {"storage_bits": "bits"}
    if macs is not None:
        units["weight_bitops"] = "bitops"
    return SensitivityTable(
        groups=tuple(
            GroupSensitivity(
                group_id=path,
                members=(path,),
                candidates=tuple(
                    CandidateScore(
                        name,
                        damages[path][name],
                        weight_costs(
                            target.weight, spec, None if macs is None else macs[path]
                        ),
                        metadata={"weight_layout": _weight_layout(target.weight, spec)},
                    )
                    for name, spec in target.specs.items()
                ),
                sample_count=counts.get(path) or None,
            )
            for path, target in targets.items()
        ),
        metric=metric,
        cost_units=units,
        metadata={"skipped": dict(skipped)} if skipped else {},
    )


def allocation_to_quant_plan(
    model: eqx.Module,
    alloc: AllocationResult,
    table: SensitivityTable,
    candidates: Mapping[str, lignax.QSpec | None],
) -> lignax.QuantPlan:
    """Turn the formats that *alloc* chose for the weights of *table* into a plan.

    Each spec is adapted to its weight, so convolutions get one scale per output channel.
    ``alloc.to_quant_plan`` uses the specs unchanged, which only suits linear layers.
    Weights that stay in float are left out of the plan. Recheck the scored layouts
    and physical costs after adapting the specs. Reuse the same model values and
    estimators as when scoring.

    Raises:
        ValueError: If *alloc* is infeasible or does not belong to *table* and
            *candidates*, or *model* does not hold a weight that the chosen spec fits.
    """
    require_no_compute_layers(model, "allocation_to_quant_plan")
    # Validates the choices against the table and the candidates.
    alloc.to_quant_plan(table, candidates)
    clean_model, _ = detach_act_quant(model)
    paths = {path for group in table.groups for path in group.members}
    if missing := paths - lignax_paths(clean_model).keys():
        raise ValueError(f"The model holds no weight at {', '.join(sorted(missing))}.")
    specs = {}
    for group in table.groups:
        name = alloc.choices[group.group_id]
        score = next(c for c in group.candidates if c.choice_id == name)
        spec = candidates[name]
        layout = score.metadata.get("weight_layout")
        reported_bits = score.costs.get("storage_bits")
        storage = 0
        for path in group.members:
            owner, weight = _owner_and_weight(clean_model, path)
            adapted = None
            if spec is not None:
                adapted = _spec_for_weight(spec, owner, weight)
                if adapted is None:
                    raise ValueError(
                        f"The spec chosen for {path!r} does not fit its shape {weight.shape}."
                    )
                specs[path] = adapted
            if layout is not None and layout != _weight_layout(weight, adapted):
                raise ValueError(
                    f"The layout of {path!r} differs from the scored choice {name!r}. "
                    "Reuse the original weights and specs or score them again."
                )
            if reported_bits is not None:
                storage += weight_costs(weight, adapted, None)["storage_bits"]
        if reported_bits is not None and reported_bits != storage:
            raise ValueError(
                f"Group {group.group_id!r} with choice {name!r} needs {storage} bits, "
                f"but the table reports {reported_bits}."
            )
    return plan_from_specs(clean_model, specs)


__all__ = [
    "Choices",
    "allocation_to_quant_plan",
    "score_choices",
    "score_fitted",
    "score_sensitivity",
    "select_choices",
    "weight_costs",
]
