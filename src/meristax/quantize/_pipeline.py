"""Post-training quantization in one call, as a sequence of the stages of this package."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray
from lignax.allocate import AllocationReport

from meristax.core._quantize import require_no_compute_layers
from meristax.core.tags import Tagger

from ._act_plan import ActivationPlan, activation_plan, prepare_activations
from ._allocate import (
    allocate,
    allocate_then_migrate,
    plan_choices,
    reads_batches,
    scoring_sources,
)
from ._calibrate import CalibrationReport, calibrate_activations, plan_calibration
from ._collector_rt import Batches, batch_args, iter_batches, require_replayable
from ._configs import (
    ACTIVATION_FILTERS,
    WEIGHT_FILTERS,
    ActivationPTQConfig,
    MigrationConfig,
    MigrationMethod,
    MixedPrecisionConfig,
    ReconstructionConfig,
    WeightPTQConfig,
)
from ._input_stats import trace_first_batch
from ._migrate import (
    MigrationReport,
    mark_unusable_bridges,
    nothing_to_migrate,
    rescale_channels,
)
from ._paths import detach_act_quant, logical_path, planned_specs
from ._placement import Placement
from ._plan import (
    ANY_SHAPE_SPEC,
    describe_unselected,
    select_weights,
    weight_leaves,
)
from ._ptq import (
    WeightPTQReport,
    check_weights,
    lookup_paths,
    pack_lookups,
    solve_weights,
)
from ._reconstruct import (
    ReconstructionReport,
    check_reconstructable,
    check_reconstruction_arguments,
    learn_rounding,
    outside_blocks,
    plan_reconstruction,
)
from ._report import Report, audit_health, to_finite_json
from ._resolve import call_resolved
from ._sensitivity import Choices
from ._topology import (
    PTQTopologyReport,
    TracedTopology,
    static_topology,
    trace_topology,
    weight_projections,
)

if TYPE_CHECKING:
    from meristax.training.config import TargetSpec

type _WeightOptions = (
    lignax.QSpec | lignax.QuantPlan | WeightPTQConfig | MixedPrecisionConfig
)
type _ActivationOptions = lignax.QSpec | ActivationPlan | ActivationPTQConfig
type _ActivationMode = Literal["dynamic", "static", "learned"]

# Settings that calibration takes from an ``ActivationPTQConfig``.
_RANGE_SETTINGS = (
    "method",
    "percentile",
    "num_candidates",
    "max_histogram_channels",
)


@dataclass(frozen=True)
class PTQPipelineReport(Report):
    """Summary of :func:`quantize_ptq`.

    ``stages_executed`` lists ``"migration"``, ``"allocation"``, ``"weights"``,
    ``"reconstruction"`` and ``"activations"`` in the order in which they ran. The report of
    a stage that did not run is ``None``, and so is that of dynamic activation quantizers,
    which need no calibration. If blocks were reconstructed, ``weight_ptq`` describes the
    weights that the reconstruction started from. ``stage_drift`` is the relative change of
    the outputs on the first batch after each stage, compared to the given model.
    """

    stages_executed: tuple[str, ...]
    topology: PTQTopologyReport
    migration: MigrationReport | None
    allocation: AllocationReport | None
    weight_ptq: WeightPTQReport | None
    reconstruction: ReconstructionReport | None
    activation_calibration: CalibrationReport | None
    health_summary: Mapping[str, Any]
    stage_drift: Mapping[str, float] | None

    def to_provenance_dict(
        self, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Build checkpoint provenance. Add JSON data and runtime metadata via context.

        Record the input revision and order, preprocessing, valid lengths, random
        seeds and attention implementation here when they are known to the caller.
        Keep the digest of the final artifact outside the artifact itself.
        """
        provenance = self.to_dict()
        del provenance["topology"]
        if context is not None:
            provenance["context"] = to_finite_json(context)
        return {"schema_version": 1, **provenance}

    def summary(self) -> str:
        """Describe each stage and the result as plain text."""
        lines = [
            f"stages: {', '.join(self.stages_executed)}",
            *describe_unselected(self.topology.unselected_weights),
        ]
        if self.migration is not None:
            lines.append(self.migration.summary())
        if self.allocation is not None:
            chosen = self.allocation.choice_histogram.items()
            counts = ", ".join(f"{count} with {name}" for name, count in chosen)
            lines.append(f"allocation ({self.allocation.status}): {counts}")
        for report in (
            self.weight_ptq,
            self.reconstruction,
            self.activation_calibration,
        ):
            if report is not None:
                lines.append(report.summary())
        lines += [
            f"relative output change after {stage}: {change:.3g}"
            for stage, change in (self.stage_drift or {}).items()
        ]
        return "\n".join(lines)


# --- Options ------------------------------------------------------------------------------


def _expand_weights(
    weights: _WeightOptions | None,
) -> WeightPTQConfig | MixedPrecisionConfig | None:
    if isinstance(weights, (lignax.QSpec, lignax.QuantPlan)):
        return WeightPTQConfig(spec=weights)
    if weights is not None and not isinstance(
        weights, (WeightPTQConfig, MixedPrecisionConfig)
    ):
        raise TypeError(
            "weights must be a lignax.QSpec, lignax.QuantPlan, WeightPTQConfig, "
            f"MixedPrecisionConfig or None, got {type(weights).__name__}."
        )
    if isinstance(weights, WeightPTQConfig) and weights.spec is None:
        raise ValueError("weights needs a WeightPTQConfig with a spec.")
    return weights


def _expand_activations(
    activations: _ActivationOptions | None,
) -> ActivationPTQConfig | None:
    if activations is None or isinstance(activations, ActivationPTQConfig):
        return activations
    return ActivationPTQConfig(spec=activations)


def _expand_migration(
    migration: MigrationMethod | MigrationConfig | None,
    weights: WeightPTQConfig | MixedPrecisionConfig | None,
) -> MigrationConfig | None:
    if migration is not None and not isinstance(migration, MigrationConfig):
        migration = MigrationConfig(method=migration)
    if migration is not None and migration.method == "awq" and weights is None:
        raise ValueError(
            "migration='awq' minimizes the quantization error of the weights, so it "
            "needs weights."
        )
    return migration


def _check_layer_selection(
    target: TargetSpec | None,
    tagger: Tagger | None,
    *configs: WeightPTQConfig | MixedPrecisionConfig | ActivationPTQConfig | None,
) -> None:
    """Reject *target* and *tagger* where they would not choose the layers."""
    if target is None and tagger is None:
        return
    given = [config for config in configs if config is not None]
    if not given:
        raise ValueError("target and tagger need weights or activations to select.")
    for config in given:
        spec = None if isinstance(config, MixedPrecisionConfig) else config.spec
        if isinstance(spec, (lignax.QuantPlan, ActivationPlan)):
            raise ValueError(
                f"target and tagger would be ignored by a pre-built {type(spec).__name__}. "
                "Pass them when building the plan, or pass a lignax.QSpec."
            )


def _check_arguments(
    weights: WeightPTQConfig | MixedPrecisionConfig | None,
    activations: ActivationPTQConfig | None,
    reconstruct: ReconstructionConfig | None,
    migration: MigrationConfig | None,
    *,
    has_fn: bool,
    has_batches: bool,
    target: TargetSpec | None,
    tagger: Tagger | None,
    loss_fn: Callable[..., jax.Array] | None,
    fisher: Any,
    key: PRNGKeyArray | None,
    compute_dtype: DTypeLike | None,
) -> None:
    """Reject arguments that the configured stages lack or would ignore."""
    if weights is None and activations is None and migration is None:
        raise ValueError("Pass at least one of weights, activations and migration.")
    if has_fn != has_batches:
        raise ValueError("fn and batches must be passed together.")
    if reconstruct is not None and not isinstance(reconstruct, ReconstructionConfig):
        raise TypeError(
            "reconstruct must be a ReconstructionConfig or None, got "
            f"{type(reconstruct).__name__}."
        )
    _check_layer_selection(target, tagger, weights, activations)
    scores_fisher = (
        isinstance(weights, MixedPrecisionConfig)
        and weights.metric == "fisher_diagonal"
    )
    needs_loss = reconstruct is not None and reconstruct.loss == "fim"
    if scores_fisher and fisher is None and loss_fn is None:
        raise ValueError("metric='fisher_diagonal' needs loss_fn or fisher.")
    for name, value, used, user in (
        ("fisher", fisher, scores_fisher, "metric='fisher_diagonal'"),
        (
            "loss_fn",
            loss_fn,
            needs_loss or (scores_fisher and fisher is None),
            "reconstruct with loss='fim', or metric='fisher_diagonal' without fisher",
        ),
        ("key", key, reconstruct is not None, "reconstruct"),
        ("compute_dtype", compute_dtype, weights is not None, "weights"),
    ):
        if value is not None and not used:
            raise ValueError(f"{name} would be ignored. It is only used by {user}.")
    if fisher is not None and migration is not None and migration.method != "awq":
        raise ValueError(
            f"migration={migration.method!r} changes the weights that fisher describes. "
            "Pass loss_fn instead, or call migrate_scales before computing fisher."
        )

    if reconstruct is None:
        return
    if weights is None:
        raise ValueError("reconstruct needs weights, which choose the formats.")
    if reconstruct.activation_aware and activations is None:
        raise ValueError(
            "ReconstructionConfig(activation_aware=True) needs activations."
        )
    solver = _weight_config(weights)
    if solver.error_prop_alpha > 0 or solver.magr or solver.bias_correction is True:
        raise ValueError(
            "reconstruct learns the rounding of the original weights, so it cannot be "
            "combined with error_prop_alpha > 0, magr=True or bias_correction=True."
        )


def _weight_config(weights: WeightPTQConfig | MixedPrecisionConfig) -> WeightPTQConfig:
    return (
        weights.weight_config if isinstance(weights, MixedPrecisionConfig) else weights
    )


# --- Plans --------------------------------------------------------------------------------


def _fields(config: Any, names: Iterable[str]) -> dict[str, Any]:
    return {name: getattr(config, name) for name in names}


@dataclass(frozen=True)
class _WeightStage:
    """Weights to quantize, with their specs by logical path, and how to solve for them.

    With *allocation*, the specs are placeholders until it has chosen the formats.
    ``unselected`` tells why each of the other :func:`weight_leaves` stays in float.
    """

    specs: Mapping[str, lignax.QSpec]
    unselected: Mapping[str, str]
    solver: WeightPTQConfig
    allocation: MixedPrecisionConfig | None
    embedding_methods: Mapping[str, tuple[str, str]]

    @property
    def reads_inputs(self) -> bool:
        """Whether the solver runs the model."""
        return len(self.embedding_methods) < len(self.specs) and (
            self.solver.method == "gptq"
            or self.solver.magr
            or self.solver.bias_correction is not False
        )


@dataclass(frozen=True)
class _ActivationStage:
    """Activations to quantize, and how their quantizers get their ranges."""

    plan: ActivationPlan
    mode: _ActivationMode
    config: ActivationPTQConfig


def _plan_weights(
    model: eqx.Module,
    weights: WeightPTQConfig | MixedPrecisionConfig,
    *,
    corrects_bias: bool,
    target: TargetSpec | None,
    tagger: Tagger | None,
) -> _WeightStage:
    """Select weights. *corrects_bias* is what ``bias_correction="auto"`` stands for."""
    allocation = weights if isinstance(weights, MixedPrecisionConfig) else None
    config = _weight_config(weights)
    plan = config.spec
    filters: dict[str, Any] = {"target": target, "tagger": tagger}
    filters |= _fields(config, WEIGHT_FILTERS)
    clean_model, _ = detach_act_quant(model)
    reasons: Mapping[str, str] = {}
    if not isinstance(plan, lignax.QuantPlan):
        plan, reasons = select_weights(model, plan or ANY_SHAPE_SPEC, **filters)
    specs = planned_specs(model, clean_model, plan)
    if not specs:
        raise ValueError("The QuantPlan selects no weight of the model.")
    unselected = {
        name: reasons.get(path, "not_in_plan")
        for key_path, path, _, _ in weight_leaves(model)
        if (name := logical_path(model, key_path)) not in specs
    }

    # The plan replaces the filters, so the solver would reject them.
    changes = _fields(WeightPTQConfig, WEIGHT_FILTERS)
    if config.bias_correction == "auto" and not corrects_bias:
        changes["bias_correction"] = False
    solver = dataclasses.replace(config, spec=None, **changes)
    lookups = lookup_paths(clean_model, specs, solver)
    methods = {
        p: (solver.method, solver.packed_embeddings)
        for p in lookups
        if solver.packed_embeddings is not None
    }
    return _WeightStage(specs, unselected, solver, allocation, methods)


def _plan_activations(
    model: eqx.Module,
    config: ActivationPTQConfig,
    *,
    target: TargetSpec | None,
    tagger: Tagger | None,
) -> _ActivationStage:
    plan = config.spec
    if not isinstance(plan, ActivationPlan):
        filters = _fields(config, ACTIVATION_FILTERS)
        plan = activation_plan(model, plan, target=target, tagger=tagger, **filters)
    if not plan.sites:
        raise ValueError("The ActivationPlan has no sites.")
    if config.mode != "auto":
        return _ActivationStage(plan, config.mode, config)

    def _mode(range_estimator: Any) -> _ActivationMode:
        if isinstance(range_estimator, lignax.Fixed):
            return "static"
        return "learned" if isinstance(range_estimator, lignax.Learned) else "dynamic"

    modes = {_mode(site.spec.range) for site in plan.sites}
    if len(modes) > 1:
        raise ValueError(
            f"The ActivationPlan mixes {', '.join(sorted(modes))} ranges. Choose one for "
            "all sites with ActivationPTQConfig.mode."
        )
    return _ActivationStage(plan, modes.pop(), config)


# --- Analysis -----------------------------------------------------------------------------


def _check_batches(
    batches: Batches | None, readers: Sequence[str], *, streams_blocks: bool
) -> None:
    """Reject missing data, or a single-use iterator, if the stages *readers* need more.

    With *streams_blocks*, one of them reads the batches more than once.
    """
    if batches is None and readers:
        raise ValueError(
            f"fn and batches are needed by: {', '.join(readers)}. Without data, weights "
            "can use method='rtn' or 'mse', and activations dynamic ranges."
        )
    if len(readers) > 1 or (readers and streams_blocks):
        require_replayable(batches)


def _check_weights(
    model: eqx.Module,
    topology: TracedTopology,
    stage: _WeightStage,
    reconstruct: ReconstructionConfig | None,
    activations: ActivationPlan | None,
) -> None:
    """Reject planned weights that the next stages cannot quantize as asked."""
    outside: tuple[str, ...] = ()
    if reconstruct is not None:
        _, outside, _ = plan_reconstruction(
            topology, stage.specs, reconstruct, activations
        )
    specs = {path: spec for path, spec in stage.specs.items() if path not in outside}
    unobserved = specs.keys() - topology.macs_per_example if topology.traced else ()
    _, skipped = check_weights(
        model,
        specs,
        stage.solver,
        runs_model=stage.reads_inputs,
        unobserved=unobserved,
    )
    if stage.allocation is None:
        return
    kept_in_float = {"WeightPTQConfig.unobserved_weights": skipped}
    if reconstruct is not None and reconstruct.non_sequential == "skip":
        kept_in_float["ReconstructionConfig.non_sequential"] = outside
    for option, paths in kept_in_float.items():
        if paths:
            raise ValueError(
                f"The budget counts {', '.join(paths)} as quantized, but {option}='skip' "
                "keeps them in float. Set it to 'rtn', or exclude these layers."
            )


def _check_activations(model: eqx.Module, stage: _ActivationStage) -> None:
    """Reject sites that do not fit the model or the mode."""
    if stage.mode == "dynamic":
        prepare_activations(model, stage.plan)
    else:
        settings = _fields(stage.config, _RANGE_SETTINGS)
        plan_calibration(model, stage.plan, mode=stage.mode, **settings)


# --- Stages -------------------------------------------------------------------------------


def _solve_weights[M: eqx.Module](
    model: M,
    fn: Any,
    batches: Any,
    stage: _WeightStage,
    **options: Any,
) -> tuple[M, WeightPTQReport]:
    """Quantize the weights of *stage*, without data if its solver has no use for it."""
    if not stage.reads_inputs:
        fn = batches = None
    return solve_weights(
        model, stage.specs, stage.solver, fn=fn, batches=batches, **options
    )


def _reconstruct[M: eqx.Module](
    model: M,
    fn: Any,
    batches: Any,
    stage: _WeightStage,
    topology: TracedTopology,
    config: ReconstructionConfig,
    *,
    activation_plan: ActivationPlan | None,
    loss_fn: Callable[..., jax.Array] | None,
    key: PRNGKeyArray | None,
    device: Placement | None,
    compute_dtype: DTypeLike | None,
    allow_nonconverged_deq: bool,
) -> tuple[M, WeightPTQReport | None, ReconstructionReport]:
    """Learn the rounding of weights in blocks, from the solution of ``stage.solver``."""
    warm_start = report = None
    specs = stage.specs
    outside = outside_blocks(specs, topology.trunks)
    inside = {path: spec for path, spec in specs.items() if path not in outside}
    if stage.solver.method != "rtn" and inside:
        warm_start, report = _solve_weights(
            model,
            fn,
            batches,
            dataclasses.replace(stage, specs=inside),
            topology=topology,
            device=device,
            compute_dtype=compute_dtype,
            allow_nonconverged_deq=allow_nonconverged_deq,
        )
        if skipped := report.skipped_unobserved_paths:
            specs = {path: spec for path, spec in specs.items() if path not in skipped}
    reconstructed, reconstruction = learn_rounding(
        model,
        specs,
        fn,
        batches,
        config,
        # Other weights may lead to other blocks.
        topology=topology if len(specs) == len(stage.specs) else None,
        warm_start=warm_start,
        device=device,
        compute_dtype=compute_dtype,
        activation_plan=activation_plan,
        loss_fn=loss_fn,
        key=key,
    )
    return reconstructed, report, reconstruction


def _drift_meter(
    model: eqx.Module, fn: Callable[..., Any], batches: Batches
) -> Callable[[eqx.Module], float]:
    """Return a function that tells how far the outputs of another model are from *model*.

    This is the norm of their difference relative to the norm of the outputs of *model*, on
    the first batch.
    """
    args = batch_args(next(iter_batches(batches)))

    def _outputs(model: eqx.Module) -> list[jax.Array]:
        outputs = call_resolved(model, lambda m: fn(m, *args), checkpoint=True)
        leaves = filter(eqx.is_inexact_array, jax.tree.leaves(outputs))
        return [leaf.astype(jnp.float32) for leaf in leaves]

    def _norm(leaves: Iterable[jax.Array]) -> float:
        return math.hypot(*(float(jnp.linalg.norm(leaf.ravel())) for leaf in leaves))

    reference = _outputs(model)
    if not reference:
        raise ValueError(
            "measure_stage_drift compares float outputs, but fn returns none."
        )

    def _measure(model: eqx.Module) -> float:
        changes = jax.tree.map(jnp.subtract, _outputs(model), reference)
        drift = _norm(changes) / max(_norm(reference), 1e-8)
        if not math.isfinite(drift):
            raise ValueError(
                "The outputs of the model on the first batch are not finite."
            )
        return drift

    return _measure


# --- Entry points -------------------------------------------------------------------------


def explain_ptq(
    model: eqx.Module,
    fn: Callable[..., Any] | None = None,
    sample_batch: Any | None = None,
    *,
    weights: _WeightOptions | None = None,
    activations: _ActivationOptions | None = None,
    migration: MigrationMethod | MigrationConfig | None = None,
    target: TargetSpec | None = None,
    tagger: Tagger | None = None,
) -> PTQTopologyReport:
    """Describe what :func:`quantize_ptq` would work on, without running the model.

    *weights*, *activations*, *migration*, *target* and *tagger* are those of
    :func:`quantize_ptq`. ``weights=None`` stands for all linear and convolution weights,
    and ``activations=None`` for the sites that :func:`activation_plan` selects by default.
    *migration* marks the scale bridges that its method cannot use.

    One abstract call of ``fn(model, *sample_batch)`` tells which weights share inputs,
    which blocks can run one by one, and which norms feed projections only. Without *fn*,
    the report is limited to what the modules themselves declare.

    Raises:
        ValueError: If only one of *fn* and *sample_batch* is given, or an option selects
            nothing.
    """
    require_no_compute_layers(model, "explain_ptq")
    if (fn is None) != (sample_batch is None):
        raise ValueError("fn and sample_batch must be passed together.")
    weight_options = _expand_weights(weights)
    activation_options = _expand_activations(activations)
    migration = _expand_migration(migration, weight_options)
    _check_layer_selection(target, tagger, weight_options, activation_options)

    clean_model, _ = detach_act_quant(model)
    weight_paths: Collection[str] = weight_projections(clean_model)
    unselected: Mapping[str, str] = {}
    if weight_options is not None:
        weight_stage = _plan_weights(
            model, weight_options, corrects_bias=False, target=target, tagger=tagger
        )
        weight_paths, unselected = weight_stage.specs, weight_stage.unselected
    if activation_options is None:
        sites = activation_plan(clean_model, lignax.presets.a8_per_tensor).sites
    else:
        sites = _plan_activations(
            model, activation_options, target=target, tagger=tagger
        ).plan.sites

    topology = (
        static_topology(model, weight_paths=weight_paths)
        if fn is None
        else trace_topology(model, fn, sample_batch, weight_paths=weight_paths)
    )
    if migration is not None:
        bridges = mark_unusable_bridges(topology.bridges, migration.method)
        topology = dataclasses.replace(topology, bridges=bridges)
    return topology.report(
        embedding_methods=weight_stage.embedding_methods
        if weight_options is not None
        else None,
        weight_site_count=len(weight_paths),
        activation_site_count=len(sites),
        unselected_weights=unselected,
    )


def quantize_ptq[M: eqx.Module](
    model: M,
    fn: Callable[..., Any] | None = None,
    batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    *,
    weights: _WeightOptions | None = None,
    activations: _ActivationOptions | None = None,
    migration: MigrationMethod | MigrationConfig | None = None,
    reconstruct: ReconstructionConfig | None = None,
    loss_fn: Callable[..., jax.Array] | None = None,
    fisher: Mapping[str, jax.Array] | eqx.Module | None = None,
    target: TargetSpec | None = None,
    tagger: Tagger | None = None,
    device: Placement | None = None,
    compute_dtype: DTypeLike | None = None,
    key: PRNGKeyArray | None = None,
    allow_nonconverged_deq: bool = False,
    measure_stage_drift: bool = False,
) -> tuple[M, PTQPipelineReport]:
    """Quantize a float model without training it.

    Runs the stages that are configured, in this order. Each one sees the model as the
    stages before it left it, and is also available as a function of its own:

    1. *migration* rescales channels between layers (:func:`migrate_scales`).
    2. *weights* as a :class:`MixedPrecisionConfig` chooses a format for each weight
       (:func:`score_sensitivity`). ``"awq"`` migration then comes after this stage,
       because it depends on the formats.
    3. *weights* quantizes the weights (:func:`quantize_weights`). With *reconstruct*, the
       result is only the starting point from which :func:`reconstruct_blocks` learns the
       rounding in blocks that run one after the other; ``method="rtn"`` then starts from
       plain rounding. Other weights follow ``reconstruct.non_sequential``.
    4. *activations* installs activation quantizers (:func:`prepare_activations` for
       dynamic ranges, :func:`calibrate_activations` otherwise).

    A ``lignax.QSpec`` or a plan stands for a :class:`WeightPTQConfig` or
    :class:`ActivationPTQConfig` with defaults, and a method name for a
    :class:`MigrationConfig`. *target* and *tagger* select layers for specs, as in
    :func:`weight_plan` and :func:`activation_plan`.

    Each element of *batches* that is a plain ``tuple`` is unpacked as
    ``fn(model, *batch)``; any other batch is one argument. The structure of the model is
    read from the first batch, so start with the one that uses most of it, with all
    modalities and the longest inputs. *batches* is read several times, so it can be a
    single-use iterator only if one pass is enough. Plain rounding (``"rtn"`` or ``"mse"``),
    the metrics ``"sse"`` and ``"fisher_diagonal"`` with *fisher*, and dynamic activations
    need no data. ``loss_fn(model, *batch)`` is a scalar loss for ``loss="fim"`` and
    ``metric="fisher_diagonal"``, and *key* serves *reconstruct*.

    Blocks and weights are staged on *device* to compute, so that a model in host memory
    may be larger than the device. Parameters stay where they were. *compute_dtype* is the
    dtype that quantized weights dequantize to, by default their own. More than 10%
    unconverged solves of a ``DEQBlock`` are an error, unless *allow_nonconverged_deq* is
    set. *measure_stage_drift* runs the whole model on the first batch after each stage.

    Raises:
        ValueError: If options contradict each other, lack data or would be ignored, which
            is checked before any batch is run, or a stage fails.
    """
    require_no_compute_layers(model, "quantize_ptq")
    weight_options = _expand_weights(weights)
    activation_options = _expand_activations(activations)
    migration = _expand_migration(migration, weight_options)
    _check_arguments(
        weight_options,
        activation_options,
        reconstruct,
        migration,
        has_fn=fn is not None,
        has_batches=batches is not None,
        target=target,
        tagger=tagger,
        loss_fn=loss_fn,
        fisher=fisher,
        key=key,
        compute_dtype=compute_dtype,
    )

    selection: dict[str, Any] = {"target": target, "tagger": tagger}
    clean_model, _ = detach_act_quant(model)
    weight_stage = activation_stage = allocation = None
    weight_paths: Collection[str] = weight_projections(clean_model)
    choices: Choices = {}
    if weight_options is not None:
        corrects_bias = fn is not None and reconstruct is None
        weight_stage = _plan_weights(
            model, weight_options, corrects_bias=corrects_bias, **selection
        )
        weight_paths, allocation = weight_stage.specs, weight_stage.allocation
        if weight_stage.embedding_methods and (
            reconstruct is not None or allocation is not None
        ):
            raise ValueError(
                "Use an explicit weight plan without reconstruction or allocation for packed_embeddings."
            )
        if allocation is not None:
            choices = plan_choices(clean_model, weight_paths, allocation)
    if activation_options is not None:
        activation_stage = _plan_activations(model, activation_options, **selection)
        _check_activations(model, activation_stage)
    qdrop_plan = fim_loss = None
    if reconstruct is not None:
        if reconstruct.activation_aware and activation_stage is not None:
            qdrop_plan = activation_stage.plan
        if reconstruct.loss == "fim":
            fim_loss = loss_fn
        check_reconstruction_arguments(
            model,
            batches,
            reconstruct,
            activation_plan=qdrop_plan,
            loss_fn=fim_loss,
            key=key,
        )

    readers = {
        "migration": migration is not None,
        "allocation": allocation is not None
        and reads_batches(allocation, fisher=fisher),
        "weights": weight_stage is not None and weight_stage.reads_inputs,
        "reconstruct": reconstruct is not None,
        "activations": (
            activation_stage is not None and activation_stage.mode != "dynamic"
        ),
        "measure_stage_drift": measure_stage_drift,
    }
    topology = static_topology(model, weight_paths=weight_paths)
    staged = readers.keys() - {"measure_stage_drift"} if device is not None else ()
    _check_batches(
        batches,
        [name for name, reads in readers.items() if reads],
        streams_blocks=bool(topology.stacks)
        and any(readers[name] for name in ("weights", *staged)),
    )

    if fn is not None and batches is not None:
        topology, batches = trace_first_batch(
            model,
            fn,
            batches,
            weight_paths=weight_paths,
            # Both compare several passes over the same batch.
            require_deterministic=reconstruct is not None
            or (weight_stage is not None and weight_stage.solver.error_prop_alpha > 0),
        )
    if migration is not None:
        bridges = mark_unusable_bridges(topology.bridges, migration.method)
        topology = dataclasses.replace(topology, bridges=bridges)
        skip_reasons = [bridge.skip_reason for bridge in bridges]
        if all(skip_reasons) and not migration.allow_empty:
            raise nothing_to_migrate(model, migration.method, skip_reasons)
    if weight_stage is not None:
        if allocation is None or None not in allocation.candidates.values():
            _check_weights(clean_model, topology, weight_stage, reconstruct, qdrop_plan)
        # The allocation may still leave any of the weights in float.
        elif reconstruct is not None:
            check_reconstructable(topology, reconstruct)

    # From here on, the stages that read data have it.
    data: tuple[Any, Any] = (fn, batches)
    options: dict[str, Any] = {
        "device": device,
        "allow_nonconverged_deq": allow_nonconverged_deq,
    }
    measure = _drift_meter(model, *data) if measure_stage_drift else None
    drift: dict[str, float] = {}
    stages: list[str] = []

    def _finish(stage: str, result: eqx.Module) -> None:
        stages.append(stage)
        if measure is not None:
            drift[stage] = measure(result)

    q_model = model
    migration_report = allocation_report = weight_report = None
    reconstruction_report = calibration_report = None
    early_migration, late_migration = migration, None
    depends_on_formats = migration is not None and migration.method == "awq"
    if depends_on_formats and allocation is not None:
        early_migration, late_migration = None, migration

    if early_migration is not None:
        q_model, _, migration_report = rescale_channels(
            q_model,
            None if weight_stage is None else weight_stage.specs,
            early_migration,
            fn=fn,
            batches=batches,
            topology=topology,
            **options,
        )
        _finish("migration", q_model)

    if weight_stage is not None:
        same_weights = True
        if allocation is not None:
            sources = scoring_sources(allocation, *data, loss_fn=loss_fn, fisher=fisher)
            allocation_inputs = (allocation, choices, sources, topology)
            stages.append("allocation")
            if late_migration is None:
                specs, allocation_report = allocate(
                    q_model, *allocation_inputs, **options
                )
            else:
                q_model, specs, allocation_report, migration_report = (
                    allocate_then_migrate(
                        q_model,
                        *data,
                        weight_stage.specs,
                        late_migration,
                        *allocation_inputs,
                        **options,
                    )
                )
                _finish("migration", q_model)
            weight_stage = dataclasses.replace(weight_stage, specs=specs)
            # Which of several nested stacks to stream depends on the weights.
            same_weights = specs.keys() == set(weight_paths)
            if reconstruct is not None and not same_weights:
                retraced, _ = trace_first_batch(q_model, *data, weight_paths=specs)
                topology = dataclasses.replace(
                    topology,
                    trunks=retraced.trunks,
                    windowed_paths=retraced.windowed_paths,
                )
            clean_model, _ = detach_act_quant(q_model)
            _check_weights(clean_model, topology, weight_stage, reconstruct, qdrop_plan)

        solver_options: dict[str, Any] = {"compute_dtype": compute_dtype, **options}
        if reconstruct is None:
            q_model, weight_report = _solve_weights(
                q_model,
                *data,
                weight_stage,
                topology=topology if same_weights else None,
                **solver_options,
            )
            _finish("weights", q_model)
        else:
            q_model, weight_report, reconstruction_report = _reconstruct(
                q_model,
                *data,
                weight_stage,
                topology,
                reconstruct,
                activation_plan=qdrop_plan,
                loss_fn=fim_loss,
                key=key,
                **solver_options,
            )
            if weight_report is not None:
                stages.append("weights")
            _finish("reconstruction", q_model)

    if activation_stage is not None:
        if activation_stage.mode == "dynamic":
            q_model = prepare_activations(q_model, activation_stage.plan)
        else:
            q_model, calibration_report = calibrate_activations(
                q_model,
                activation_stage.plan,
                *data,
                mode=activation_stage.mode,
                allow_unobserved=activation_stage.config.allow_unobserved,
                **_fields(activation_stage.config, _RANGE_SETTINGS),
                **options,
            )
        _finish("activations", q_model)

    if weight_report is not None and stages[-1] == "weights":
        health = weight_report.health_summary
    else:
        health = audit_health(q_model)
    num_sites = 0 if activation_stage is None else len(activation_stage.plan.sites)
    if weight_report is not None:
        q_model = pack_lookups(q_model, weight_report)
    return q_model, PTQPipelineReport(
        stages_executed=tuple(stages),
        topology=topology.report(
            embedding_methods=weight_stage.embedding_methods if weight_stage else None,
            weight_site_count=0 if weight_stage is None else len(weight_paths),
            activation_site_count=num_sites,
            unselected_weights={} if weight_stage is None else weight_stage.unselected,
        ),
        migration=migration_report,
        allocation=allocation_report,
        weight_ptq=weight_report,
        reconstruction=reconstruction_report,
        activation_calibration=calibration_report,
        health_summary=health,
        stage_drift=drift if measure_stage_drift else None,
    )


__all__ = ["PTQPipelineReport", "explain_ptq", "quantize_ptq"]
