"""Compare a predeclared menu of weight-only recipes on paired evaluation units."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import equinox as eqx
import jax
import lignax
import numpy as np

from meristax._io import sha256_file

from ._collector_rt import batch_args
from ._configs import WeightPTQConfig, is_finite_number, is_int
from ._paired import (
    PairedScore,
    PTQBatch,
    metric_vector,
    paired_score,
    snapshot_batches,
)
from ._pipeline import quantize_ptq
from ._report import Report, to_finite_json
from ._resolve import call_resolved


@dataclass(frozen=True)
class PTQTrial(Report):
    """Costs include retained floating layers. A missing score never qualifies."""

    recipe: str
    status: str
    reason: str | None = None
    score: PairedScore | None = None
    groups: Mapping[str, PairedScore | None] | None = None
    logical_packed_bytes: int | None = None
    resident_bytes: int | None = None
    serialized_artifact_bytes: int | None = None
    artifact_sha256: str | None = None
    measurements: Mapping[str, float] | None = None
    fit_seconds: float | None = None
    retained_weights: int | None = None
    fallbacks: int | None = None
    provenance: Mapping[str, Any] | None = None

    def load_weights[M: eqx.Module](self, model: M, *, directory: str | Path) -> M:
        """Verify and reload this trial for inference from the comparison directory."""
        if self.artifact_sha256 is None:
            raise ValueError(f"No checkpoint was written for {self.recipe}.")
        return _load_verified_weights(
            model,
            Path(directory) / self.recipe,
            self.serialized_artifact_bytes,
            self.artifact_sha256,
        )


@dataclass(frozen=True)
class PTQComparison(Report):
    """Results in menu order and the single, optional holdout decision."""

    mode: str
    trials: tuple[PTQTrial, ...]
    selected: str | None
    confirmation: PTQTrial | None
    protocol: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PTQComparison:
        """Restore a trusted ``to_dict()`` report for inspection and checkpoint replay.

        Check the menu, recorded decision and any confirmation against one
        another. The report is the source of the expected checkpoint hashes.
        Authenticate it separately if it came from another party.
        """

        def trial(raw: dict[str, Any]) -> PTQTrial:
            if raw["score"] is not None:
                raw["score"] = PairedScore(**raw["score"])
            if raw["groups"] is not None:
                raw["groups"] = {
                    k: None if v is None else PairedScore(**v)
                    for k, v in raw["groups"].items()
                }
            return PTQTrial(**raw)

        # Work on a copy so rebuilding the nested scores never mutates the input.
        record = to_finite_json(dict(data))
        try:
            record["trials"] = tuple(trial(raw) for raw in record["trials"])
            if record["confirmation"] is not None:
                record["confirmation"] = trial(record["confirmation"])
            report = cls(**record)
            menu = list(_menu())
            if (
                report.protocol["mode"] != report.mode
                or report.protocol["menu"] != menu
                or [t.recipe for t in report.trials] != menu
            ):
                raise ValueError("Comparison menu or mode differs from its protocol.")
            best = _smallest_eligible(report.mode, report.trials)
            if report.selected != _decision(report.mode, best, report.confirmation):
                raise ValueError(
                    "Comparison selection differs from the recorded results."
                )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed PTQ comparison report.") from exc
        return report

    def load_selected[M: eqx.Module](self, model: M, *, directory: str | Path) -> M:
        """Load the selected checkpoint, rejecting an absent decision or changed files."""
        for trial in self.trials:
            if trial.recipe == self.selected:
                return trial.load_weights(model, directory=directory)
        raise ValueError("The comparison selected no checkpoint.")

    def summary(self) -> str:
        def describe(trial: PTQTrial) -> str:
            line = f"{trial.recipe}: {trial.status}"
            if trial.reason:
                line += f" ({trial.reason})"
            if trial.score:
                s = trial.score
                upper = "unknown" if s.upper is None else f"{s.upper:.5g}"
                line += f", drop {s.drop:+.5g}, upper {upper}"
            if trial.serialized_artifact_bytes is not None:
                line += f", {trial.serialized_artifact_bytes} bytes"
            if trial.retained_weights is not None:
                line += (
                    f", {trial.retained_weights} retained, {trial.fallbacks} fallbacks"
                )
            if trial.measurements:
                line += "".join(f", {k}={v:.5g}" for k, v in trial.measurements.items())
            return line

        lines = [describe(trial) for trial in self.trials]
        if self.confirmation:
            lines.append(f"holdout: {describe(self.confirmation)}")
        if self.mode != "compare":
            lines.append(f"selected: {self.selected or 'none'}")
        return "\n".join(lines)


def _smallest_eligible(mode: str, trials: Sequence[PTQTrial]) -> PTQTrial | None:
    if mode == "compare":
        return None
    if mode not in ("fixed_menu", "two_stage"):
        raise ValueError(f"Unknown comparison mode {mode!r}.")
    status = "screened" if mode == "two_stage" else "pass"
    eligible = [t for t in trials if t.status == status]
    if any(
        not t.artifact_sha256 or not is_int(t.serialized_artifact_bytes, 1)
        for t in eligible
    ):
        raise ValueError("Eligible comparisons require checkpoint sizes and hashes.")
    return min(eligible, key=lambda t: t.serialized_artifact_bytes or 0, default=None)


def _decision(
    mode: str, best: PTQTrial | None, confirmation: PTQTrial | None
) -> str | None:
    if mode == "two_stage" and best is not None:
        if (
            confirmation is None
            or confirmation.recipe != best.recipe
            or confirmation.artifact_sha256 != best.artifact_sha256
            or confirmation.serialized_artifact_bytes != best.serialized_artifact_bytes
        ):
            raise ValueError("Holdout must refer to the screened checkpoint.")
        return best.recipe if confirmation.status == "pass" else None
    if confirmation is not None:
        raise ValueError("Unexpected holdout confirmation.")
    return None if best is None else best.recipe


def _menu() -> dict[str, WeightPTQConfig]:
    w4 = lignax.presets.w4_per_channel
    options: dict[str, Any] = {
        "allow_conv": True,
        "min_filter_fan_in": 64,
        "bias_correction": False,
    }
    recipes = {
        "w8_rtn": WeightPTQConfig(
            lignax.presets.w8_per_channel, method="rtn", **options
        ),
        "w4_gptq": WeightPTQConfig(w4, **options),
    }
    for width in (128, 64):
        scale = replace(w4.encoding.scales[0], granularity=lignax.Block(-1, width))
        spec = replace(w4, encoding=replace(w4.encoding, scales=(scale,)))
        recipes[f"w4_gptq_g{width}"] = WeightPTQConfig(spec, **options)
    return recipes


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _inventory(path: Path) -> tuple[int, str]:
    files = sorted(p for p in path.iterdir() if p.is_file())
    return sum(f.stat().st_size for f in files), _digest(
        {f.name: sha256_file(f) for f in files}
    )


def _load_verified_weights[M: eqx.Module](
    model: M, path: Path, size: int | None, digest: str
) -> M:
    from meristax.serialization import load_weights

    if _inventory(path) != (size, digest):
        raise ValueError(f"Artifact changed before reload of {path.name}.")
    return load_weights(model, path=path)


def _groups(groups: Mapping[str, Collection[str]] | None) -> dict[str, frozenset[str]]:
    if groups is not None and not isinstance(groups, Mapping):
        raise ValueError("Provide a mapping from group names to unit IDs.")
    result = {}
    for name, members in (groups or {}).items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(members, Collection)
            or isinstance(members, (str, bytes))
            or any(not isinstance(member, str) or not member for member in members)
        ):
            raise ValueError(
                "Provide a nonempty group name and a collection of nonempty string IDs."
            )
        result[name] = frozenset(members)
    return result


def _resource_costs(values: Mapping[str, float], source: str) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{source} must be a mapping of resource names to costs.")
    costs = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{source} requires nonempty string resource names.")
        raw = np.asarray(value)
        if (
            raw.ndim
            or np.ma.is_masked(value)
            or (
                raw.dtype.kind not in "iu"
                and not jax.numpy.issubdtype(raw.dtype, jax.numpy.floating)
            )
        ):
            raise ValueError(f"{source}[{name!r}] must be an unmasked real scalar.")
        # Preserve integral byte counts exactly when checking a hard limit.
        cost = int(raw) if raw.dtype.kind in "iu" else float(raw)
        if not 0 <= cost < math.inf:
            raise ValueError(f"{source}[{name!r}] must be finite and nonnegative.")
        costs[name] = cost
    return costs


@eqx.filter_jit
def _predict(
    net: Any, forward: Callable[..., Any], inputs: Any
) -> tuple[Any, jax.Array]:
    output = call_resolved(net, lambda m: forward(m, *batch_args(inputs)))
    # Check before a lossy operation such as argmax can hide NaNs.
    finite = jax.numpy.asarray(True)
    for leaf in jax.tree.leaves(output):
        if isinstance(leaf, (float, complex)):
            finite &= np.isfinite(leaf)
        elif eqx.is_array(leaf) and jax.numpy.issubdtype(leaf.dtype, jax.numpy.inexact):
            finite &= jax.numpy.all(jax.numpy.isfinite(leaf))
    return output, finite


def _verdict(
    total: PairedScore,
    groups: Mapping[str, PairedScore | None],
    monitoring: Collection[str],
    *,
    margin: float | None,
    screen_kappa: float | None,
) -> tuple[str, str | None]:
    """Require every primary bound. Monitoring groups can veto a result."""
    if margin is None:
        return "descriptive", total.uncertainty_reason
    for name in monitoring:
        score = groups[name]
        if score and score.lower is not None and score.lower > margin:
            return "fail", f"monitoring group {name!r} exceeds the margin"

    reason = None
    required = [
        (f"group {name!r}", s) for name, s in groups.items() if name not in monitoring
    ]
    for label, score in [("overall", total), *required]:
        if score is None:
            reason = reason or f"{label} has no observations"
        elif score.uncertainty_reason:
            reason = reason or f"{label}: {score.uncertainty_reason}"
        elif screen_kappa is not None:
            se = score.standard_error
            if se is None or score.drop + screen_kappa * se > margin:
                reason = reason or f"{label} did not pass the development screen"
        else:
            decision = score.decision(margin)
            if decision == "fail":
                return "fail", f"{label} exceeds the margin"
            if decision != "pass":
                reason = reason or f"{label} has insufficient evidence at this margin"
    if reason:
        return "inconclusive", reason
    return ("pass" if screen_kappa is None else "screened"), None


def compare_ptq(
    model: eqx.Module,
    forward: Callable[..., Any],
    *,
    calibration: Sequence[PTQBatch],
    evaluation: Sequence[PTQBatch],
    metric: Callable[[Any, Any], Any],
    directory: str | Path,
    mode: Literal["compare", "fixed_menu", "two_stage"] = "compare",
    holdout: Callable[[], Sequence[PTQBatch]] | None = None,
    max_quality_drop: float | None = None,
    max_file_bytes: int | None = None,
    measure: Callable[[Any], Mapping[str, float]] | None = None,
    limits: Mapping[str, float] | None = None,
    confidence: float = 0.95,
    kappa: float = 1.0,
    binary: bool = True,
    higher_is_better: bool = True,
    primary_groups: Mapping[str, Collection[str]] | None = None,
    monitoring_groups: Mapping[str, Collection[str]] | None = None,
    seed: int = 0,
    model_config: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> PTQComparison:
    """Fit one recipe at a time, then score its reloaded checkpoint.

    Supply a batched forward function and a metric returning one value per
    independent unit in input order. For binary values use matched-pair
    score limits, otherwise a paired percentile bootstrap for the mean.
    Use fresh output directories. Split IDs must be disjoint. Run in one
    JAX process with one or more local devices so all IDs, scores and
    checkpoint writes belong to the same comparison.
    Optionally measure the reloaded model on a fixed, unlabeled workload.
    Limits and measurements map nonempty resource names to finite,
    nonnegative real scalars. Measure every named limit in the same units,
    for example peak bytes and p95 milliseconds.

    The baseline, calibration and reloaded checkpoints all use Equinox inference mode.
    Comparison is descriptive. Fixed-menu qualification uses Bonferroni
    bounds across all four candidates. Two-stage selection screens on
    development and opens an independent holdout once, for the smallest
    eligible artifact. A failed confirmation ends the comparison. Monitoring
    vetoes adjust across all groups and candidates sharing a decision split.
    """
    from meristax.serialization import save_model
    from meristax.training.peft._compat import hash_inexact_pytree

    if not callable(forward) or not callable(metric):
        raise ValueError("Provide callable forward and metric functions.")
    if mode not in ("compare", "fixed_menu", "two_stage"):
        raise ValueError(f"Unknown comparison mode {mode!r}.")
    if mode == "two_stage":
        if not callable(holdout):
            raise ValueError("two_stage requires a callable holdout factory.")
    elif holdout is not None:
        raise ValueError("Only two_stage accepts a holdout factory.")
    if (mode == "compare") != (max_quality_drop is None):
        raise ValueError("Declare max_quality_drop for fixed_menu or two_stage only.")
    if max_quality_drop is not None and not (
        is_finite_number(max_quality_drop) and max_quality_drop >= 0
    ):
        raise ValueError("max_quality_drop must be finite and nonnegative.")
    if type(binary) is not bool or type(higher_is_better) is not bool:
        raise ValueError("binary and higher_is_better must be bools.")
    if not is_int(seed, 0):
        raise ValueError("seed must be a nonnegative integer.")
    if not (
        is_finite_number(confidence)
        and 0.5 < confidence < 1
        and is_finite_number(kappa)
        and kappa >= 0
    ):
        raise ValueError("Require 0.5 < confidence < 1 and finite nonnegative kappa.")
    if max_file_bytes is not None and not is_int(max_file_bytes, 1):
        raise ValueError("max_file_bytes must be a positive integer.")
    caps = {} if limits is None else _resource_costs(limits, "limits")
    if (measure is not None or caps) and not callable(measure):
        raise ValueError("Provide a callable measure for resource measurements.")
    primary, monitoring = _groups(primary_groups), _groups(monitoring_groups)
    if primary.keys() & monitoring.keys():
        raise ValueError("Primary and monitoring groups must have distinct names.")
    used: set[str] = set()
    calibration, fit_ids = snapshot_batches(calibration, used)
    evaluation, dev_ids = snapshot_batches(evaluation, used)
    if not dev_ids:
        raise ValueError("An independent evaluation split is required.")
    model = eqx.nn.inference_mode(model)
    menu = _menu()
    root = Path(directory)
    # Freeze nested settings before user callbacks can change later trials.
    checkpoint_config = to_finite_json(dict(model_config or {}))
    protocol = {
        "mode": mode,
        "menu": list(menu),
        "confidence": confidence,
        "binary": binary,
        "seed": seed,
        "higher_is_better": higher_is_better,
        "kappa": kappa,
        "max_file_bytes": max_file_bytes,
        "limits": caps,
        "weights_sha256": hash_inexact_pytree(
            model,
            include_head=True,
            include_values=True,
            logical_ids_only=False,
            prefix="",
        ),
        "metric": getattr(metric, "__qualname__", type(metric).__qualname__),
        "forward": getattr(forward, "__qualname__", type(forward).__qualname__),
        "max_quality_drop": max_quality_drop,
        "fit_ids": _digest(fit_ids),
        "evaluation_ids": _digest(dev_ids),
        "primary": {k: _digest(sorted(v)) for k, v in primary.items()},
        "monitoring": {k: _digest(sorted(v)) for k, v in monitoring.items()},
        "calibration_shapes": [
            [list(x.shape) for x in jax.tree.leaves(b.inputs) if eqx.is_array(x)]
            for b in calibration
        ],
        "devices": [str(d) for d in jax.devices()],
        "versions": {
            p: version(p)
            for p in ("meristax", "lignax", "jax", "jaxlib", "equinox", "numpy")
        },
        "inference_mode": True,
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "backend": jax.default_backend(),
        "source": to_finite_json(dict(provenance or {})),
    }
    _digest(protocol)
    root.mkdir(exist_ok=False, parents=True)

    def evaluate(net: Any, batches: Sequence[PTQBatch]) -> np.ndarray:
        scores = []
        for batch in batches:
            output, finite = _predict(net, forward, batch.inputs)
            if not bool(finite):
                raise ValueError("Nonfinite predictions before metric evaluation.")
            # A metric may reuse its output buffer on the next batch.
            values = metric_vector(
                metric(output, batch.targets), binary=binary, copy=True
            )
            if len(values) != len(batch.ids):
                raise ValueError("Metric must return one finite value per ID.")
            scores.append(values)
        return np.concatenate(scores)

    def assess(
        trial: PTQTrial,
        net: Any,
        batches: Sequence[PTQBatch],
        ids: tuple[str, ...],
        reference: np.ndarray,
        *,
        confirm: bool = False,
    ) -> PTQTrial:
        if measure is not None and not confirm:
            measurements = _resource_costs(measure(net), "measure(net)")
            if missing := caps.keys() - measurements.keys():
                raise ValueError(
                    f"Missing resource measurements for {', '.join(sorted(missing))}."
                )
            trial = replace(trial, measurements=measurements)
            over = [k for k in caps if measurements[k] > caps[k]]
            if over:
                return replace(trial, status="over_budget", reason=", ".join(over))
        candidate = evaluate(net, batches)
        claims = len(menu) if mode == "fixed_menu" else 1
        alpha = (1 - confidence) / claims
        # The development screen uses κ for the primary decision, but any
        # of its candidates can still trigger a monitoring veto.
        shared = not confirm and mode != "compare"
        warnings = len(monitoring) * (len(menu) if shared else 1)

        def score(index: Any, level: float) -> PairedScore:
            return paired_score(
                reference[index],
                candidate[index],
                alpha=level,
                binary=binary,
                higher_is_better=higher_is_better,
                seed=seed,
            )

        total = score(slice(None), alpha)
        groups = {}
        for name, members in (primary | monitoring).items():
            mask = np.array([unit in members for unit in ids])
            level = (1 - confidence) / warnings if name in monitoring else alpha
            groups[name] = score(mask, level) if mask.any() else None
        status, reason = _verdict(
            total,
            groups,
            monitoring,
            margin=max_quality_drop,
            screen_kappa=kappa if mode == "two_stage" and not confirm else None,
        )
        return replace(trial, score=total, groups=groups, status=status, reason=reason)

    def fit(name: str, config: WeightPTQConfig) -> PTQTrial:
        if config.method == "gptq" and not fit_ids:
            return PTQTrial(name, "unsupported", "GPTQ requires calibration batches")
        data = (
            (forward, [batch.inputs for batch in calibration])
            if config.method == "gptq"
            else ()
        )
        start = perf_counter()
        try:
            net, report = quantize_ptq(model, *data, weights=config)
        except ValueError as exc:
            return PTQTrial(name, "failed", str(exc))
        jax.block_until_ready(net)
        elapsed = perf_counter() - start
        assert isinstance(config.spec, lignax.QSpec)
        solver = {
            f.name: getattr(config, f.name) for f in fields(config) if f.name != "spec"
        }
        solver["spec"] = config.spec.to_dict()
        build = report.to_provenance_dict(
            context={"protocol": protocol, "solver": solver}
        )
        build.update(recipe=name, topology=report.topology.to_dict())
        assert report.weight_ptq is not None
        destination = save_model(root / name, net, checkpoint_config, provenance=build)
        size, digest = _inventory(destination)
        over = max_file_bytes is not None and size > max_file_bytes
        return PTQTrial(
            name,
            "over_budget" if over else "fitted",
            reason=f"{size} bytes exceeds {max_file_bytes}" if over else None,
            retained_weights=len(report.topology.unselected_weights),
            fallbacks=sum(
                e.fallback_reason is not None for e in report.weight_ptq.leaves.values()
            ),
            provenance=build,
            serialized_artifact_bytes=size,
            artifact_sha256=digest,
            fit_seconds=elapsed,
            logical_packed_bytes=lignax.tree_nbytes(net, packed=True),
            resident_bytes=lignax.tree_nbytes(net, packed=None),
        )

    baseline = evaluate(model, evaluation)
    trials = []
    for name, config in menu.items():
        trial = fit(name, config)
        if trial.status == "fitted":
            trial = assess(
                trial,
                trial.load_weights(model, directory=root),
                evaluation,
                dev_ids,
                baseline,
            )
        trials.append(trial)
    best = _smallest_eligible(mode, trials)
    confirmation = None
    if best and holdout is not None:
        # A broken checkpoint must not consume the one-shot holdout.
        selected_net = best.load_weights(model, directory=root)
        final, final_ids = snapshot_batches(holdout(), used)
        if not final_ids:
            raise ValueError("An independent nonempty holdout is required.")
        protocol = {**protocol, "holdout_ids": _digest(final_ids)}
        confirmation = assess(
            best, selected_net, final, final_ids, evaluate(model, final), confirm=True
        )
    return PTQComparison(
        mode, tuple(trials), _decision(mode, best, confirmation), confirmation, protocol
    )
