"""Frozen stage configurations for post-training quantization."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAliasType, get_args

import equinox as eqx
import lignax
from lignax.allocate import budget_from_avg_bits, budget_from_bytes

from ._act_plan import ActivationPlan, AsymmetryPolicy

type MigrationMethod = Literal["smoothquant", "awq", "repq_ln"]
type WeightPTQMethod = Literal["rtn", "mse", "gptq"]
type UnobservedWeights = Literal["error", "skip", "rtn"]
type SensitivityMetric = Literal["hessian_trace", "fisher_diagonal", "sse"]
type Allocator = Literal["lp_hull", "milp"]
type ReconstructionLoss = Literal["mse", "fim"]
type NonSequentialPolicy = Literal["rtn", "skip", "error"]
type ActivationMode = Literal["auto", "dynamic", "static", "learned"]
type ActivationCalibrationMethod = Literal["minmax", "percentile", "mse"]
type CandidateFilter = Callable[[str, eqx.Module, lignax.QSpec | None], bool]

# Settings that select layers for a ``lignax.QSpec``. A pre-built plan has done so already.
WEIGHT_FILTERS = (
    "allow_conv",
    "min_in_features",
    "min_filter_fan_in",
    "include_head",
    "include_embeddings",
)
ACTIVATION_FILTERS = (
    "asymmetry",
    "allow_conv",
    "include_head",
    "include_embeddings",
    "include_attention_probs",
    "include_qkv_inputs",
    "include_conv_outputs",
)

DEFAULT_HOST_CACHE_BYTES = 4 << 30

# Checkpoints store codes in power-of-2 widths.
_CANDIDATE_BITS = (2, 4, 8, 16, 32)
_BUDGET_UNITS = ("storage_bits", "bytes", "weight_bitops")


def _require(config: Any, name: str, valid: bool, expected: str) -> None:
    if not valid:
        raise ValueError(
            f"{type(config).__name__}.{name} must be {expected}, "
            f"got {getattr(config, name)!r}."
        )


def _require_choice(config: Any, name: str, choices: TypeAliasType) -> None:
    allowed = get_args(choices.__value__)
    _require(config, name, getattr(config, name) in allowed, f"one of {allowed}")


def _require_int(config: Any, name: str, minimum: int) -> None:
    _require(
        config, name, is_int(getattr(config, name), minimum), f"an int >= {minimum}"
    )


def _require_number(
    config: Any, name: str, accepts: Callable[[float], bool], expected: str
) -> None:
    value = getattr(config, name)
    _require(config, name, is_finite_number(value) and accepts(value), expected)


def _require_bools(config: Any, *names: str) -> None:
    for name in names:
        _require(config, name, isinstance(getattr(config, name), bool), "a bool")


def validate_range_settings(
    *,
    method: Any,
    percentile: Any,
    num_candidates: Any,
    max_histogram_channels: Any,
    owner: str = "",
) -> None:
    """Check how calibration turns observed values into a range.

    Raises:
        ValueError: If a setting is invalid, naming it after the prefix *owner*.
    """
    methods = get_args(ActivationCalibrationMethod.__value__)
    in_range = is_finite_number(percentile) and 50 < percentile <= 100
    for name, value, valid, expected in (
        ("method", method, method in methods, f"one of {methods}"),
        ("percentile", percentile, in_range, "a number in (50, 100]"),
        (
            "num_candidates",
            num_candidates,
            is_int(num_candidates, 2),
            "an int >= 2",
        ),
        (
            "max_histogram_channels",
            max_histogram_channels,
            is_int(max_histogram_channels, 1),
            "an int >= 1",
        ),
    ):
        if not valid:
            raise ValueError(f"{owner}{name} must be {expected}, got {value!r}.")


def is_int(value: Any, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _reject_plan_filters(config: Any, *names: str) -> None:
    """Reject filters that a pre-built plan in ``config.spec`` would silently ignore."""
    changed = [
        name for name in names if getattr(config, name) != getattr(type(config), name)
    ]
    if changed:
        raise ValueError(
            f"{type(config).__name__}.spec is a pre-built {type(config.spec).__name__}, "
            f"which already fixes its sites, so {', '.join(changed)} would be ignored. "
            "Pass these filters when building the plan, or pass a lignax.QSpec."
        )


def validate_candidates(candidates: Mapping[str, lignax.QSpec | None]) -> None:
    """Check mixed-precision candidates, where ``None`` keeps a layer in float.

    Raises:
        ValueError: If *candidates* is not a mapping of non-empty names to specs, holds
            no ``lignax.QSpec``, or holds one with stochastic rounding or whose storage
            width is not a power of 2.
    """
    if not isinstance(candidates, Mapping):
        raise ValueError(
            "candidates must map names to lignax.QSpec or None, "
            f"got {type(candidates).__name__}."
        )
    for name, spec in candidates.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Candidate names must be non-empty str, got {name!r}.")
        if spec is None:
            continue
        if not isinstance(spec, lignax.QSpec):
            raise ValueError(
                f"Candidate {name!r} must be a lignax.QSpec or None, "
                f"got {type(spec).__name__}."
            )
        if spec.rounding == "stochastic":
            raise ValueError(
                f"Candidate {name!r} asks for stochastic rounding, but weights are "
                "quantized once. Use rounding='nearest'."
            )
        bits = spec.encoding.format.bits
        if bits not in _CANDIDATE_BITS:
            raise ValueError(
                f"Candidate {name!r} uses a {bits}-bit format; mixed-precision "
                f"candidates must use one of {_CANDIDATE_BITS} bits."
            )
    if all(spec is None for spec in candidates.values()):
        raise ValueError("candidates must hold at least one lignax.QSpec.")


@dataclass(frozen=True)
class MigrationConfig:
    """Cross-layer scale migration settings.

    ``alpha`` weights activations against weights in ``"smoothquant"``, and
    ``num_grid`` is the number of exponents ``"awq"`` searches. Per-channel
    scales are clipped to ``[scale_min, scale_max]``. Models without an eligible
    bridge are rejected unless ``allow_empty`` is set.
    """

    method: MigrationMethod = "smoothquant"
    alpha: float = 0.5
    num_grid: int = 20
    scale_min: float = 1e-3
    scale_max: float = 1e3
    allow_empty: bool = False

    def __post_init__(self) -> None:
        _require_choice(self, "method", MigrationMethod)
        _require_number(self, "alpha", lambda v: 0 <= v <= 1, "a number in [0, 1]")
        _require_int(self, "num_grid", 2)
        _require_number(self, "scale_min", lambda v: v > 0, "a positive finite number")
        _require_number(
            self,
            "scale_max",
            lambda v: v >= self.scale_min,
            f"a finite number >= scale_min ({self.scale_min!r})",
        )
        _require_bools(self, "allow_empty")


@dataclass(frozen=True)
class WeightPTQConfig:
    """Closed-form weight quantization settings.

    ``error_prop_alpha`` moves GPTQ targets by the error that quantized upstream
    layers pass on (0 disables it, 1 compensates it fully). ``actorder`` and
    ``percdamp`` are GPTQ's column ordering and relative Hessian damping.
    ``magr`` (experimental) shrinks weight outliers before quantization.
    ``bias_correction="auto"`` corrects biases for ``"rtn"`` and ``"mse"`` when
    input statistics are available, and not for plain GPTQ, whose objective includes the
    mean error. ``True`` can still improve GPTQ clearly, at no extra cost, if layers with
    biases get inputs with large means. With an explicit plan, ``packed_embeddings``
    rounds selected untied embedding tables by RTN or MSE and keeps them packed
    during lookup. No calibration data is needed for these tables. Other fields filter layers when
    ``spec`` is a ``lignax.QSpec``, as in :func:`meristax.quantize.weight_plan`.
    """

    spec: lignax.QSpec | lignax.QuantPlan | None = None
    method: WeightPTQMethod = "gptq"
    error_prop_alpha: float = 0.0
    actorder: bool = True
    percdamp: float = 0.01
    magr: bool = False
    magr_alpha: float = 1e-4
    magr_iters: int = 200
    bias_correction: bool | Literal["auto"] = "auto"
    unobserved_weights: UnobservedWeights = "error"
    allow_conv: bool = False
    min_in_features: int = 64
    include_head: bool = False
    include_embeddings: bool = False
    min_filter_fan_in: int | None = None
    packed_embeddings: Literal["rtn", "mse"] | None = None

    def __post_init__(self) -> None:
        _require(
            self,
            "spec",
            self.spec is None
            or isinstance(self.spec, (lignax.QSpec, lignax.QuantPlan)),
            "a lignax.QSpec, a lignax.QuantPlan, or None",
        )
        _require_choice(self, "method", WeightPTQMethod)
        if self.packed_embeddings is not None:
            _require(
                self,
                "packed_embeddings",
                self.packed_embeddings in ("rtn", "mse"),
                "'rtn', 'mse' or None",
            )
            if self.spec is not None and not isinstance(self.spec, lignax.QuantPlan):
                raise ValueError(
                    "packed_embeddings requires an explicit QuantPlan selecting the lookup weights."
                )
        _require_number(
            self, "error_prop_alpha", lambda v: 0 <= v <= 1, "a number in [0, 1]"
        )
        if self.error_prop_alpha > 0 and self.method != "gptq":
            raise ValueError(
                "WeightPTQConfig.error_prop_alpha > 0 requires method='gptq', "
                f"got method={self.method!r}."
            )
        _require_number(self, "percdamp", lambda v: v > 0, "a positive finite number")
        _require_number(
            self, "magr_alpha", lambda v: v >= 0, "a non-negative finite number"
        )
        _require_int(self, "magr_iters", 1)
        _require(
            self,
            "bias_correction",
            isinstance(self.bias_correction, bool) or self.bias_correction == "auto",
            "a bool or 'auto'",
        )
        _require_choice(self, "unobserved_weights", UnobservedWeights)
        _require_int(self, "min_in_features", 1)
        if self.min_filter_fan_in is not None:
            _require_int(self, "min_filter_fan_in", 1)
        _require_bools(
            self, "actorder", "magr", "allow_conv", "include_head", "include_embeddings"
        )
        if isinstance(self.spec, lignax.QuantPlan):
            _reject_plan_filters(self, *WEIGHT_FILTERS)


@dataclass(frozen=True)
class MixedPrecisionConfig:
    """Mixed-precision allocation settings.

    ``candidates`` names the specs each layer can take (``None`` keeps it in
    float). Exactly one of ``avg_bits`` (per targeted weight), ``max_bytes``, and
    ``budgets`` (``"storage_bits"`` or ``"bytes"``, and ``"weight_bitops"``) must be set.
    Storage includes the scales and the padding to whole bytes, so ``avg_bits`` must be
    above the width of the narrowest candidate. Layers that ``metric`` cannot score, such
    as grouped convolutions with ``"hessian_trace"``, count with their widest candidate.
    ``weight_config`` supplies the weight quantization settings and layer
    filters; its ``spec`` must stay ``None``, because the allocation chooses it.
    """

    candidates: Mapping[str, lignax.QSpec | None]
    metric: SensitivityMetric = "hessian_trace"
    avg_bits: float | None = None
    max_bytes: int | None = None
    budgets: Mapping[str, float] | None = None
    allocator: Allocator = "lp_hull"
    candidate_filter: CandidateFilter | None = None
    allow_zero_sensitivity: bool = False
    weight_config: WeightPTQConfig = WeightPTQConfig()

    def __post_init__(self) -> None:
        validate_candidates(self.candidates)
        # Copy, so that mutating the caller's mapping cannot bypass validation.
        object.__setattr__(self, "candidates", dict(self.candidates))
        _require_choice(self, "metric", SensitivityMetric)
        _require_choice(self, "allocator", Allocator)
        self._validate_budget()
        _require(
            self,
            "candidate_filter",
            self.candidate_filter is None or callable(self.candidate_filter),
            "a callable or None",
        )
        _require_bools(self, "allow_zero_sensitivity")
        _require(
            self,
            "weight_config",
            isinstance(self.weight_config, WeightPTQConfig),
            "a WeightPTQConfig",
        )
        if self.weight_config.spec is not None:
            raise ValueError(
                "MixedPrecisionConfig.weight_config.spec must be None, because the "
                "allocation picks each layer's spec; pass specs through candidates."
            )

    def _validate_budget(self) -> None:
        names = ("avg_bits", "max_bytes", "budgets")
        given = [name for name in names if getattr(self, name) is not None]
        if len(given) != 1:
            raise ValueError(
                f"MixedPrecisionConfig needs exactly one of {names}, "
                f"got {given or 'none'}."
            )
        if self.avg_bits is not None:
            _require_number(
                self, "avg_bits", lambda v: v > 0, "a positive finite number"
            )
        elif self.max_bytes is not None:
            _require_int(self, "max_bytes", 1)
        elif self.budgets is not None:
            _require(
                self,
                "budgets",
                isinstance(self.budgets, Mapping)
                and len(self.budgets) > 0
                and set(self.budgets) <= set(_BUDGET_UNITS)
                and all(is_finite_number(v) and v > 0 for v in self.budgets.values()),
                f"a non-empty mapping from {_BUDGET_UNITS} to positive finite numbers",
            )
            budgets = dict(self.budgets)
            object.__setattr__(self, "budgets", budgets)
            if {"bytes", "storage_bits"} <= set(budgets):
                raise ValueError(
                    "MixedPrecisionConfig.budgets constrains storage twice; pass "
                    "either 'bytes' or 'storage_bits'."
                )
            if self.allocator == "lp_hull" and len(budgets) > 1:
                raise ValueError(
                    "allocator='lp_hull' supports one budget, got "
                    f"{sorted(budgets)}; use allocator='milp' for several."
                )

    def cost_budgets(self, total_params: int) -> dict[str, float]:
        """Return the budget in the cost units of a ``lignax.allocate.SensitivityTable``.

        *total_params* is the number of targeted weights, which ``avg_bits`` is
        averaged over.
        """
        if self.avg_bits is not None:
            return {"storage_bits": budget_from_avg_bits(total_params, self.avg_bits)}
        if self.max_bytes is not None:
            return {"storage_bits": budget_from_bytes(self.max_bytes)}
        assert self.budgets is not None
        budgets = dict(self.budgets)
        if "bytes" in budgets:
            budgets["storage_bits"] = budget_from_bytes(budgets.pop("bytes"))
        return budgets


@dataclass(frozen=True)
class ReconstructionConfig:
    """Block-wise soft-rounding reconstruction settings.

    Each block runs ``num_steps`` Adam steps at learning rate ``lr`` on slices of
    ``micro_batch_size`` examples, compiled in chunks of ``scan_chunk`` steps, with
    a rounding regularizer weighted by ``reg_weight``. ``loss="fim"``
    (experimental) weights output errors by a rank-``fim_rank`` Fisher
    approximation. ``activation_aware`` randomly drops activation quantization
    while rounding is learned. ``non_sequential`` handles projections outside
    streamable blocks. Up to ``replay_chunk_size`` examples are joined on the device.
    Larger sets use host replay with the same sample order and optimizer steps.
    Cached block inputs and replay targets stay under ``max_host_cache_bytes``
    of host memory, or go to files under ``memmap_dir``. Neither applies to the weight
    quantization that :func:`meristax.quantize.quantize_ptq` starts from.
    """

    loss: ReconstructionLoss = "mse"
    num_steps: int = 1000
    micro_batch_size: int = 16
    scan_chunk: int = 50
    lr: float = 2e-2
    reg_weight: float = 5e-2
    fim_rank: int = 16
    activation_aware: bool = False
    non_sequential: NonSequentialPolicy = "skip"
    allow_empty: bool = False
    max_host_cache_bytes: int = DEFAULT_HOST_CACHE_BYTES
    memmap_dir: str | Path | None = None
    replay_chunk_size: int = 256

    def __post_init__(self) -> None:
        _require_choice(self, "loss", ReconstructionLoss)
        for name in (
            "num_steps",
            "micro_batch_size",
            "scan_chunk",
            "fim_rank",
            "max_host_cache_bytes",
        ):
            _require_int(self, name, 1)
        _require_int(self, "replay_chunk_size", self.micro_batch_size)
        _require_number(self, "lr", lambda v: v > 0, "a positive finite number")
        _require_number(
            self, "reg_weight", lambda v: v >= 0, "a non-negative finite number"
        )
        _require_choice(self, "non_sequential", NonSequentialPolicy)
        _require_bools(self, "activation_aware", "allow_empty")
        _require(
            self,
            "memmap_dir",
            self.memmap_dir is None or isinstance(self.memmap_dir, (str, Path)),
            "a str, a pathlib.Path, or None",
        )


@dataclass(frozen=True)
class ActivationPTQConfig:
    """Activation quantization settings.

    ``mode="auto"`` follows the range of each spec: dynamic ranges need no
    calibration, fixed ranges are calibrated to static scales, and learned
    ranges to trainable ones. ``method``, ``percentile``, ``num_candidates``, and
    ``max_histogram_channels`` configure calibration as in
    :func:`meristax.quantize.calibrate_activations`. ``asymmetry`` and the
    ``allow_conv``/``include_*`` fields select sites when ``spec`` is a
    ``lignax.QSpec``, as in :func:`meristax.quantize.activation_plan`.
    """

    spec: lignax.QSpec | ActivationPlan
    mode: ActivationMode = "auto"
    method: ActivationCalibrationMethod = "mse"
    percentile: float = 99.99
    num_candidates: int = 100
    max_histogram_channels: int = 4096
    asymmetry: AsymmetryPolicy = "auto"
    allow_conv: bool = True
    include_head: bool = False
    include_embeddings: bool = False
    include_attention_probs: bool = True
    include_qkv_inputs: bool = False
    include_conv_outputs: bool = False
    allow_unobserved: bool = False

    def __post_init__(self) -> None:
        _require(
            self,
            "spec",
            isinstance(self.spec, (lignax.QSpec, ActivationPlan)),
            "a lignax.QSpec or an ActivationPlan",
        )
        _require_choice(self, "mode", ActivationMode)
        validate_range_settings(
            method=self.method,
            percentile=self.percentile,
            num_candidates=self.num_candidates,
            max_histogram_channels=self.max_histogram_channels,
            owner="ActivationPTQConfig.",
        )
        _require_choice(self, "asymmetry", AsymmetryPolicy)
        _require_bools(
            self,
            "allow_conv",
            "include_head",
            "include_embeddings",
            "include_attention_probs",
            "include_qkv_inputs",
            "include_conv_outputs",
            "allow_unobserved",
        )
        if isinstance(self.spec, ActivationPlan):
            _reject_plan_filters(self, *ACTIVATION_FILTERS)


__all__ = [
    "ACTIVATION_FILTERS",
    "DEFAULT_HOST_CACHE_BYTES",
    "WEIGHT_FILTERS",
    "ActivationCalibrationMethod",
    "ActivationPTQConfig",
    "CandidateFilter",
    "MigrationConfig",
    "MigrationMethod",
    "MixedPrecisionConfig",
    "NonSequentialPolicy",
    "ReconstructionConfig",
    "ReconstructionLoss",
    "SensitivityMetric",
    "WeightPTQConfig",
    "WeightPTQMethod",
    "is_finite_number",
    "is_int",
    "validate_candidates",
    "validate_range_settings",
]
