"""Quantization of Equinox models: planning, calibration, post-training methods, and QLoRA."""

from __future__ import annotations

from ._act_plan import (
    ActivationPlan,
    ActivationPlanReport,
    ActivationSite,
    activation_plan,
    explain_activations,
    prepare_activations,
    strip_activations,
)
from ._bias import align_biases
from ._calibrate import CalibrationReport, SiteCalibrationStats, calibrate_activations
from ._cloq import CLoQReport, LeafCLoQEntry, apply_cloq
from ._collector_rt import DEQConvergenceStats
from ._compare import PTQComparison, PTQTrial, compare_ptq
from ._compute import (
    ComputeLinear,
    ComputePlan,
    ComputePlanReport,
    ComputeSite,
    bind_compute_keys,
    compute_plan,
    explain_compute,
    prepare_compute,
    strip_compute,
    with_compute_backend,
)
from ._configs import (
    ActivationPTQConfig,
    MigrationConfig,
    MixedPrecisionConfig,
    ReconstructionConfig,
    WeightPTQConfig,
)
from ._fixed import freeze_codes, prepare_fixed_codes
from ._input_stats import (
    InputStatsBundle,
    SiteInputStats,
    SiteStatsReport,
    StatsCollectionReport,
    collect_input_stats,
)
from ._loftq import apply_loftq
from ._migrate import MigrationReport, migrate_scales, transport_input_stats
from ._paired import PTQBatch
from ._pipeline import PTQPipelineReport, explain_ptq, quantize_ptq
from ._plan import weight_plan
from ._ptq import LeafWeightPTQEntry, WeightPTQReport, quantize_weights
from ._reconstruct import (
    BlockReconstructionEntry,
    ReconstructionReport,
    reconstruct_blocks,
)
from ._resolve import call_resolved
from ._sensitivity import allocation_to_quant_plan, score_fitted, score_sensitivity
from ._topology import BridgeMigrationEntry, PTQTopologyReport

__all__ = [
    "ActivationPTQConfig",
    "ActivationPlan",
    "ActivationPlanReport",
    "ActivationSite",
    "BlockReconstructionEntry",
    "BridgeMigrationEntry",
    "CLoQReport",
    "CalibrationReport",
    "ComputeLinear",
    "ComputePlan",
    "ComputePlanReport",
    "ComputeSite",
    "DEQConvergenceStats",
    "InputStatsBundle",
    "LeafCLoQEntry",
    "LeafWeightPTQEntry",
    "MigrationConfig",
    "MigrationReport",
    "MixedPrecisionConfig",
    "PTQBatch",
    "PTQComparison",
    "PTQPipelineReport",
    "PTQTopologyReport",
    "PTQTrial",
    "ReconstructionConfig",
    "ReconstructionReport",
    "SiteCalibrationStats",
    "SiteInputStats",
    "SiteStatsReport",
    "StatsCollectionReport",
    "WeightPTQConfig",
    "WeightPTQReport",
    "activation_plan",
    "align_biases",
    "allocation_to_quant_plan",
    "apply_cloq",
    "apply_loftq",
    "bind_compute_keys",
    "calibrate_activations",
    "call_resolved",
    "collect_input_stats",
    "compare_ptq",
    "compute_plan",
    "explain_activations",
    "explain_compute",
    "explain_ptq",
    "freeze_codes",
    "migrate_scales",
    "prepare_activations",
    "prepare_compute",
    "prepare_fixed_codes",
    "quantize_ptq",
    "quantize_weights",
    "reconstruct_blocks",
    "score_fitted",
    "score_sensitivity",
    "strip_activations",
    "strip_compute",
    "transport_input_stats",
    "weight_plan",
    "with_compute_backend",
]
