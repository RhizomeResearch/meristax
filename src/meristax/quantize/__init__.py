"""Equinox-native quantization planning, calibration, rematerialized execution, and LoftQ."""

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
from ._fixed import freeze_codes, prepare_fixed_codes
from ._loftq import apply_loftq
from ._plan import weight_plan
from ._resolve import call_resolved

__all__ = [
    "ActivationPlan",
    "ActivationPlanReport",
    "ActivationSite",
    "CalibrationReport",
    "SiteCalibrationStats",
    "activation_plan",
    "align_biases",
    "apply_loftq",
    "calibrate_activations",
    "call_resolved",
    "explain_activations",
    "freeze_codes",
    "prepare_activations",
    "prepare_fixed_codes",
    "strip_activations",
    "weight_plan",
]
