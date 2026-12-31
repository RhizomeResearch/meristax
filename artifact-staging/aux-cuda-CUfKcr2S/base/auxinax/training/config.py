"""Configuration and report objects for plan-aware training optimizers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from importlib import metadata as importlib_metadata
from numbers import Integral, Real
from typing import Any, Literal, NamedTuple, Protocol, cast

import jax
import jax.numpy as jnp
import optax

from auxinax.optim._dion_polar import PolarDType
from auxinax.optim._tensor_factors import validate_dimension
from auxinax.optim.apollo import _validate_apollo_projection
from auxinax.optim.aurora import AuroraPolarSteps
from auxinax.optim.codecs import (
    Blockwise8Codec,
    CompandedCodec,
    PairedStateCodec,
    SplitCodec,
    StateCodec,
)
from auxinax.optim.galore import _validate_galore_projection
from auxinax.optim.magma import validate_magma_args
from auxinax.optim.psgd import PreconditionerMode, _resolve_preconditioner_mode
from auxinax.schedules.cosine_annealing import AfterEnd
from auxinax.schedules.wsd import ScheduleShape, _validate_shape
from auxinax.utils import (
    _UNSET,
    AxisName,
    ProjectParamsFn,
    _apply_validated_projection,
    _validate_projection_mode,
    resolve_partition_norm_axis_name,
)
from auxinax.utils import (
    apply_updates as _apply_updates,
)

from ._fingerprint import FINGERPRINT_VERSION
from .update_status import UpdateStatus, _update_status

SCHEMA_VERSION = 1

ScheduleKind = Literal[
    "constant",
    "adafactor_relative",
    "warmup_cosine",
    "cosine_annealing",
    "wsd",
    "linear",
    "polynomial",
]
StepCounter = Literal["optimizer", "attempt", "micro"]
NonFinitePolicy = Literal["skip", "none", "raise"]
Normalization = Literal["examples", "tokens", "pairs", "pixels", "custom", "none"]
SAMNorm = Literal["global_l2"]
ParameterRounding = Literal["nearest", "stochastic"]
PrecisionMode = Literal[
    "full_precision",
    "master_mixed_precision",
    "master_split_bf16",
    "master_free_stochastic",
    "master_free_nearest",
]
StateCodecShorthand = Literal["companded", "split", "blockwise"]
AveragingSourceView = Literal["optimizer", "schedule_free_eval"]
OptimizerName = Literal[
    "adamw",
    "adamw8",
    "apollo_adamw",
    "galore_adamw",
    "adafactor",
    "dion",
    "dion2",
    "dion3",
    "soap",
    "shampoo",
    "lora_fa",
    "lora_pro",
    "schedule_free_adam",
    "aurora_adam",
    "prism_adam",
    "kron_adam",
    "muon_adam",
    "normuon_adam",
]


@dataclass(frozen=True)
class ScheduleConfig:
    """Serializable learning-rate schedule configuration.

    ``warmup_shape``, ``decay_shape``, ``warmup_power``, ``decay_power``, and
    ``exponential_rate`` apply only to ``kind="wsd"``; see
    :func:`auxinax.schedules.wsd.wsd_schedule` for their slot semantics.

    ``step_counter`` selects the clock that indexes the schedule.
    ``"optimizer"`` counts applied updates. ``"attempt"`` counts update
    attempts: a rejected update, a discarded accumulation window, or an
    explicitly skipped attempt still consumes its schedule slot, while the
    optimizer's moments and bias-correction count follow applied updates only.
    With accumulation, one attempt is one optimizer window.

    ``steps_per_interval`` holds the learning rate for that many counts of the
    clock, so every kind can be stepped once per epoch as PyTorch schedulers
    usually are: the schedule is indexed by ``count // steps_per_interval``, and
    ``total_steps``, ``warmup_steps``, ``decay_steps`` and ``t_max`` count
    intervals. ``total_updates`` is the run's length in clock counts.

    ``kind="cosine_annealing"`` is PyTorch's ``CosineAnnealingLR`` after the
    warmup (see :func:`auxinax.schedules.cosine_annealing_schedule`). It reaches
    the floor at interval ``warmup + t_max``, where ``t_max`` defaults to
    ``total_steps - warmup``, so the last interval of the run is still above
    it. ``after_end`` selects what follows the floor. ``t_max`` and
    ``after_end="cycle"`` apply only to this kind. PyTorch's parity needs
    ``warmup_fraction=0.0`` and ``end_lr_ratio=0.0``, as the defaults are
    shared by every kind.
    """

    kind: ScheduleKind = "warmup_cosine"
    total_steps: int | None = None
    warmup_steps: int | None = None
    warmup_fraction: float = 0.05
    decay_steps: int | None = None
    decay_fraction: float = 0.10
    end_lr_ratio: float = 0.01
    power: float = 1.0
    step_counter: StepCounter = "optimizer"
    warmup_shape: ScheduleShape = "linear"
    decay_shape: ScheduleShape = "linear"
    warmup_power: float = 1.0
    decay_power: float = 1.0
    exponential_rate: float = 5.0
    steps_per_interval: int = 1
    t_max: int | None = None
    after_end: AfterEnd = "clamp"

    def __post_init__(self) -> None:
        supported_kinds = (
            "constant",
            "adafactor_relative",
            "warmup_cosine",
            "cosine_annealing",
            "wsd",
            "linear",
            "polynomial",
        )
        if self.kind not in supported_kinds:
            raise NotImplementedError(
                "ScheduleConfig.kind supports only "
                f"{', '.join(repr(kind) for kind in supported_kinds)}; "
                f"got {self.kind!r}."
            )
        if self.step_counter not in ("optimizer", "attempt"):
            raise NotImplementedError(
                "ScheduleConfig.step_counter supports only 'optimizer' and "
                f"'attempt'; got {self.step_counter!r}."
            )
        if self.total_steps is not None and self.total_steps <= 0:
            raise ValueError("total_steps must be positive when provided.")
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative when provided.")
        if self.decay_steps is not None and self.decay_steps < 0:
            raise ValueError("decay_steps must be non-negative when provided.")
        _check_fraction("warmup_fraction", self.warmup_fraction)
        _check_fraction("decay_fraction", self.decay_fraction)
        if self.end_lr_ratio < 0.0:
            raise ValueError("end_lr_ratio must be non-negative.")
        if self.power <= 0.0:
            raise ValueError("power must be positive.")
        _validate_shape("warmup_shape", self.warmup_shape)
        _validate_shape("decay_shape", self.decay_shape)
        if self.warmup_power <= 0.0:
            raise ValueError("warmup_power must be positive.")
        if self.decay_power <= 0.0:
            raise ValueError("decay_power must be positive.")
        if self.exponential_rate == 0.0:
            raise ValueError("exponential_rate must be nonzero.")
        if (
            not isinstance(self.steps_per_interval, int)
            or isinstance(self.steps_per_interval, bool)
            or self.steps_per_interval < 1
        ):
            raise ValueError("steps_per_interval must be a positive integer.")
        if self.after_end not in ("clamp", "cycle"):
            raise ValueError(
                f"after_end must be 'clamp' or 'cycle'; got {self.after_end!r}."
            )
        if self.kind != "cosine_annealing":
            if self.t_max is not None:
                raise ValueError("t_max applies only to kind='cosine_annealing'.")
            if self.after_end != "clamp":
                raise ValueError(
                    "after_end='cycle' applies only to kind='cosine_annealing'."
                )
        if self.t_max is not None and self.t_max <= 0:
            raise ValueError("t_max must be positive when provided.")

    @property
    def total_updates(self) -> int | None:
        """Run length in schedule-clock counts: ``total_steps`` intervals."""

        if self.total_steps is None:
            return None
        return self.total_steps * self.steps_per_interval

    def resolved(self, total_steps: int | None = None) -> ScheduleConfig:
        """Return a copy with ``total_steps`` (in intervals) filled in if supplied."""

        resolved_total = self.total_steps if total_steps is None else total_steps
        return replace(self, total_steps=resolved_total)

    @classmethod
    def warmup_cosine_from_epochs(
        cls,
        *,
        num_epochs: int,
        num_batches: int,
        warmup_epochs: float,
        end_lr_ratio: float = 0.01,
        step_counter: StepCounter = "optimizer",
    ) -> ScheduleConfig:
        """Build a warmup-cosine schedule from epoch and batch counts."""

        if num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")
        if num_batches <= 0:
            raise ValueError("num_batches must be positive.")
        warmup_epoch_count = float(warmup_epochs)
        if not math.isfinite(warmup_epoch_count) or warmup_epoch_count < 0.0:
            raise ValueError("warmup_epochs must be finite and non-negative.")
        return cls(
            kind="warmup_cosine",
            total_steps=int(num_epochs * num_batches),
            warmup_steps=int(warmup_epoch_count * num_batches),
            end_lr_ratio=end_lr_ratio,
            step_counter=step_counter,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": self.kind,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "warmup_fraction": self.warmup_fraction,
            "decay_steps": self.decay_steps,
            "decay_fraction": self.decay_fraction,
            "end_lr_ratio": self.end_lr_ratio,
            "power": self.power,
            "step_counter": self.step_counter,
            "warmup_shape": self.warmup_shape,
            "decay_shape": self.decay_shape,
            "warmup_power": self.warmup_power,
            "decay_power": self.decay_power,
            "exponential_rate": self.exponential_rate,
            "steps_per_interval": self.steps_per_interval,
            "t_max": self.t_max,
            "after_end": self.after_end,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScheduleConfig:
        return cls(
            kind=data.get("kind", "warmup_cosine"),
            total_steps=data.get("total_steps"),
            warmup_steps=data.get("warmup_steps"),
            warmup_fraction=data.get("warmup_fraction", 0.05),
            decay_steps=data.get("decay_steps"),
            decay_fraction=data.get("decay_fraction", 0.10),
            end_lr_ratio=data.get("end_lr_ratio", 0.01),
            power=data.get("power", 1.0),
            step_counter=data.get("step_counter", "optimizer"),
            warmup_shape=data.get("warmup_shape", "linear"),
            decay_shape=data.get("decay_shape", "linear"),
            warmup_power=data.get("warmup_power", 1.0),
            decay_power=data.get("decay_power", 1.0),
            exponential_rate=data.get("exponential_rate", 5.0),
            steps_per_interval=data.get("steps_per_interval", 1),
            t_max=data.get("t_max"),
            after_end=data.get("after_end", "clamp"),
        )


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimizer-family defaults before plan group multipliers are applied."""

    name: OptimizerName = "adamw"
    base_lr: float = 5e-4
    weight_decay: float = 0.05
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-6
    eps_root: float = 0.0
    nesterov: bool = False
    use_magma: bool = False
    magma_p: float = 0.5
    magma_tau: float = 2.0
    lora_b_lr_ratio: float | None = None
    caution: bool = False

    def __post_init__(self) -> None:
        _check_positive_finite("base_lr", self.base_lr)
        _check_nonnegative_finite("weight_decay", self.weight_decay)
        if not 0.0 <= self.b1 < 1.0:
            raise ValueError("b1 must satisfy 0 <= b1 < 1.")
        if not 0.0 <= self.b2 < 1.0:
            raise ValueError("b2 must satisfy 0 <= b2 < 1.")
        _check_nonnegative_finite("eps", self.eps)
        _check_nonnegative_finite("eps_root", self.eps_root)
        validate_magma_args(self.magma_p, self.magma_tau)
        if self.lora_b_lr_ratio is not None:
            _check_positive_finite("lora_b_lr_ratio", self.lora_b_lr_ratio)
        if type(self.caution) is not bool:
            raise TypeError(
                f"caution must be a bool, got {type(self.caution).__name__}."
            )
        if self.caution and self.use_magma:
            raise ValueError("caution=True cannot be combined with use_magma=True.")
        if self.caution and self.name not in ("adamw", "adamw8"):
            hint = (
                " Use SOAPConfig(caution=True) for cautious SOAP."
                if self.name == "soap"
                else ""
            )
            raise ValueError(
                "OptimizerConfig(caution=True) is only supported for name='adamw' "
                f"or name='adamw8', got {self.name!r}.{hint}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "base_lr": self.base_lr,
            "weight_decay": self.weight_decay,
            "b1": self.b1,
            "b2": self.b2,
            "eps": self.eps,
            "eps_root": self.eps_root,
            "nesterov": self.nesterov,
            "use_magma": self.use_magma,
            "magma_p": self.magma_p,
            "magma_tau": self.magma_tau,
            "lora_b_lr_ratio": self.lora_b_lr_ratio,
            "caution": self.caution,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OptimizerConfig:
        return cls(
            name=data.get("name", "adamw"),
            base_lr=data.get("base_lr", 5e-4),
            weight_decay=data.get("weight_decay", 0.05),
            b1=data.get("b1", 0.9),
            b2=data.get("b2", 0.999),
            eps=data.get("eps", 1e-6),
            eps_root=data.get("eps_root", 0.0),
            nesterov=data.get("nesterov", False),
            use_magma=data.get("use_magma", False),
            magma_p=data.get("magma_p", 0.5),
            magma_tau=data.get("magma_tau", 2.0),
            lora_b_lr_ratio=data.get("lora_b_lr_ratio"),
            caution=data.get("caution", False),
        )


@dataclass(frozen=True)
class GradientPolicy:
    """Gradient preprocessing and finite-value behavior.

    ``nonfinite="skip"`` wraps the optimizer in a guard: a nonfinite gradient
    or update yields zero updates and leaves the optimizer state unchanged.
    ``nonfinite="none"`` compiles no guard, so ``bundle.update`` and the steps
    that add no finite check of their own (``make_update_step``,
    ``make_plan_update_step``, ``make_master_update_step``) write a nonfinite
    update into the parameters; stopping on a nonfinite loss is then up to the
    training loop. The loss-scaled steps and ``make_train_step``
    reject nonfinite gradients themselves under either setting.
    ``nonfinite="raise"`` is rejected at compile time.

    ``max_consecutive_nonfinite`` is a diagnostic threshold. Under ``"skip"``,
    every nonfinite update is rejected regardless of the threshold.
    """

    clip_global_norm: float | None = 1.0
    nonfinite: NonFinitePolicy = "skip"
    max_consecutive_nonfinite: int = 1
    axis_name: AxisName | None = None
    partition_axis_names: AxisName | None = None
    replicated_axis_names: AxisName | None = None

    def __post_init__(self) -> None:
        if self.clip_global_norm is not None:
            _check_positive_finite("clip_global_norm", self.clip_global_norm)
        if self.max_consecutive_nonfinite <= 0:
            raise ValueError("max_consecutive_nonfinite must be positive.")
        self.resolve_partition_axes()  # Validate the partition and replica axes at construction.

    def resolve_partition_axes(self) -> AxisName | None:
        """Parameter shard axes for global norms, finite votes and rounding keys."""
        return resolve_partition_norm_axis_name(
            axis_name=self.axis_name,
            partition_axis_names=self.partition_axis_names,
            replicated_axis_names=self.replicated_axis_names,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "clip_global_norm": self.clip_global_norm,
            "nonfinite": self.nonfinite,
            "max_consecutive_nonfinite": self.max_consecutive_nonfinite,
            "axis_name": self.axis_name,
            "partition_axis_names": self.partition_axis_names,
            "replicated_axis_names": self.replicated_axis_names,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GradientPolicy:
        return cls(
            clip_global_norm=data.get("clip_global_norm", 1.0),
            nonfinite=data.get("nonfinite", "skip"),
            max_consecutive_nonfinite=data.get("max_consecutive_nonfinite", 1),
            axis_name=data.get("axis_name"),
            partition_axis_names=data.get("partition_axis_names"),
            replicated_axis_names=data.get("replicated_axis_names"),
        )


@dataclass(frozen=True)
class AccumulationConfig:
    """Microbatch accumulation settings.

    A positive flora_rank enables a fresh one-sided FP32 Gaussian sketch per
    window for eligible matrices. flora_min_dim sets the shortest eligible
    axis. flora_seed makes projected updates reproducible across checkpoints.
    """

    steps: int = 1
    normalization: Normalization = "examples"
    remainder: Literal["error", "drop", "apply_with_true_normalizer"] = "error"
    accumulate_dtype: Any = jnp.float32
    reduce_after_accumulation: bool = True
    finite_policy: Literal["discard_window", "error"] = "discard_window"

    flora_rank: int | None = None
    flora_min_dim: int = 128
    flora_seed: int = 0

    def __post_init__(self) -> None:
        if self.flora_rank is not None:
            if (
                type(self.flora_rank) is not int
                or self.flora_rank < 1
                or self.steps < 2
            ):
                raise ValueError(
                    "Flora requires a positive integer rank and at least two accumulation steps."
                )
            if (
                type(self.flora_min_dim) is not int
                or self.flora_min_dim < 1
                or _canonical_dtype(self.accumulate_dtype) != jnp.float32
            ):
                raise ValueError(
                    "Flora requires a positive minimum dimension and FP32 accumulation."
                )
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, Integral)
            or self.steps <= 0
        ):
            raise ValueError("steps must be a positive integer.")
        if self.normalization not in (
            "examples",
            "tokens",
            "pairs",
            "pixels",
            "custom",
            "none",
        ):
            raise ValueError(
                f"Unknown accumulation normalization {self.normalization!r}."
            )
        if self.remainder != "error":
            raise NotImplementedError(
                "AccumulationConfig.remainder supports only 'error'; "
                f"got {self.remainder!r}."
            )
        if self.reduce_after_accumulation is not True:
            raise NotImplementedError(
                "AccumulationConfig.reduce_after_accumulation supports only True; "
                f"got {self.reduce_after_accumulation!r}."
            )
        if self.finite_policy != "discard_window":
            raise NotImplementedError(
                "AccumulationConfig.finite_policy supports only 'discard_window'; "
                f"got {self.finite_policy!r}."
            )
        if not jnp.issubdtype(_canonical_dtype(self.accumulate_dtype), jnp.floating):
            raise ValueError("accumulate_dtype must be a real floating dtype.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "steps": self.steps,
            "normalization": self.normalization,
            "remainder": self.remainder,
            "accumulate_dtype": _dtype_name(self.accumulate_dtype),
            "reduce_after_accumulation": self.reduce_after_accumulation,
            "finite_policy": self.finite_policy,
            **(
                {
                    "flora_rank": self.flora_rank,
                    "flora_min_dim": self.flora_min_dim,
                    "flora_seed": self.flora_seed,
                }
                if self.flora_rank is not None
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AccumulationConfig:
        return cls(
            steps=data.get("steps", 1),
            flora_rank=data.get("flora_rank"),
            flora_min_dim=data.get("flora_min_dim", 128),
            flora_seed=data.get("flora_seed", 0),
            normalization=data.get("normalization", "examples"),
            remainder=data.get("remainder", "error"),
            accumulate_dtype=_dtype_from_name(data.get("accumulate_dtype", "float32")),
            reduce_after_accumulation=data.get("reduce_after_accumulation", True),
            finite_policy=data.get("finite_policy", "discard_window"),
        )


@dataclass(frozen=True)
class PrecisionConfig:
    """Mixed-precision policy for trainable parameters, gradients, and state.

    ``master_params`` keeps the optimization parameters in
    ``master_param_dtype`` and casts them back to each visible leaf's dtype with
    round-to-nearest. ``"auto"`` creates masters when any trainable leaf is
    BF16 or FP16. A master leaf never has less precision than its visible leaf,
    and complex leaves keep complex masters.

    ``parameter_rounding`` controls how master-free parameter storage receives
    updates. ``"stochastic"`` adds each update in float32 and stochastically
    rounds BF16 leaves back to BF16, drawing keys from the step's
    ``RNGStreams.stochastic_rounding`` stream. It requires
    ``master_params="never"`` or a BF16 split master.

    ``expected_model_compute_dtype`` is recorded metadata: Auxinax never casts
    the model. ``accumulation_dtype`` must match
    ``AccumulationConfig.accumulate_dtype``, which controls gradient
    accumulation. ``preconditioner_dtype`` applies to ``kron_adam`` only.
    Dynamic loss scaling stays within ``[min_loss_scale, max_loss_scale]``.
    """

    expected_model_compute_dtype: Any | None = None
    gradient_dtype: Any = jnp.float32
    accumulation_dtype: Any = jnp.float32
    master_params: Literal["auto", "always", "never", "split"] = "auto"
    master_param_dtype: Any = jnp.float32
    moment_dtype: Any = jnp.float32
    preconditioner_dtype: Any = jnp.float32
    update_compute_dtype: Any = jnp.float32
    cast_back: Literal["nearest", "stochastic"] = "nearest"
    loss_scale: Literal["none", "static", "dynamic"] = "none"
    static_loss_scale: float = 2**15
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000
    parameter_rounding: ParameterRounding = "nearest"
    min_loss_scale: float = 1.0
    max_loss_scale: float = 2.0**24

    def __post_init__(self) -> None:
        if self.expected_model_compute_dtype is not None:
            _canonical_dtype(self.expected_model_compute_dtype)
        for name in (
            "gradient_dtype",
            "accumulation_dtype",
            "master_param_dtype",
            "moment_dtype",
            "preconditioner_dtype",
        ):
            if not jnp.issubdtype(_canonical_dtype(getattr(self, name)), jnp.inexact):
                raise ValueError(f"PrecisionConfig.{name} must be a floating dtype.")
        if _canonical_dtype(self.update_compute_dtype) != jnp.dtype(jnp.float32):
            raise NotImplementedError(
                "PrecisionConfig.update_compute_dtype supports only 'float32'; "
                f"got {_dtype_name(self.update_compute_dtype)!r}. Auxinax "
                "optimizers compute updates in float32."
            )
        if self.master_params not in {"auto", "always", "never", "split"}:
            raise ValueError(
                "PrecisionConfig.master_params must be 'auto', 'always', 'never', "
                f"or 'split'; got {self.master_params!r}."
            )
        if self.master_params == "split" and _canonical_dtype(
            self.master_param_dtype
        ) != jnp.dtype(jnp.float32):
            raise ValueError(
                "PrecisionConfig.master_params='split' requires "
                "master_param_dtype='float32'."
            )
        if (
            self.master_params not in {"never", "split"}
            and _canonical_dtype(self.master_param_dtype).itemsize < 4
        ):
            raise ValueError(
                "PrecisionConfig.master_param_dtype must have at least float32 "
                "precision; low-precision masters lose the small updates they "
                "exist to keep."
            )
        if self.cast_back != "nearest":
            raise NotImplementedError(
                "PrecisionConfig.cast_back supports only 'nearest'; "
                f"got {self.cast_back!r}. For stochastic BF16 parameter storage, "
                "use parameter_rounding='stochastic' with master_params='never' "
                "or master_params='split'."
            )
        if self.parameter_rounding not in {"nearest", "stochastic"}:
            raise ValueError(
                "PrecisionConfig.parameter_rounding must be 'nearest' or "
                f"'stochastic'; got {self.parameter_rounding!r}."
            )
        if self.parameter_rounding == "stochastic" and self.master_params not in {
            "never",
            "split",
        }:
            raise ValueError(
                "parameter_rounding='stochastic' requires master_params='never' "
                "or master_params='split'. FP32 masters already keep small updates."
            )
        if self.loss_scale not in {"none", "static", "dynamic"}:
            raise ValueError(
                "PrecisionConfig.loss_scale must be 'none', 'static', or "
                f"'dynamic'; got {self.loss_scale!r}."
            )
        _check_positive_finite("static_loss_scale", self.static_loss_scale)
        _check_positive_finite("min_loss_scale", self.min_loss_scale)
        _check_positive_finite("max_loss_scale", self.max_loss_scale)
        if not math.isfinite(self.growth_factor) or self.growth_factor <= 1.0:
            raise ValueError("growth_factor must be finite and > 1.")
        if not 0.0 < self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must satisfy 0 < value < 1.")
        if self.growth_interval <= 0:
            raise ValueError("growth_interval must be positive.")
        if self.min_loss_scale > self.max_loss_scale:
            raise ValueError("min_loss_scale cannot exceed max_loss_scale.")
        if self.loss_scale == "dynamic" and not (
            self.min_loss_scale <= self.static_loss_scale <= self.max_loss_scale
        ):
            raise ValueError(
                "dynamic loss scaling requires min_loss_scale <= "
                "static_loss_scale <= max_loss_scale."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "expected_model_compute_dtype": None
            if self.expected_model_compute_dtype is None
            else _dtype_name(self.expected_model_compute_dtype),
            "gradient_dtype": _dtype_name(self.gradient_dtype),
            "accumulation_dtype": _dtype_name(self.accumulation_dtype),
            "master_params": self.master_params,
            "master_param_dtype": _dtype_name(self.master_param_dtype),
            "moment_dtype": _dtype_name(self.moment_dtype),
            "preconditioner_dtype": _dtype_name(self.preconditioner_dtype),
            "update_compute_dtype": _dtype_name(self.update_compute_dtype),
            "cast_back": self.cast_back,
            "loss_scale": self.loss_scale,
            "static_loss_scale": self.static_loss_scale,
            "growth_factor": self.growth_factor,
            "backoff_factor": self.backoff_factor,
            "growth_interval": self.growth_interval,
            "parameter_rounding": self.parameter_rounding,
            "min_loss_scale": self.min_loss_scale,
            "max_loss_scale": self.max_loss_scale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrecisionConfig:
        expected = data.get("expected_model_compute_dtype")
        return cls(
            expected_model_compute_dtype=None
            if expected is None
            else _dtype_from_name(expected),
            gradient_dtype=_dtype_from_name(data.get("gradient_dtype", "float32")),
            accumulation_dtype=_dtype_from_name(
                data.get("accumulation_dtype", "float32")
            ),
            master_params=data.get("master_params", "auto"),
            master_param_dtype=_dtype_from_name(
                data.get("master_param_dtype", "float32")
            ),
            moment_dtype=_dtype_from_name(data.get("moment_dtype", "float32")),
            preconditioner_dtype=_dtype_from_name(
                data.get("preconditioner_dtype", "float32")
            ),
            update_compute_dtype=_dtype_from_name(
                data.get("update_compute_dtype", "float32")
            ),
            cast_back=data.get("cast_back", "nearest"),
            loss_scale=data.get("loss_scale", "none"),
            static_loss_scale=data.get("static_loss_scale", 2**15),
            growth_factor=data.get("growth_factor", 2.0),
            backoff_factor=data.get("backoff_factor", 0.5),
            growth_interval=data.get("growth_interval", 2000),
            parameter_rounding=data.get("parameter_rounding", "nearest"),
            min_loss_scale=data.get("min_loss_scale", 1.0),
            max_loss_scale=data.get("max_loss_scale", 2.0**24),
        )


_DEFAULT_KEEP_FP32_TAGS: tuple[str, ...] = (
    "bias",
    "norm",
    "embed",
    "embedding",
    "prompt",
    "ia3",
    "scale_shift",
)


_CODEC_SHORTHANDS: dict[StateCodecShorthand, Callable[[], StateCodec]] = {
    "companded": CompandedCodec,
    "split": SplitCodec,
    "blockwise": Blockwise8Codec,
}


def _resolve_codec(codec: Any) -> StateCodec:
    if isinstance(codec, StateCodec):
        return codec
    if isinstance(codec, str) and codec in _CODEC_SHORTHANDS:
        return _CODEC_SHORTHANDS[cast(StateCodecShorthand, codec)]()
    raise ValueError(
        "StateQuantizationConfig.codec must be a StateCodec instance or one of "
        f"'companded', 'split', or 'blockwise'; got {codec!r}."
    )


def _codec_from_manifest(raw: Any) -> StateCodec | StateCodecShorthand:
    if isinstance(raw, StateCodec):
        return raw
    if isinstance(raw, str):
        if raw in _CODEC_SHORTHANDS:
            return cast(StateCodecShorthand, raw)
        if raw == "blockwise8":
            return Blockwise8Codec()
        return _resolve_codec(raw)
    if isinstance(raw, Mapping):
        codec_id = raw.get("codec_id")
        if codec_id == "companded":
            fb = raw.get("fallback_dtype")
            return CompandedCodec(
                group_size=raw.get("group_size", 32),
                scale_dtype=_dtype_from_name(raw.get("scale_dtype", "bfloat16")),
                min_size=raw.get("min_size", 4096),
                fallback_dtype=None if fb is None else _dtype_from_name(fb),
                forbidden_axes=tuple(raw.get("forbidden_axes", ())),
            )
        if codec_id == "split":
            fb = raw.get("fallback_dtype")
            return SplitCodec(
                stochastic_rounding=bool(raw.get("stochastic_rounding", False)),
                min_size=raw.get("min_size", 0),
                fallback_dtype=None if fb is None else _dtype_from_name(fb),
            )
        if codec_id == "blockwise8":
            fb = raw.get("fallback_dtype")
            return Blockwise8Codec(
                block_size=raw.get("block_size", 2048),
                min_size=raw.get("min_size", 4096),
                scale_dtype=_dtype_from_name(raw.get("scale_dtype", "float32")),
                fallback_dtype=None if fb is None else _dtype_from_name(fb),
                stochastic_rounding=bool(raw.get("stochastic_rounding", False)),
                quantizer=raw.get("quantizer", "dynamic"),
            )
        if codec_id == "paired":
            if "mu" not in raw or "nu" not in raw:
                raise ValueError(
                    "PairedStateCodec manifest descriptor requires both 'mu' and 'nu'."
                )
            return PairedStateCodec(
                mu=_resolve_codec(_codec_from_manifest(raw["mu"])),
                nu=_resolve_codec(_codec_from_manifest(raw["nu"])),
            )
        if codec_id == "lignax_qspec":
            raise ValueError(
                "Cannot deserialize codec_id='lignax_qspec' via "
                "StateQuantizationConfig.from_dict(); reconstruct "
                "LignaxQSpecCodec(QSpec.from_dict(...)) explicitly and pass it "
                "to StateQuantizationConfig(codec=...)."
            )
        raise ValueError(
            f"Unsupported codec_id {codec_id!r} in StateQuantizationConfig.from_dict(); "
            "instantiate the custom StateCodec directly and pass it to "
            "StateQuantizationConfig(codec=...)."
        )
    raise TypeError(
        "StateQuantizationConfig.codec must be a StateCodec, shorthand string, "
        f"or codec descriptor mapping; got {type(raw).__name__}."
    )


@dataclass(frozen=True)
class StateQuantizationConfig:
    """Codec-first low-precision storage policy for optimizer moments."""

    enabled: bool = False
    codec: StateCodec | StateCodecShorthand = "companded"
    keep_fp32_tags: tuple[str, ...] = _DEFAULT_KEEP_FP32_TAGS

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError(
                "StateQuantizationConfig.enabled must be a bool, "
                f"got {type(self.enabled).__name__}."
            )
        self.resolved_codec()
        object.__setattr__(
            self, "keep_fp32_tags", tuple(str(tag) for tag in self.keep_fp32_tags)
        )

    def resolved_codec(self) -> StateCodec:
        """Resolve shorthand names or return the supplied ``StateCodec``."""
        return _resolve_codec(self.codec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "enabled": self.enabled,
            "codec": self.resolved_codec().to_dict(),
            "keep_fp32_tags": list(self.keep_fp32_tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateQuantizationConfig:
        raw_codec = data.get("codec", "companded")
        return cls(
            enabled=bool(data.get("enabled", False)),
            codec=_codec_from_manifest(raw_codec),
            keep_fp32_tags=tuple(data.get("keep_fp32_tags", _DEFAULT_KEEP_FP32_TAGS)),
        )


@dataclass(frozen=True)
class GroupRule:
    """Auxinax-side override for groups emitted by a training plan.

    ``weight_decay`` and ``weight_decay_value`` apply only to groups the plan
    decays; groups the plan marks as no-decay stay undecayed. Set ``required``
    when a missing matching group should reject compilation.
    """

    label: str | None = None
    label_prefix: str | None = None
    role: str | None = None
    tag: str | None = None
    min_depth: int | None = None
    max_depth: int | None = None
    lr_multiplier: float = 1.0
    weight_decay: bool | None = None
    weight_decay_value: float | None = None
    optimizer: OptimizerName | None = None
    priority: int = 0
    name: str = ""
    required: bool = False
    freeze_after_steps: int | None = None
    freeze_after_fraction: float | None = None
    terms_any: tuple[str, ...] = ()
    forbidden: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.lr_multiplier, bool)
            or not isinstance(self.lr_multiplier, Real)
            or not math.isfinite(float(self.lr_multiplier))
            or float(self.lr_multiplier) <= 0.0
        ):
            raise ValueError("lr_multiplier must be a finite positive real.")
        if not isinstance(self.terms_any, tuple):
            raise TypeError(
                "terms_any must be a tuple of strings, got "
                f"{type(self.terms_any).__name__}."
            )
        for term in self.terms_any:
            if not isinstance(term, str) or not term.strip():
                raise ValueError(
                    "terms_any elements must be non-empty, non-whitespace strings."
                )
        if self.terms_any and (self.role is not None or self.tag is not None):
            raise ValueError("terms_any is mutually exclusive with role and tag.")
        if type(self.forbidden) is not bool:
            raise TypeError(
                f"forbidden must be a bool, got {type(self.forbidden).__name__}."
            )
        if self.forbidden:
            if self.required:
                raise ValueError("forbidden and required are mutually exclusive.")
            if (
                float(self.lr_multiplier) != 1.0
                or self.weight_decay is not None
                or self.weight_decay_value is not None
                or self.optimizer is not None
                or self.freeze_after_steps is not None
                or self.freeze_after_fraction is not None
            ):
                raise ValueError(
                    "forbidden GroupRule cannot set modifier fields "
                    "(lr_multiplier, weight_decay, weight_decay_value, optimizer, "
                    "freeze_after_steps, freeze_after_fraction)."
                )
        if self.weight_decay is not None and self.weight_decay_value is not None:
            raise ValueError(
                "weight_decay and weight_decay_value are mutually exclusive."
            )
        if self.weight_decay_value is not None:
            weight_decay_value = float(self.weight_decay_value)
            if not math.isfinite(weight_decay_value):
                raise ValueError("weight_decay_value must be finite.")
            if weight_decay_value < 0.0:
                raise ValueError("weight_decay_value must be non-negative.")
        if (
            self.min_depth is not None
            and self.max_depth is not None
            and self.min_depth > self.max_depth
        ):
            raise ValueError("min_depth cannot exceed max_depth.")
        if (
            self.freeze_after_steps is not None
            and self.freeze_after_fraction is not None
        ):
            raise ValueError(
                "freeze_after_steps and freeze_after_fraction are mutually exclusive."
            )
        if self.freeze_after_steps is not None and (
            isinstance(self.freeze_after_steps, bool)
            or not isinstance(self.freeze_after_steps, Integral)
            or int(self.freeze_after_steps) < 0
        ):
            raise ValueError("freeze_after_steps must be a non-negative integer.")
        if self.freeze_after_fraction is not None and (
            isinstance(self.freeze_after_fraction, bool)
            or not isinstance(self.freeze_after_fraction, Real)
            or not math.isfinite(float(self.freeze_after_fraction))
            or not 0.0 <= float(self.freeze_after_fraction) <= 1.0
        ):
            raise ValueError(
                "freeze_after_fraction must be a finite real in [0.0, 1.0]."
            )


@dataclass(frozen=True)
class EMAConfig:
    """Configuration for maintaining an exponential moving average of params."""

    enabled: bool = False
    decay: float = 0.9999
    update_every: int = 1
    start_step: int = 0
    source_view: AveragingSourceView | None = None
    debias: bool = False
    state_dtype: Any = jnp.float32
    include_tags: tuple[str, ...] = ()
    exclude_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("EMA decay must satisfy 0 <= decay < 1.")
        if self.update_every <= 0:
            raise ValueError("EMA update_every must be positive.")
        if self.start_step < 0:
            raise ValueError("EMA start_step must be non-negative.")
        if self.source_view not in {None, "optimizer", "schedule_free_eval"}:
            raise ValueError(
                "EMA source_view must be 'optimizer' or 'schedule_free_eval'."
            )
        if not jnp.issubdtype(_canonical_dtype(self.state_dtype), jnp.inexact):
            raise ValueError("EMA state_dtype must be a floating dtype.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "enabled": self.enabled,
            "decay": self.decay,
            "update_every": self.update_every,
            "start_step": self.start_step,
            "source_view": self.source_view,
            "debias": self.debias,
            "state_dtype": _dtype_name(self.state_dtype),
            "include_tags": self.include_tags,
            "exclude_tags": self.exclude_tags,
        }


@dataclass(frozen=True)
class SWAConfig:
    """Configuration for stochastic weight averaging over applied updates."""

    enabled: bool = False
    start_step: int | None = None
    start_fraction: float = 0.75
    frequency: int = 1
    averaging: Literal["uniform"] = "uniform"
    source_view: AveragingSourceView | None = None
    state_dtype: Any = jnp.float32

    def __post_init__(self) -> None:
        if self.start_step is not None and self.start_step < 0:
            raise ValueError("SWA start_step must be non-negative when provided.")
        _check_fraction("start_fraction", self.start_fraction)
        if self.frequency <= 0:
            raise ValueError("SWA frequency must be positive.")
        if self.averaging != "uniform":
            raise ValueError("SWA averaging currently supports only 'uniform'.")
        if self.source_view not in {None, "optimizer", "schedule_free_eval"}:
            raise ValueError(
                "SWA source_view must be 'optimizer' or 'schedule_free_eval'."
            )
        if not jnp.issubdtype(_canonical_dtype(self.state_dtype), jnp.inexact):
            raise ValueError("SWA state_dtype must be a floating dtype.")

    def resolved_start_step(self, total_steps: int | None) -> int:
        if self.start_step is not None:
            return self.start_step
        if total_steps is None:
            return 0
        return int(total_steps * self.start_fraction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "enabled": self.enabled,
            "start_step": self.start_step,
            "start_fraction": self.start_fraction,
            "frequency": self.frequency,
            "averaging": self.averaging,
            "source_view": self.source_view,
            "state_dtype": _dtype_name(self.state_dtype),
        }


@dataclass(frozen=True)
class SAMConfig:
    """Configuration for a plain sharpness-aware minimization two-pass step."""

    rho: float = 0.05
    norm: SAMNorm = "global_l2"
    eps: float = 1e-12
    perturb_bias: bool = True
    perturb_norm: bool = True
    perturb_quant_params: bool = False
    axis_name: AxisName | None = None
    partition_axis_names: AxisName | None = None
    replicated_axis_names: AxisName | None = None

    def __post_init__(self) -> None:
        _check_positive_finite("SAM rho", self.rho)
        if self.norm != "global_l2":
            raise ValueError("SAM currently supports only norm='global_l2'.")
        _check_positive_finite("SAM eps", self.eps)
        resolve_partition_norm_axis_name(
            axis_name=self.axis_name,
            partition_axis_names=self.partition_axis_names,
            replicated_axis_names=self.replicated_axis_names,
        )

    @property
    def adaptive(self) -> Literal[False]:
        """Plain SAM is never adaptive; use ASAMConfig for adaptive SAM."""

        return False

    @property
    def eta(self) -> float:
        """Plain SAM has no ASAM eta term."""

        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "rho": self.rho,
            "norm": self.norm,
            "eps": self.eps,
            "perturb_bias": self.perturb_bias,
            "perturb_norm": self.perturb_norm,
            "perturb_quant_params": self.perturb_quant_params,
            "axis_name": self.axis_name,
            "partition_axis_names": self.partition_axis_names,
            "replicated_axis_names": self.replicated_axis_names,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SAMConfig:
        return cls(
            rho=data.get("rho", 0.05),
            norm=data.get("norm", "global_l2"),
            eps=data.get("eps", 1e-12),
            perturb_bias=data.get("perturb_bias", True),
            perturb_norm=data.get("perturb_norm", True),
            perturb_quant_params=data.get("perturb_quant_params", False),
            axis_name=data.get("axis_name"),
            partition_axis_names=data.get("partition_axis_names"),
            replicated_axis_names=data.get("replicated_axis_names"),
        )


@dataclass(frozen=True)
class ASAMConfig:
    """Configuration for adaptive sharpness-aware minimization."""

    rho: float = 0.5
    eta: float = 0.01
    norm: SAMNorm = "global_l2"
    eps: float = 1e-12
    perturb_bias: bool = False
    perturb_norm: bool = False
    perturb_quant_params: bool = False
    axis_name: AxisName | None = None
    partition_axis_names: AxisName | None = None
    replicated_axis_names: AxisName | None = None

    def __post_init__(self) -> None:
        _check_positive_finite("ASAM rho", self.rho)
        _check_nonnegative_finite("ASAM eta", self.eta)
        if self.norm != "global_l2":
            raise ValueError("ASAM currently supports only norm='global_l2'.")
        _check_positive_finite("ASAM eps", self.eps)
        resolve_partition_norm_axis_name(
            axis_name=self.axis_name,
            partition_axis_names=self.partition_axis_names,
            replicated_axis_names=self.replicated_axis_names,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "rho": self.rho,
            "eta": self.eta,
            "norm": self.norm,
            "eps": self.eps,
            "perturb_bias": self.perturb_bias,
            "perturb_norm": self.perturb_norm,
            "perturb_quant_params": self.perturb_quant_params,
            "axis_name": self.axis_name,
            "partition_axis_names": self.partition_axis_names,
            "replicated_axis_names": self.replicated_axis_names,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ASAMConfig:
        return cls(
            rho=data.get("rho", 0.5),
            eta=data.get("eta", 0.01),
            norm=data.get("norm", "global_l2"),
            eps=data.get("eps", 1e-12),
            perturb_bias=data.get("perturb_bias", False),
            perturb_norm=data.get("perturb_norm", False),
            perturb_quant_params=data.get("perturb_quant_params", False),
            axis_name=data.get("axis_name"),
            partition_axis_names=data.get("partition_axis_names"),
            replicated_axis_names=data.get("replicated_axis_names"),
        )


@dataclass(frozen=True)
class AdaLoRAControllerConfig:
    """Configuration for fixed-shape AdaLoRA rank-budget scheduling."""

    initial_budget: int | None = None
    target_budget: int = 8
    t_init: int = 0
    t_final: int = 0
    allocation_interval: int = 1
    min_rank: int = 0
    beta_sensitivity: float = 0.85
    beta_uncertainty: float = 0.85
    orthogonal_reg_weight: float = 0.5
    score_eps: float = 1e-8
    final_support_frozen: bool = True
    tie_break: Literal["logical_id"] = "logical_id"

    def __post_init__(self) -> None:
        if self.initial_budget is not None and self.initial_budget < 1:
            raise ValueError("AdaLoRA initial_budget must be positive.")
        if self.target_budget < 1:
            raise ValueError("AdaLoRA target_budget must be positive.")
        if self.t_init < 0 or self.t_final < 0:
            raise ValueError("AdaLoRA t_init and t_final must be non-negative.")
        if self.allocation_interval < 1:
            raise ValueError("AdaLoRA allocation_interval must be positive.")
        if self.min_rank < 0:
            raise ValueError("AdaLoRA min_rank must be non-negative.")
        if not 0.0 <= self.beta_sensitivity < 1.0:
            raise ValueError("AdaLoRA beta_sensitivity must satisfy 0 <= beta < 1.")
        if not 0.0 <= self.beta_uncertainty < 1.0:
            raise ValueError("AdaLoRA beta_uncertainty must satisfy 0 <= beta < 1.")
        if self.orthogonal_reg_weight < 0.0:
            raise ValueError("AdaLoRA orthogonal_reg_weight must be non-negative.")
        if self.score_eps <= 0.0:
            raise ValueError("AdaLoRA score_eps must be positive.")

    def resolved_interval(self, total_steps: int) -> int:
        del total_steps
        return self.allocation_interval

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "initial_budget": self.initial_budget,
            "target_budget": self.target_budget,
            "t_init": self.t_init,
            "t_final": self.t_final,
            "allocation_interval": self.allocation_interval,
            "min_rank": self.min_rank,
            "beta_sensitivity": self.beta_sensitivity,
            "beta_uncertainty": self.beta_uncertainty,
            "orthogonal_reg_weight": self.orthogonal_reg_weight,
            "score_eps": self.score_eps,
            "final_support_frozen": self.final_support_frozen,
            "tie_break": self.tie_break,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdaLoRAControllerConfig:
        return cls(
            initial_budget=data.get("initial_budget"),
            target_budget=data.get("target_budget", 8),
            t_init=data.get("t_init", 0),
            t_final=data.get("t_final", 0),
            allocation_interval=data.get("allocation_interval", 1),
            min_rank=data.get("min_rank", 0),
            beta_sensitivity=data.get("beta_sensitivity", 0.85),
            beta_uncertainty=data.get("beta_uncertainty", 0.85),
            orthogonal_reg_weight=data.get("orthogonal_reg_weight", 0.5),
            score_eps=data.get("score_eps", 1e-8),
            final_support_frozen=data.get("final_support_frozen", True),
            tie_break=data.get("tie_break", "logical_id"),
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LossBundle:
    """Summed loss contract for exact accumulation."""

    loss_sum: Any
    normalizer: Any
    metrics_sums: Mapping[str, Any]
    metric_normalizers: Mapping[str, Any]
    new_model_state: Any | None
    aux_sums: Mapping[str, Any] = field(default_factory=dict)
    aux_normalizers: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoRAPlusConfig:
    """LoRA+ learning-rate ratio policy."""

    ratio_B_over_A: float = 16.0
    anchor: Literal["A", "B", "geometric_mean"] = "A"
    weight_decay_A: float = 0.0
    weight_decay_B: float = 0.0

    def __post_init__(self):
        if (
            not math.isfinite(self.ratio_B_over_A)
            or self.ratio_B_over_A <= 0
            or self.anchor not in ("A", "B", "geometric_mean")
        ):
            raise ValueError("Invalid LoRA+ ratio or anchor.")
        if not all(
            math.isfinite(x) and x >= 0
            for x in (self.weight_decay_A, self.weight_decay_B)
        ):
            raise ValueError("LoRA+ weight decay must be finite and nonnegative.")


@dataclass(frozen=True)
class ShardingPolicy:
    """Optimizer-state sharding and placement contract."""

    mesh_axes: tuple[str, ...] = ()
    data_axes: tuple[str, ...] = ("data",)
    parameter_axes: tuple[str, ...] = ()
    state_placement: Literal[
        "follow_param",
        "replicate_small_follow_large",
        "explicit",
    ] = "follow_param"
    small_state_threshold: int = 4096
    allow_host_materialization: bool = False

    def __post_init__(self) -> None:
        if self.small_state_threshold < 0:
            raise ValueError("small_state_threshold must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "mesh_axes": self.mesh_axes,
            "data_axes": self.data_axes,
            "parameter_axes": self.parameter_axes,
            "state_placement": self.state_placement,
            "small_state_threshold": self.small_state_threshold,
            "allow_host_materialization": self.allow_host_materialization,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardingPolicy:
        return cls(
            mesh_axes=tuple(data.get("mesh_axes", ())),
            data_axes=tuple(data.get("data_axes", ("data",))),
            parameter_axes=tuple(data.get("parameter_axes", ())),
            state_placement=data.get("state_placement", "follow_param"),
            small_state_threshold=data.get("small_state_threshold", 4096),
            allow_host_materialization=data.get("allow_host_materialization", False),
        )


@dataclass(frozen=True)
class StateOffloadPolicy:
    """Explicit host/device optimizer-state offload policy."""

    enabled: bool = False
    target: Literal["host", "device"] = "host"
    min_bytes: int = 0
    preserve_sharding: bool = True

    def __post_init__(self) -> None:
        if self.min_bytes < 0:
            raise ValueError("StateOffloadPolicy.min_bytes must be non-negative.")
        if self.target not in {"host", "device"}:
            raise ValueError("StateOffloadPolicy.target must be 'host' or 'device'.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "enabled": self.enabled,
            "target": self.target,
            "min_bytes": self.min_bytes,
            "preserve_sharding": self.preserve_sharding,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateOffloadPolicy:
        return cls(
            enabled=bool(data.get("enabled", False)),
            target=data.get("target", "host"),
            min_bytes=int(data.get("min_bytes", 0)),
            preserve_sharding=bool(data.get("preserve_sharding", True)),
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AccumulationState:
    """State accumulated across microbatches before an optimizer update."""

    grad_numerator: Any
    loss_sum: Any
    normalizer: Any
    metric_sums: Any
    metric_normalizers: Any
    aux_sums: Any
    aux_normalizers: Any
    microsteps_in_window: Any
    all_finite: Any
    pending_model_state: Any | None
    pending_model_state_valid: Any
    config: AccumulationConfig | None = field(default=None, metadata={"static": True})


class LossScaleState(NamedTuple):
    """Dynamic/static loss-scaling state."""

    loss_scale: Any
    growth_tracker: Any


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StepCounters:
    """Logical counters used by training step helpers."""

    microstep: Any
    attempted_update: Any
    successful_update: Any
    schedule_step: Any
    rank_step: Any
    average_step: Any
    loss_scale_growth_step: Any


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RNGStreams:
    """Named PRNG streams carried by stateful training steps."""

    forward: Any
    sam: Any
    stochastic_rounding: Any
    quantization: Any


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TrainState:
    """Complete mutable state bundle for stateful training step helpers.

    The state is a PyTree, so it can be carried through ``jax.jit`` and
    ``jax.lax.scan``. ``master_params`` is ``None`` when the precision policy
    resolves to master-free storage.
    """

    optimizer_state: Any
    model_state: Any | None
    master_params: Any | None
    accumulation: AccumulationState
    loss_scale: Any | None
    adalora_state: Any | None
    counters: StepCounters
    rng: RNGStreams


@dataclass(frozen=True)
class AuroraConfig:
    beta: float = 0.95
    polar_ns_iters: AuroraPolarSteps = "cans12"


@dataclass(frozen=True)
class PrismConfig:
    beta: float = 0.95
    ns_iters: int = 5
    adam_nesterov: bool | None = None


@dataclass(frozen=True)
class KronConfig:
    """PSGD settings for Kron groups. AdamW groups keep the recipe's settings."""

    beta: float = 0.9
    preconditioner_update_probability: float = 1.0
    preconditioner_mode: str | PreconditionerMode = PreconditionerMode.Q0P5EQ1P5

    def __post_init__(self) -> None:
        # Equivalent spellings must produce identical checkpoint manifests.
        mode = _resolve_preconditioner_mode(self.preconditioner_mode)
        object.__setattr__(self, "preconditioner_mode", mode.value)


@dataclass(frozen=True)
class ScheduleFreeConfig:
    sf_b1: float = 0.9
    state_dtype: str | None = None
    weighting_mode: str = "power"
    sf_use_lr_max: bool | None = True
    sf_weight_lr_power: float = 2.0
    sf_r: float = 0.0
    sf_c_warmup: int = 0
    schedule_free_plus: bool = False
    sf_b1_anneal_steps: int = 0
    sf_b1_max: float | None = 0.965
    polyak: bool | None = None
    use_adamc: bool | None = None
    polyak_beta: float = 0.0
    polyak_f_star: float = 0.0
    polyak_axis_name: str | tuple[str, ...] | None = None


@dataclass(frozen=True)
class AdafactorConfig:
    """Factored second moments and update clipping using the Optax convention."""

    factored: bool = True
    min_dim_size_to_factor: int = 128
    decay_rate: float = 0.8
    clipping_threshold: float | None = 1.0
    multiply_by_parameter_scale: bool = True
    parameter_scale_floor: float = 1e-3
    momentum: float | None = None
    eps: float = 1e-30


@dataclass(frozen=True)
class DionConfig:
    """Low-rank power iteration with FP32 error feedback."""

    rank_fraction: float = 0.25
    mu: float = 0.95
    power_iters: int = 1
    rank_multiple_of: int = 1


@dataclass(frozen=True)
class Dion2Config:
    """L1-selected submatrix orthogonalization along a logical weight axis."""

    selection_axis: Literal["rows", "columns", "shorter"] = "shorter"
    selection_shards: int = 1
    fraction: float = 0.25
    ef_decay: float = 0.95
    adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm"


@dataclass(frozen=True)
class Dion3Config:
    """L1-selected row orthogonalization with neuronwise variance."""

    selection_shards: int = 1
    fraction: float = 0.25
    mu: float = 0.95
    muon_beta2: float = 0.95
    adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm"
    use_gram_newton_schulz: bool = True
    use_symmetric_kernels: bool = True
    polar_dtype: PolarDType = "float32"


@dataclass(frozen=True)
class SOAPConfig:
    precondition_frequency: int = 10
    max_precond_dim: int = 10000
    merge_dims: bool = False
    precondition_1d: bool = False
    shampoo_beta: float | None = None
    normalize_grads: bool = False
    correct_bias: bool = True
    caution: bool = False


@dataclass(frozen=True)
class ShampooConfig:
    profile: Literal["scalable", "paper"] = "scalable"
    block_size: int | None = None
    matrix_epsilon: float = 1e-6
    precondition_frequency: int = 1
    start_preconditioning_step: int | None = None
    momentum: float | None = None
    beta2: float | None = None
    grafting: Literal["sgd", "adagrad", "none"] | None = None
    nesterov: bool | None = None
    merge_dims: bool | None = None
    merge_max_dim: int = 4096
    max_precond_dim: int | None = None
    min_precond_ndim: int | None = None


@dataclass(frozen=True)
class GaLoreConfig:
    """GaLore optimizer projection configuration."""

    rank: int | Mapping[str, int]
    update_interval: int = 200
    scale: float = 1.0
    projection: Literal["std", "auto", "left", "right", "two_sided"] = "std"
    basis_method: Literal["svd", "randomized_svd"] = "svd"
    canonicalize_basis: bool = False
    allow_gathered_svd: bool = True
    basis_dtype: Any = jnp.float32
    state_on_basis_refresh: Literal["reuse_coordinates", "reset", "transport"] = (
        "reuse_coordinates"
    )
    min_matrix_size: int = 4096
    target: Literal["matrix_only"] = "matrix_only"
    fallback_optimizer: OptimizerName = "adamw"

    def __post_init__(self) -> None:
        if isinstance(self.rank, Mapping):
            rank = cast(Mapping[str, int], self.rank)
            if not rank:
                raise ValueError("GaLore rank mapping must not be empty.")
            for label, dimension in rank.items():
                validate_dimension(f"GaLore rank for {label!r}", dimension)
        else:
            validate_dimension("GaLore rank", self.rank)
        _validate_galore_projection(
            update_interval=self.update_interval,
            scale=self.scale,
            projection=self.projection,
            basis_method=self.basis_method,
            basis_dtype=self.basis_dtype,
            state_on_basis_refresh=self.state_on_basis_refresh,
            min_matrix_size=self.min_matrix_size,
        )
        if self.target != "matrix_only" or self.fallback_optimizer != "adamw":
            raise NotImplementedError(
                "GaLore supports matrix_only with AdamW fallback."
            )


@dataclass(frozen=True)
class APOLLOConfig:
    """APOLLO projected gradient-scaling configuration."""

    rank: int = 256
    projection_seed: int = 0
    projection_refresh_interval: int | None = 200
    scaling: Literal["channel", "tensor"] = "channel"
    mini: bool = False
    scale: float | None = None
    scale_front: bool = False
    disable_norm_growth_limiter: bool = False
    eps: float = 1e-6
    weight_decay: float = 0.0
    fallback_optimizer: OptimizerName = "adamw"
    norm_growth_limiter: float = 1.01

    def __post_init__(self) -> None:
        _validate_apollo_projection(
            rank=self.rank,
            projection_refresh_interval=self.projection_refresh_interval,
            scaling=self.scaling,
            scale=self.scale,
            norm_growth_limiter=self.norm_growth_limiter,
        )
        _check_nonnegative_finite("APOLLO eps", self.eps)
        _check_nonnegative_finite("APOLLO weight_decay", self.weight_decay)
        if self.fallback_optimizer != "adamw":
            raise NotImplementedError(
                "APOLLO currently supports fallback_optimizer='adamw'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "rank": self.rank,
            "projection_seed": self.projection_seed,
            "projection_refresh_interval": self.projection_refresh_interval,
            "scaling": self.scaling,
            "mini": self.mini,
            "scale": self.scale,
            "scale_front": self.scale_front,
            "disable_norm_growth_limiter": self.disable_norm_growth_limiter,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "fallback_optimizer": self.fallback_optimizer,
            "norm_growth_limiter": self.norm_growth_limiter,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> APOLLOConfig:
        return cls(
            rank=data.get("rank", 256),
            projection_seed=data.get("projection_seed", 0),
            projection_refresh_interval=data.get("projection_refresh_interval", 200),
            scaling=data.get("scaling", "channel"),
            mini=data.get("mini", False),
            scale=data.get("scale"),
            scale_front=data.get("scale_front", False),
            disable_norm_growth_limiter=data.get("disable_norm_growth_limiter", False),
            eps=data.get("eps", 1e-6),
            weight_decay=data.get("weight_decay", 0.0),
            fallback_optimizer=data.get("fallback_optimizer", "adamw"),
            norm_growth_limiter=data.get("norm_growth_limiter", 1.01),
        )


@dataclass(frozen=True)
class MuonConfig:
    """Muon/Adam matrix optimizer configuration."""

    ns_iters: int = 5
    beta1: float = 0.95
    eps: float = 1e-8
    preconditioning: Literal["frobenius", "spectral", "aol", "schatten"] = "frobenius"
    nesterov: bool = True
    adaptive: bool = False
    consistent_rms: float | None = None
    fallback_optimizer: OptimizerName = "adamw"
    adam_nesterov: bool | None = None

    def __post_init__(self) -> None:
        if self.ns_iters < 1:
            raise ValueError("Muon ns_iters must be >= 1.")
        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError("Muon beta1 must satisfy 0 <= beta1 < 1.")
        if self.eps <= 0.0:
            raise ValueError("Muon eps must be positive.")
        if self.consistent_rms is not None and self.consistent_rms <= 0.0:
            raise ValueError("Muon consistent_rms must be positive when provided.")
        if self.fallback_optimizer != "adamw":
            raise NotImplementedError(
                "Muon currently supports fallback_optimizer='adamw'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "ns_iters": self.ns_iters,
            "beta1": self.beta1,
            "eps": self.eps,
            "preconditioning": self.preconditioning,
            "nesterov": self.nesterov,
            "adaptive": self.adaptive,
            "consistent_rms": self.consistent_rms,
            "fallback_optimizer": self.fallback_optimizer,
            "adam_nesterov": self.adam_nesterov,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MuonConfig:
        return cls(
            ns_iters=data.get("ns_iters", 5),
            beta1=data.get("beta1", 0.95),
            eps=data.get("eps", 1e-8),
            preconditioning=data.get("preconditioning", "frobenius"),
            nesterov=data.get("nesterov", True),
            adaptive=data.get("adaptive", False),
            consistent_rms=data.get("consistent_rms"),
            fallback_optimizer=data.get("fallback_optimizer", "adamw"),
            adam_nesterov=data.get("adam_nesterov"),
        )


@dataclass(frozen=True)
class NorMuonConfig:
    """Neuron-normalized Muon, with one FP32 statistic per output filter in Fourier mode."""

    beta1: float = 0.95
    beta2: float = 0.95
    ns_iters: int = 5
    nesterov: bool = True
    eps: float = 1e-8
    adam_nesterov: bool | None = None


@dataclass(frozen=True)
class PlanGroup:
    """Auxinax-owned normalized plan group."""

    label: str
    role: str
    depth: int | None
    lr_multiplier: float
    weight_decay: bool
    tags: frozenset[str]
    param_count: int = 0
    byte_count: int = 0
    leaf_count: int = 0


@dataclass(frozen=True)
class CompiledGroup:
    """One resolved optimizer group after Auxinax rules are applied."""

    source_label: str
    optimizer: OptimizerName
    base_lr: float
    plan_lr_multiplier: float
    rule_lr_multiplier: float
    effective_lr: float
    weight_decay: bool
    weight_decay_value: float
    role: str
    depth: int | None
    tags: frozenset[str]
    param_count: int
    byte_count: int
    leaf_count: int
    matched_rule_names: tuple[str, ...] = ()
    freeze_after_steps: int | None = None


@dataclass(frozen=True)
class SchedulePoint:
    """One sampled step/value pair from a compiled schedule preview."""

    step: int
    value: float


@dataclass(frozen=True)
class PrecisionReport:
    """Precision policy resolved against a plan's trainable parameters.

    ``mode`` names the parameter-storage regime: ``"master_mixed_precision"``
    keeps masters, ``"master_free_stochastic"`` and ``"master_free_nearest"``
    update BF16/FP16 leaves in place, and ``"full_precision"`` has no
    low-precision trainable leaves. ``moment_rounding`` describes how the
    optimizer stores moments: ``"none"`` for float32 or wider state.
    """

    mode: PrecisionMode
    trainable_dtypes: tuple[str, ...]
    master_params: bool
    master_param_dtypes: tuple[str, ...]
    cast_back: str | None
    parameter_rounding: ParameterRounding
    gradient_dtype: str
    accumulation_dtype: str
    moment_storage: str
    moment_rounding: str
    loss_scale: str
    expected_model_compute_dtype: str | None
    visible_param_bytes: int
    master_param_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "trainable_dtypes": self.trainable_dtypes,
            "master_params": self.master_params,
            "master_param_dtypes": self.master_param_dtypes,
            "cast_back": self.cast_back,
            "parameter_rounding": self.parameter_rounding,
            "gradient_dtype": self.gradient_dtype,
            "accumulation_dtype": self.accumulation_dtype,
            "moment_storage": self.moment_storage,
            "moment_rounding": self.moment_rounding,
            "loss_scale": self.loss_scale,
            "expected_model_compute_dtype": self.expected_model_compute_dtype,
            "visible_param_bytes": self.visible_param_bytes,
            "master_param_bytes": self.master_param_bytes,
        }

    def __str__(self) -> str:
        masters = (
            f"masters={'/'.join(self.master_param_dtypes)} cast_back={self.cast_back}"
            if self.master_params
            else f"masters=none parameter_rounding={self.parameter_rounding}"
        )
        moments = (
            self.moment_storage
            if self.moment_rounding == "none"
            else f"{self.moment_storage} ({self.moment_rounding} rounding)"
        )
        return (
            f"{self.mode}: params={'/'.join(self.trainable_dtypes)} {masters} "
            f"moments={moments} loss_scale={self.loss_scale}"
        )


@dataclass(frozen=True)
class OptimizerReport:
    """Static report for a compiled plan-aware optimizer.

    ``total_steps`` is the schedule's ``total_updates``: the run length in
    schedule-clock counts, not in intervals.
    """

    fingerprint: str
    groups: tuple[CompiledGroup, ...]
    schedule_preview: tuple[SchedulePoint, ...]
    trainable_params: int
    trainable_bytes: int
    estimated_state_bytes: int
    total_steps: int | None
    logical_id_table_hash: str = ""
    model_state_structure_hash: str | None = None
    accumulation_steps: int = 1
    schedule_step_counter: StepCounter = "optimizer"
    state_policies: Mapping[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    precision: PrecisionReport | None = None

    def group_table(self, verbose: bool = False) -> tuple[dict[str, Any], ...]:
        rows = []
        for group in self.groups:
            row = {
                "label": group.source_label,
                "optimizer": group.optimizer,
                "effective_lr": group.effective_lr,
                "weight_decay": group.weight_decay_value,
                "params": group.param_count,
                "bytes": group.byte_count,
                "state_policy": self.state_policies.get(group.source_label, "moments"),
                "role": group.role,
                "depth": group.depth,
                "freeze_after_steps": group.freeze_after_steps,
            }
            if verbose:
                row.update(
                    {
                        "base_lr": group.base_lr,
                        "plan_lr_multiplier": group.plan_lr_multiplier,
                        "rule_lr_multiplier": group.rule_lr_multiplier,
                        "weight_decay_enabled": group.weight_decay,
                        "tags": tuple(sorted(group.tags)),
                        "matched_rules": group.matched_rule_names,
                        "leaves": group.leaf_count,
                    }
                )
            rows.append(row)
        return tuple(rows)

    def policy_table(self) -> tuple[dict[str, Any], ...]:
        return self.group_table(verbose=True)

    def __str__(self) -> str:
        lines = [
            "Auxinax training optimizer",
            f"fingerprint: {self.fingerprint[:16]}",
            f"trainable params: {self.trainable_params}",
            f"estimated state bytes: {self.estimated_state_bytes}",
        ]
        if self.precision is not None:
            lines.append(f"precision: {self.precision}")
        lines.append("groups:")
        for group in self.groups:
            lines.append(
                "  "
                f"{group.source_label}: opt={group.optimizer} "
                f"lr={group.effective_lr:.6g} wd={group.weight_decay_value:.6g} "
                f"params={group.param_count}"
            )
        return "\n".join(lines)


class _UnaryEvalFn(Protocol):
    def __call__(self, params: Any, state: optax.OptState | None, view: str) -> Any: ...


class _FrozenEvalFn(Protocol):
    def __call__(
        self,
        params: Any,
        state: optax.OptState | None,
        view: str,
        *,
        frozen: Any = ...,
    ) -> Any: ...


EvalFn = _UnaryEvalFn | _FrozenEvalFn


@dataclass(frozen=True)
class OptimizerBundle:
    """Compiled Optax transformation plus static training metadata."""

    tx: optax.GradientTransformation
    report: OptimizerReport
    optimizer_config: OptimizerConfig
    schedule_config: ScheduleConfig
    gradient_policy: GradientPolicy
    accumulation_config: AccumulationConfig
    precision_config: PrecisionConfig
    quantization_config: StateQuantizationConfig
    sharding_policy: ShardingPolicy = field(default_factory=ShardingPolicy)
    offload_policy: StateOffloadPolicy = field(default_factory=StateOffloadPolicy)
    ema_config: EMAConfig = field(default_factory=EMAConfig)
    swa_config: SWAConfig = field(default_factory=SWAConfig)
    method_config: Mapping[str, Any] = field(default_factory=dict)
    eval_fn: EvalFn | None = None
    eval_params_kind: str = "identity"
    eval_views: tuple[str, ...] = ("optimizer",)
    default_eval_view: str = "optimizer"
    project_params_fn: ProjectParamsFn | None = None
    flora_exclude_mask: Any | None = None
    project_params_takes_frozen: bool = False
    codec_leaf_plans: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_projection_mode(
            self.project_params_fn,
            self.project_params_takes_frozen,
            caller="OptimizerBundle",
        )

    def init(self, params: Any) -> optax.OptState:
        return self.tx.init(params)

    def update(
        self,
        grads: Any,
        state: optax.OptState,
        params: Any | None = None,
        **extra_args: Any,
    ) -> tuple[Any, optax.OptState]:
        frozen = extra_args.pop("frozen", _UNSET)
        master_residuals = extra_args.pop("master_residuals", _UNSET)
        needs_frozen = self.project_params_takes_frozen and (
            self.ema_config.enabled
            or self.swa_config.enabled
            or "schedule_free" in self.eval_views
        )
        if needs_frozen:
            if frozen is _UNSET:
                raise ValueError(
                    "OptimizerBundle.update requires frozen=... when "
                    "project_params_takes_frozen=True with EMA/SWA or Schedule-Free."
                )
            extra_args["frozen"] = frozen
        if self.precision_config.master_params == "split":
            if master_residuals is _UNSET or master_residuals is None:
                raise ValueError(
                    "OptimizerBundle.update requires master_residuals=... when "
                    "precision_config.master_params == 'split'."
                )
            extra_args["master_residuals"] = master_residuals
        return self.tx.update(grads, state, params, **extra_args)

    def apply_split_updates(
        self,
        visible_params: Any,
        master_residuals: Any,
        updates: Any,
        *,
        key: jax.Array | None = None,
        stochastic: bool | None = None,
        frozen: Any = _UNSET,
    ) -> tuple[Any, Any]:
        """Apply updates to split ``(visible_bf16, int8_residual)`` parameters."""
        if self.precision_config.master_params != "split":
            raise ValueError(
                "OptimizerBundle.apply_split_updates requires "
                "precision_config.master_params == 'split'."
            )
        from ._precision import _MasterStoragePolicy

        use_stochastic = (
            self.precision_config.parameter_rounding == "stochastic"
            if stochastic is None
            else stochastic
        )
        if use_stochastic and key is None:
            raise ValueError(
                "OptimizerBundle.apply_split_updates requires a PRNG `key` when "
                "stochastic=True."
            )
        policy = _MasterStoragePolicy.from_precision(
            visible_params, self.precision_config
        )
        return policy.commit_per_leaf(
            visible_params,
            master_residuals,
            updates,
            stochastic=use_stochastic,
            key=key,
            partition_axes=self.gradient_policy.resolve_partition_axes(),
            project_params_fn=(
                self.project_params_fn
                if "schedule_free" not in self.eval_views
                else None
            ),
            project_params_takes_frozen=self.project_params_takes_frozen,
            frozen=frozen,
            caller="OptimizerBundle.apply_split_updates",
        )

    def apply_updates(
        self,
        params: Any,
        updates: Any,
        *,
        key: jax.Array | None = None,
        stochastic: bool | None = None,
        frozen: Any = _UNSET,
    ) -> Any:
        use_stochastic = (
            self.precision_config.parameter_rounding == "stochastic"
            if stochastic is None
            else stochastic
        )
        candidate = _apply_updates(params, updates, key=key, stochastic=use_stochastic)
        if (
            self.project_params_fn is not None
            and "schedule_free" not in self.eval_views
        ):
            return _apply_validated_projection(
                self.project_params_fn,
                candidate,
                caller="OptimizerBundle.apply_updates",
                frozen=frozen,
                takes_frozen=self.project_params_takes_frozen,
            )
        return candidate

    def update_with_status(
        self,
        grads: Any,
        state: optax.OptState,
        params: Any | None = None,
        **extra_args: Any,
    ) -> tuple[Any, optax.OptState, UpdateStatus]:
        """Update once and report whether work accumulated, applied, or discarded."""

        updates, next_state = self.update(grads, state, params, **extra_args)
        return updates, next_state, _update_status(state, next_state)

    def eval_params(
        self,
        params: Any,
        state: optax.OptState | None = None,
        *,
        view: str | None = None,
        frozen: Any = _UNSET,
    ) -> Any:
        resolved_view = self.default_eval_view if view is None else view
        if resolved_view == "optimizer":
            return params
        if self.eval_fn is not None:
            if self.project_params_takes_frozen:
                return cast(_FrozenEvalFn, self.eval_fn)(
                    params, state, resolved_view, frozen=frozen
                )
            return self.eval_fn(params, state, resolved_view)
        raise ValueError(f"unknown eval params view: {resolved_view!r}.")

    def manifest(self) -> dict[str, Any]:
        optimizer_profiles = (self.optimizer_config.name,)
        return {
            "schema_version": SCHEMA_VERSION,
            "auxinax_revision": _auxinax_revision(),
            "plan_fingerprint_version": FINGERPRINT_VERSION,
            "plan_fingerprint": self.report.fingerprint,
            "model_checkpoint_id": None,
            "base_model_value_hash": None,
            "optimizer_profiles": optimizer_profiles,
            "optimizer": self.optimizer_config.to_dict(),
            "schedule": self.schedule_config.to_dict(),
            "gradient_policy": self.gradient_policy.to_dict(),
            "accumulation": self.accumulation_config.to_dict(),
            "precision": self.precision_config.to_dict(),
            "resolved_precision": None
            if self.report.precision is None
            else self.report.precision.to_dict(),
            "sharding": self.sharding_policy.to_dict(),
            "state_offload": self.offload_policy.to_dict(),
            "state_quantization": self.quantization_config.to_dict(),
            "method_config": deepcopy(dict(self.method_config)),
            "ema": self.ema_config.to_dict(),
            "swa": self.swa_config.to_dict(),
            "eval_params_kind": self.eval_params_kind,
            "eval_views": self.eval_views,
            "default_eval_view": self.default_eval_view,
            "has_project_params_fn": self.project_params_fn is not None,
            "project_params_takes_frozen": self.project_params_takes_frozen,
            "groups": self.report.group_table(),
            "logical_id_table_hash": self.report.logical_id_table_hash,
            "model_state_structure_hash": self.report.model_state_structure_hash,
            "counters": {},
            "serializable": True,
            "schedule_preview": [
                {"step": point.step, "value": point.value}
                for point in self.report.schedule_preview
            ],
        }


def _auxinax_revision() -> str:
    try:
        return importlib_metadata.version("auxinax")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def _check_fraction(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must satisfy 0 <= {name} <= 1.")


def _check_nonnegative_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative.")


def _check_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")


def _canonical_dtype(dtype: Any) -> jnp.dtype:
    return jnp.dtype(dtype)


def _dtype_name(dtype: Any) -> str:
    return jnp.dtype(dtype).name


def _dtype_from_name(name: str) -> jnp.dtype:
    return jnp.dtype(name)


__all__ = (
    "SCHEMA_VERSION",
    "APOLLOConfig",
    "ASAMConfig",
    "AccumulationConfig",
    "AccumulationState",
    "AdaLoRAControllerConfig",
    "AdafactorConfig",
    "AveragingSourceView",
    "CompiledGroup",
    "Dion2Config",
    "Dion3Config",
    "DionConfig",
    "EMAConfig",
    "GaLoreConfig",
    "GradientPolicy",
    "GroupRule",
    "LoRAPlusConfig",
    "LossBundle",
    "LossScaleState",
    "MuonConfig",
    "NorMuonConfig",
    "OptimizerBundle",
    "OptimizerConfig",
    "OptimizerReport",
    "PlanGroup",
    "PrecisionConfig",
    "PrecisionReport",
    "RNGStreams",
    "SAMConfig",
    "SWAConfig",
    "ScheduleConfig",
    "SchedulePoint",
    "ShardingPolicy",
    "StateOffloadPolicy",
    "StateQuantizationConfig",
    "StepCounters",
    "TrainState",
)
