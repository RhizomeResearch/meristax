"""Optimizer recipes for training and adaptation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Literal

import jax.numpy as jnp

from .adapter_optim import LoRAFAConfig, LoRAProConfig
from .config import (
    AccumulationConfig,
    AdafactorConfig,
    APOLLOConfig,
    AuroraConfig,
    Dion2Config,
    Dion3Config,
    DionConfig,
    EMAConfig,
    GaLoreConfig,
    GradientPolicy,
    GroupRule,
    KronConfig,
    LoRAPlusConfig,
    MuonConfig,
    NorMuonConfig,
    OptimizerConfig,
    PrecisionConfig,
    PrismConfig,
    ScheduleConfig,
    ScheduleFreeConfig,
    ShampooConfig,
    ShardingPolicy,
    SOAPConfig,
    StateQuantizationConfig,
    SWAConfig,
)

OptimizerMethod = (
    GaLoreConfig
    | APOLLOConfig
    | AdafactorConfig
    | DionConfig
    | Dion2Config
    | Dion3Config
    | SOAPConfig
    | ShampooConfig
    | LoRAFAConfig
    | LoRAProConfig
    | AuroraConfig
    | PrismConfig
    | KronConfig
    | ScheduleFreeConfig
    | MuonConfig
    | NorMuonConfig
)


@dataclass(frozen=True)
class OptimizerRecipe:
    """Serializable collection of configs consumed by ``compile_optimizer``."""

    optimizer: OptimizerConfig
    schedule: ScheduleConfig
    gradient_policy: GradientPolicy = field(default_factory=GradientPolicy)
    accumulation: AccumulationConfig = field(default_factory=AccumulationConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    swa: SWAConfig = field(default_factory=SWAConfig)
    group_rules: tuple[GroupRule, ...] = ()
    method: OptimizerMethod | None = None
    lora_plus: LoRAPlusConfig | None = None
    sharding: ShardingPolicy | None = None
    state_quantization: StateQuantizationConfig | None = None


# Mirrors meristax.core.parameters.DEFAULT_NO_DECAY_TAGS except "quant.scale"
# and "quant.zero_point" (which default to zero decay via specificity-gated
# routing in compile_groups rather than priority=1 no_decay_rules, so priority=0
# quantizer-specific user rules are not shadowed). Meristax plans already apply
# these tags; these rules matter for plans from other producers.
DEFAULT_NO_DECAY_TAGS = (
    "bias",
    "norm",
    "block.layer_scale",
    "ssm",
    "vector",
    "embedding.position",
    "embedding.class_token",
    "embedding.register_token",
    "embedding.distillation_token",
    "embedding.mask_token",
)


def no_decay_rules(
    tags: tuple[str, ...] = DEFAULT_NO_DECAY_TAGS,
    *,
    priority: int = 1,
) -> tuple[GroupRule, ...]:
    """Return common tag-based rules that force zero weight decay."""

    return tuple(
        GroupRule(
            tag=tag,
            weight_decay_value=0.0,
            priority=priority,
            name=f"no_decay:{tag}",
        )
        for tag in dict.fromkeys(str(tag) for tag in tags)
    )


def discriminative_adamw_rules(
    *,
    backbone_lr: float,
    head_lr: float,
    backbone_weight_decay: float = 0.05,
    head_weight_decay: float = 0.01,
    no_decay_tags: tuple[str, ...] = DEFAULT_NO_DECAY_TAGS,
    no_decay_priority: int = 1,
) -> tuple[float, float, tuple[GroupRule, ...]]:
    """Return base AdamW settings and rules for head/backbone fine-tuning."""

    _check_positive_finite("backbone_lr", backbone_lr)
    _check_positive_finite("head_lr", head_lr)
    _check_non_negative_finite("backbone_weight_decay", backbone_weight_decay)
    _check_non_negative_finite("head_weight_decay", head_weight_decay)

    rules = (
        GroupRule(
            role="head",
            lr_multiplier=float(head_lr) / float(backbone_lr),
            weight_decay_value=float(head_weight_decay),
            name="head_backbone:head",
        ),
        *no_decay_rules(no_decay_tags, priority=no_decay_priority),
    )
    return float(backbone_lr), float(backbone_weight_decay), rules


def head_backbone_adamw(
    *,
    backbone_lr: float,
    head_lr: float,
    total_steps: int | None = None,
    backbone_weight_decay: float = 0.05,
    head_weight_decay: float = 0.01,
    no_decay_tags: tuple[str, ...] = DEFAULT_NO_DECAY_TAGS,
    no_decay_priority: int = 1,
    eps: float = 1e-6,
) -> OptimizerRecipe:
    """Return AdamW defaults for discriminative head/backbone fine-tuning."""

    base_lr, weight_decay, group_rules = discriminative_adamw_rules(
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        backbone_weight_decay=backbone_weight_decay,
        head_weight_decay=head_weight_decay,
        no_decay_tags=no_decay_tags,
        no_decay_priority=no_decay_priority,
    )
    return OptimizerRecipe(
        optimizer=OptimizerConfig(
            base_lr=base_lr,
            weight_decay=weight_decay,
            eps=eps,
        ),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
        group_rules=group_rules,
    )


def full_ft_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    weight_decay: float = 0.05,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerRecipe:
    """Return AdamW defaults for full-model fine-tuning."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
        state_quantization=state_quantization,
    )


def partial_ft_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 2e-4,
    weight_decay: float = 0.05,
) -> OptimizerRecipe:
    """Return AdamW defaults for partial fine-tuning."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
    )


def linear_probe_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> OptimizerRecipe:
    """Return AdamW defaults for training only a linear probe head."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
    )


def lora_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 2e-4,
    weight_decay: float = 0.0,
    eps: float = 1e-6,
    lora_b_lr_ratio: float | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerRecipe:
    """Return AdamW defaults for LoRA or LoRA+ fine-tuning."""

    _check_non_negative_finite("eps", eps)
    return OptimizerRecipe(
        optimizer=OptimizerConfig(
            base_lr=base_lr,
            weight_decay=weight_decay,
            eps=float(eps),
            lora_b_lr_ratio=lora_b_lr_ratio,
        ),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
        state_quantization=state_quantization,
    )


def adapters_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 1e-3,
    weight_decay: float = 0.01,
) -> OptimizerRecipe:
    """Return AdamW defaults for adapter-module fine-tuning."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
    )


def prompts_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> OptimizerRecipe:
    """Return AdamW defaults for prompt-parameter fine-tuning."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
    )


def bitfit_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> OptimizerRecipe:
    """Return AdamW defaults for bias-only fine-tuning."""

    return OptimizerRecipe(
        optimizer=OptimizerConfig(base_lr=base_lr, weight_decay=weight_decay),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=total_steps),
    )


def qat_group_rules(
    *,
    latent_weight_decay: float | None = 0.0,
    scale_lr_multiplier: float = 1.0,
    zero_point_lr_multiplier: float | None = None,
    freeze_scales_after_steps: int | None = None,
    freeze_scales_after_fraction: float | None = None,
    priority: int = 1,
) -> tuple[GroupRule, ...]:
    """Return QAT group rules for latent weight decay and quantizer step sizes.

    Applies ParetoQ zero latent weight decay by default (``priority=1`` to match
    ``no_decay_rules`` without conflicting with ``priority=0`` head/backbone
    rules), optional LSQ/LSQ+ scale and zero-point LR scaling, and optional
    cooldown freezing on ``quant.scale`` / ``quant.zero_point`` groups.
    """

    if latent_weight_decay is not None:
        _check_non_negative_finite("latent_weight_decay", latent_weight_decay)
    _check_positive_finite("scale_lr_multiplier", scale_lr_multiplier)
    if zero_point_lr_multiplier is not None:
        _check_positive_finite("zero_point_lr_multiplier", zero_point_lr_multiplier)
    resolved_freeze_steps, resolved_freeze_fraction = _check_freeze_horizon(
        steps=freeze_scales_after_steps,
        fraction=freeze_scales_after_fraction,
        steps_name="freeze_scales_after_steps",
        fraction_name="freeze_scales_after_fraction",
    )
    resolved_priority = _check_int("priority", priority)

    rules: list[GroupRule] = []
    if latent_weight_decay is not None:
        rules.append(
            GroupRule(
                terms_any=("quant.latent", "latent_weight"),
                weight_decay_value=float(latent_weight_decay),
                priority=resolved_priority,
                name="qat:latent_decay",
            )
        )

    scale_lr = float(scale_lr_multiplier)
    zp_lr = (
        scale_lr
        if zero_point_lr_multiplier is None
        else float(zero_point_lr_multiplier)
    )
    has_freeze = (
        resolved_freeze_steps is not None or resolved_freeze_fraction is not None
    )
    quant_specs = (
        ((("quant.scale", "quant.zero_point"), scale_lr, "qat:quant_params"),)
        if zp_lr == scale_lr
        else (
            (("quant.scale",), scale_lr, "qat:quant.scale"),
            (("quant.zero_point",), zp_lr, "qat:quant.zero_point"),
        )
    )
    for terms, lr_mult, name in quant_specs:
        if lr_mult != 1.0 or has_freeze:
            rules.append(
                GroupRule(
                    terms_any=terms,
                    lr_multiplier=lr_mult,
                    freeze_after_steps=resolved_freeze_steps,
                    freeze_after_fraction=resolved_freeze_fraction,
                    priority=resolved_priority,
                    name=name,
                )
            )
    return tuple(rules)


def qat_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 1e-4,
    weight_decay: float = 0.05,
    eps: float = 1e-8,
    caution: bool = False,
    latent_weight_decay: float | None = 0.0,
    scale_lr_multiplier: float = 1.0,
    zero_point_lr_multiplier: float | None = None,
    freeze_scales_after_steps: int | None = None,
    freeze_scales_after_fraction: float | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerRecipe:
    """Return AdamW defaults for Quantization-Aware Training (ParetoQ / LSQ+)."""

    resolved_total_steps = (
        None if total_steps is None else _check_positive_int("total_steps", total_steps)
    )
    _check_positive_finite("base_lr", base_lr)
    _check_non_negative_finite("weight_decay", weight_decay)
    _check_non_negative_finite("eps", eps)
    if type(caution) is not bool:
        raise TypeError(f"caution must be a bool, got {type(caution).__name__}.")
    rules = qat_group_rules(
        latent_weight_decay=latent_weight_decay,
        scale_lr_multiplier=scale_lr_multiplier,
        zero_point_lr_multiplier=zero_point_lr_multiplier,
        freeze_scales_after_steps=freeze_scales_after_steps,
        freeze_scales_after_fraction=freeze_scales_after_fraction,
    )
    return OptimizerRecipe(
        optimizer=OptimizerConfig(
            base_lr=float(base_lr),
            weight_decay=float(weight_decay),
            eps=float(eps),
            caution=caution,
        ),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=resolved_total_steps),
        group_rules=rules,
        state_quantization=state_quantization,
    )


def qat_scale_only_adamw(
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-5,
    eps: float = 1e-8,
    zero_point_lr_multiplier: float | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerRecipe:
    """Return FP32-moment, zero-decay AdamW defaults for EfficientQAT E2E-QP."""

    resolved_total_steps = (
        None if total_steps is None else _check_positive_int("total_steps", total_steps)
    )
    _check_positive_finite("base_lr", base_lr)
    _check_non_negative_finite("eps", eps)
    if zero_point_lr_multiplier is not None:
        _check_positive_finite("zero_point_lr_multiplier", zero_point_lr_multiplier)
    rules: list[GroupRule] = [
        GroupRule(
            terms_any=("quant.scale",),
            required=True,
            name="qat_scale_only:quant.scale",
        ),
        GroupRule(
            terms_any=("quant.latent", "latent_weight"),
            forbidden=True,
            name="qat_scale_only:forbid_latent",
        ),
    ]
    if zero_point_lr_multiplier is not None and float(zero_point_lr_multiplier) != 1.0:
        rules.append(
            GroupRule(
                terms_any=("quant.zero_point",),
                lr_multiplier=float(zero_point_lr_multiplier),
                priority=1,
                name="qat_scale_only:quant.zero_point",
            )
        )
    return OptimizerRecipe(
        optimizer=OptimizerConfig(
            base_lr=float(base_lr),
            weight_decay=0.0,
            eps=float(eps),
            caution=False,
        ),
        schedule=ScheduleConfig(kind="warmup_cosine", total_steps=resolved_total_steps),
        precision=PrecisionConfig(moment_dtype=jnp.float32),
        group_rules=tuple(rules),
        state_quantization=state_quantization,
    )


def bf16_split_master_precision(
    *,
    moment_dtype: Any = jnp.float32,
    loss_scale: Literal["none", "static", "dynamic"] = "none",
    stochastic_rounding: bool = False,
) -> PrecisionConfig:
    """Return BF16 parameter storage paired with 1 B/elem ``int8`` split residuals.

    Store each BF16 parameter and its signed residual in three bytes.
    Reconstruction in FP32 retains sub-BF16 updates with a quantized
    residual. Pass ``stochastic_rounding=True`` to round that residual
    stochastically.
    """

    if type(stochastic_rounding) is not bool:
        raise TypeError(
            "stochastic_rounding must be a bool, "
            f"got {type(stochastic_rounding).__name__}."
        )
    return PrecisionConfig(
        master_params="split",
        master_param_dtype=jnp.float32,
        moment_dtype=moment_dtype,
        loss_scale=loss_scale,
        parameter_rounding="stochastic" if stochastic_rounding else "nearest",
    )


def bf16_mixed_precision(*, moment_dtype: Any = jnp.float32) -> PrecisionConfig:
    """Return BF16 compute with float32 master parameters.

    Masters are created for BF16/FP16 trainable leaves and cast back with
    round-to-nearest. ``moment_dtype=jnp.bfloat16`` halves moment storage; the
    optimizer stores BF16 moments with stochastic rounding.
    """

    return PrecisionConfig(master_params="auto", moment_dtype=moment_dtype)


def bf16_master_free_precision(
    *,
    moment_dtype: Any = jnp.bfloat16,
) -> PrecisionConfig:
    """Return BF16 parameter storage with stochastic rounding and no masters.

    This saves the four bytes per parameter that float32 masters cost. Steps
    must carry ``RNGStreams``; checkpoints store the rounding stream.
    """

    return PrecisionConfig(
        master_params="never",
        parameter_rounding="stochastic",
        moment_dtype=moment_dtype,
    )


def fp16_mixed_precision(
    *,
    static_loss_scale: float = 2**15,
    growth_interval: int = 2000,
) -> PrecisionConfig:
    """Return FP16 compute with float32 masters and dynamic loss scaling."""

    return PrecisionConfig(
        master_params="auto",
        loss_scale="dynamic",
        static_loss_scale=static_loss_scale,
        growth_interval=growth_interval,
    )


def _check_positive_finite(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")


def _check_non_negative_finite(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and non-negative.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")


def _check_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer.")
    return int(value)


def _check_positive_int(name: str, value: Any) -> int:
    integer = _check_int(name, value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return integer


def _check_freeze_horizon(
    *,
    steps: int | None,
    fraction: float | None,
    steps_name: str,
    fraction_name: str,
) -> tuple[int | None, float | None]:
    if steps is not None and fraction is not None:
        raise ValueError(f"{steps_name} and {fraction_name} are mutually exclusive.")
    resolved_steps: int | None = None
    if steps is not None:
        resolved_steps = _check_int(steps_name, steps)
        if resolved_steps < 0:
            raise ValueError(f"{steps_name} must be a non-negative integer.")
    resolved_fraction: float | None = None
    if fraction is not None:
        if isinstance(fraction, bool) or not isinstance(fraction, Real):
            raise ValueError(f"{fraction_name} must be a finite real in [0.0, 1.0].")
        resolved_fraction = float(fraction)
        if not math.isfinite(resolved_fraction) or not 0.0 <= resolved_fraction <= 1.0:
            raise ValueError(f"{fraction_name} must be a finite real in [0.0, 1.0].")
    return resolved_steps, resolved_fraction


__all__ = (
    "DEFAULT_NO_DECAY_TAGS",
    "OptimizerRecipe",
    "adapters_adamw",
    "bf16_master_free_precision",
    "bf16_mixed_precision",
    "bf16_split_master_precision",
    "bitfit_adamw",
    "discriminative_adamw_rules",
    "fp16_mixed_precision",
    "full_ft_adamw",
    "head_backbone_adamw",
    "linear_probe_adamw",
    "lora_adamw",
    "no_decay_rules",
    "partial_ft_adamw",
    "prompts_adamw",
    "qat_adamw",
    "qat_group_rules",
    "qat_scale_only_adamw",
)
