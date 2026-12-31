"""Optimizer builders for structural training plans."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import asdict, replace
from functools import partial
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from jax.sharding import NamedSharding

from auxinax.optim.adafactor import adafactor
from auxinax.optim.adam import adamw, scale_by_adam
from auxinax.optim.apollo import apollo_adamw
from auxinax.optim.aurora import AuroraPolarSteps, aurora
from auxinax.optim.cautious import cautious_preconditioner
from auxinax.optim.codecs import (
    Blockwise8Codec,
    CompandedCodec,
    PairedStateCodec,
    StateCodec,
    _bind_fallback_dtype,
    _codec_is_ema_only,
    tree_state_nbytes,
)
from auxinax.optim.convolution import (
    ConvLayout,
    equinox_convolution_spec,
    partition_convolutions,
)
from auxinax.optim.dimension_numbers import (
    MatrixDimensionNumbers,
    _is_dimension_numbers_leaf,
)
from auxinax.optim.dion import dion, dion2, dion3
from auxinax.optim.galore import galore_adamw
from auxinax.optim.muon import muon as auxinax_muon
from auxinax.optim.normuon import normuon
from auxinax.optim.prism import prism
from auxinax.optim.psgd import PreconditionerMode, kron
from auxinax.optim.shampoo import shampoo
from auxinax.optim.soap import soap
from auxinax.schedules.schedulefree import (
    WeightingMode,
    schedule_free,
    schedule_free_eval_params,
)
from auxinax.utils import (
    _UNSET,
    ProjectParamsFn,
    _fresh_prng_key,
    _validate_projection_mode,
)

from ._precision import (
    _check_no_bf16_qat_latent_weights,
    precision_report,
    reconstruct_split_params,
    validate_precision,
)
from ._protocols import TrainingPlanProtocol
from ._state_tree import _format_tokens, _path_tokens
from .adapter_optim import LoRAFAConfig, LoRAProConfig, adapter_transform
from .averaging import _build_averaging
from .config import (
    AccumulationConfig,
    AdafactorConfig,
    APOLLOConfig,
    AuroraConfig,
    AveragingSourceView,
    CompiledGroup,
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
    OptimizerBundle,
    OptimizerConfig,
    OptimizerName,
    OptimizerReport,
    PrecisionConfig,
    PrismConfig,
    ScheduleConfig,
    ScheduleFreeConfig,
    ScheduleKind,
    ShampooConfig,
    ShardingPolicy,
    SOAPConfig,
    StateQuantizationConfig,
    SWAConfig,
)
from .flora import flora_multisteps
from .groups import compile_groups, lora_plus_rules, unmatched_rule_warnings
from .recipes import OptimizerMethod, OptimizerRecipe
from .schedules import build_schedule, preview_schedule
from .state_estimation import (
    adam_moment_dtypes,
    group_forces_fp32_moments,
    quantize_group_state,
)
from .transforms import (
    AlwaysSkipNonFiniteState,
    FreezeGroupsState,
    accumulate_gradients,
    always_skip_nonfinite,
    clip_by_global_norm,
    freeze_groups,
)
from .validation import validate_plan


class _FactorizedAdamWState(NamedTuple):
    count: jax.Array
    inner_state: optax.OptState


# State types whose ``count`` indexes only a learning-rate schedule. Under
# ScheduleConfig(step_counter="attempt") these counts are the attempt clock.
_SCHEDULE_CLOCK_STATES = (optax.ScaleByScheduleState, _FactorizedAdamWState)


def _advance_schedule_clocks(state: Any, increment: Any) -> Any:
    """Add ``increment`` to every learning-rate schedule count in ``state``.

    Moments, bias-correction counts, and all other state are left unchanged.
    """

    def advance(node):
        if isinstance(node, FreezeGroupsState):
            count = node.freeze_count
            return node._replace(
                freeze_count=count + jnp.asarray(increment, dtype=count.dtype),
                inner_state=_advance_schedule_clocks(node.inner_state, increment),
            )
        if not isinstance(node, _SCHEDULE_CLOCK_STATES):
            return node
        count = node.count
        return node._replace(count=count + jnp.asarray(increment, dtype=count.dtype))

    return jax.tree.map(
        advance,
        state,
        is_leaf=lambda node: isinstance(
            node, (*_SCHEDULE_CLOCK_STATES, FreezeGroupsState)
        ),
    )


def _consume_rejected_attempts(
    guard: optax.GradientTransformationExtraArgs,
) -> optax.GradientTransformationExtraArgs:
    """Advance the schedule clocks of a finite guard's rejected updates.

    The guard keeps its inner state for a rejected update; advancing only the
    schedule counts afterwards lets the rejection consume its schedule slot.
    The state structure is the guard's own.
    """

    def update_fn(updates, state, params=None, **extra_args):
        updates, next_state = guard.update(updates, state, params, **extra_args)
        state = cast(AlwaysSkipNonFiniteState, next_state)
        rejected = jnp.logical_not(state.last_finite)
        return updates, state._replace(
            inner_state=_advance_schedule_clocks(state.inner_state, rejected)
        )

    return optax.GradientTransformationExtraArgs(guard.init, update_fn)


def _require_optimizer_schedule_clock(schedule: ScheduleConfig, family: str) -> None:
    if schedule.step_counter == "attempt":
        raise NotImplementedError(
            f"{family} reads its learning rate from a count that other optimizer "
            "state shares, so it supports only ScheduleConfig(step_counter="
            "'optimizer')."
        )


def _validate_complex_plan_compatibility(
    trainable: Any,
    *,
    family: str,
    caution: bool = False,
    moment_dtype: Any | None = None,
    state_quantization_enabled: bool = False,
) -> None:
    if (
        caution
        and moment_dtype is not None
        and jnp.issubdtype(jnp.dtype(moment_dtype), jnp.complexfloating)
    ):
        raise ValueError(
            "OptimizerConfig(caution=True) does not support complex moment_dtype."
        )
    complex_paths = [
        jax.tree_util.keystr(path)
        for path, leaf in jax.tree_util.tree_leaves_with_path(trainable)
        if hasattr(leaf, "dtype")
        and jnp.issubdtype(jnp.dtype(leaf.dtype), jnp.complexfloating)
    ]
    if complex_paths and (family != "adamw" or caution or state_quantization_enabled):
        target = (
            "Cautious AdamW"
            if caution
            else (family if family != "adamw" else "StateQuantizationConfig")
        )
        raise ValueError(
            f"{target} does not support complex training leaves; found one at "
            f"{complex_paths[0]}. Use plain AdamW or a complex-safe matrix/Adam "
            "wrapper."
        )


def _resolve_builder_precision(
    precision: PrecisionConfig | None,
    *,
    moment_dtype: Any | None,
) -> PrecisionConfig:
    if precision is None:
        return PrecisionConfig(
            moment_dtype=jnp.float32 if moment_dtype is None else moment_dtype
        )
    if moment_dtype is not None and jnp.dtype(moment_dtype) != jnp.dtype(
        precision.moment_dtype
    ):
        raise ValueError(
            "moment_dtype conflicts with precision.moment_dtype; pass only one."
        )
    return precision


def _resolve_builder_accumulation(
    accumulation: AccumulationConfig | None,
    *,
    accumulation_steps: int,
) -> AccumulationConfig:
    if accumulation is None:
        return AccumulationConfig(steps=accumulation_steps)
    if accumulation_steps != 1 and accumulation_steps != accumulation.steps:
        raise ValueError(
            "accumulation_steps conflicts with accumulation.steps; pass only one."
        )
    return accumulation


# The builders' ``clip_global_norm`` default. A shorthand left at it defers to an
# explicit ``gradient_policy``.
_BUILDER_CLIP_GLOBAL_NORM = 1.0


def _resolve_builder_gradient_policy(
    gradient_policy: GradientPolicy | None,
    *,
    clip_global_norm: float | None,
    axis_name: str | tuple[str, ...] | None,
) -> GradientPolicy:
    if gradient_policy is None:
        return GradientPolicy(clip_global_norm=clip_global_norm, axis_name=axis_name)
    if (
        clip_global_norm != _BUILDER_CLIP_GLOBAL_NORM
        and clip_global_norm != gradient_policy.clip_global_norm
    ):
        raise ValueError(
            "clip_global_norm conflicts with gradient_policy.clip_global_norm; "
            "pass only one."
        )
    if axis_name is not None and axis_name != gradient_policy.axis_name:
        raise ValueError(
            "axis_name conflicts with gradient_policy.axis_name; pass only one."
        )
    return gradient_policy


def _validate_builder_precision(
    trainable: Any,
    precision: PrecisionConfig,
    accumulation: AccumulationConfig,
    *,
    family: str,
) -> None:
    validate_precision(trainable, precision, accumulation)
    if family != "kron" and jnp.dtype(precision.preconditioner_dtype) != jnp.dtype(
        jnp.float32
    ):
        raise ValueError(
            "PrecisionConfig.preconditioner_dtype applies to kron_adam only; "
            f"{family} requires the default FP32 preconditioner policy."
        )


_RESEARCH_GROUPS: dict[
    type, tuple[OptimizerName, Callable[..., optax.GradientTransformation]]
] = {
    AdafactorConfig: ("adafactor", adafactor),
    DionConfig: ("dion", dion),
    Dion2Config: ("dion2", dion2),
    Dion3Config: ("dion3", dion3),
    SOAPConfig: ("soap", soap),
    ShampooConfig: ("shampoo", shampoo),
}
_RESEARCH_FAMILIES: dict[type, OptimizerName] = {
    **{cls: family for cls, (family, _) in _RESEARCH_GROUPS.items()},
    LoRAFAConfig: "lora_fa",
    LoRAProConfig: "lora_pro",
}

# Families whose state is not two moments per parameter: matrix leaves keep no
# second moment, and Schedule-Free adds an averaged sequence. Their estimates
# come from the shapes of the initialized state.
_TRACED_STATE_FAMILIES = frozenset(
    (
        *_RESEARCH_FAMILIES.values(),
        "galore_adamw",
        "apollo_adamw",
        "muon_adam",
        "normuon_adam",
        "aurora_adam",
        "prism_adam",
        "schedule_free_adam",
    )
)

_METHOD_FAMILIES: dict[type, OptimizerName] = {
    **_RESEARCH_FAMILIES,
    GaLoreConfig: "galore_adamw",
    APOLLOConfig: "apollo_adamw",
    MuonConfig: "muon_adam",
    NorMuonConfig: "normuon_adam",
    AuroraConfig: "aurora_adam",
    PrismConfig: "prism_adam",
    KronConfig: "kron_adam",
    ScheduleFreeConfig: "schedule_free_adam",
}


def _keyed_matrix_factory(key, *, factory, options):
    if factory is dion:
        return factory(**{**options, "key": key})
    if factory is apollo_adamw:
        seed = jax.random.bits(jax.random.fold_in(key, options["projection_seed"]), ())
        return factory(**{**options, "projection_seed": seed})
    return factory(**options)


def _build_research_transform(
    plan,
    method,
    optimizer,
    groups,
    schedule,
    precision,
    gradient_policy,
    key,
    convolution_spec=None,
):
    _require_optimizer_schedule_clock(schedule, optimizer.name)
    if jnp.dtype(precision.moment_dtype) != jnp.float32:
        raise ValueError(f"{optimizer.name} requires FP32 moment storage.")
    if optimizer.use_magma or optimizer.nesterov or optimizer.eps_root:
        raise ValueError(
            f"{optimizer.name} does not accept generic Magma, Nesterov or eps_root overrides."
        )
    if any(g.optimizer not in (optimizer.name, "adamw") for g in groups):
        raise ValueError(f"{optimizer.name} requires consistent optimizer groups.")
    paired = None
    if isinstance(method, (LoRAFAConfig, LoRAProConfig)):
        paired = adapter_transform(plan, method, optimizer, groups, schedule)
        if not any(group.optimizer == "adamw" for group in groups):
            return paired
    root_key = _fresh_prng_key(key)
    transforms = {
        group.source_label: _adamw_for_group(
            group,
            build_schedule(schedule, peak_lr=group.effective_lr),
            optimizer,
            precision,
            gradient_policy,
            jax.random.fold_in(root_key, index),
        )
        for index, group in enumerate(groups)
        if group.optimizer == "adamw"
    }
    if paired is not None:
        # A pair may span labels. Keep its update joint, then send all
        # processed leaves through one identity mask in the AdamW partition.
        native = next(g.source_label for g in groups if g.optimizer != "adamw")
        labels = jax.tree.map(
            lambda label: label if label in transforms else native, plan.labels
        )
        transforms[native] = optax.identity()
        return optax.chain(paired, _multi_transform(transforms, labels))

    _, factory = _RESEARCH_GROUPS[type(method)]
    options = asdict(method)
    if isinstance(method, SOAPConfig):
        options.update(b1=optimizer.b1, b2=optimizer.b2, eps=optimizer.eps)
    if isinstance(method, (DionConfig, Dion2Config, Dion3Config)):
        options.update(adam_b1=optimizer.b1, adam_b2=optimizer.b2, eps=optimizer.eps)
    for index, group in enumerate(groups):
        if group.optimizer == "adamw":
            continue
        lr = build_schedule(schedule, peak_lr=group.effective_lr)
        group_key = jax.random.fold_in(root_key, index)
        group_options = (
            {**options, "key": group_key} if isinstance(method, DionConfig) else options
        )
        if convolution_spec is None:
            transforms[group.source_label] = factory(
                lr, weight_decay=group.weight_decay_value, **group_options
            )
        else:
            create = partial(
                _keyed_matrix_factory,
                factory=factory,
                options={
                    **group_options,
                    "learning_rate": lr,
                    "weight_decay": group.weight_decay_value,
                },
            )
            transforms[group.source_label] = partition_convolutions(
                create,
                convolution_spec,
                key=group_key,
                fallback=adamw(
                    lr,
                    weight_decay=group.weight_decay_value,
                    b1=optimizer.b1,
                    b2=optimizer.b2,
                    eps=optimizer.eps,
                ),
            )
    return _multi_transform(transforms, plan.labels)


def _resolve_method(method: OptimizerMethod | None, optimizer: OptimizerConfig | None):
    if method is None and optimizer is not None:
        if optimizer.name in ("lora_fa", "lora_pro", "galore_adamw"):
            raise ValueError(f"{optimizer.name} requires an explicit method config.")
        cls = next(
            (cls for cls, name in _METHOD_FAMILIES.items() if name == optimizer.name),
            None,
        )
        method = None if cls is None else cls()
    if method is None:
        return None, optimizer
    family = _METHOD_FAMILIES.get(type(method))
    if family is None:
        raise ValueError(f"Unsupported training method {type(method).__name__}.")
    if optimizer is not None:
        if optimizer.name not in ("adamw", family):
            raise ValueError(
                f"{type(method).__name__} cannot configure {optimizer.name}."
            )
        if (
            isinstance(method, ScheduleFreeConfig)
            and optimizer.name == "adamw"
            and not method.schedule_free_plus
        ):
            # Schedule-Free's momentum is the interpolation coefficient sf_b1.
            # AdamW's first moment would be a second momentum on top of it; only
            # ScheduleFree+ keeps one. A config named schedule_free_adam opts in.
            optimizer = replace(optimizer, b1=0.0)
        return method, replace(optimizer, name=family)
    if isinstance(method, SOAPConfig):
        optimizer = OptimizerConfig(
            name=family, base_lr=0.003, b1=0.95, b2=0.95, eps=1e-8, weight_decay=0.01
        )
    elif isinstance(method, AdafactorConfig):
        optimizer = OptimizerConfig(name=family, base_lr=0.01, weight_decay=0)
    elif isinstance(method, (DionConfig, Dion2Config, Dion3Config)):
        optimizer = OptimizerConfig(
            name=family, base_lr=0.01, b2=0.95, eps=1e-8, weight_decay=0.01
        )
    elif isinstance(method, APOLLOConfig):
        optimizer = OptimizerConfig(
            name=family, base_lr=0.001, eps=method.eps, weight_decay=method.weight_decay
        )
    elif isinstance(method, ScheduleFreeConfig):
        optimizer = OptimizerConfig(
            name=family,
            base_lr=0.0025,
            b1=0.9 if method.schedule_free_plus else 0.0,
            b2=0.95 if method.schedule_free_plus else 0.999,
            eps=1e-8,
            weight_decay=0.0,
        )
    else:
        optimizer = OptimizerConfig(
            name=family,
            base_lr=0.001 if isinstance(method, (GaLoreConfig, LoRAFAConfig)) else 5e-4,
            eps=1e-6 if isinstance(method, (GaLoreConfig, LoRAFAConfig)) else 1e-8,
            weight_decay=0.0,
        )
    return method, optimizer


def compile_optimizer(
    plan: TrainingPlanProtocol,
    *,
    recipe: OptimizerRecipe | None = None,
    method: OptimizerMethod | None = None,
    lora_plus: LoRAPlusConfig | None = None,
    key: jax.Array | None = None,
    optimizer: OptimizerConfig | None = None,
    schedule: ScheduleConfig | None = None,
    gradient_policy: GradientPolicy | None = None,
    accumulation: AccumulationConfig | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    sharding: ShardingPolicy | None = None,
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    convolution_spec: Any = None,
    group_rules: Iterable[GroupRule] | None = None,
    total_steps: int | None = None,
    allow_empty_groups: bool = False,
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
) -> OptimizerBundle:
    """Compile a structural training plan into an Optax transformation.

    For a matrix optimizer, convolution_spec selects the treatment of convolution
    weights. Supply a matching tree of ConvLayout, MatrixDimensionNumbers and None,
    or use "fourier", "flatten" or "delegate" on an Equinox plan.
    """

    _validate_projection_mode(
        project_params_fn,
        project_params_takes_frozen,
        caller="compile_optimizer",
    )
    if recipe is not None:
        recipe_method = getattr(recipe, "method", None)
        if (
            schedule is None
            and isinstance(method, ScheduleFreeConfig)
            and not isinstance(recipe_method, ScheduleFreeConfig)
        ):
            # The recipe's schedule was written for another optimizer. Iterate
            # averaging replaces its decay phase and warmup stays, so the
            # schedule keeps its warmup slots and then holds the peak. A recipe
            # or schedule argument written for Schedule-Free is used as given.
            schedule = replace(recipe.schedule, end_lr_ratio=1.0)
        method = method if method is not None else recipe_method
        lora_plus = (
            lora_plus if lora_plus is not None else getattr(recipe, "lora_plus", None)
        )
        optimizer = recipe.optimizer if optimizer is None else optimizer
        schedule = recipe.schedule if schedule is None else schedule
        gradient_policy = (
            recipe.gradient_policy if gradient_policy is None else gradient_policy
        )
        accumulation = recipe.accumulation if accumulation is None else accumulation
        precision = recipe.precision if precision is None else precision
        if sharding is None:
            sharding = getattr(recipe, "sharding", None)
        if state_quantization is None:
            state_quantization = getattr(recipe, "state_quantization", None)
        if ema is None:
            ema = getattr(recipe, "ema", None)
        if swa is None:
            swa = getattr(recipe, "swa", None)
        if group_rules is None:
            group_rules = recipe.group_rules

    group_rules = tuple(group_rules or ())
    raw_optimizer_b1 = None if optimizer is None else optimizer.b1
    method, optimizer = _resolve_method(method, optimizer)
    if method is not None:
        if schedule is None:
            schedule = ScheduleConfig(
                kind="adafactor_relative"
                if isinstance(method, AdafactorConfig)
                else "constant"
            )
        if gradient_policy is None:
            gradient_policy = GradientPolicy(clip_global_norm=None)
    optimizer = OptimizerConfig() if optimizer is None else optimizer
    candidate_sf_adam_b1 = (
        optimizer.b1 if raw_optimizer_b1 is None else raw_optimizer_b1
    )
    sf_adam_b1 = 0.9 if candidate_sf_adam_b1 == 0.0 else candidate_sf_adam_b1
    schedule = ScheduleConfig() if schedule is None else schedule
    gradient_policy = GradientPolicy() if gradient_policy is None else gradient_policy
    accumulation = AccumulationConfig() if accumulation is None else accumulation
    precision = PrecisionConfig() if precision is None else precision
    sharding = ShardingPolicy() if sharding is None else sharding
    gradient_policy = _with_sharding_norm_axes(gradient_policy, sharding)
    ema = EMAConfig() if ema is None else ema
    swa = SWAConfig() if swa is None else swa
    ema, swa = _resolve_averaging_sources(
        ema,
        swa,
        default_source_view="schedule_free_eval"
        if isinstance(method, ScheduleFreeConfig)
        else "optimizer",
    )
    state_quantization = (
        StateQuantizationConfig() if state_quantization is None else state_quantization
    )
    if precision.master_params == "split" and isinstance(method, ScheduleFreeConfig):
        raise ValueError(
            "PrecisionConfig(master_params='split') is not supported with "
            "ScheduleFreeConfig."
        )
    if state_quantization.enabled:
        resolved_codec = state_quantization.resolved_codec()
        if optimizer.use_magma:
            raise ValueError(
                "StateQuantizationConfig cannot be combined with "
                "OptimizerConfig(use_magma=True)."
            )
        if type(method) in _RESEARCH_FAMILIES:
            raise ValueError(
                f"StateQuantizationConfig is not supported for {optimizer.name!r}."
            )
        if isinstance(method, (GaLoreConfig, APOLLOConfig)):
            if _codec_is_ema_only(resolved_codec):
                raise ValueError(
                    f"{optimizer.name} does not support EMA-only codec "
                    f"{resolved_codec.codec_id!r}; use SplitCodec(stochastic_rounding=False)."
                )
            if resolved_codec.needs_prng_key("mu") or resolved_codec.needs_prng_key(
                "nu"
            ):
                raise ValueError(
                    f"{optimizer.name} does not support stochastic codecs; "
                    "use SplitCodec(stochastic_rounding=False)."
                )
        if (
            isinstance(method, (MuonConfig, NorMuonConfig, AuroraConfig, PrismConfig))
            and getattr(method, "momentum_accumulator", "ema") == "heavy_ball"
            and _codec_is_ema_only(resolved_codec)
        ):
            raise ValueError(
                f"{optimizer.name} with momentum_accumulator='heavy_ball' does not "
                f"support EMA-only codec {resolved_codec.codec_id!r}; use SplitCodec."
            )

    normalized = validate_plan(plan, allow_empty_groups=allow_empty_groups)
    if isinstance(convolution_spec, str):
        convolution_spec = equinox_convolution_spec(
            normalized.trainable, mode=convolution_spec
        )
    if convolution_spec is not None and not isinstance(
        method,
        (
            MuonConfig,
            NorMuonConfig,
            PrismConfig,
            AuroraConfig,
            DionConfig,
            Dion2Config,
            Dion3Config,
            GaLoreConfig,
            APOLLOConfig,
        ),
    ):
        raise ValueError("This optimizer does not use a convolution matrix layout.")
    _validate_complex_plan_compatibility(
        normalized.trainable,
        family="adamw"
        if isinstance(
            method, (MuonConfig, NorMuonConfig, AuroraConfig, PrismConfig, KronConfig)
        )
        else optimizer.name,
        caution=optimizer.caution,
        moment_dtype=precision.moment_dtype,
        state_quantization_enabled=state_quantization.enabled,
    )
    _validate_builder_precision(
        normalized.trainable,
        precision,
        accumulation,
        family="kron" if isinstance(method, KronConfig) else optimizer.name,
    )
    schedule = schedule.resolved(total_steps)
    if lora_plus is not None:
        if optimizer.lora_b_lr_ratio is not None:
            raise ValueError("Specify a single LoRA+ ratio policy.")
        group_rules = (*lora_plus_rules(normalized.groups, lora_plus), *group_rules)
    compiled_groups = compile_groups(
        normalized.groups,
        optimizer,
        group_rules,
        total_updates=schedule.total_updates,
    )
    if precision.master_params == "split":
        _check_no_bf16_qat_latent_weights(
            normalized.trainable,
            groups=compiled_groups,
            labels=normalized.labels,
            caller="compile_optimizer",
        )
    if not state_quantization.enabled and any(
        group.optimizer == "adamw8" for group in compiled_groups
    ):
        raise ValueError("adamw8 groups require StateQuantizationConfig(enabled=True).")
    rule_warnings = unmatched_rule_warnings(normalized.groups, group_rules)
    quant_param_labels = {
        group.source_label
        for group in compiled_groups
        if group_forces_fp32_moments(group)
    }
    flora_exclude_mask = jax.tree.map(
        lambda label: None if label is None else (str(label) in quant_param_labels),
        normalized.labels,
        is_leaf=lambda x: x is None,
    )
    group_freeze_steps = {
        group.source_label: group.freeze_after_steps
        for group in compiled_groups
        if group.freeze_after_steps is not None
    }
    method_config = {}
    warnings = []
    projected_labels: frozenset[str] = frozenset()
    common: dict[str, Any] = {
        "labels": normalized.labels,
        "groups": compiled_groups,
        "optimizer": optimizer,
        "schedule": schedule,
        "gradient_policy": gradient_policy,
        "accumulation": accumulation,
        "precision": precision,
        "group_freeze_steps": group_freeze_steps,
        "flora_exclude_mask": flora_exclude_mask,
    }
    if optimizer.use_magma:
        if isinstance(
            method,
            (
                ScheduleFreeConfig,
                MuonConfig,
                NorMuonConfig,
                AuroraConfig,
                PrismConfig,
                KronConfig,
            ),
        ):
            raise ValueError(f"The {optimizer.name} plan builder does not apply Magma.")
        if isinstance(method, (GaLoreConfig, APOLLOConfig)) and not any(
            group.optimizer == "adamw" for group in compiled_groups
        ):
            raise ValueError(
                "Magma requires an explicit AdamW group in a projected optimizer plan."
            )
    if isinstance(method, ScheduleFreeConfig):
        tx = _build_grouped_schedule_free_transform(
            **common,
            **asdict(method),
            state_quantization=state_quantization,
            adam_b1=sf_adam_b1,
            project_params_fn=project_params_fn,
            project_params_takes_frozen=project_params_takes_frozen,
            key=key,
        )
        method_config = _schedule_free_method_config(
            schedule,
            weighting_mode=method.weighting_mode,
            schedule_free_plus=method.schedule_free_plus,
        )
        method_config["config"].update(asdict(method))
        if any(group.optimizer == "adamw" for group in compiled_groups):
            # The resolved optimizer b1 can be zero even when plain AdamW
            # groups retain the recipe's first moment.
            method_config["adam_b1"] = sf_adam_b1
    elif isinstance(
        method, (MuonConfig, NorMuonConfig, AuroraConfig, PrismConfig, KronConfig)
    ):
        family_name = optimizer.name.removesuffix("_adam")
        family_kwargs = asdict(method)
        momentum = family_kwargs.pop(
            "beta1" if isinstance(method, (MuonConfig, NorMuonConfig)) else "beta"
        )
        if isinstance(method, MuonConfig):
            family_kwargs.pop("fallback_optimizer")
        if isinstance(method, KronConfig):
            family_kwargs["precond_dtype"] = precision.preconditioner_dtype
        common["optimizer"] = replace(optimizer, b1=momentum)
        tx = _build_grouped_hybrid_transform(
            **common,
            state_quantization=state_quantization,
            family=family_name,
            adam_b1=optimizer.b1,
            adam_b2=optimizer.b2,
            adam_eps=optimizer.eps,
            key=key,
            family_kwargs=family_kwargs
            if convolution_spec is None
            else {
                **family_kwargs,
                f"{family_name}_weight_dimension_numbers": convolution_spec,
            },
        )
        method_config = _hybrid_method_config(
            family_name,
            method.to_dict() if isinstance(method, MuonConfig) else family_kwargs,
        )
        if isinstance(method, KronConfig):
            method_config["precond_dtype"] = jnp.dtype(
                precision.preconditioner_dtype
            ).name
        method_config.update(asdict(method))
        if not isinstance(method, KronConfig) or any(
            g.optimizer == "adamw" for g in compiled_groups
        ):
            method_config["adam_b1"] = optimizer.b1
        warnings = list(_hybrid_profile_warnings(family_name))
    elif isinstance(method, GaLoreConfig):
        projected_labels = frozenset(
            g.source_label for g in compiled_groups if g.optimizer == "galore_adamw"
        )
        communication = _estimate_galore_refresh_communication_bytes(
            normalized.trainable,
            normalized.labels,
            method,
            set(projected_labels),
            sharding,
            convolution_spec,
        )
        if communication and not method.allow_gathered_svd:
            raise ValueError(
                "GaLore basis refresh may require a device all-gather. "
                "Enable GaLoreConfig.allow_gathered_svd or exclude partitioned matrices."
            )
        method_config = _galore_method_config(
            method, sharding, refresh_communication_bytes=communication
        )
        tx = _build_projected_transform(
            **common,
            method=method,
            state_quantization=state_quantization,
            key=key,
            convolution_spec=convolution_spec,
        )
        warnings = [
            *_galore_profile_warnings(method),
            *_galore_sharding_warnings(refresh_communication_bytes=communication),
        ]
    elif isinstance(method, APOLLOConfig):
        method_config = _apollo_method_config(method)
        tx = _build_projected_transform(
            **common,
            method=method,
            state_quantization=state_quantization,
            key=key,
            convolution_spec=convolution_spec,
        )
        warnings = list(_apollo_profile_warnings())
    elif type(method) in _RESEARCH_FAMILIES:
        base_tx = _build_research_transform(
            normalized,
            method,
            optimizer,
            compiled_groups,
            schedule,
            precision,
            gradient_policy,
            key,
            convolution_spec,
        )
        method_config = {
            "method": optimizer.name,
            **asdict(method),
            "profile_fidelity": "experimental",
            "reference_validated": False,
        }
        tx = _with_guard_and_accumulation(
            _chain_with_clipping(
                base_tx,
                gradient_policy,
                split_master=(precision.master_params == "split"),
            ),
            gradient_policy,
            accumulation,
            schedule,
            labels=normalized.labels,
            group_freeze_steps=group_freeze_steps,
            flora_exclude_mask=flora_exclude_mask,
        )
    else:
        tx = _build_grouped_transform(
            **common, state_quantization=state_quantization, key=key
        )
    if convolution_spec is not None:
        routes = {}

        group_methods = {g.source_label: g.optimizer for g in compiled_groups}

        def record(p, identity, spec, label):
            if p is None:
                return
            if group_methods[label] != optimizer.name or jnp.iscomplexobj(p):
                routes[identity.logical_id] = {"mode": "delegate"}
            elif isinstance(spec, ConvLayout):
                routes[identity.logical_id] = asdict(spec)
            elif isinstance(spec, MatrixDimensionNumbers):
                routes[identity.logical_id] = {
                    "mode": "matrix",
                    "reduction_axis": spec.reduction_axis,
                    "output_axis": spec.output_axis,
                }
            else:
                routes[identity.logical_id] = {"mode": "delegate"}

        jax.tree.map(
            record,
            normalized.trainable,
            normalized.identities,
            convolution_spec,
            normalized.labels,
            is_leaf=_is_dimension_numbers_leaf,
        )
        method_config.update(
            convolution_routes=routes, matrix_eligibility="explicit_layout"
        )
    tx, eval_fn, views, default_view = _build_averaging(
        tx,
        inner_eval_fn=partial(
            _schedule_free_eval_params,
            project_params_fn=project_params_fn,
            project_params_takes_frozen=project_params_takes_frozen,
        )
        if isinstance(method, ScheduleFreeConfig)
        else None,
        inner_views=("optimizer", "schedule_free")
        if isinstance(method, ScheduleFreeConfig)
        else ("optimizer",),
        inner_default="schedule_free"
        if isinstance(method, ScheduleFreeConfig)
        else "optimizer",
        ema=ema,
        swa=swa,
        total_steps=schedule.total_updates,
        labels=normalized.labels,
        groups=compiled_groups,
        project_params_fn=project_params_fn,
        project_params_takes_frozen=project_params_takes_frozen,
        requires_split_residuals=(precision.master_params == "split"),
    )
    codec_leaf_plans, codec_warnings = _build_codec_leaf_plans_and_warnings(
        normalized.trainable,
        normalized.labels,
        compiled_groups,
        precision,
        state_quantization,
    )
    if _uses_traced_state_estimate(
        optimizer=optimizer,
        groups=compiled_groups,
        precision=precision,
        accumulation=accumulation,
        has_convolution_spec=convolution_spec is not None,
        state_quantization=state_quantization,
    ):
        state_estimate = tree_state_nbytes(
            jax.eval_shape(tx.init, normalized.trainable)
        )
    else:
        state_estimate = estimate_optimizer_state(
            compiled_groups,
            precision,
            state_quantization,
            trainable=normalized.trainable,
            labels=normalized.labels,
        )
    state_policies = _state_policies(
        compiled_groups,
        precision,
        state_quantization,
        optimizer=optimizer,
        method=method,
        projected_labels=projected_labels,
        has_convolution_spec=convolution_spec is not None,
    )
    report = _make_report(
        normalized.fingerprint,
        normalized.logical_id_table_hash,
        normalized.model_state_structure_hash,
        compiled_groups,
        schedule,
        accumulation,
        precision,
        normalized.trainable,
        state_estimate,
        state_quantization=state_quantization,
        state_policies=state_policies,
        warnings=(
            *_report_warnings(normalized.warnings, normalized.trainable, precision),
            *rule_warnings,
            *codec_warnings,
            *warnings,
        ),
        stochastic_bf16_moments=not isinstance(method, (GaLoreConfig, APOLLOConfig)),
    )
    if lora_plus is not None:
        method_config["lora_plus"] = asdict(lora_plus)
    return OptimizerBundle(
        tx=tx,
        method_config=method_config,
        report=report,
        optimizer_config=optimizer,
        schedule_config=schedule,
        gradient_policy=gradient_policy,
        accumulation_config=accumulation,
        precision_config=precision,
        quantization_config=state_quantization,
        sharding_policy=sharding,
        ema_config=ema,
        swa_config=swa,
        eval_fn=eval_fn,
        eval_params_kind=(
            (
                "averaging_schedule_free"
                if ema.enabled or swa.enabled
                else "schedule_free"
            )
            if isinstance(method, ScheduleFreeConfig)
            else ("averaging" if eval_fn is not None else "identity")
        ),
        eval_views=views,
        default_eval_view=default_view,
        project_params_fn=project_params_fn,
        flora_exclude_mask=flora_exclude_mask,
        project_params_takes_frozen=project_params_takes_frozen,
        codec_leaf_plans=codec_leaf_plans,
    )


def optimizer_from_plan(
    plan: TrainingPlanProtocol,
    **kwargs: Any,
) -> OptimizerBundle:
    """Alias for ``compile_optimizer``."""

    return compile_optimizer(plan, **kwargs)


def _with_sharding_norm_axes(
    gradient_policy: GradientPolicy,
    sharding: ShardingPolicy,
) -> GradientPolicy:
    if not sharding.mesh_axes or gradient_policy.axis_name is None:
        return gradient_policy
    if (
        gradient_policy.partition_axis_names is not None
        or gradient_policy.replicated_axis_names is not None
    ):
        return gradient_policy
    return replace(
        gradient_policy,
        partition_axis_names=sharding.parameter_axes or None,
        replicated_axis_names=sharding.data_axes or None,
    )


def _clip_by_policy(gradient_policy: GradientPolicy) -> optax.GradientTransformation:
    if gradient_policy.clip_global_norm is None:
        raise ValueError("clip_global_norm is disabled.")
    return clip_by_global_norm(
        gradient_policy.clip_global_norm,
        axis_name=gradient_policy.axis_name,
        partition_axis_names=gradient_policy.partition_axis_names,
        replicated_axis_names=gradient_policy.replicated_axis_names,
    )


def _apply_gradient_policy(
    tx: optax.GradientTransformation,
    gradient_policy: GradientPolicy,
) -> optax.GradientTransformation:
    if gradient_policy.nonfinite == "none":
        return tx
    if gradient_policy.nonfinite == "skip":
        return always_skip_nonfinite(
            tx,
            alert_threshold=gradient_policy.max_consecutive_nonfinite,
            partition_axis_names=gradient_policy.resolve_partition_axes(),
        )
    if gradient_policy.nonfinite == "raise":
        raise ValueError(
            "GradientPolicy(nonfinite='raise') is unsupported because a pure JIT "
            "Optax transformation cannot promise a Python exception. Use "
            "nonfinite='skip' to reject nonfinite updates."
        )
    raise ValueError(
        f"unknown nonfinite gradient policy: {gradient_policy.nonfinite!r}."
    )


def _with_split_master_params(
    inner: optax.GradientTransformation,
    *,
    enabled: bool,
) -> optax.GradientTransformation:
    """Stateless intermediary reconstructing 24-bit split weights inside accumulation."""
    if not enabled:
        return inner
    inner_tx = optax.with_extra_args_support(inner)

    def init_fn(params):
        return inner_tx.init(params)

    def update_fn(updates, state, params=None, **extra_args):
        master_residuals = extra_args.pop("master_residuals", _UNSET)
        if master_residuals is _UNSET or master_residuals is None:
            raise ValueError(
                "Split-master optimizer update requires master_residuals=..."
            )
        params_24 = (
            None
            if params is None
            else reconstruct_split_params(params, master_residuals)
        )
        return inner_tx.update(updates, state, params_24, **extra_args)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _chain_with_clipping(
    tx: optax.GradientTransformation,
    gradient_policy: GradientPolicy,
    *,
    split_master: bool = False,
) -> optax.GradientTransformation:
    parts = []
    if gradient_policy.clip_global_norm is not None:
        parts.append(_clip_by_policy(gradient_policy))
    parts.append(_with_split_master_params(tx, enabled=split_master))
    # Keep the chain even without clipping: its tuple is part of checkpoint state.
    return optax.chain(*parts)


def _with_guard_and_accumulation(
    tx: optax.GradientTransformation,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    schedule: ScheduleConfig,
    *,
    optimizer_collectives: bool = False,
    labels: Any = None,
    group_freeze_steps: Mapping[str, int] | None = None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    tx = _apply_gradient_policy(tx, gradient_policy)
    if schedule.step_counter == "attempt" and gradient_policy.nonfinite == "skip":
        tx = _consume_rejected_attempts(cast(optax.GradientTransformationExtraArgs, tx))
    if group_freeze_steps:
        tx = freeze_groups(
            tx,
            labels=labels,
            group_freeze_steps=group_freeze_steps,
            step_counter=cast(Any, schedule.step_counter),
        )
    if accumulation.steps > 1:
        has_collectives = (
            optimizer_collectives
            or gradient_policy.axis_name is not None
            or gradient_policy.resolve_partition_axes() is not None
        )
        if accumulation.flora_rank is not None:
            return flora_multisteps(
                tx,
                accumulation,
                has_collectives=has_collectives,
                exclude_mask=flora_exclude_mask,
            )
        return accumulate_gradients(
            tx,
            accumulation,
            has_collectives=has_collectives,
        )
    return tx


def _schedule_config(
    schedule: ScheduleKind | ScheduleConfig,
    total_steps: int | None,
) -> ScheduleConfig:
    if isinstance(schedule, ScheduleConfig):
        return schedule.resolved(total_steps)
    return ScheduleConfig(kind=schedule, total_steps=total_steps)


def _optimizer_axis_name(axis_name: Any) -> str | None:
    return cast(str | None, axis_name)


def _multi_transform(
    transforms: Any,
    labels: Any,
) -> optax.GradientTransformation:
    return cast(
        optax.GradientTransformation,
        optax.multi_transform(
            cast(Mapping[Hashable, optax.GradientTransformation], transforms),
            lambda _: labels,
        ),
    )


def adamw_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-6,
    caution: bool = False,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    lora_b_lr_ratio: float | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    sharding: ShardingPolicy | None = None,
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    **kwargs: Any,
) -> OptimizerBundle:
    """Build grouped AdamW from a training plan.

    ``b1`` and ``b2`` are the moment decay rates. ``eps`` defaults to ``1e-6``,
    not the ``1e-8`` of Optax and PyTorch; pass ``eps=1e-8`` to match them.
    ``precision`` sets master parameters, loss scaling, and parameter rounding.
    ``moment_dtype`` is shorthand for ``precision.moment_dtype``; the default
    stores float32 moments.
    ``gradient_policy`` sets clipping, the nonfinite policy, and collective
    axes; without it the builder clips at ``clip_global_norm`` and skips
    nonfinite updates. ``clip_global_norm`` and ``axis_name`` are shorthands for
    its fields: left at their defaults they defer to ``gradient_policy``, and
    otherwise they must match it.
    ``accumulation`` sets microbatch accumulation, including Flora;
    ``accumulation_steps`` is shorthand for its ``steps`` and follows the same
    rule.
    ``total_steps`` counts schedule intervals of
    ``ScheduleConfig.steps_per_interval`` updates.
    """

    optimizer = OptimizerConfig(
        name="adamw",
        base_lr=base_lr,
        weight_decay=weight_decay,
        b1=b1,
        b2=b2,
        eps=eps,
        caution=caution,
        lora_b_lr_ratio=lora_b_lr_ratio,
        **kwargs,
    )
    schedule_config = _schedule_config(schedule, total_steps)
    return compile_optimizer(
        plan,
        optimizer=optimizer,
        schedule=schedule_config,
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=_resolve_builder_precision(precision, moment_dtype=moment_dtype),
        state_quantization=state_quantization,
        sharding=sharding,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        total_steps=total_steps,
    )


def galore_adamw_from_plan(
    plan: TrainingPlanProtocol,
    *,
    galore: GaLoreConfig,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-6,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    sharding: ShardingPolicy | None = None,
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    **kwargs: Any,
) -> OptimizerBundle:
    """Build grouped GaLore AdamW from a training plan.

    ``b1``, ``b2``, ``eps``, ``precision``, ``moment_dtype``, and
    ``gradient_policy`` behave as in ``adamw_from_plan``. Projected moments narrower than float32 are stored
    with round-to-nearest.
    """

    return compile_optimizer(
        plan,
        method=galore,
        optimizer=OptimizerConfig(
            name="galore_adamw",
            base_lr=base_lr,
            weight_decay=weight_decay,
            b1=b1,
            b2=b2,
            eps=eps,
            **kwargs,
        ),
        schedule=_schedule_config(schedule, total_steps),
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=_resolve_builder_precision(precision, moment_dtype=moment_dtype),
        state_quantization=state_quantization,
        sharding=sharding,
        ema=ema,
        swa=swa,
        group_rules=group_rules,
        total_steps=total_steps,
    )


def apollo_adamw_from_plan(
    plan: TrainingPlanProtocol,
    *,
    apollo: APOLLOConfig | None = None,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float | None = None,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    sharding: ShardingPolicy | None = None,
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    **kwargs: Any,
) -> OptimizerBundle:
    """Build grouped APOLLO AdamW from a training plan.

    ``precision``, ``moment_dtype``, and ``gradient_policy`` behave as in
    ``adamw_from_plan``. Moments narrower than float32 are stored with round-to-nearest.
    """

    apollo = apollo or APOLLOConfig()
    weight_decay = apollo.weight_decay if weight_decay is None else weight_decay
    return compile_optimizer(
        plan,
        method=apollo,
        optimizer=OptimizerConfig(
            name="apollo_adamw",
            base_lr=base_lr,
            weight_decay=weight_decay,
            eps=apollo.eps,
            **kwargs,
        ),
        schedule=_schedule_config(schedule, total_steps),
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=_resolve_builder_precision(precision, moment_dtype=moment_dtype),
        state_quantization=state_quantization,
        sharding=sharding,
        ema=ema,
        swa=swa,
        group_rules=group_rules,
        total_steps=total_steps,
    )


def schedule_free_adam_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "wsd",
    weight_decay: float = 0.0,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    state_dtype: Any | None = None,
    lora_b_lr_ratio: float | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    weighting_mode: str | WeightingMode = WeightingMode.PRACTICAL,
    sf_b1: float = 0.9,
    b1: float | None = None,
    b2: float | None = None,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    schedule_free_plus: bool = False,
    sf_r: float = 0.0,
    sf_c_warmup: int = 0,
    sf_weight_lr_power: float = 2.0,
    sf_use_lr_max: bool | None = None,
    sf_b1_anneal_steps: int = 0,
    sf_b1_max: float | None = 0.965,
    polyak: bool | None = None,
    use_adamc: bool | None = None,
    polyak_beta: float = 0.0,
    polyak_f_star: float = 0.0,
    polyak_axis_name: str | tuple[str, ...] | None = None,
    key: jax.Array | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerBundle:
    """Build grouped Schedule-Free Adam from a training plan.

    ``precision``, ``moment_dtype``, and ``gradient_policy`` behave as in
    ``adamw_from_plan``; ``state_dtype`` separately sets the Schedule-Free averaging state.
    """

    optimizer = OptimizerConfig(
        name="schedule_free_adam",
        base_lr=base_lr,
        weight_decay=weight_decay,
        b1=(0.9 if schedule_free_plus else 0.0) if b1 is None else b1,
        b2=(0.95 if schedule_free_plus else 0.999) if b2 is None else b2,
        eps=eps,
        eps_root=eps_root,
        lora_b_lr_ratio=lora_b_lr_ratio,
    )
    method = ScheduleFreeConfig(
        weighting_mode=weighting_mode,
        sf_b1=sf_b1,
        state_dtype=None if state_dtype is None else jnp.dtype(state_dtype).name,
        schedule_free_plus=schedule_free_plus,
        sf_r=sf_r,
        sf_c_warmup=sf_c_warmup,
        sf_weight_lr_power=sf_weight_lr_power,
        sf_use_lr_max=sf_use_lr_max,
        sf_b1_anneal_steps=sf_b1_anneal_steps,
        sf_b1_max=sf_b1_max,
        polyak=polyak,
        use_adamc=use_adamc,
        polyak_beta=polyak_beta,
        polyak_f_star=polyak_f_star,
        polyak_axis_name=polyak_axis_name,
    )
    return compile_optimizer(
        plan,
        method=method,
        optimizer=optimizer,
        key=key,
        schedule=_schedule_config(schedule, total_steps),
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=_resolve_builder_precision(precision, moment_dtype=moment_dtype),
        state_quantization=state_quantization,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        total_steps=total_steps,
    )


def adamw8_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-6,
    caution: bool = False,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    lora_b_lr_ratio: float | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    sharding: ShardingPolicy | None = None,
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    precision: PrecisionConfig | None = None,
    **kwargs: Any,
) -> OptimizerBundle:
    """Build grouped AdamW with ``Blockwise8Codec`` 8-bit moment state."""

    if state_quantization is None:
        quantization = StateQuantizationConfig(enabled=True, codec=Blockwise8Codec())
    else:
        if not state_quantization.enabled:
            raise ValueError(
                "adamw8_from_plan requires StateQuantizationConfig(enabled=True)."
            )
        if not isinstance(state_quantization.resolved_codec(), Blockwise8Codec):
            raise ValueError(
                "adamw8_from_plan requires a Blockwise8Codec; use adamw_from_plan "
                "or compile_optimizer for other codecs."
            )
        quantization = state_quantization
    codec = cast(Blockwise8Codec, quantization.resolved_codec())
    optimizer = OptimizerConfig(
        name="adamw8",
        base_lr=base_lr,
        weight_decay=weight_decay,
        b1=b1,
        b2=b2,
        eps=eps,
        caution=caution,
        lora_b_lr_ratio=lora_b_lr_ratio,
        **kwargs,
    )
    schedule_config = _schedule_config(schedule, total_steps)
    return compile_optimizer(
        plan,
        optimizer=optimizer,
        schedule=schedule_config,
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=PrecisionConfig(
            moment_dtype=jnp.float32
            if codec.fallback_dtype is None
            else codec.fallback_dtype
        )
        if precision is None
        else precision,
        state_quantization=quantization,
        sharding=sharding,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        total_steps=total_steps,
    )


def hybrid_aurora_adam_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    b1: float = 0.95,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    polar_ns_iters: AuroraPolarSteps = "cans12",
    key: jax.Array | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerBundle:
    """Build grouped Aurora/Adam from a training plan."""

    return _hybrid_optimizer_from_plan(
        plan,
        optimizer_name="aurora_adam",
        method=AuroraConfig(beta=b1, polar_ns_iters=polar_ns_iters),
        total_steps=total_steps,
        base_lr=base_lr,
        schedule=schedule,
        weight_decay=weight_decay,
        clip_global_norm=clip_global_norm,
        gradient_policy=gradient_policy,
        accumulation_steps=accumulation_steps,
        accumulation=accumulation,
        moment_dtype=moment_dtype,
        precision=precision,
        state_quantization=state_quantization,
        axis_name=axis_name,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        key=key,
    )


def hybrid_prism_adam_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    b1: float = 0.95,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    ns_iters: int = 5,
    key: jax.Array | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerBundle:
    """Build grouped PRISM/Adam from a training plan."""

    return _hybrid_optimizer_from_plan(
        plan,
        optimizer_name="prism_adam",
        method=PrismConfig(beta=b1, ns_iters=ns_iters),
        total_steps=total_steps,
        base_lr=base_lr,
        schedule=schedule,
        weight_decay=weight_decay,
        clip_global_norm=clip_global_norm,
        gradient_policy=gradient_policy,
        accumulation_steps=accumulation_steps,
        accumulation=accumulation,
        moment_dtype=moment_dtype,
        precision=precision,
        state_quantization=state_quantization,
        axis_name=axis_name,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        key=key,
    )


def hybrid_kron_adam_from_plan(
    plan: TrainingPlanProtocol,
    *,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    preconditioner_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    b1: float = 0.9,
    preconditioner_update_probability: float = 1.0,
    preconditioner_mode: str | PreconditionerMode = PreconditionerMode.Q0P5EQ1P5,
    key: jax.Array | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerBundle:
    """Build grouped PSGD/Kron from a training plan.

    ``preconditioner_dtype`` is shorthand for ``precision.preconditioner_dtype``.
    Kron stores preconditioner factors in float32 by default.
    ``preconditioner_mode`` selects the same update as standalone ``kron``.
    """

    resolved = _resolve_builder_precision(precision, moment_dtype=moment_dtype)
    if preconditioner_dtype is not None:
        if precision is not None and jnp.dtype(preconditioner_dtype) != jnp.dtype(
            precision.preconditioner_dtype
        ):
            raise ValueError(
                "preconditioner_dtype conflicts with precision.preconditioner_dtype; "
                "pass only one."
            )
        resolved = replace(resolved, preconditioner_dtype=preconditioner_dtype)
    return _hybrid_optimizer_from_plan(
        plan,
        optimizer_name="kron_adam",
        method=KronConfig(
            beta=b1,
            preconditioner_update_probability=preconditioner_update_probability,
            preconditioner_mode=preconditioner_mode,
        ),
        total_steps=total_steps,
        base_lr=base_lr,
        schedule=schedule,
        weight_decay=weight_decay,
        clip_global_norm=clip_global_norm,
        gradient_policy=gradient_policy,
        accumulation_steps=accumulation_steps,
        accumulation=accumulation,
        moment_dtype=None,
        precision=resolved,
        state_quantization=state_quantization,
        axis_name=axis_name,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_eps=1e-8,
        key=key,
    )


def muon_adam_from_plan(
    plan: TrainingPlanProtocol,
    *,
    muon: MuonConfig | None = None,
    total_steps: int | None = None,
    base_lr: float = 5e-4,
    schedule: ScheduleKind | ScheduleConfig = "warmup_cosine",
    weight_decay: float = 0.05,
    clip_global_norm: float | None = 1.0,
    gradient_policy: GradientPolicy | None = None,
    accumulation_steps: int = 1,
    accumulation: AccumulationConfig | None = None,
    moment_dtype: Any | None = None,
    axis_name: str | tuple[str, ...] | None = None,
    group_rules: Iterable[GroupRule] = (),
    ema: EMAConfig | None = None,
    swa: SWAConfig | None = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    key: jax.Array | None = None,
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
) -> OptimizerBundle:
    """Build grouped Muon/AdamW from a training plan."""

    muon = MuonConfig() if muon is None else muon
    return _hybrid_optimizer_from_plan(
        plan,
        optimizer_name="muon_adam",
        method=muon,
        total_steps=total_steps,
        base_lr=base_lr,
        schedule=schedule,
        weight_decay=weight_decay,
        clip_global_norm=clip_global_norm,
        gradient_policy=gradient_policy,
        accumulation_steps=accumulation_steps,
        accumulation=accumulation,
        moment_dtype=moment_dtype,
        precision=precision,
        state_quantization=state_quantization,
        axis_name=axis_name,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        adam_b1=adam_b1,
        adam_b2=adam_b2,
        adam_eps=adam_eps,
        key=key,
    )


def _hybrid_optimizer_from_plan(
    plan: TrainingPlanProtocol,
    *,
    optimizer_name: OptimizerName,
    method: AuroraConfig | PrismConfig | KronConfig | MuonConfig,
    total_steps: int | None,
    base_lr: float,
    schedule: ScheduleKind | ScheduleConfig,
    weight_decay: float,
    clip_global_norm: float | None,
    gradient_policy: GradientPolicy | None,
    accumulation_steps: int,
    accumulation: AccumulationConfig | None,
    moment_dtype: Any | None,
    precision: PrecisionConfig | None,
    state_quantization: StateQuantizationConfig | None,
    axis_name: str | tuple[str, ...] | None,
    group_rules: Iterable[GroupRule],
    ema: EMAConfig | None,
    swa: SWAConfig | None,
    adam_b1: float,
    adam_b2: float,
    adam_eps: float,
    key: jax.Array | None,
) -> OptimizerBundle:
    return compile_optimizer(
        plan,
        method=method,
        key=key,
        optimizer=OptimizerConfig(
            name=optimizer_name,
            base_lr=base_lr,
            weight_decay=weight_decay,
            b1=adam_b1,
            b2=adam_b2,
            eps=adam_eps,
        ),
        schedule=_schedule_config(schedule, total_steps),
        gradient_policy=_resolve_builder_gradient_policy(
            gradient_policy, clip_global_norm=clip_global_norm, axis_name=axis_name
        ),
        accumulation=_resolve_builder_accumulation(
            accumulation, accumulation_steps=accumulation_steps
        ),
        precision=_resolve_builder_precision(precision, moment_dtype=moment_dtype),
        state_quantization=state_quantization,
        group_rules=group_rules,
        ema=ema,
        swa=swa,
        total_steps=total_steps,
    )


def _uses_traced_state_estimate(
    *,
    optimizer: OptimizerConfig,
    groups: tuple[CompiledGroup, ...],
    precision: PrecisionConfig,
    accumulation: AccumulationConfig,
    has_convolution_spec: bool,
    state_quantization: StateQuantizationConfig | None = None,
) -> bool:
    if state_quantization is not None and state_quantization.enabled:
        return True
    if optimizer.name in _TRACED_STATE_FAMILIES or optimizer.name == "kron_adam":
        return True
    if accumulation.steps > 1 or accumulation.flora_rank is not None:
        return True
    if has_convolution_spec:
        return True
    if any(group.optimizer != optimizer.name for group in groups):
        return True
    if any(group.freeze_after_steps is not None for group in groups):
        return True
    return jnp.dtype(precision.moment_dtype) != jnp.dtype(jnp.float32) and any(
        group_forces_fp32_moments(group) for group in groups
    )


def _group_moment_storage(
    group: CompiledGroup,
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig | None,
) -> Any:
    if group_forces_fp32_moments(group):
        return jnp.dtype(jnp.float32)
    if state_quantization is not None and state_quantization.enabled:
        if quantize_group_state(group, state_quantization):
            return _bind_fallback_dtype(
                state_quantization.resolved_codec(), precision.moment_dtype
            )
        return jnp.dtype(jnp.float32)
    return jnp.dtype(precision.moment_dtype)


def _build_codec_leaf_plans_and_warnings(
    trainable: Any,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig,
) -> tuple[dict[str, dict[str, dict[str, Any]]], tuple[str, ...]]:
    if not state_quantization.enabled:
        return {}, ()
    codec = state_quantization.resolved_codec()
    bound_codec = _bind_fallback_dtype(codec, precision.moment_dtype)
    groups_by_label = {group.source_label: group for group in groups}
    entries, structure = jax.tree_util.tree_flatten_with_path(
        trainable, is_leaf=lambda x: x is None
    )
    label_leaves = structure.flatten_up_to(labels)
    plans: dict[str, dict[str, dict[str, Any]]] = {}
    warnings_list: list[str] = []

    def _companded_for_role(c: StateCodec, role: str) -> CompandedCodec | None:
        if isinstance(c, PairedStateCodec):
            sub = c.mu if role == "mu" else c.nu
            return sub if isinstance(sub, CompandedCodec) else None
        return c if isinstance(c, CompandedCodec) else None

    for (path, leaf), label in zip(entries, label_leaves, strict=True):
        if leaf is None or label is None:
            continue
        param_key = _format_tokens(_path_tokens(path))
        group = groups_by_label[str(label)]
        if group_forces_fp32_moments(group):
            entry = {
                "codec_id": None,
                "group_axis": None,
                "fallback_reason": "quant_param_terms",
            }
            plans[param_key] = {"mu": entry, "nu": entry}
            continue
        if not quantize_group_state(group, state_quantization):
            entry = {
                "codec_id": None,
                "group_axis": None,
                "fallback_reason": "keep_fp32_tags",
            }
            plans[param_key] = {"mu": entry, "nu": entry}
            continue

        mu_plan = bound_codec.inspect_leaf(
            leaf, role="mu", resolved_fallback=precision.moment_dtype
        )
        nu_plan = bound_codec.inspect_leaf(
            leaf, role="nu", resolved_fallback=precision.moment_dtype
        )
        plans[param_key] = {
            "mu": {
                "codec_id": mu_plan.codec_id,
                "group_axis": mu_plan.group_axis,
                "fallback_reason": mu_plan.fallback_reason,
            },
            "nu": {
                "codec_id": nu_plan.codec_id,
                "group_axis": nu_plan.group_axis,
                "fallback_reason": nu_plan.fallback_reason,
            },
        }
        for role_name, role_plan in (("mu", mu_plan), ("nu", nu_plan)):
            role_codec = (
                (codec.mu if role_name == "mu" else codec.nu)
                if isinstance(codec, PairedStateCodec)
                else codec
            )
            role_fb = role_codec.resolved_fallback_dtype(precision.moment_dtype).name
            if role_plan.fallback_reason == "incompatible_shape":
                warnings_list.append(
                    f"Leaf {param_key} ({role_name}, shape={tuple(leaf.shape)}) fell back "
                    f"from {role_codec.codec_id!r} to {role_fb} due to incompatible_shape."
                )
            companded = _companded_for_role(codec, role_name)
            if (
                companded is not None
                and role_plan.encoded
                and role_plan.group_axis is not None
            ):
                sharding = getattr(leaf, "sharding", None)
                if isinstance(sharding, NamedSharding):
                    ax = role_plan.group_axis
                    axis_spec = sharding.spec[ax] if ax < len(sharding.spec) else None
                    if axis_spec is not None:
                        axes = (
                            (axis_spec,)
                            if isinstance(axis_spec, str)
                            else tuple(axis_spec)
                        )
                        mesh_prod = math.prod(sharding.mesh.shape[a] for a in axes)
                        if mesh_prod > 1 and (
                            (int(leaf.shape[ax]) // mesh_prod) % companded.group_size
                            != 0
                        ):
                            warnings_list.append(
                                f"Leaf {param_key} has local extent "
                                f"{int(leaf.shape[ax]) // mesh_prod} along sharded "
                                f"group_axis={ax}, which is not divisible by "
                                f"group_size={companded.group_size}; scales will "
                                "replicate along that axis and may incur halo "
                                f"communication (set forbidden_axes=({ax},) to group "
                                "along an unsharded axis)."
                            )
    return plans, tuple(dict.fromkeys(warnings_list))


def estimate_optimizer_state(
    groups: tuple[CompiledGroup, ...],
    precision: PrecisionConfig | None = None,
    state_quantization: StateQuantizationConfig | None = None,
    *,
    trainable: Any | None = None,
    labels: Any | None = None,
) -> int:
    """Estimate first- and second-moment state bytes for compiled groups."""

    precision = PrecisionConfig() if precision is None else precision
    state_quantization = (
        StateQuantizationConfig() if state_quantization is None else state_quantization
    )
    if not state_quantization.enabled:
        if trainable is not None and labels is not None:
            groups_by_label = {group.source_label: group for group in groups}
            total = 0
            for leaf, label in zip(
                jax.tree.leaves(trainable, is_leaf=lambda x: x is None),
                jax.tree.leaves(labels, is_leaf=lambda x: x is None),
                strict=True,
            ):
                if leaf is None or label is None:
                    continue
                group = groups_by_label[str(label)]
                storage = (
                    jnp.float32
                    if group_forces_fp32_moments(group)
                    else precision.moment_dtype
                )
                mu, nu = adam_moment_dtypes(leaf.dtype, storage)
                total += int(leaf.size * (mu.itemsize + nu.itemsize))
            return total

        if trainable is not None:

            def bytes_per_parameter(dtype):
                mu, nu = adam_moment_dtypes(dtype, precision.moment_dtype)
                return mu.itemsize + nu.itemsize

            return sum(
                leaf.size * bytes_per_parameter(leaf.dtype)
                for leaf in jax.tree.leaves(trainable)
            )

        total = 0
        for group in groups:
            storage = (
                jnp.float32
                if group_forces_fp32_moments(group)
                else precision.moment_dtype
            )
            mu, nu = adam_moment_dtypes(jnp.float32, storage)
            total += group.param_count * (mu.itemsize + nu.itemsize)
        return total

    if trainable is None or labels is None:
        raise ValueError(
            "trainable and labels are required for quantized state estimation."
        )
    groups_by_label = {group.source_label: group for group in groups}
    bound_codec = _bind_fallback_dtype(
        state_quantization.resolved_codec(), precision.moment_dtype
    )
    total = 0
    for leaf, label in zip(
        jax.tree.leaves(trainable, is_leaf=lambda x: x is None),
        jax.tree.leaves(labels, is_leaf=lambda x: x is None),
        strict=True,
    ):
        if leaf is None or label is None:
            continue
        group = groups_by_label[str(label)]
        if group_forces_fp32_moments(group) or not quantize_group_state(
            group, state_quantization
        ):
            mu, nu = adam_moment_dtypes(leaf.dtype, jnp.float32)
            total += int(leaf.size * (mu.itemsize + nu.itemsize))
            continue
        abstract_pair = jax.eval_shape(
            lambda x: (
                bound_codec.init_leaf(x, role="mu"),
                bound_codec.init_leaf(x, role="nu"),
            ),
            leaf,
        )
        total += tree_state_nbytes(abstract_pair)
    return total


def _build_grouped_hybrid_transform(
    *,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
    schedule: ScheduleConfig,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig,
    family: str,
    adam_b1: float,
    adam_b2: float,
    adam_eps: float,
    key: jax.Array | None,
    family_kwargs: dict[str, Any],
    group_freeze_steps: Mapping[str, int] | None = None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    root_key = _fresh_prng_key(key)
    transforms = {}
    for index, group in enumerate(groups):
        if group.optimizer not in (optimizer.name, "adamw"):
            raise NotImplementedError(
                f"Unsupported optimizer {group.optimizer!r} for {optimizer.name!r} builder."
            )
        lr_schedule = build_schedule(
            schedule,
            peak_lr=group.effective_lr,
            total_steps=schedule.total_steps,
        )
        group_key = jax.random.fold_in(root_key, index)
        moment_storage = _group_moment_storage(group, precision, state_quantization)
        if group.optimizer == "adamw":
            adam_nesterov = (
                optimizer.nesterov
                if family_kwargs.get("adam_nesterov") is None
                else family_kwargs["adam_nesterov"]
            )
            transforms[group.source_label] = adamw(
                learning_rate=lr_schedule,
                b1=adam_b1,
                b2=adam_b2,
                eps=adam_eps,
                eps_root=optimizer.eps_root,
                mu_dtype=moment_storage,
                weight_decay=group.weight_decay_value,
                nesterov=adam_nesterov,
                use_magma=False,
                axis_name=_optimizer_axis_name(gradient_policy.axis_name),
                key=group_key,
            )
            continue
        transforms[group.source_label] = _hybrid_group_transform(
            family,
            learning_rate=lr_schedule,
            weight_decay=group.weight_decay_value,
            b1=optimizer.b1,
            adam_b1=adam_b1,
            adam_b2=adam_b2,
            adam_eps=adam_eps,
            moment_dtype=moment_storage,
            axis_name=_optimizer_axis_name(gradient_policy.axis_name),
            key=group_key,
            family_kwargs=family_kwargs,
        )

    tx = _chain_with_clipping(
        _multi_transform(transforms, labels),
        gradient_policy,
        split_master=(precision.master_params == "split"),
    )
    return _with_guard_and_accumulation(
        tx,
        gradient_policy,
        accumulation,
        schedule,
        labels=labels,
        group_freeze_steps=group_freeze_steps,
        flora_exclude_mask=flora_exclude_mask,
    )


def _hybrid_group_transform(
    family: str,
    *,
    learning_rate: Any,
    weight_decay: float,
    b1: float,
    adam_b1: float,
    adam_b2: float,
    adam_eps: float,
    moment_dtype: Any,
    axis_name: str | None,
    key: jax.Array,
    family_kwargs: dict[str, Any],
) -> optax.GradientTransformation:
    shared: dict[str, Any] = {
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "mu_dtype": moment_dtype,
        "key": key,
        **family_kwargs,
    }
    if family == "kron":
        return kron(b1=b1, axis_name=axis_name, **shared)
    shared.update(adam_b1=adam_b1, adam_b2=adam_b2, adam_eps=adam_eps)
    if family == "normuon":
        return normuon(beta1=b1, **shared)
    if family == "muon":
        return auxinax_muon(beta1=b1, **shared)
    if family in ("aurora", "prism"):
        factory = aurora if family == "aurora" else prism
        return factory(b1=b1, axis_name=axis_name, **shared)
    raise ValueError(f"unknown hybrid optimizer family: {family!r}.")


def _build_grouped_schedule_free_transform(
    *,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
    schedule: ScheduleConfig,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig,
    weighting_mode: str | WeightingMode,
    sf_b1: float,
    state_dtype: Any | None,
    key: jax.Array | None,
    schedule_free_plus: bool,
    sf_r: float,
    sf_c_warmup: int,
    sf_weight_lr_power: float,
    sf_use_lr_max: bool | None,
    sf_b1_anneal_steps: int,
    sf_b1_max: float | None,
    polyak: bool | None,
    use_adamc: bool | None,
    polyak_beta: float,
    polyak_f_star: float,
    polyak_axis_name: str | tuple[str, ...] | None,
    adam_b1: float = 0.9,
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
    group_freeze_steps: Mapping[str, int] | None = None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    _require_optimizer_schedule_clock(schedule, "schedule_free_adam")
    root_key = _fresh_prng_key(key)
    polyak_enabled = _resolve_sf_bool(schedule_free_plus, polyak)
    use_adamc_enabled = _resolve_sf_bool(schedule_free_plus, use_adamc)
    use_lr_max_enabled = _resolve_sf_bool(schedule_free_plus, sf_use_lr_max)

    transforms = {}
    lr_schedules = {}
    decay_mask = _decay_mask_from_labels(labels, groups)
    sf_by_label = {
        group.source_label: (group.optimizer == "schedule_free_adam")
        for group in groups
    }
    if sf_b1_anneal_steps > 0 and sf_b1_max not in (None, sf_b1):
        # A frozen y and z must keep their interpolation coefficient for x
        # to stay fixed. All participating groups share that scalar in state.
        end = sf_b1_anneal_steps + 1
        horizons = {
            end if g.freeze_after_steps is None else min(g.freeze_after_steps, end)
            for g in groups
            if g.leaf_count and sf_by_label[g.source_label]
        }
        if len(horizons) > 1:
            raise ValueError(
                "Schedule-Free groups need the same freeze horizon during "
                "sf_b1 annealing. Freeze them together or after annealing."
            )
    averaging_mask = jax.tree.map(
        lambda label: None if label is None else sf_by_label[str(label)],
        labels,
        is_leaf=lambda x: x is None,
    )
    for index, group in enumerate(groups):
        if group.optimizer not in ("schedule_free_adam", "adamw"):
            raise NotImplementedError(f"Unsupported optimizer: {group.optimizer!r}.")
        is_sf_group = group.optimizer == "schedule_free_adam"
        lr_schedule = build_schedule(
            schedule,
            peak_lr=group.effective_lr,
            total_steps=schedule.total_steps,
        )
        lr_schedules[group.source_label] = lr_schedule
        inner_weight_decay = (
            0.0 if (use_adamc_enabled and is_sf_group) else group.weight_decay_value
        )
        group_b1 = optimizer.b1 if is_sf_group else adam_b1
        moment_storage = _group_moment_storage(group, precision, state_quantization)
        group_key = jax.random.fold_in(root_key, index)
        transforms[group.source_label] = adamw(
            learning_rate=lr_schedule,
            b1=group_b1,
            b2=optimizer.b2,
            eps=optimizer.eps,
            eps_root=optimizer.eps_root,
            mu_dtype=moment_storage,
            weight_decay=inner_weight_decay,
            nesterov=optimizer.nesterov,
            use_magma=False,
            axis_name=_optimizer_axis_name(gradient_policy.axis_name),
            key=group_key,
        )

    base_optimizer = _chain_with_clipping(
        _multi_transform(transforms, labels),
        gradient_policy,
        split_master=(precision.master_params == "split"),
    )
    adamc_weight_decay = (
        _single_adamc_weight_decay(groups) if use_adamc_enabled else 0.0
    )

    def learning_rate_tree(count, params):
        del params
        return jax.tree.map(
            lambda label: None if label is None else lr_schedules[label](count),
            labels,
            is_leaf=lambda x: x is None,
        )

    tx = schedule_free(
        base_optimizer=base_optimizer,
        learning_rate=learning_rate_tree,
        b1=sf_b1,
        weighting_mode=weighting_mode,
        state_dtype=state_dtype,
        key=root_key,
        r=sf_r,
        c_warmup=sf_c_warmup,
        weight_lr_power=sf_weight_lr_power,
        use_lr_max=use_lr_max_enabled,
        b1_anneal_steps=sf_b1_anneal_steps,
        b1_max=sf_b1_max,
        polyak=polyak_enabled,
        polyak_beta=polyak_beta,
        polyak_f_star=polyak_f_star,
        polyak_axis_name=polyak_axis_name,
        lr_max_init=optimizer.eps,
        adamc_weight_decay=adamc_weight_decay,
        adamc_weight_decay_mask=decay_mask,
        averaging_mask=averaging_mask,
        project_params_fn=project_params_fn,
        project_params_takes_frozen=project_params_takes_frozen,
    )
    return _with_guard_and_accumulation(
        tx,
        gradient_policy,
        accumulation,
        schedule,
        optimizer_collectives=polyak_axis_name is not None,
        labels=labels,
        group_freeze_steps=group_freeze_steps,
        flora_exclude_mask=flora_exclude_mask,
    )


def _adamw_for_group(
    group: CompiledGroup,
    lr_schedule: optax.Schedule,
    optimizer: OptimizerConfig,
    precision: PrecisionConfig,
    gradient_policy: GradientPolicy,
    key: jax.Array,
    state_quantization: StateQuantizationConfig | None = None,
) -> optax.GradientTransformation:
    moment_storage = _group_moment_storage(group, precision, state_quantization)
    group_caution = optimizer.caution and not group_forces_fp32_moments(group)
    return adamw(
        learning_rate=lr_schedule,
        b1=optimizer.b1,
        b2=optimizer.b2,
        eps=optimizer.eps,
        eps_root=optimizer.eps_root,
        mu_dtype=moment_storage,
        weight_decay=group.weight_decay_value,
        nesterov=optimizer.nesterov,
        caution=group_caution,
        partition_axis_names=(
            gradient_policy.resolve_partition_axes() if group_caution else None
        ),
        use_magma=optimizer.use_magma,
        magma_p=optimizer.magma_p,
        magma_tau=optimizer.magma_tau,
        key=key,
        axis_name=(
            _optimizer_axis_name(gradient_policy.axis_name)
            if optimizer.use_magma
            else None
        ),
    )


def _projection_options(
    method: GaLoreConfig | APOLLOConfig, label: str
) -> dict[str, Any]:
    if isinstance(method, GaLoreConfig):
        return {
            "rank": _galore_rank_for_group(method, label),
            "update_interval": method.update_interval,
            "scale": method.scale,
            "projection": method.projection,
            "basis_method": method.basis_method,
            "canonicalize_basis": method.canonicalize_basis,
            "basis_dtype": method.basis_dtype,
            "state_on_basis_refresh": method.state_on_basis_refresh,
            "min_matrix_size": method.min_matrix_size,
        }
    return {
        "rank": method.rank,
        "projection_seed": method.projection_seed,
        "projection_refresh_interval": method.projection_refresh_interval,
        "scaling": method.scaling,
        "mini": method.mini,
        "scale": _apollo_effective_scale(method),
        "scale_front": method.scale_front,
        "disable_norm_growth_limiter": method.disable_norm_growth_limiter,
        "norm_growth_limiter": method.norm_growth_limiter,
    }


def _build_projected_transform(
    *,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
    schedule: ScheduleConfig,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    method: GaLoreConfig | APOLLOConfig,
    state_quantization: StateQuantizationConfig,
    convolution_spec: Any = None,
    key: jax.Array | None,
    group_freeze_steps: Mapping[str, int] | None = None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    _require_optimizer_schedule_clock(schedule, optimizer.name)
    factory = galore_adamw if isinstance(method, GaLoreConfig) else apollo_adamw
    transforms = {}
    root_key = _fresh_prng_key(key)
    for index, group in enumerate(groups):
        lr = build_schedule(
            schedule, peak_lr=group.effective_lr, total_steps=schedule.total_steps
        )
        group_key = jax.random.fold_in(root_key, index)
        if group.optimizer != optimizer.name:
            if group.optimizer != "adamw" or method.fallback_optimizer != "adamw":
                raise NotImplementedError(
                    f"Unsupported optimizer for {optimizer.name} builder: {group.optimizer!r}."
                )
            transforms[group.source_label] = _adamw_for_group(
                group,
                lr,
                optimizer,
                precision,
                gradient_policy,
                group_key,
                state_quantization=state_quantization,
            )
            continue
        options: dict[str, Any] = {
            **_projection_options(method, group.source_label),
            "learning_rate": lr,
            "b1": optimizer.b1,
            "b2": optimizer.b2,
            "eps": optimizer.eps,
            "eps_root": optimizer.eps_root,
            "mu_dtype": _group_moment_storage(group, precision, state_quantization),
            "weight_decay": group.weight_decay_value,
        }
        if convolution_spec is None:
            transforms[group.source_label] = factory(**options)
        else:
            transforms[group.source_label] = partition_convolutions(
                partial(_keyed_matrix_factory, factory=factory, options=options),
                convolution_spec,
                key=group_key,
                fallback=_adamw_for_group(
                    group,
                    lr,
                    optimizer,
                    precision,
                    gradient_policy,
                    group_key,
                    state_quantization=state_quantization,
                ),
            )
    tx = _chain_with_clipping(
        _multi_transform(transforms, labels),
        gradient_policy,
        split_master=(precision.master_params == "split"),
    )
    return _with_guard_and_accumulation(
        tx,
        gradient_policy,
        accumulation,
        schedule,
        labels=labels,
        group_freeze_steps=group_freeze_steps,
        flora_exclude_mask=flora_exclude_mask,
    )


def _build_factorized_adamw_transform(
    *,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
    schedule: ScheduleConfig,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig,
    key: jax.Array | None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    lr_schedules = {
        group.source_label: build_schedule(
            schedule,
            peak_lr=group.effective_lr,
            total_steps=schedule.total_steps,
        )
        for group in groups
    }
    weight_decays = {group.source_label: group.weight_decay_value for group in groups}
    needs_leaf_storage = state_quantization.enabled or (
        jnp.dtype(precision.moment_dtype) != jnp.dtype(jnp.float32)
        and any(group_forces_fp32_moments(group) for group in groups)
    )
    if needs_leaf_storage:
        storage = {
            group.source_label: _group_moment_storage(
                group, precision, state_quantization
            )
            for group in groups
        }
        leaf_storage = jax.tree.map(
            lambda label: None if label is None else storage[str(label)],
            labels,
            is_leaf=lambda x: x is None,
        )
    else:
        leaf_storage = None

    adam: optax.GradientTransformation = scale_by_adam(
        b1=optimizer.b1,
        b2=optimizer.b2,
        eps=optimizer.eps,
        eps_root=optimizer.eps_root,
        mu_dtype=precision.moment_dtype,
        leaf_storage=leaf_storage,
        weight_decay=0.0,
        nesterov=optimizer.nesterov,
        use_magma=False,
        key=key,
        axis_name=None,
    )
    if optimizer.caution:
        quant_param_labels = {
            group.source_label for group in groups if group_forces_fp32_moments(group)
        }
        caution_mask = jax.tree.map(
            lambda label: (
                None if label is None else (str(label) not in quant_param_labels)
            ),
            labels,
            is_leaf=lambda x: x is None,
        )
        adam = cautious_preconditioner(
            adam,
            partition_axis_names=gradient_policy.resolve_partition_axes(),
            mask=caution_mask,
        )

    def init_fn(params):
        return _FactorizedAdamWState(
            count=jnp.zeros([], jnp.int32),
            inner_state=adam.init(params),
        )

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("`params` must be provided to factorized AdamW.")
        adam_updates, inner_state = adam.update(
            updates,
            state.inner_state,
            params,
        )
        learning_rates = {label: fn(state.count) for label, fn in lr_schedules.items()}
        scaled = jax.tree.map(
            lambda update, param, label: _scale_factorized_adamw_leaf(
                update,
                param,
                label,
                learning_rates=learning_rates,
                weight_decays=weight_decays,
            ),
            adam_updates,
            params,
            labels,
            is_leaf=lambda x: x is None,
        )
        return scaled, _FactorizedAdamWState(
            count=jax.lax.convert_element_type(state.count + 1, jnp.int32),
            inner_state=inner_state,
        )

    tx = optax.GradientTransformation(init_fn, update_fn)
    tx = _chain_with_clipping(
        tx,
        gradient_policy,
        split_master=(precision.master_params == "split"),
    )
    return _with_guard_and_accumulation(
        tx,
        gradient_policy,
        accumulation,
        schedule,
        flora_exclude_mask=flora_exclude_mask,
    )


def _scale_factorized_adamw_leaf(
    update: Any,
    param: Any,
    label: Any,
    *,
    learning_rates: Mapping[str, Any],
    weight_decays: Mapping[str, float],
) -> Any:
    if update is None:
        return None
    if label is None:
        return update
    label = str(label)
    scaled = update
    weight_decay = weight_decays[label]
    if weight_decay != 0.0 and param is not None:
        scaled = scaled + weight_decay * param.astype(update.dtype)
    return (-learning_rates[label] * scaled).astype(update.dtype)


def _build_grouped_transform(
    *,
    labels: Any,
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
    schedule: ScheduleConfig,
    gradient_policy: GradientPolicy,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig,
    key: jax.Array | None,
    group_freeze_steps: Mapping[str, int] | None = None,
    flora_exclude_mask: Any | None = None,
) -> optax.GradientTransformation:
    if _can_use_factorized_adamw(groups, optimizer):
        return _build_factorized_adamw_transform(
            labels=labels,
            groups=groups,
            optimizer=optimizer,
            schedule=schedule,
            gradient_policy=gradient_policy,
            accumulation=accumulation,
            precision=precision,
            state_quantization=state_quantization,
            key=key,
            flora_exclude_mask=flora_exclude_mask,
        )

    transforms = {}
    root_key = _fresh_prng_key(key)
    for index, group in enumerate(groups):
        if group.optimizer not in ("adamw", "adamw8"):
            raise NotImplementedError(f"Unsupported optimizer: {group.optimizer!r}.")
        lr_schedule = build_schedule(
            schedule,
            peak_lr=group.effective_lr,
            total_steps=schedule.total_steps,
        )
        transforms[group.source_label] = _adamw_for_group(
            group,
            lr_schedule,
            optimizer,
            precision,
            gradient_policy,
            jax.random.fold_in(root_key, index),
            state_quantization=state_quantization,
        )

    tx = _chain_with_clipping(
        _multi_transform(transforms, labels),
        gradient_policy,
        split_master=(precision.master_params == "split"),
    )
    return _with_guard_and_accumulation(
        tx,
        gradient_policy,
        accumulation,
        schedule,
        labels=labels,
        group_freeze_steps=group_freeze_steps,
        flora_exclude_mask=flora_exclude_mask,
    )


def _schedule_free_eval_params(
    params: Any,
    state: optax.OptState | None,
    view: str,
    *,
    project_params_fn: ProjectParamsFn | None = None,
    project_params_takes_frozen: bool = False,
    frozen: Any = _UNSET,
) -> Any:
    if view == "optimizer":
        return params
    if view != "schedule_free":
        raise ValueError(f"unknown eval params view: {view!r}.")
    if state is None:
        raise ValueError("schedule-free eval_params requires optimizer state.")
    schedule_free_state = _unwrap_schedule_free_state(state)
    return schedule_free_eval_params(
        schedule_free_state,
        params,
        project_params_fn=project_params_fn,
        project_params_takes_frozen=project_params_takes_frozen,
        frozen=frozen,
    )


def _resolve_averaging_sources(
    ema: EMAConfig,
    swa: SWAConfig,
    *,
    default_source_view: AveragingSourceView,
) -> tuple[EMAConfig, SWAConfig]:
    if ema.source_view is None:
        ema = replace(ema, source_view=default_source_view)
    if swa.source_view is None:
        swa = replace(swa, source_view=default_source_view)
    return ema, swa


def _unwrap_schedule_free_state(state: Any) -> Any:
    current = state
    for _ in range(8):
        if hasattr(current, "b1") and hasattr(current, "z"):
            return current
        if hasattr(current, "inner_opt_state"):
            current = current.inner_opt_state
            continue
        if hasattr(current, "inner_state"):
            current = current.inner_state
            continue
        break
    raise ValueError("could not find ScheduleFreeState inside optimizer state.")


def _decay_mask_from_labels(
    labels: Any,
    groups: tuple[CompiledGroup, ...],
) -> Any:
    decay_by_label = {
        group.source_label: (
            group.optimizer == "schedule_free_adam" and group.weight_decay
        )
        for group in groups
    }
    return jax.tree.map(
        lambda label: None if label is None else bool(decay_by_label[label]),
        labels,
        is_leaf=lambda x: x is None,
    )


def _single_adamc_weight_decay(groups: tuple[CompiledGroup, ...]) -> float:
    values = {
        group.weight_decay_value
        for group in groups
        if group.optimizer == "schedule_free_adam" and group.weight_decay_value
    }
    if len(values) > 1:
        raise ValueError(
            "Schedule-Free AdamC supports only one nonzero weight_decay_value "
            "across groups."
        )
    return next(iter(values), 0.0)


def _resolve_sf_bool(enabled_by_plus: bool, value: bool | None) -> bool:
    return enabled_by_plus if value is None else bool(value)


def _make_report(
    fingerprint: str,
    logical_id_table_hash: str,
    model_state_structure_hash: str | None,
    groups: tuple[CompiledGroup, ...],
    schedule: ScheduleConfig,
    accumulation: AccumulationConfig,
    precision: PrecisionConfig,
    trainable: Any,
    estimated_state_bytes: int,
    state_quantization: StateQuantizationConfig | None = None,
    *,
    state_policies: Mapping[str, str],
    warnings: tuple[str, ...],
    stochastic_bf16_moments: bool = True,
) -> OptimizerReport:
    moment_storage, moment_rounding = _moment_precision(
        precision,
        state_quantization,
        stochastic_bf16=stochastic_bf16_moments,
    )
    preview_lr = max((group.effective_lr for group in groups), default=0.0)
    schedule_preview = preview_schedule(
        schedule,
        peak_lr=preview_lr,
        total_steps=schedule.total_steps,
    )
    trainable_params = sum(group.param_count for group in groups)
    trainable_bytes = sum(group.byte_count for group in groups)
    return OptimizerReport(
        fingerprint=fingerprint,
        groups=groups,
        schedule_preview=schedule_preview,
        trainable_params=trainable_params,
        trainable_bytes=trainable_bytes,
        estimated_state_bytes=estimated_state_bytes,
        total_steps=schedule.total_updates,
        logical_id_table_hash=logical_id_table_hash,
        model_state_structure_hash=model_state_structure_hash,
        accumulation_steps=accumulation.steps,
        schedule_step_counter=schedule.step_counter,
        state_policies=dict(state_policies),
        warnings=tuple(dict.fromkeys(warnings)),
        precision=precision_report(
            trainable,
            precision,
            accumulation,
            moment_storage=moment_storage,
            moment_rounding=moment_rounding,
        ),
    )


def _moment_precision(
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig | None,
    *,
    stochastic_bf16: bool,
) -> tuple[str, str]:
    """Return how the optimizer stores moments and how it rounds into storage."""
    if state_quantization is not None and state_quantization.enabled:
        codec = state_quantization.resolved_codec()
        fallback = codec.resolved_fallback_dtype(precision.moment_dtype).name
        rounding = (
            "stochastic"
            if (codec.needs_prng_key("mu") or codec.needs_prng_key("nu"))
            else "nearest"
        )
        return f"{codec.codec_id}+{fallback}_fallback", rounding
    dtype = jnp.dtype(precision.moment_dtype)
    if dtype.itemsize >= 4:
        return dtype.name, "none"
    stochastic = stochastic_bf16 and dtype == jnp.dtype(jnp.bfloat16)
    return dtype.name, "stochastic" if stochastic else "nearest"


def _report_warnings(
    plan_warnings: tuple[str, ...],
    trainable: Any,
    precision: PrecisionConfig,
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *plan_warnings,
                *_precision_warnings(trainable, precision),
            )
        )
    )


def _hybrid_profile_warnings(family: str) -> tuple[str, ...]:
    if family == "aurora":
        return (
            (
                "Aurora builder is experimental until validated against the "
                "Tilde Research reference implementation."
            ),
        )
    if family == "prism":
        return (
            (
                "PRISM builder is experimental until validated against the "
                "public PRISM reference profile."
            ),
        )
    if family == "muon":
        return (
            (
                "Muon builder is experimental for pretrained fine-tuning until "
                "benchmarked on target workloads."
            ),
        )
    if family == "kron":
        return (
            (
                "Kron/PSGD remains experimental for pretrained fine-tuning. "
                "The whitening updates match a five-step FP32 PyTorch replay "
                "with shared random draws."
            ),
            (
                "kron_adam applies PSGD to every leaf in each Kron group. "
                "Select AdamW groups explicitly because Kron has no internal Adam fallback."
            ),
        )
    return ()


def _hybrid_method_config(
    family: str, family_kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    if family == "normuon":
        return {
            "method": family,
            **family_kwargs,
            "implemented_profile": "auxinax_normuon",
            "matrix_eligibility": "rank_2_parameters",
            "fallback_optimizer": "adamw",
            "profile_fidelity": "experimental",
            "reference_validated": False,
        }
    if family == "muon":
        return {
            "method": "muon",
            **family_kwargs,
            "implemented_profile": "auxinax_muon",
            "reference_algorithm": "muon_newton_schulz_matrix_momentum",
            "matrix_optimizer": "auxinax.optim.muon",
            "fallback_optimizer": "adamw",
            "matrix_eligibility": "rank_2_parameters",
            "orthogonalization": "newton_schulz",
            "paper_profile": False,
            "pretrained_finetuning_recommendation": "benchmark_required",
            "known_deviations": (
                "uses_auxinax_local_profile_not_moonlight_distributed_reference",
                "pretrained_finetuning_benchmark_gate_not_satisfied",
            ),
            "profile_fidelity": "experimental",
            "reference_validated": False,
        }
    if family == "aurora":
        return {
            "method": family,
            **{key: value for key, value in family_kwargs.items() if key != "config"},
            "implemented_profile": "auxinax_aurora_balanced_polar",
            "reference_algorithm": "tilde_aurora_balanced_polar",
            "matrix_optimizer": "auxinax.optim.aurora",
            "fallback_optimizer": "adamw",
            "matrix_eligibility": "rank_2_parameters",
            "paper_profile": False,
            "known_deviations": (
                "reference_parity_fixture_pending",
                "pretrained_finetuning_benchmark_gate_not_satisfied",
            ),
            "profile_fidelity": "experimental",
            "reference_validated": False,
        }
    if family == "prism":
        return {
            "method": family,
            **{key: value for key, value in family_kwargs.items() if key != "config"},
            "implemented_profile": "auxinax_prism_original",
            "reference_algorithm": "prism_innovation_augmented_spectral_shaping",
            "matrix_optimizer": "auxinax.optim.prism",
            "fallback_optimizer": "adamw",
            "matrix_eligibility": "rank_2_parameters",
            "paper_profile": False,
            "known_deviations": (
                "reference_parity_fixture_pending",
                "pretrained_finetuning_benchmark_gate_not_satisfied",
            ),
            "profile_fidelity": "experimental",
            "reference_validated": False,
        }
    if family == "kron":
        return {
            "method": family,
            **{key: value for key, value in family_kwargs.items() if key != "config"},
            "implemented_profile": "auxinax_psgd_kron",
            "reference_algorithm": "psgd_kronecker_factored_preconditioner",
            "matrix_optimizer": "auxinax.optim.psgd.kron",
            "fallback_optimizer": None,
            "matrix_eligibility": "caller_routed_group_leaves",
            "paper_profile": False,
            "known_deviations": ("no_internal_adam_fallback_in_kron_transform",),
            "profile_fidelity": "experimental",
            "reference_validated": False,
            "reference_validation": "cpu_fp32_kronwhiten_shared_draws",
        }
    return {"method": family}


def _schedule_free_method_config(
    schedule: ScheduleConfig,
    *,
    weighting_mode: str | WeightingMode,
    schedule_free_plus: bool,
) -> dict[str, Any]:
    mode = (
        weighting_mode.value
        if isinstance(weighting_mode, WeightingMode)
        else str(weighting_mode)
    )
    known_deviations = (
        (f"uses_external_{schedule.kind}_schedule",)
        if schedule.kind != "constant"
        else ()
    )
    return {
        "id": "schedule_free_adam_library",
        "method": "schedule_free_adam",
        "profile_fidelity": "safe_default",
        "reference_ids": ("defazio_2024_schedule_free",),
        "config": {
            "external_schedule": schedule.kind,
            "weighting_mode": mode,
            "schedule_free_plus": schedule_free_plus,
        },
        "known_deviations": known_deviations,
        "paper_profile": False,
    }


def _precision_warnings(trainable: Any, precision: PrecisionConfig) -> tuple[str, ...]:
    dtypes = {
        jnp.dtype(leaf.dtype)
        for leaf in jax.tree.leaves(trainable, is_leaf=lambda x: x is None)
        if leaf is not None and hasattr(leaf, "dtype")
    }
    warnings: list[str] = []
    if jnp.dtype(jnp.float16) in dtypes and precision.loss_scale == "none":
        warnings.append("fp16 without loss scaling.")
    if (
        precision.master_params == "never"
        and precision.parameter_rounding == "nearest"
        and dtypes & {jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)}
    ):
        warnings.append("low-precision stored parameters without master parameters.")
    return tuple(warnings)


def _state_policies(
    groups: tuple[CompiledGroup, ...],
    precision: PrecisionConfig,
    state_quantization: StateQuantizationConfig | None,
    *,
    optimizer: OptimizerConfig,
    method: OptimizerMethod | None = None,
    projected_labels: frozenset[str] = frozenset(),
    has_convolution_spec: bool = False,
) -> dict[str, str]:
    policies: dict[str, str] = {}
    moment_dtype_name = jnp.dtype(precision.moment_dtype).name
    is_non_fp32 = jnp.dtype(precision.moment_dtype) != jnp.dtype(jnp.float32)
    quant_enabled = bool(state_quantization is not None and state_quantization.enabled)
    for group in groups:
        if (
            group_forces_fp32_moments(group)
            and group.optimizer == "adamw"
            and (is_non_fp32 or quant_enabled or optimizer.name != "adamw")
        ):
            policies[group.source_label] = "adamw_fp32_moments"
        elif isinstance(method, GaLoreConfig):
            policies[group.source_label] = (
                "galore_projected_moments"
                if group.source_label in projected_labels
                else group.optimizer
            )
        elif isinstance(method, APOLLOConfig):
            apollo_policy = (
                "apollo_mini_tensor_scaling"
                if method.mini
                else f"apollo_{method.scaling}_scaling"
            )
            policies[group.source_label] = (
                apollo_policy if group.optimizer == "apollo_adamw" else group.optimizer
            )
        elif type(method) in _RESEARCH_FAMILIES:
            policies[group.source_label] = group.optimizer
        elif quant_enabled and state_quantization is not None:
            codec = state_quantization.resolved_codec()
            policies[group.source_label] = (
                f"{codec.codec_id}_moments"
                if quantize_group_state(group, state_quantization)
                else "float32_fallback_moments"
            )
        elif has_convolution_spec or isinstance(method, NorMuonConfig):
            policies[group.source_label] = group.optimizer
        else:
            policies[group.source_label] = f"{moment_dtype_name}_moments"
    return policies


def _can_use_factorized_adamw(
    groups: tuple[CompiledGroup, ...],
    optimizer: OptimizerConfig,
) -> bool:
    return (
        bool(groups)
        and optimizer.name in ("adamw", "adamw8")
        and not optimizer.use_magma
        and all(group.optimizer in ("adamw", "adamw8") for group in groups)
        and all(group.freeze_after_steps is None for group in groups)
    )


def _galore_rank_for_group(galore: GaLoreConfig, label: str) -> int:
    if isinstance(galore.rank, Mapping):
        if label not in galore.rank:
            raise ValueError(f"GaLore rank mapping is missing label {label!r}.")
        return int(cast(Mapping[str, int], galore.rank)[label])
    return int(galore.rank)


def _estimate_galore_refresh_communication_bytes(
    trainable: Any,
    labels: Any,
    galore: GaLoreConfig,
    projected_labels: set[str],
    sharding: ShardingPolicy,
    convolution_spec: Any = None,
) -> int:
    total = 0
    leaves = jax.tree.leaves(trainable, is_leaf=lambda x: x is None)
    specs = (
        [None] * len(leaves)
        if convolution_spec is None
        else jax.tree.leaves(convolution_spec, is_leaf=_is_dimension_numbers_leaf)
    )
    for leaf, label, spec in zip(
        leaves,
        jax.tree.leaves(labels, is_leaf=lambda x: x is None),
        specs,
        strict=True,
    ):
        if (
            leaf is None
            or label not in projected_labels
            or (convolution_spec is not None and spec is None)
        ):
            continue
        placed = getattr(leaf, "sharding", None)
        partitioned = bool(sharding.parameter_axes) or (
            placed is not None and not placed.is_fully_replicated
        )
        if (
            partitioned
            and (len(leaf.shape) == 2 or isinstance(spec, ConvLayout))
            and int(leaf.size) // (spec.groups if isinstance(spec, ConvLayout) else 1)
            >= galore.min_matrix_size
        ):
            total += int(leaf.size * jnp.dtype(jnp.float32).itemsize)
    return total


def _galore_sharding_warnings(
    *,
    refresh_communication_bytes: int,
) -> tuple[str, ...]:
    if refresh_communication_bytes == 0:
        return ()
    return (
        (
            "GaLore basis refresh may materialize full gradient matrices; "
            f"estimated refresh communication bytes={refresh_communication_bytes}."
        ),
    )


def _galore_profile_warnings(galore: GaLoreConfig) -> tuple[str, ...]:
    warnings = []
    if galore.projection == "auto":
        warnings.append(
            "GaLore projection='auto' projects the longer side to minimize the "
            "moment count. Total bytes depend on the basis and moment dtypes. "
            "Use projection='std' for the authors' orientation."
        )
    if galore.state_on_basis_refresh == "transport":
        warnings.append(
            "GaLore basis-aware projected-state transport is experimental and not "
            "reference-validated."
        )
    elif galore.state_on_basis_refresh == "reset":
        warnings.append(
            "GaLore state_on_basis_refresh='reset' is experimental. Each basis "
            "change restarts projected moments and their bias correction. The "
            "learning-rate schedule and dense fallback keep their global clocks."
        )
    return tuple(warnings)


def _galore_method_config(
    galore: GaLoreConfig,
    sharding: ShardingPolicy,
    *,
    refresh_communication_bytes: int,
) -> dict[str, Any]:
    rank = dict(galore.rank) if isinstance(galore.rank, Mapping) else int(galore.rank)
    refresh = galore.state_on_basis_refresh
    return {
        "method": "galore",
        "update_equation_version": 3 if refresh == "reset" else 2,
        "rank": rank,
        "update_interval": galore.update_interval,
        "scale": galore.scale,
        "projection": galore.projection,
        "projection_profile": _galore_projection_profile(galore.projection),
        "reference_projection": "galore_std",
        "adam_update_profile": "hf_post_update_decay",
        "basis_method": galore.basis_method,
        "canonicalize_basis": galore.canonicalize_basis,
        "allow_gathered_svd": galore.allow_gathered_svd,
        "basis_dtype": jnp.dtype(galore.basis_dtype).name,
        "state_on_basis_refresh": refresh,
        "state_transport_profile": (
            "experimental_basis_overlap" if refresh == "transport" else refresh
        ),
        "known_deviations": _galore_known_deviations(galore),
        "profile_fidelity": (
            "safe_default"
            if galore.projection == "auto" and refresh == "reuse_coordinates"
            else "experimental"
        ),
        "reference_validated": False,
        "min_matrix_size": galore.min_matrix_size,
        "basis_refresh_communication_bytes": refresh_communication_bytes,
        "basis_refresh_collective": (
            "possible_device_all_gather" if refresh_communication_bytes > 0 else "local"
        ),
        "allow_host_materialization": sharding.allow_host_materialization,
    }


def _galore_projection_profile(projection: str) -> str:
    if projection == "std":
        return "galore_std"
    if projection == "auto":
        return "auxinax_memory_min_auto"
    if projection == "two_sided":
        return "galore_full"
    return f"galore_explicit_{projection}"


def _galore_known_deviations(galore: GaLoreConfig) -> tuple[str, ...]:
    deviations = []
    if galore.projection == "auto":
        deviations.append("projection_auto_uses_memory_min_orientation_not_galore_std")
    if galore.state_on_basis_refresh == "transport":
        deviations.append("basis_transport_experimental_not_reference_validated")
    elif galore.state_on_basis_refresh == "reset":
        deviations.append("basis_reset_restarts_projected_bias_correction")
    return tuple(deviations)


def _apollo_effective_scale(apollo: APOLLOConfig) -> float:
    if apollo.scale is not None:
        return float(apollo.scale)
    return 128.0 if apollo.mini else 1.0


def _apollo_method_config(apollo: APOLLOConfig) -> dict[str, Any]:
    refresh_policy = (
        "fixed"
        if apollo.projection_refresh_interval is None
        else f"every_{apollo.projection_refresh_interval}_steps"
    )
    return {
        "method": "apollo_mini" if apollo.mini else "apollo",
        "update_equation_version": 2,
        **apollo.to_dict(),
        "effective_rank": 1 if apollo.mini else apollo.rank,
        "effective_scaling": "tensor" if apollo.mini else apollo.scaling,
        "effective_scale": _apollo_effective_scale(apollo),
        "projection_type": "std",
        "weight_decay_order": "after_parameter_update",
        "projection_orientation": "std_right_when_rows_gte_cols",
        "projection_matrix_variance": "normal/sqrt(rank)",
        "adam_update_profile": "author_step_size_uncorrected_second_moment",
        "scaling_denominator_eps": 1e-8,
        "normalization_axes": "projected_l2_per_channel_or_tensor",
        "projection_refresh_policy": refresh_policy,
        "profile_fidelity": "experimental",
        "reference_validated": False,
        "reference_validation": "cpu_fp32_shared_projection_trace",
    }


def _apollo_profile_warnings() -> tuple[str, ...]:
    return (
        (
            "APOLLO uses JAX random projections. CPU traces cover channel and Mini tensor "
            "scaling with shared projection matrices."
        ),
    )


__all__ = (
    "adamw8_from_plan",
    "adamw_from_plan",
    "apollo_adamw_from_plan",
    "compile_optimizer",
    "estimate_optimizer_state",
    "galore_adamw_from_plan",
    "hybrid_aurora_adam_from_plan",
    "hybrid_kron_adam_from_plan",
    "hybrid_prism_adam_from_plan",
    "muon_adam_from_plan",
    "optimizer_from_plan",
    "schedule_free_adam_from_plan",
)
