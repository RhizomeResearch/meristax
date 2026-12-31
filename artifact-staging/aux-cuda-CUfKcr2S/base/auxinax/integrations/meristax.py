"""Optional Meristax training plan conveniences."""

from __future__ import annotations

from typing import Any, Literal

from auxinax.training import (
    AdapterPair,
    LoRAFAConfig,
    LoRAProConfig,
    OptimizerBundle,
    adamw_from_plan,
    compile_optimizer,
    make_plan_update_step,
)


def from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle:
    """Compile a Meristax ``TrainingPlan`` using structural plan fields."""

    _validate_meristax_like_plan(plan)
    return compile_optimizer(plan, **kwargs)


def adamw_from_meristax_plan(plan: Any, **kwargs: Any) -> OptimizerBundle:
    """Build grouped AdamW from a Meristax ``TrainingPlan``."""

    _validate_meristax_like_plan(plan)
    return adamw_from_plan(plan, **kwargs)


def adapter_method_from_plan(
    plan: Any,
    method: Literal["lora_fa", "lora_pro"],
) -> LoRAFAConfig | LoRAProConfig:
    """Bind Meristax adapter IDs, forward scales and gradient correction ownership."""
    import meristax.training as mxt

    _validate_meristax_like_plan(plan)
    if method not in ("lora_fa", "lora_pro"):
        raise ValueError(f"Unknown paired adapter method {method!r}.")
    model = plan.combine(plan.trainable)
    if method == "lora_pro":
        ids: dict[Any, Any] = dict(mxt.iter_lora_modules(plan.identities))
        pairs = tuple(
            AdapterPair(
                ids[path].lora_A.logical_id, ids[path].lora_B.logical_id, module.scaling
            )
            for path, module in mxt.iter_lora_modules(model)
        )
        return LoRAProConfig(pairs)

    fa_ids: dict[Any, Any] = dict(mxt.iter_lora_fa_modules(plan.identities))
    fa_pairs = []
    correction_policies: set[tuple[Literal["corrected", "raw"], float]] = set()
    for path, module in mxt.iter_lora_fa_modules(model):
        ident = fa_ids[path]
        fa_pairs.append(
            AdapterPair(
                ident.frozen_A.logical_id, ident.lora_fa_B.logical_id, module.scaling
            )
        )
        corrected = module.custom_vjp and module.gradient_mode == "corrected_v3"
        correction_policies.add(
            ("corrected" if corrected else "raw", module.gram_ridge)
        )
    if len(correction_policies) != 1:
        raise ValueError(
            "Expected LoRA-FA adapters with a common gradient mode and Gram ridge."
        )
    mode, ridge = correction_policies.pop()
    return LoRAFAConfig(tuple(fa_pairs), gradient_input=mode, ridge=ridge)


def make_meristax_update_step(
    plan: Any, loss_fn: Any, optimizer: OptimizerBundle, **kwargs: Any
):
    """Return a single-update helper that calls ``plan.combine`` before loss."""

    _validate_meristax_like_plan(plan)
    _require_combine(plan)
    return make_plan_update_step(plan, loss_fn, optimizer, **kwargs)


def transition_lpft_stage(plan: Any, **kwargs: Any) -> OptimizerBundle:
    """Compile a new optimizer for an externally prepared LP-FT stage."""

    return from_meristax_plan(plan, **kwargs)


def _validate_meristax_like_plan(plan: Any) -> None:
    missing = [
        attr
        for attr in ("trainable", "frozen", "labels", "group_specs", "identities")
        if not hasattr(plan, attr)
    ]
    if missing:
        raise TypeError(
            "expected a Meristax-like TrainingPlan with attributes "
            "trainable, frozen, labels, group_specs, and identities; "
            f"missing {missing!r}."
        )


def _require_combine(plan: Any) -> None:
    if not hasattr(plan, "combine"):
        raise TypeError(
            "expected a Meristax-like TrainingPlan with a combine method for "
            "plan-aware update steps."
        )


__all__ = (
    "adamw_from_meristax_plan",
    "adapter_method_from_plan",
    "from_meristax_plan",
    "make_meristax_update_step",
    "transition_lpft_stage",
)
