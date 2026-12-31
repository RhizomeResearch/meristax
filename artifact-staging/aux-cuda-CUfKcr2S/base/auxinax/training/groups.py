"""Group-rule resolution for plan-aware optimizers."""

from __future__ import annotations

from collections.abc import Iterable

from .config import (
    CompiledGroup,
    GroupRule,
    LoRAPlusConfig,
    OptimizerConfig,
    OptimizerName,
    PlanGroup,
)

QUANT_PARAM_TERMS = frozenset({"quant.scale", "quant.zero_point"})
QUANT_LATENT_TERMS = frozenset({"quant.latent", "latent_weight"})


def _group_matches_terms(
    group: PlanGroup | CompiledGroup, terms: frozenset[str]
) -> bool:
    if group.role.lower() in terms:
        return True
    return any(tag.lower() in terms for tag in group.tags)


def _is_quantizer_specific_rule(group: PlanGroup, rule: GroupRule) -> bool:
    if rule.label is not None and rule.label == group.label:
        return True
    if rule.role is not None and rule.role.lower() in QUANT_PARAM_TERMS:
        return True
    if rule.tag is not None and rule.tag.lower() in QUANT_PARAM_TERMS:
        return True
    return bool(rule.terms_any) and all(
        term.lower() in QUANT_PARAM_TERMS for term in rule.terms_any
    )


def compile_groups(
    groups: dict[str, PlanGroup],
    optimizer: OptimizerConfig,
    rules: Iterable[GroupRule] = (),
    *,
    total_updates: int | None = None,
) -> tuple[CompiledGroup, ...]:
    """Resolve plan groups into optimizer groups."""

    rules = tuple(rules)
    for rule in rules:
        if rule.required and not any(
            group.leaf_count > 0 and matches_rule(group, rule)
            for group in groups.values()
        ):
            raise ValueError(
                f"required group rule {rule.name or repr(rule)!r} matched no "
                "trainable groups."
            )
        if rule.forbidden:
            offending = sorted(
                label
                for label, group in groups.items()
                if group.leaf_count > 0 and matches_rule(group, rule)
            )
            if offending:
                raise ValueError(
                    f"forbidden group rule {rule.name or repr(rule)!r} matched "
                    f"trainable groups: {', '.join(offending)}."
                )

    compiled = []
    for label, group in sorted(groups.items()):
        matched = tuple(
            rule for rule in rules if not rule.forbidden and matches_rule(group, rule)
        )
        is_quant_param = _group_matches_terms(group, QUANT_PARAM_TERMS)
        if is_quant_param:
            opt_wd_rules = tuple(
                rule for rule in matched if _is_quantizer_specific_rule(group, rule)
            )
            effective_matched = tuple(
                rule
                for rule in matched
                if (
                    _is_quantizer_specific_rule(group, rule)
                    or rule.lr_multiplier != 1.0
                    or rule.freeze_after_steps is not None
                    or rule.freeze_after_fraction is not None
                )
            )
            default_optimizer: OptimizerName = "adamw"
            default_weight_decay = 0.0
        else:
            opt_wd_rules = matched
            effective_matched = matched
            default_optimizer = optimizer.name
            default_weight_decay = optimizer.weight_decay

        matched_rule_names = tuple(
            dict.fromkeys(rule.name for rule in effective_matched if rule.name)
        )
        rule_lr = _rule_lr_multiplier(group, optimizer, matched)
        weight_decay_value = _resolve_weight_decay_value(
            group,
            optimizer,
            opt_wd_rules,
            default_weight_decay=default_weight_decay,
        )
        weight_decay = weight_decay_value != 0.0
        optimizer_name = _resolve_optimizer(default_optimizer, opt_wd_rules)
        freeze_after_steps = _resolve_freeze_after_steps(
            matched, total_updates=total_updates
        )
        effective_lr = optimizer.base_lr * group.lr_multiplier * rule_lr
        compiled.append(
            CompiledGroup(
                source_label=label,
                optimizer=optimizer_name,
                base_lr=optimizer.base_lr,
                plan_lr_multiplier=group.lr_multiplier,
                rule_lr_multiplier=rule_lr,
                effective_lr=effective_lr,
                weight_decay=weight_decay,
                weight_decay_value=weight_decay_value,
                role=group.role,
                depth=group.depth,
                tags=group.tags,
                param_count=group.param_count,
                byte_count=group.byte_count,
                leaf_count=group.leaf_count,
                matched_rule_names=matched_rule_names,
                freeze_after_steps=freeze_after_steps,
            )
        )
    return tuple(compiled)


def lora_plus_rules(groups: dict[str, PlanGroup], policy: LoRAPlusConfig):
    ratio = policy.ratio_B_over_A
    a = {"A": 1.0, "B": 1.0 / ratio, "geometric_mean": ratio**-0.5}[policy.anchor]
    for group in groups.values():
        if _is_lora_b_group(group):
            multiplier, decay = a * ratio, policy.weight_decay_B
        elif group.label.startswith("lora_A") or {
            "lora.factor_A",
            "lora_a",
        }.intersection(group.tags):
            multiplier, decay = a, policy.weight_decay_A
        else:
            continue
        yield GroupRule(
            label=group.label,
            lr_multiplier=multiplier,
            weight_decay_value=decay,
            priority=-1,
            name="lora_plus",
        )


def matches_rule(group: PlanGroup, rule: GroupRule) -> bool:
    """Return whether a plan group satisfies an Auxinax override rule."""

    if rule.label is not None and group.label != rule.label:
        return False
    if rule.label_prefix is not None and not group.label.startswith(rule.label_prefix):
        return False
    if rule.role is not None and group.role != rule.role:
        return False
    if rule.tag is not None and rule.tag not in group.tags:
        return False
    if rule.terms_any and not _group_matches_terms(
        group, frozenset(term.lower() for term in rule.terms_any)
    ):
        return False
    if rule.min_depth is not None and (
        group.depth is None or group.depth < rule.min_depth
    ):
        return False
    return not (
        rule.max_depth is not None
        and (group.depth is None or group.depth > rule.max_depth)
    )


def preview_groups(groups: tuple[CompiledGroup, ...]) -> tuple[dict[str, object], ...]:
    """Return JSON-friendly group rows for diagnostics."""

    return tuple(
        {
            "label": group.source_label,
            "optimizer": group.optimizer,
            "base_lr": group.base_lr,
            "plan_lr_multiplier": group.plan_lr_multiplier,
            "rule_lr_multiplier": group.rule_lr_multiplier,
            "effective_lr": group.effective_lr,
            "weight_decay": group.weight_decay_value,
            "params": group.param_count,
            "bytes": group.byte_count,
            "role": group.role,
            "depth": group.depth,
            "tags": tuple(sorted(group.tags)),
            "matched_rules": group.matched_rule_names,
            "freeze_after_steps": group.freeze_after_steps,
        }
        for group in groups
    )


def unmatched_rule_warnings(
    groups: dict[str, PlanGroup],
    rules: Iterable[GroupRule] = (),
) -> tuple[str, ...]:
    """Return warnings for named rules that do not match any plan group."""

    plan_groups = tuple(groups.values())
    warnings = []
    for rule in rules:
        if not rule.name or rule.forbidden:
            continue
        if not any(matches_rule(group, rule) for group in plan_groups):
            warnings.append(f"group rule {rule.name!r} matched no groups.")
    return tuple(dict.fromkeys(warnings))


def _rule_lr_multiplier(
    group: PlanGroup,
    optimizer: OptimizerConfig,
    rules: tuple[GroupRule, ...],
) -> float:
    multiplier = 1.0
    for rule in rules:
        multiplier *= rule.lr_multiplier
    if optimizer.lora_b_lr_ratio is not None and _is_lora_b_group(group):
        multiplier *= optimizer.lora_b_lr_ratio
    return multiplier


def _resolve_weight_decay_value(
    group: PlanGroup,
    optimizer: OptimizerConfig,
    rules: tuple[GroupRule, ...],
    *,
    default_weight_decay: float | None = None,
) -> float:
    # The plan's no-decay groups (biases, norms, buffers, embeddings) stay
    # undecayed: rules only tune the decay of groups the plan decays.
    if not group.weight_decay:
        return 0.0
    selected = [
        rule
        for rule in rules
        if rule.weight_decay is not None or rule.weight_decay_value is not None
    ]
    if not selected:
        return (
            optimizer.weight_decay
            if default_weight_decay is None
            else default_weight_decay
        )
    max_priority = max(rule.priority for rule in selected)
    highest = [rule for rule in selected if rule.priority == max_priority]
    values = {_rule_weight_decay_value(rule, optimizer) for rule in highest}
    if len(values) > 1:
        names = tuple(rule.name or repr(rule) for rule in highest)
        raise ValueError(
            f"conflicting weight_decay rules at priority {max_priority}: {names}"
        )
    return _rule_weight_decay_value(highest[-1], optimizer)


def _resolve_freeze_after_steps(
    rules: tuple[GroupRule, ...],
    *,
    total_updates: int | None,
) -> int | None:
    selected = [
        rule
        for rule in rules
        if rule.freeze_after_steps is not None or rule.freeze_after_fraction is not None
    ]
    if not selected:
        return None
    for rule in selected:
        if rule.freeze_after_fraction is not None and total_updates is None:
            raise ValueError(
                "freeze_after_fraction requires schedule total_updates "
                "(set total_steps on the schedule or compiler)."
            )
    max_priority = max(rule.priority for rule in selected)
    highest = [rule for rule in selected if rule.priority == max_priority]

    def _rule_freeze_steps(rule: GroupRule) -> int:
        if rule.freeze_after_steps is not None:
            return int(rule.freeze_after_steps)
        assert rule.freeze_after_fraction is not None
        assert total_updates is not None
        return round(float(rule.freeze_after_fraction) * total_updates)

    values = {_rule_freeze_steps(rule) for rule in highest}
    if len(values) > 1:
        names = tuple(rule.name or repr(rule) for rule in highest)
        raise ValueError(
            f"conflicting freeze_after_steps rules at priority {max_priority}: {names}"
        )
    return next(iter(values))


def _rule_weight_decay_value(rule: GroupRule, optimizer: OptimizerConfig) -> float:
    if rule.weight_decay_value is not None:
        return float(rule.weight_decay_value)
    return optimizer.weight_decay if rule.weight_decay else 0.0


def _resolve_optimizer(
    default: OptimizerName,
    rules: tuple[GroupRule, ...],
) -> OptimizerName:
    selected = [rule for rule in rules if rule.optimizer is not None]
    if not selected:
        return default
    max_priority = max(rule.priority for rule in selected)
    highest = [rule for rule in selected if rule.priority == max_priority]
    values = {rule.optimizer for rule in highest}
    if len(values) > 1:
        names = tuple(rule.name or repr(rule) for rule in highest)
        raise ValueError(
            f"conflicting optimizer rules at priority {max_priority}: {names}"
        )
    return highest[-1].optimizer or default


def _is_lora_b_group(group: PlanGroup) -> bool:
    return (
        group.label.startswith("lora_B")
        or "lora.factor_B" in group.tags
        or "lora_b" in group.tags
    )


__all__ = (
    "compile_groups",
    "matches_rule",
    "preview_groups",
    "unmatched_rule_warnings",
)
