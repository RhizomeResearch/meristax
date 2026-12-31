"""Conservative optimizer-state migration for staged training."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from auxinax.optim.adam import ScaleByAdamState
from auxinax.optim.codecs import (
    EncodedStateLeaf,
    _is_encoded_state_leaf,
    tree_state_nbytes,
)
from auxinax.optim.psgd import KronState
from auxinax.schedules.schedulefree import ScheduleFreeState
from auxinax.utils import _AUXINAX_SKIP_FILE_PREFIXES

from ._checkpoint_tree import _strict_json_equal
from ._protocols import TrainingPlanProtocol
from ._state_tree import _format_tokens, _is_state_leaf, _path_leaves, _path_tokens
from .adapter_optim import AdapterState
from .builders import _SCHEDULE_CLOCK_STATES, _FactorizedAdamWState, compile_optimizer
from .config import SCHEMA_VERSION, OptimizerBundle
from .groups import QUANT_PARAM_TERMS
from .transforms import FreezeGroupsState, GlobalNormClipState

StatePolicy = Literal[
    "reset_all",
    "preserve_shared",
    "preserve_exact_group",
]
CounterPolicy = Literal[
    "restart_schedule",
    "continue_global_step",
    "continue_optimizer_step_with_new_schedule",
]
_CounterOwner = Literal[
    "optimizer_algorithm_schedule",
    "finite_guard",
    "accumulation",
    "averaging",
    "freeze_schedule",
]


class _MigratedState(NamedTuple):
    state: Any
    preserved: tuple[str, ...]
    initialized: tuple[str, ...]
    dropped: tuple[str, ...]
    incompatible: tuple[str, ...]
    reset_params: tuple[str, ...]
    clocks: dict[str, str]
    mismatch_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimizerMigrationReport:
    """Static report describing a conservative optimizer-state migration."""

    schema_version: int
    state_policy: StatePolicy
    counter_policy: CounterPolicy
    old_fingerprint: str
    new_fingerprint: str
    preserved_state_leaves: tuple[str, ...]
    initialized_state_leaves: tuple[str, ...]
    dropped_state_leaves: tuple[str, ...]
    incompatible_state_leaves: tuple[str, ...]
    preserved_param_leaves: tuple[str, ...]
    initialized_param_leaves: tuple[str, ...]
    dropped_param_leaves: tuple[str, ...]
    changed_group_leaves: tuple[str, ...]
    old_state_bytes: int
    new_state_bytes: int
    schedule_counter_behavior: str
    clock_behavior: Mapping[str, str] = field(default_factory=dict)
    reset_param_leaves: tuple[str, ...] = ()
    mismatch_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_policy": self.state_policy,
            "counter_policy": self.counter_policy,
            "old_fingerprint": self.old_fingerprint,
            "new_fingerprint": self.new_fingerprint,
            "preserved_state_leaves": self.preserved_state_leaves,
            "initialized_state_leaves": self.initialized_state_leaves,
            "dropped_state_leaves": self.dropped_state_leaves,
            "incompatible_state_leaves": self.incompatible_state_leaves,
            "preserved_param_leaves": self.preserved_param_leaves,
            "initialized_param_leaves": self.initialized_param_leaves,
            "dropped_param_leaves": self.dropped_param_leaves,
            "changed_group_leaves": self.changed_group_leaves,
            "old_state_bytes": self.old_state_bytes,
            "new_state_bytes": self.new_state_bytes,
            "schedule_counter_behavior": self.schedule_counter_behavior,
            "clock_behavior": dict(self.clock_behavior),
            "reset_param_leaves": self.reset_param_leaves,
            "mismatch_reasons": self.mismatch_reasons,
        }

    def to_state_transfer_report(self) -> StateTransferReport:
        """Return the 2026 state-transfer report view for this migration."""

        reset_ids = self.reset_param_leaves or (
            self.preserved_param_leaves if self.state_policy == "reset_all" else ()
        )
        reset = set(reset_ids)
        preserved_ids = tuple(p for p in self.preserved_param_leaves if p not in reset)
        converted_ids = tuple(p for p in self.changed_group_leaves if p not in reset)
        warnings = _transfer_warnings(self, reset_ids, converted_ids)
        exact = (
            self.old_fingerprint == self.new_fingerprint
            and not self.initialized_param_leaves
            and not self.dropped_param_leaves
            and not self.changed_group_leaves
            and not self.initialized_state_leaves
            and not self.dropped_state_leaves
            and not self.incompatible_state_leaves
            and not reset_ids
            and self.old_state_bytes == self.new_state_bytes
        )
        return StateTransferReport(
            schema_version=self.schema_version,
            exact=exact,
            preserved_ids=preserved_ids,
            converted_ids=converted_ids,
            reset_ids=reset_ids,
            dropped_ids=self.dropped_param_leaves,
            new_ids=self.initialized_param_leaves,
            counter_policy={
                "optimizer": self.counter_policy,
                "schedule": self.schedule_counter_behavior,
                "selected_policy": self.counter_policy,
                **self.clock_behavior,
            },
            source_state_bytes=self.old_state_bytes,
            target_state_bytes=self.new_state_bytes,
            warnings=warnings,
        )


@dataclass(frozen=True)
class StateTransferReport:
    """2026 staged optimizer-state transfer report."""

    schema_version: int
    exact: bool
    preserved_ids: tuple[str, ...]
    converted_ids: tuple[str, ...]
    reset_ids: tuple[str, ...]
    dropped_ids: tuple[str, ...]
    new_ids: tuple[str, ...]
    counter_policy: Mapping[str, str]
    source_state_bytes: int
    target_state_bytes: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "exact": self.exact,
            "preserved_ids": self.preserved_ids,
            "converted_ids": self.converted_ids,
            "reset_ids": self.reset_ids,
            "dropped_ids": self.dropped_ids,
            "new_ids": self.new_ids,
            "counter_policy": dict(self.counter_policy),
            "source_state_bytes": self.source_state_bytes,
            "target_state_bytes": self.target_state_bytes,
            "warnings": self.warnings,
        }


def reconfigure_optimizer(
    *,
    old_plan: TrainingPlanProtocol,
    old_bundle: OptimizerBundle,
    old_state: Any,
    new_plan: TrainingPlanProtocol,
    new_recipe: Any | None = None,
    new_bundle: OptimizerBundle | None = None,
    state_policy: StatePolicy = "preserve_shared",
    counter_policy: CounterPolicy = "restart_schedule",
    strict: bool = True,
    **compile_kwargs: Any,
) -> tuple[OptimizerBundle, Any, OptimizerMigrationReport]:
    """Compile a new bundle and migrate compatible optimizer state.

    The default policy preserves compatible shared moment leaves by parameter
    path and initializes newly trainable leaves. Clock handling is selected by
    ``counter_policy``. In particular,
    ``continue_optimizer_step_with_new_schedule`` preserves the optimizer's
    algorithm/schedule count, so the new schedule is evaluated at that continued
    optimizer step rather than at zero; wrapper-local clocks restart.
    New quantizer moments start at age zero. If their Adam clock is shared,
    its other moments restart as well. See the report for the affected IDs.
    """

    _validate_policy(state_policy, counter_policy)
    if new_bundle is None:
        new_bundle = compile_optimizer(new_plan, recipe=new_recipe, **compile_kwargs)
    new_state = new_bundle.init(new_plan.trainable)
    if strict:
        _validate_counter_paths(old_state)
        _validate_counter_paths(new_state)
    old_params = _param_records(old_plan)
    new_params = _param_records(new_plan)
    param_report = _param_report(old_params, new_params)
    if strict and param_report["incompatible"]:
        paths = ", ".join(param_report["incompatible"])
        raise ValueError(f"incompatible shared parameter leaves: {paths}")

    if state_policy == "reset_all":
        transfer = _MigratedState(
            new_state,
            (),
            _array_state_paths(new_state),
            _array_state_paths(old_state),
            (),
            tuple(sorted((*param_report["preserved"], *param_report["incompatible"]))),
            _clock_behavior("restart_schedule", {}),
        )
    else:
        transfer = _migrate_state_tree(
            old_state,
            new_state,
            state_policy=state_policy,
            counter_policy=counter_policy,
            old_layout=_StateLayout(old_bundle, old_params),
            new_layout=_StateLayout(new_bundle, new_params),
        )
        if strict and transfer.incompatible:
            paths = ", ".join(transfer.incompatible)
            raise ValueError(f"incompatible shared optimizer-state leaves: {paths}")

    report = OptimizerMigrationReport(
        schema_version=SCHEMA_VERSION,
        state_policy=state_policy,
        counter_policy=counter_policy,
        old_fingerprint=old_bundle.report.fingerprint,
        new_fingerprint=new_bundle.report.fingerprint,
        preserved_state_leaves=transfer.preserved,
        initialized_state_leaves=transfer.initialized,
        dropped_state_leaves=transfer.dropped,
        incompatible_state_leaves=transfer.incompatible,
        reset_param_leaves=transfer.reset_params,
        preserved_param_leaves=tuple(param_report["preserved"]),
        initialized_param_leaves=tuple(param_report["initialized"]),
        dropped_param_leaves=tuple(param_report["dropped"]),
        changed_group_leaves=tuple(param_report["changed_group"]),
        old_state_bytes=tree_state_nbytes(old_state),
        new_state_bytes=tree_state_nbytes(transfer.state),
        schedule_counter_behavior=_counter_behavior(counter_policy, state_policy),
        clock_behavior=transfer.clocks,
        mismatch_reasons=transfer.mismatch_reasons,
    )
    if (
        old_bundle.project_params_fn is not None
        and new_bundle.project_params_fn is None
    ):
        warnings.warn(
            "reconfigure_optimizer migrated from a bundle with project_params_fn "
            "to a bundle with project_params_fn=None; pass project_params_fn "
            "(and project_params_takes_frozen if applicable) when compiling "
            "new_bundle if parameter projection should remain active.",
            UserWarning,
            skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES,
        )
    elif (
        old_bundle.project_params_fn is not None
        and new_bundle.project_params_fn is not None
        and old_bundle.project_params_takes_frozen
        != new_bundle.project_params_takes_frozen
    ):
        warnings.warn(
            "reconfigure_optimizer changed project_params_takes_frozen from "
            f"{old_bundle.project_params_takes_frozen} to "
            f"{new_bundle.project_params_takes_frozen}; ensure training steps and "
            "evaluation views supply `frozen` matching the new bundle.",
            UserWarning,
            skip_file_prefixes=_AUXINAX_SKIP_FILE_PREFIXES,
        )
    return new_bundle, transfer.state, report


def transfer_optimizer_state(
    *,
    old_plan: TrainingPlanProtocol,
    old_bundle: OptimizerBundle,
    old_state: Any,
    new_plan: TrainingPlanProtocol,
    new_recipe: Any | None = None,
    new_bundle: OptimizerBundle | None = None,
    state_policy: StatePolicy = "preserve_shared",
    counter_policy: CounterPolicy = "restart_schedule",
    strict: bool = True,
    **compile_kwargs: Any,
) -> tuple[OptimizerBundle, Any, StateTransferReport]:
    """Explicit 2026 staged optimizer-state transfer utility."""

    new_bundle, migrated_state, migration = reconfigure_optimizer(
        old_plan=old_plan,
        old_bundle=old_bundle,
        old_state=old_state,
        new_plan=new_plan,
        new_recipe=new_recipe,
        new_bundle=new_bundle,
        state_policy=state_policy,
        counter_policy=counter_policy,
        strict=strict,
        **compile_kwargs,
    )
    return new_bundle, migrated_state, migration.to_state_transfer_report()


_PARAM_FIELDS = frozenset(
    {
        "attr:mu",
        "attr:nu",
        "attr:Qs_preconditioners",
        "attr:Ls_lipschitz",
        "attr:v_row",
        "attr:v_col",
        "attr:v",
        "attr:ema",
        "attr:leaves",
        "attr:z",
        "attr:weight_sum",
        "attr:lr_max",
        "attr:scheduled_lr",
    }
)


class _ParamRecord(NamedTuple):
    flat_index: int
    shape: tuple[int, ...]
    dtype: Any
    label: str
    physical_path: tuple[str, ...]


class _BufferOwner(NamedTuple):
    identity: tuple[str, ...]
    family: str
    group: str | None
    shape: tuple[int, ...]
    dtype: Any
    quantizer_roles: frozenset[str]


class _StateLayout:
    """Resolve the parameter that owns a buffer in an initialized optimizer."""

    def __init__(self, bundle, records):
        self.bundle = bundle
        optimizer = bundle.optimizer_config
        self.adam_betas = (
            bundle.method_config.get("adam_b1", optimizer.b1),
            optimizer.b2,
        )
        self.method = dict(bundle.method_config)
        if optimizer.name in ("schedule_free_adam", "kron_adam"):
            # Only separately routed AdamW groups use this setting. Adding one
            # must not discard the shared Schedule-Free iterate or Kron factors.
            self.method.pop("adam_b1", None)
        self.records = records
        self.physical = {r.physical_path: key for key, r in records.items()}
        self.indexed = {f"idx:{r.flat_index}": key for key, r in records.items()}
        self.groups = {g.source_label: g.optimizer for g in bundle.report.groups}
        self.quantizer_roles = {
            g.source_label: QUANT_PARAM_TERMS.intersection(
                term.lower() for term in (g.role, *g.tags)
            )
            for g in bundle.report.groups
        }

    def split_group(self, path):
        if "attr:inner_states" in path:
            i = path.index("attr:inner_states") + 1
            label = path[i].removeprefix("key:")
            if label in self.groups:
                return label, path[i + 1 :]
        return None, path

    def parameter_field(self, path, exact_group):
        group, local = self.split_group(path)
        family = self.groups.get(group, self.bundle.optimizer_config.name)
        for i, token in enumerate(local):
            # Dion nests a parameter-shaped matrix state in its inner partition.
            matrix_state = (
                family in ("dion", "dion2", "dion3")
                and token == "attr:inner_state"
                and i > 0
                and local[i - 1] == "key:matrix"
            )
            if token not in _PARAM_FIELDS and not matrix_state:
                continue
            tail = local[i + 1 :]
            indexed = (family in ("soap", "shampoo") and token == "attr:leaves") or (
                family in ("lora_fa", "lora_pro") and token in ("attr:mu", "attr:nu")
            )
            if indexed:
                identity = self.indexed.get(tail[0]) if tail else None
                length = 1
            else:
                for length in range(len(tail) + 1):
                    identity = self.physical.get(tail[:length])
                    if identity is not None:
                        break
                else:
                    continue
            if identity is not None:
                record = self.records[identity]
                label = record.label
                owner = _BufferOwner(
                    identity,
                    self.groups[label],
                    label if exact_group else None,
                    record.shape,
                    record.dtype,
                    self.quantizer_roles[label],
                )
                return owner, (token, *tail[length:])
        return None

    def buffers(self, leaves, exact_group):
        buffers = {}
        for path, leaf in leaves.items():
            resolved = self.parameter_field(path, exact_group)
            if resolved is not None:
                owner, field = resolved
                fields = buffers.setdefault(owner, {})
                if field in fields:
                    raise ValueError(
                        f"Ambiguous optimizer state ownership at {_format_tokens(path)}."
                    )
                fields[field] = (path, leaf)
        return buffers


def _source_groups(old_layout, new_layout):
    origins: dict[str, set[str]] = {}
    for identity in old_layout.records.keys() & new_layout.records.keys():
        source = old_layout.records[identity].label
        dest = new_layout.records[identity].label
        if (
            old_layout.groups[source] == new_layout.groups[dest]
            and old_layout.quantizer_roles[source] == new_layout.quantizer_roles[dest]
        ):
            origins.setdefault(dest, set()).add(source)
    return origins


def _strip_freeze_groups_tree(tree: Any, *, normalize_adamw_core: bool = False) -> Any:
    def _unwrap(node: Any) -> Any:
        if isinstance(node, FreezeGroupsState):
            return _strip_freeze_groups_tree(
                node.inner_state, normalize_adamw_core=normalize_adamw_core
            )
        if normalize_adamw_core and isinstance(
            node, (_FactorizedAdamWState, optax.MultiTransformState)
        ):
            return None
        return node

    def _is_special(node: Any) -> bool:
        if isinstance(node, FreezeGroupsState):
            return True
        return normalize_adamw_core and isinstance(
            node, (_FactorizedAdamWState, optax.MultiTransformState)
        )

    return jax.tree.map(_unwrap, tree, is_leaf=_is_special)


def _is_group_key(path, owner):
    return (
        owner in (KronState, ScaleByAdamState)
        and path[-1:] == ("attr:key",)
        and "attr:inner_states" in path
    )


def _walk_storage_with_canonical(
    tree: Any,
) -> tuple[
    dict[tuple[str, ...], Any],
    dict[tuple[str, ...], tuple[str, ...]],
    dict[tuple[str, ...], tuple[str, ...]],
    dict[tuple[str, ...], type],
]:
    raw_to_leaf: dict[tuple[str, ...], Any] = {}
    raw_to_canonical: dict[tuple[str, ...], tuple[str, ...]] = {}
    canonical_to_raw: dict[tuple[str, ...], tuple[str, ...]] = {}
    owner_types: dict[tuple[str, ...], type] = {}

    def _record_leaf(
        node: Any,
        raw_tokens: tuple[str, ...],
        canon_tokens: tuple[str, ...],
        parent_type: type,
    ) -> None:
        if _state_leaf_has_storage(node):
            if parent_type is ScheduleFreeState:
                # The single Schedule-Free wrapper can move when adding EMA,
                # accumulation or a guard. Its shared fields move together.
                canon_tokens = ("schedule_free", raw_tokens[-1])
            elif (
                parent_type is KronState
                or _is_group_key(raw_tokens, parent_type)
                or _counter_owner(raw_tokens, node) == "optimizer_algorithm_schedule"
            ):
                # Wrappers can shift the chain index. Match shared state by
                # type and retain its path inside the grouped optimizer.
                start = (
                    raw_tokens.index("attr:inner_states")
                    if "attr:inner_states" in raw_tokens
                    else -1
                )
                local = raw_tokens[start:]
                if (
                    parent_type is optax.ScaleByScheduleState
                    and start >= 0
                    and local[-2].startswith("idx:")
                ):
                    # Optional decay shifts the LR transform's chain index.
                    # Nested partitions still need their own schedule clocks.
                    local = (*local[:-2], local[-1])
                canon_tokens = (f"group:{parent_type.__name__}", *local)
            raw_to_leaf[raw_tokens] = node
            raw_to_canonical[raw_tokens] = canon_tokens
            canonical_to_raw[canon_tokens] = raw_tokens
            owner_types[raw_tokens] = parent_type

    def _visit(
        node: Any,
        raw_tokens: tuple[str, ...],
        canon_tokens: tuple[str, ...],
        parent_type: type,
    ) -> None:
        if _is_state_leaf(node):
            _record_leaf(node, raw_tokens, canon_tokens, parent_type)
            return
        is_freeze = isinstance(node, FreezeGroupsState)
        entries, _ = jax.tree_util.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if len(entries) == 1 and entries[0][0] == () and entries[0][1] is node:
            _record_leaf(node, raw_tokens, canon_tokens, parent_type)
            return
        node_type = type(node)
        for child_path, child in entries:
            child_tok = _path_tokens(child_path)
            next_raw = raw_tokens + child_tok
            if is_freeze and child_tok == ("attr:inner_state",):
                next_canon = canon_tokens
            else:
                next_canon = canon_tokens + child_tok
            _visit(child, next_raw, next_canon, node_type)

    _visit(tree, (), (), type(tree))
    return raw_to_leaf, raw_to_canonical, canonical_to_raw, owner_types


def _extract_global_step_counter(
    leaves: Mapping[tuple[str, ...], Any],
    owner_types: Mapping[tuple[str, ...], type],
    layout: _StateLayout,
    *,
    accepted_only: bool,
) -> int | None:
    """Prefer the LR clock: a new quantizer can reset the Adam age independently."""
    freeze_count = next(
        (
            int(leaves[p])
            for p, owner in owner_types.items()
            if owner is FreezeGroupsState and p[-1:] == ("attr:freeze_count",)
        ),
        None,
    )
    active = {
        g.source_label
        for g in layout.bundle.report.groups
        if freeze_count is None
        or g.freeze_after_steps is None
        or freeze_count < g.freeze_after_steps
    }
    if not active:
        return None if accepted_only else freeze_count

    schedules = []
    algorithms = []
    for path, owner in owner_types.items():
        if _counter_owner(path, leaves[path]) != "optimizer_algorithm_schedule":
            continue
        # A paused group no longer advances its schedule. The joint adapter
        # clock pauses only once every native group has frozen.
        group, _ = layout.split_group(path)
        if group is not None and group not in active:
            continue
        if owner is AdapterState and not any(
            layout.groups[k] == layout.bundle.optimizer_config.name for k in active
        ):
            continue
        if owner in (*_SCHEDULE_CLOCK_STATES, AdapterState):
            schedules.append(leaves[path])
        elif owner is not GlobalNormClipState:
            algorithms.append(leaves[path])

    # An attempt-based LR includes rejected updates. Only algorithm
    # clocks can supply the number of applied updates in that case.
    values = algorithms if accepted_only else schedules or algorithms
    unique = {int(x) for x in jax.device_get(values)}
    if len(unique) == 1:
        return next(iter(unique))
    return None


def _shared_group_field(
    canon_path: tuple[str, ...],
    sources: set[str],
    old_canon_to_raw: Mapping[tuple[str, ...], tuple[str, ...]],
    old: Mapping[tuple[str, ...], Any],
) -> tuple[str, ...] | None:
    i = canon_path.index("attr:inner_states") + 1
    candidates = [
        old_canon_to_raw.get((*canon_path[:i], f"key:{source}", *canon_path[i + 1 :]))
        for source in sorted(sources)
    ]
    first, *others = candidates
    if first is None or first not in old:
        return None
    if any(p is None or p not in old or int(old[p]) != int(old[first]) for p in others):
        return None
    return first


def _leaf_storage_descriptor(leaf: Any) -> str:
    if isinstance(leaf, EncodedStateLeaf):
        buf_dtypes = ",".join(buf.dtype.name for buf in leaf.buffers)
        return f"{leaf.codec_id}({buf_dtypes})"
    if hasattr(leaf, "dtype"):
        return str(jnp.dtype(leaf.dtype).name)
    return type(leaf).__name__


def _match_parameter_buffers(before, after, *, same_method, same_projection):
    migrated = {}
    incompatible = []
    mismatch_reasons: list[str] = []
    owned = set()
    for owner, fields in after.items():
        paths = [path for path, _ in fields.values()]
        owned.update(paths)
        previous = before.get(owner)
        family = owner.family
        compatible_method = same_method or family in ("adamw", "adamw8")
        if family == "galore_adamw":
            # Basis and moment geometry encode the effective per-group rank.
            compatible_method = same_projection
        if previous is None or not compatible_method:
            continue
        # A basis, its statistics and its moments are one coordinate system.
        if fields.keys() != previous.keys() or not all(
            _compatible_leaf(previous[key][1], leaf)
            for key, (_, leaf) in fields.items()
        ):
            incompatible.extend(paths)
            for key, (path, leaf) in fields.items():
                prev_entry = previous.get(key)
                if prev_entry is None:
                    continue
                prev_leaf = prev_entry[1]
                if not _compatible_leaf(prev_leaf, leaf) and (
                    _is_encoded_state_leaf(prev_leaf) or _is_encoded_state_leaf(leaf)
                ):
                    mismatch_reasons.append(
                        f"reset {_format_tokens(path)}: codec mismatch "
                        f"({_leaf_storage_descriptor(prev_leaf)} -> "
                        f"{_leaf_storage_descriptor(leaf)})"
                    )
            continue
        migrated.update({path: previous[key][0] for key, (path, _) in fields.items()})

    return migrated, incompatible, owned, mismatch_reasons


def _group_transfers(layout, origins, path_to_group, migrated):
    """Find Kron fits to restart and one-to-one streams for Kron and Adam."""

    # One lazy scale flag and momentum age cover a whole Kron group. Fitting
    # new leaves alongside retained ones would scale the old factors twice.
    fresh = {
        group
        for path, group in path_to_group.items()
        if path not in migrated and layout.groups[group] == "kron_adam"
    }
    # A split cannot duplicate a key and a merge has no unique source key.
    # Count only destinations retaining the source's fit.
    sources = {
        group: next(iter(names))
        for group, names in origins.items()
        if group not in fresh and len(names) == 1
    }
    fanout = Counter(sources.values())
    return fresh, {group for group, src in sources.items() if fanout[src] == 1}


def _migrate_state_tree(
    old_state: Any,
    new_state: Any,
    *,
    state_policy: StatePolicy,
    counter_policy: CounterPolicy,
    old_layout: _StateLayout,
    new_layout: _StateLayout,
) -> _MigratedState:
    old, _old_raw_to_canon, old_canon_to_raw, old_owner_types = (
        _walk_storage_with_canonical(old_state)
    )
    new, new_raw_to_canon, _, new_owner_types = _walk_storage_with_canonical(new_state)
    exact_group = state_policy == "preserve_exact_group"
    before = old_layout.buffers(old, exact_group)
    after = new_layout.buffers(new, exact_group)
    path_to_group: dict[tuple[str, ...], str] = {}
    for owner, fields in after.items():
        group_label = new_layout.records[owner.identity].label
        for path, _ in fields.values():
            path_to_group[path] = group_label
    same_method = old_layout.method == new_layout.method
    origins = _source_groups(old_layout, new_layout)
    normalize_adamw_core = (
        old_layout.bundle.optimizer_config.name in ("adamw", "adamw8")
        and new_layout.bundle.optimizer_config.name in ("adamw", "adamw8")
        and not old_layout.bundle.optimizer_config.use_magma
        and not new_layout.bundle.optimizer_config.use_magma
    )
    same_layout = (
        same_method
        and old_layout.groups == new_layout.groups
        and old_layout.records == new_layout.records
        and jax.tree.structure(
            _strip_freeze_groups_tree(
                old_state, normalize_adamw_core=normalize_adamw_core
            )
        )
        == jax.tree.structure(
            _strip_freeze_groups_tree(
                new_state, normalize_adamw_core=normalize_adamw_core
            )
        )
    )
    migrated, incompatible, owned, mismatch_reasons = _match_parameter_buffers(
        before,
        after,
        same_method=same_method,
        same_projection=old_layout.bundle.method_config.get("projection")
        == new_layout.bundle.method_config.get("projection"),
    )
    shared_anchors = any(
        fields[("attr:z",)][0] in migrated
        for fields in after.values()
        if ("attr:z",) in fields
    )
    seeded: dict[tuple[str, ...], Any] = {}
    attempts_to_updates = (
        old_layout.bundle.schedule_config.step_counter == "attempt"
        and new_layout.bundle.schedule_config.step_counter == "optimizer"
    )

    @cache
    def global_step():
        return _extract_global_step_counter(
            old, old_owner_types, old_layout, accepted_only=attempts_to_updates
        )

    def seed_schedule(path):
        step = global_step()
        if step is None:
            mismatch_reasons.append(
                f"reset {_format_tokens(path)}: source clocks do not identify a unique global step."
            )
        else:
            seeded[path] = jnp.asarray(step, dtype=new[path].dtype)

    same_window = (
        same_layout
        and old_layout.bundle.accumulation_config
        == new_layout.bundle.accumulation_config
    )
    keep_averages = (
        same_layout
        and _preserve_counter("averaging", counter_policy)
        and old_layout.bundle.ema_config == new_layout.bundle.ema_config
        and old_layout.bundle.swa_config == new_layout.bundle.swa_config
    )
    old_group_optimizers = {
        g.source_label: g.optimizer for g in old_layout.bundle.report.groups
    }
    old_has_inner_states = any("attr:inner_states" in p for p in old)
    old_factorized_schedule_path = next(
        (
            p
            for p, owner_cls in old_owner_types.items()
            if owner_cls is _FactorizedAdamWState and p[-1:] == ("attr:count",)
        ),
        None,
    )
    old_factorized_adam_path = next(
        (
            p
            for p, owner_cls in old_owner_types.items()
            if owner_cls is ScaleByAdamState
            and p[-1:] == ("attr:count",)
            and not old_has_inner_states
        ),
        None,
    )
    fresh_kron, retained_keys = _group_transfers(
        new_layout, origins, path_to_group, migrated
    )
    if fresh_kron:
        migrated = {
            p: src for p, src in migrated.items() if path_to_group[p] not in fresh_kron
        }
    restart_groups: set[str] = set()
    for path in new.keys() - owned:
        clock = _counter_owner(path, new[path])
        group_key = _is_group_key(path, new_owner_types[path])
        canon_path = new_raw_to_canon[path]
        candidate: tuple[str, ...] | None = old_canon_to_raw.get(canon_path)
        if (clock == "accumulation" or "attr:acc_grads" in path) and (
            not same_window or not _preserve_counter("accumulation", counter_policy)
        ):
            continue
        if (
            clock == "averaging"
            or path[:1] in (("attr:ema_params",), ("attr:swa_params",))
        ) and not keep_averages:
            continue
        if path[-1:] in (
            ("attr:last_finite",),
            ("attr:threshold_reached",),
        ) and not _preserve_counter("finite_guard", counter_policy):
            continue
        if clock == "freeze_schedule":
            if not _preserve_counter("freeze_schedule", counter_policy):
                continue
            if candidate is None or attempts_to_updates:
                seed_schedule(path)
                continue
        elif clock is not None or new_owner_types[path] is KronState or group_key:
            if clock is not None and not _preserve_counter(clock, counter_policy):
                continue
            if attempts_to_updates and new_owner_types[path] in _SCHEDULE_CLOCK_STATES:
                seed_schedule(path)
                continue
            group, _ = new_layout.split_group(path)
            if group is not None:
                sources = origins.get(group, set())
                if exact_group:
                    sources = sources & {group}
                if not sources:
                    if new_owner_types[path] is optax.ScaleByScheduleState:
                        seed_schedule(path)
                    continue
                if new_owner_types[path] is KronState and group in fresh_kron:
                    continue
                if group_key and (
                    group not in retained_keys or not old_has_inner_states
                ):
                    continue
                if not old_has_inner_states:
                    owner_cls = new_owner_types.get(path)
                    if owner_cls is optax.ScaleByScheduleState:
                        candidate = old_factorized_schedule_path
                    elif owner_cls is ScaleByAdamState:
                        candidate = old_factorized_adam_path
                    else:
                        candidate = None
                    if candidate is None:
                        continue
                else:
                    candidate = _shared_group_field(
                        canon_path, sources, old_canon_to_raw, old
                    )
                    if candidate is None:
                        restart_groups.add(group)
                        continue
            elif (
                clock == "optimizer_algorithm_schedule"
                and old_has_inner_states
                and new_owner_types.get(path)
                in (_FactorizedAdamWState, ScaleByAdamState)
            ):
                cross_family = (
                    old_layout.bundle.optimizer_config.name
                    != new_layout.bundle.optimizer_config.name
                )
                all_sources: set[str] = set()
                affected_new_groups: set[str] = set()
                for dest_group, src_groups in origins.items():
                    valid = src_groups & {dest_group} if exact_group else src_groups
                    if cross_family:
                        valid = {
                            src
                            for src in valid
                            if old_group_optimizers.get(src) == "adamw"
                        }
                    if valid:
                        all_sources.update(valid)
                        affected_new_groups.add(dest_group)
                if not all_sources:
                    if new_owner_types[path] is _FactorizedAdamWState:
                        seed_schedule(path)
                    continue
                target_cls = (
                    optax.ScaleByScheduleState
                    if new_owner_types[path] is _FactorizedAdamWState
                    else ScaleByAdamState
                )
                matching_paths = [
                    old_p
                    for old_p, old_cls in old_owner_types.items()
                    if old_cls is target_cls
                    and old_p[-1:] == ("attr:count",)
                    and old_layout.split_group(old_p)[0] in all_sources
                ]
                matching_groups = {
                    old_layout.split_group(old_p)[0] for old_p in matching_paths
                }
                if matching_groups != all_sources or not matching_paths:
                    if new_owner_types[path] is ScaleByAdamState:
                        restart_groups.update(affected_new_groups)
                    continue
                values = {int(old[old_p]) for old_p in matching_paths}
                if len(values) != 1:
                    if new_owner_types[path] is ScaleByAdamState:
                        restart_groups.update(affected_new_groups)
                    continue
                candidate = matching_paths[0]
            elif (
                clock == "optimizer_algorithm_schedule"
                and old_layout.bundle.optimizer_config.name
                != new_layout.bundle.optimizer_config.name
            ):
                if new_owner_types[path] is _FactorizedAdamWState:
                    seed_schedule(path)
                continue
        elif new_owner_types[path] is ScheduleFreeState:
            # A retained z needs the old b1 to recover x from the current y.
            # The Polyak norm EMA belongs to its bias-correction clock.
            if not shared_anchors or (
                path[-1] not in ("attr:b1", "attr:key")
                and not _preserve_counter(
                    "optimizer_algorithm_schedule", counter_policy
                )
            ):
                continue
        elif not same_layout or "attr:corrections" in path:
            # Raw LoRA-FA corrections depend on frozen values in the new plan.
            continue
        if candidate is not None and candidate in old:
            if _compatible_leaf(old[candidate], new[path]):
                migrated[path] = candidate
            else:
                incompatible.append(path)
                if _is_encoded_state_leaf(old[candidate]) or _is_encoded_state_leaf(
                    new[path]
                ):
                    mismatch_reasons.append(
                        f"reset {_format_tokens(path)}: codec mismatch "
                        f"({_leaf_storage_descriptor(old[candidate])} -> "
                        f"{_leaf_storage_descriptor(new[path])})"
                    )

    if restart_groups:
        # A merged group has one clock for all moments and basis refreshes.
        # Conflicting source clocks require a fresh state for the whole group.
        migrated = {
            p: source
            for p, source in migrated.items()
            if (new_layout.split_group(p)[0] or path_to_group.get(p))
            not in restart_groups
        }

    # Adam's bias correction assumes one pair of betas since initialization.
    # Reset just the sharing Adam state, preserving independently owned clocks.
    fresh_quantizers = {
        path
        for path, group in path_to_group.items()
        if new_layout.quantizer_roles[group] and path not in migrated
    }
    changed_betas = old_layout.adam_betas != new_layout.adam_betas
    if fresh_quantizers or changed_betas:
        for count, owner_type in new_owner_types.items():
            if owner_type is not ScaleByAdamState or count[-1] != "attr:count":
                continue
            prefix = count[:-1]
            group, _ = new_layout.split_group(count)
            family = new_layout.groups.get(
                group, new_layout.bundle.optimizer_config.name
            )
            if changed_betas and family in ("adamw", "adamw8"):
                reason = "changed AdamW betas"
            elif any(p[: len(prefix)] == prefix for p in fresh_quantizers):
                reason = "fresh quantizer parameters"
            else:
                continue
            shared = [p for p in migrated if p[: len(prefix)] == prefix]
            if shared:
                for path in shared:
                    del migrated[path]
                mismatch_reasons.append(
                    f"reset {_format_tokens(prefix)}: {reason} "
                    "require a new Adam bias-correction clock."
                )

    def place(value, target):
        sharding = getattr(target, "sharding", None)
        if sharding is None or getattr(value, "sharding", None) == sharding:
            return value
        return jax.device_put(value, sharding)

    # Group initialization folds a sorted index into the root key. After an
    # insertion that index may still belong to a retained (even frozen) group.
    # Separate newly allocated streams using the destination plan fingerprint.
    rekey = old_layout.bundle.report.fingerprint != new_layout.bundle.report.fingerprint

    def restore(path, target):
        tokens = _path_tokens(path)
        if tokens in seeded:
            return jax.tree.map(place, seeded[tokens], target)
        source = migrated.get(tokens)
        if source is not None:
            return jax.tree.map(place, old[source], target)
        if rekey and _is_group_key(tokens, new_owner_types.get(tokens)):
            return jax.random.fold_in(
                target, int(new_layout.bundle.report.fingerprint[:8], 16)
            )
        return target

    result = jax.tree_util.tree_map_with_path(
        restore,
        new_state,
        is_leaf=_is_state_leaf,
    )

    def names(paths):
        return tuple(sorted(map(_format_tokens, paths)))

    preserved_paths = set(migrated) | set(seeded)
    reset_params = {
        owner.identity
        for owner, fields in after.items()
        if owner.identity in old_layout.records
        and not any(p in preserved_paths for p, _ in fields.values())
    }
    clock_outcomes: dict[_CounterOwner, set[bool]] = {}
    for path in new.keys() - owned:
        if (clock := _counter_owner(path, new[path])) is not None:
            clock_outcomes.setdefault(clock, set()).add(path in preserved_paths)
    return _MigratedState(
        result,
        names(preserved_paths),
        names(new.keys() - preserved_paths),
        names(old.keys() - set(migrated.values())),
        names(incompatible),
        names(reset_params),
        _clock_behavior(counter_policy, clock_outcomes),
        tuple(sorted(set(mismatch_reasons))),
    )


def _param_records(plan: TrainingPlanProtocol) -> dict[tuple[str, ...], _ParamRecord]:
    paths, structure = jax.tree_util.tree_flatten_with_path(
        plan.trainable, is_leaf=lambda x: x is None
    )
    records = {}
    for index, ((path, leaf), label, identity) in enumerate(
        zip(
            paths,
            structure.flatten_up_to(plan.labels),
            structure.flatten_up_to(plan.identities),
            strict=True,
        )
    ):
        if leaf is None:
            continue
        physical = _path_tokens(path)
        logical_id = getattr(identity, "logical_id", None)
        key = ("logical", str(logical_id)) if logical_id else physical
        records[key] = _ParamRecord(
            index, tuple(leaf.shape), leaf.dtype, label, physical
        )
    return records


def _param_report(
    old: Mapping[tuple[str, ...], _ParamRecord],
    new: Mapping[tuple[str, ...], _ParamRecord],
) -> dict[str, list[str]]:
    old_paths = set(old)
    new_paths = set(new)
    shared = sorted(old_paths & new_paths)
    report = {
        "preserved": [],
        "initialized": [_format_tokens(path) for path in sorted(new_paths - old_paths)],
        "dropped": [_format_tokens(path) for path in sorted(old_paths - new_paths)],
        "changed_group": [],
        "incompatible": [],
    }
    for path in shared:
        old_record = old[path]
        new_record = new[path]
        if (
            old_record.shape == new_record.shape
            and old_record.dtype == new_record.dtype
        ):
            report["preserved"].append(_format_tokens(path))
        else:
            report["incompatible"].append(_format_tokens(path))
        if old_record.label != new_record.label:
            report["changed_group"].append(_format_tokens(path))
    return report


def _array_state_paths(tree: Any) -> tuple[str, ...]:
    return tuple(
        sorted(
            _format_tokens(_path_tokens(path))
            for path, leaf in _path_leaves(tree)
            if _state_leaf_has_storage(leaf)
        )
    )


def _state_leaf_has_storage(leaf: Any) -> bool:
    return _is_encoded_state_leaf(leaf) or (
        hasattr(leaf, "shape") and hasattr(leaf, "dtype")
    )


def _compatible_leaf(old: Any, new: Any) -> bool:
    if _is_encoded_state_leaf(old) or _is_encoded_state_leaf(new):
        return (
            isinstance(old, EncodedStateLeaf)
            and isinstance(new, EncodedStateLeaf)
            and old.codec_id == new.codec_id
            and old.role == new.role
            and old.logical_shape == new.logical_shape
            and _strict_json_equal(old.metadata(), new.metadata())
            and len(old.buffers) == len(new.buffers)
            and all(
                tuple(ob.shape) == tuple(nb.shape) and ob.dtype == nb.dtype
                for ob, nb in zip(old.buffers, new.buffers, strict=True)
            )
        )
    return (
        hasattr(old, "shape")
        and hasattr(new, "shape")
        and tuple(old.shape) == tuple(new.shape)
        and old.dtype == new.dtype
    )


def _counter_owner(tokens: tuple[str, ...], value: Any = None) -> _CounterOwner | None:
    if not tokens:
        return None
    # Model parameters named count can also appear inside moments or averages.
    if value is not None and (
        getattr(value, "shape", None) != ()
        or not jnp.issubdtype(value.dtype, jnp.integer)
    ):
        return None
    field_name = tokens[-1]
    if field_name in {"attr:count", "attr:step_count"}:
        return "optimizer_algorithm_schedule"
    if field_name == "attr:freeze_count":
        return "freeze_schedule"
    if field_name in {
        "attr:notfinite_count",
        "attr:total_notfinite",
        "attr:consecutive_nonfinite",
        "attr:total_nonfinite",
    }:
        return "finite_guard"
    if field_name in {"attr:mini_step", "attr:gradient_step"}:
        return "accumulation"
    if field_name in {"attr:ema_count", "attr:swa_count"}:
        return "averaging"
    if tokens == ("attr:step",):
        return "averaging"
    return None


def _looks_like_unknown_counter(tokens: tuple[str, ...]) -> bool:
    if not tokens or not tokens[-1].startswith("attr:"):
        return False
    field_name = tokens[-1].removeprefix("attr:")
    return field_name == "step" or field_name.endswith("_count")


def _validate_counter_paths(state: Any) -> None:
    for path, leaf in _path_leaves(state):
        if not _state_leaf_has_storage(leaf):
            continue
        tokens = _path_tokens(path)
        if _counter_owner(tokens) is None and _looks_like_unknown_counter(tokens):
            raise ValueError(
                "unclassified optimizer-state counter: " + _format_tokens(tokens)
            )


def _preserve_counter(owner: _CounterOwner, policy: CounterPolicy) -> bool:
    if policy == "continue_global_step":
        return True
    return (
        policy == "continue_optimizer_step_with_new_schedule"
        and owner == "optimizer_algorithm_schedule"
    )


def _clock_behavior(
    counter_policy: CounterPolicy,
    outcomes: dict[_CounterOwner, set[bool]],
) -> dict[str, str]:
    owners: list[_CounterOwner] = [
        "optimizer_algorithm_schedule",
        "finite_guard",
        "accumulation",
        "averaging",
    ]
    if "freeze_schedule" in outcomes:
        owners.append("freeze_schedule")
    behavior = {}
    for owner in owners:
        observed = outcomes.get(owner, {_preserve_counter(owner, counter_policy)})
        if len(observed) > 1:
            behavior[owner] = "mixed"
        else:
            behavior[owner] = "preserved" if True in observed else "reset"
    return behavior


def _counter_behavior(
    counter_policy: CounterPolicy,
    state_policy: StatePolicy,
) -> str:
    if state_policy == "reset_all":
        return "all known clocks reset with all optimizer state"
    if counter_policy == "restart_schedule":
        return "all known clocks reset; stage schedule restarts at zero"
    if counter_policy == "continue_global_step":
        return "all compatible known clocks preserved"
    return (
        "optimizer algorithm/schedule clocks preserved; finite guard, accumulation, "
        "and averaging clocks reset; the new schedule is evaluated at the continued "
        "optimizer step"
    )


def _transfer_warnings(
    report: OptimizerMigrationReport,
    reset_ids: tuple[str, ...],
    converted_ids: tuple[str, ...],
) -> tuple[str, ...]:
    warnings: list[str] = []
    if converted_ids:
        warnings.append(
            "optimizer state was deliberately transferred across group or "
            "optimizer-state path changes."
        )
    if reset_ids:
        warnings.append("shared parameter optimizer state was reset by policy.")
    if report.initialized_param_leaves:
        warnings.append("new trainable parameters received freshly initialized state.")
    if report.dropped_param_leaves:
        warnings.append("optimizer state for removed trainable parameters was dropped.")
    if report.incompatible_state_leaves:
        warnings.append("incompatible optimizer-state leaves could not be preserved.")
    warnings.extend(report.mismatch_reasons)
    if report.counter_policy != "continue_global_step":
        warnings.append(report.schedule_counter_behavior)
    return tuple(dict.fromkeys(warnings))


def _validate_policy(state_policy: str, counter_policy: str) -> None:
    if state_policy not in {
        "reset_all",
        "preserve_shared",
        "preserve_exact_group",
    }:
        raise ValueError(f"unknown state_policy: {state_policy!r}.")
    if counter_policy not in {
        "restart_schedule",
        "continue_global_step",
        "continue_optimizer_step_with_new_schedule",
    }:
        raise ValueError(f"unknown counter_policy: {counter_policy!r}.")


__all__ = (
    "CounterPolicy",
    "OptimizerMigrationReport",
    "StatePolicy",
    "StateTransferReport",
    "reconfigure_optimizer",
    "transfer_optimizer_state",
)
