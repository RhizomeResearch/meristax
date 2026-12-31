"""Structural protocols accepted by ``auxinax.training``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

PyTree = Any


@runtime_checkable
class GroupSpecProtocol(Protocol):
    """Minimum group metadata Auxinax consumes from a model library."""

    @property
    def label(self) -> str: ...

    @property
    def role(self) -> str: ...

    @property
    def depth(self) -> int | None: ...

    @property
    def lr_multiplier(self) -> float: ...

    @property
    def weight_decay(self) -> bool: ...

    @property
    def tags(self) -> tuple[str, ...]: ...


@runtime_checkable
class TrainingPlanProtocol(Protocol):
    """Minimum structural protocol for compiling a training plan.

    Meristax's ``TrainingPlan`` satisfies this protocol, but Auxinax does not
    import Meristax to check it.
    """

    @property
    def trainable(self) -> PyTree: ...

    @property
    def frozen(self) -> PyTree: ...

    @property
    def labels(self) -> PyTree: ...

    @property
    def group_specs(self) -> Mapping[str, GroupSpecProtocol]: ...

    @property
    def identities(self) -> PyTree: ...


@runtime_checkable
class CombinableTrainingPlanProtocol(TrainingPlanProtocol, Protocol):
    """Training plan accepted by plan-aware update helpers."""

    def combine(self, trainable: PyTree) -> Any: ...


__all__ = (
    "CombinableTrainingPlanProtocol",
    "GroupSpecProtocol",
    "PyTree",
    "TrainingPlanProtocol",
)
