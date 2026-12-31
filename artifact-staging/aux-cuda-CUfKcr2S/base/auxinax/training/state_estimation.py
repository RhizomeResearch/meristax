"""Private shared helpers for optimizer-state estimation."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from .config import CompiledGroup, StateQuantizationConfig
from .groups import QUANT_PARAM_TERMS, _group_matches_terms


def group_forces_fp32_moments(group: CompiledGroup) -> bool:
    """Return whether a compiled group forces FP32 optimizer moments."""
    return _group_matches_terms(group, QUANT_PARAM_TERMS)


def adam_moment_dtypes(
    param_dtype: Any, storage_dtype: Any
) -> tuple[jnp.dtype, jnp.dtype]:
    """Storage used by Adam for its first moment and squared magnitude."""
    storage = jnp.dtype(storage_dtype)
    if jnp.issubdtype(storage, jnp.complexfloating):
        return storage, jnp.dtype(jnp.float32)
    if jnp.issubdtype(param_dtype, jnp.complexfloating):
        return jnp.dtype(jnp.complex64), storage
    return storage, storage


def quantize_group_state(
    group: CompiledGroup,
    quantization: StateQuantizationConfig,
) -> bool:
    """Return whether a compiled group permits codec-based moment quantization."""

    if not quantization.enabled:
        return False
    if group_forces_fp32_moments(group):
        return False
    keep_tags = {tag.lower() for tag in quantization.keep_fp32_tags}
    group_terms = {tag.lower() for tag in group.tags}
    group_terms.update((group.source_label.lower(), group.role.lower()))
    return not any(keep_tag in term for keep_tag in keep_tags for term in group_terms)
