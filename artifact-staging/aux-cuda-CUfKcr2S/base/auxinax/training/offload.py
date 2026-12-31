"""Explicit optimizer-state host/device offload helpers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.tree_util as jtu

from auxinax.optim.codecs import EncodedStateLeaf, _is_encoded_state_leaf

from .config import OptimizerBundle, StateOffloadPolicy


def with_state_offload(
    bundle: OptimizerBundle,
    policy: StateOffloadPolicy | None = None,
) -> OptimizerBundle:
    """Return ``bundle`` with an explicit optimizer-state offload policy."""

    resolved = StateOffloadPolicy(enabled=True) if policy is None else policy
    return replace(bundle, offload_policy=resolved)


def offload_optimizer_state(
    state: Any,
    *,
    policy: StateOffloadPolicy | None = None,
) -> Any:
    """Move eligible optimizer-state array and encoded leaves according to ``policy``.

    Without a policy every array or ``EncodedStateLeaf`` moves to host memory.
    A disabled policy returns ``state`` unchanged.
    """

    resolved = StateOffloadPolicy(enabled=True) if policy is None else policy
    if not resolved.enabled:
        return state
    if resolved.target == "device":
        return jtu.tree_map(
            lambda leaf: _device_leaf(leaf, resolved),
            state,
            is_leaf=_is_offload_leaf,
        )
    leaves, treedef = jtu.tree_flatten(state, is_leaf=_is_offload_leaf)
    eligible_entries: list[tuple[int, int, int]] = []
    buffers_to_fetch: list[Any] = []
    for index, leaf in enumerate(leaves):
        if not _eligible_leaf(leaf, resolved):
            continue
        start = len(buffers_to_fetch)
        if isinstance(leaf, EncodedStateLeaf):
            buffers_to_fetch.extend(leaf.buffers)
            eligible_entries.append((index, start, len(leaf.buffers)))
        else:
            buffers_to_fetch.append(leaf)
            eligible_entries.append((index, start, 1))
    # Issue one batched async transfer across all eligible buffers before waiting.
    host_buffers = jax.device_get(buffers_to_fetch) if buffers_to_fetch else []
    for index, start, count in eligible_entries:
        leaf = leaves[index]
        if isinstance(leaf, EncodedStateLeaf):
            leaves[index] = EncodedStateLeaf(
                buffers=tuple(host_buffers[start : start + count]),
                codec_id=leaf.codec_id,
                role=leaf.role,
                logical_shape=leaf.logical_shape,
                metadata_items=leaf.metadata_items,
            )
        else:
            leaves[index] = host_buffers[start]
    return treedef.unflatten(leaves)


def restore_offloaded_optimizer_state(
    state: Any,
    *,
    reference: Any | None = None,
    policy: StateOffloadPolicy | None = None,
) -> Any:
    """Move an offloaded optimizer state back to device arrays."""

    resolved = (
        StateOffloadPolicy(enabled=True, target="device") if policy is None else policy
    )
    if not resolved.enabled:
        return state
    if reference is None:
        return jtu.tree_map(
            lambda leaf: _device_leaf(leaf, resolved),
            state,
            is_leaf=_is_offload_leaf,
        )
    return jtu.tree_map(
        lambda leaf, ref: _device_leaf(leaf, resolved, reference=ref),
        state,
        reference,
        is_leaf=_is_offload_leaf,
    )


def state_offload_manifest(
    policy: StateOffloadPolicy,
    state: Any | None = None,
) -> dict[str, Any]:
    """Return serializable offload policy metadata and optional state counts."""

    manifest = policy.to_dict()
    if state is None:
        return manifest
    eligible_leaves = 0
    eligible_bytes = 0
    for leaf in jtu.tree_leaves(state, is_leaf=_is_offload_leaf):
        if _eligible_leaf(leaf, policy):
            eligible_leaves += 1
            eligible_bytes += _leaf_nbytes(leaf)
    manifest.update(
        {
            "eligible_leaves": eligible_leaves,
            "eligible_bytes": eligible_bytes,
        }
    )
    return manifest


def _place_buffer(
    buf: Any,
    policy: StateOffloadPolicy,
    reference: Any | None,
) -> Any:
    sharding = getattr(reference, "sharding", None)
    if policy.preserve_sharding and sharding is not None:
        return jax.device_put(buf, sharding)
    return jax.device_put(buf)


def _device_leaf(
    leaf: Any,
    policy: StateOffloadPolicy,
    *,
    reference: Any | None = None,
) -> Any:
    if not _eligible_leaf(leaf, policy):
        return leaf
    if isinstance(leaf, EncodedStateLeaf):
        ref_buffers = (
            reference.buffers
            if isinstance(reference, EncodedStateLeaf)
            and len(reference.buffers) == len(leaf.buffers)
            else (None,) * len(leaf.buffers)
        )
        placed = tuple(
            _place_buffer(buf, policy, ref_buf)
            for buf, ref_buf in zip(leaf.buffers, ref_buffers, strict=True)
        )
        return EncodedStateLeaf(
            buffers=placed,
            codec_id=leaf.codec_id,
            role=leaf.role,
            logical_shape=leaf.logical_shape,
            metadata_items=leaf.metadata_items,
        )
    return _place_buffer(leaf, policy, reference)


def _is_offload_leaf(leaf: Any) -> bool:
    return _is_encoded_state_leaf(leaf) or _is_array_like(leaf)


def _eligible_leaf(leaf: Any, policy: StateOffloadPolicy) -> bool:
    return _is_offload_leaf(leaf) and _leaf_nbytes(leaf) >= policy.min_bytes


def _is_array_like(leaf: Any) -> bool:
    return hasattr(leaf, "shape") and hasattr(leaf, "dtype")


def _leaf_nbytes(leaf: Any) -> int:
    nbytes = getattr(leaf, "nbytes", None)
    return int(nbytes) if nbytes is not None else 0


__all__ = (
    "offload_optimizer_state",
    "restore_offloaded_optimizer_state",
    "state_offload_manifest",
    "with_state_offload",
)
