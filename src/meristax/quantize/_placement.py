"""Transfers of PyTrees between devices, and the shardings that go with them."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax

from meristax.serialization import Placement


def place_tree[T](tree: T, device: Placement | None) -> T:
    """Move the arrays of *tree* to *device*, or leave them in place if it is ``None``."""
    if device is None:
        return tree
    return jax.tree.map(
        lambda leaf: jax.device_put(leaf, device) if eqx.is_array(leaf) else leaf, tree
    )


def solver_mesh[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """Let staged arrays carry their own mesh while running a host-side solver.

    An ambient explicit mesh conflicts with the automatic shardings of the solver
    inputs. Limit this scope to the fit so model calls keep their caller's mesh.
    """

    @functools.wraps(fn)
    def run(*args: P.args, **kwargs: P.kwargs) -> T:
        with jax.set_mesh(None):
            return fn(*args, **kwargs)

    return run


def with_automatic_sharding[T](tree: T) -> T:
    """Let the compiler choose how results computed from *tree* are sharded.

    ``jax.make_mesh`` makes shardings part of the array types by default, and the solvers
    of ``lignax`` do not declare any.
    """

    def _convert(leaf: jax.Array) -> jax.Array:
        sharding = leaf.sharding
        if not isinstance(sharding, jax.sharding.NamedSharding):
            return leaf
        mesh = jax.sharding.Mesh(sharding.mesh.devices, sharding.mesh.axis_names)
        return jax.device_put(leaf, jax.sharding.NamedSharding(mesh, sharding.spec))

    return jax.tree.map(_convert, tree)


def stage[T](tree: T, device: Placement | None) -> T:
    """Move the arrays of *tree* to *device*, as input of the solvers of ``lignax``."""
    return with_automatic_sharding(place_tree(tree, device))


def _replicated(sharding: jax.sharding.Sharding) -> jax.sharding.Sharding:
    """Return the sharding that puts whole arrays on each device of the mesh, if any."""
    if not isinstance(sharding, jax.sharding.NamedSharding):
        return sharding
    return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())


def _move(leaf: Any, target: jax.sharding.Sharding) -> jax.Array:
    # ``device_put`` would bind an array to its device that JAX is still free to move.
    if isinstance(leaf, jax.Array) and leaf.sharding == target:
        return leaf
    return jax.device_put(leaf, target)


def replicate[T](tree: T) -> T:
    """Put whole arrays on each device, where the compiler may have left shards."""
    return jax.tree.map(lambda leaf: _move(leaf, _replicated(leaf.sharding)), tree)


def place_like[T](tree: T, original: jax.Array) -> T:
    """Move the arrays of *tree*, which replace *original*, to where it is.

    Arrays of the same shape keep its sharding. Others, such as quantization scales, are
    replicated over its devices. Arrays that are there already are not copied, and those
    that JAX may move to other devices stay so.
    """
    same_shape, other_shape = original.sharding, _replicated(original.sharding)
    return jax.tree.map(
        lambda leaf: _move(
            leaf, same_shape if leaf.shape == original.shape else other_shape
        ),
        tree,
    )


def require_own_copies(weights: Mapping[str, jax.Array]) -> None:
    """Reject weights that are spread over several JAX processes.

    Statistics from running the model are bound to a device of each process. JAX cannot
    combine them with arrays of which other processes hold a part, as it can if they come
    from the host.
    """
    if shared := [p for p, w in weights.items() if not w.is_fully_addressable]:
        raise ValueError(
            f"The weights {', '.join(shared)} are spread over several JAX processes, so "
            "they cannot be combined with statistics while the model runs. Pass the result "
            "of collect_input_stats as stats, or load a copy of the model on the devices "
            "of each process."
        )


def align_to_matrix[T](tree: T, matrix: jax.Array) -> T:
    """Replicate the arrays of *tree* over the devices that hold *matrix*.

    If these belong to several JAX processes, the compiler has to do so, because
    ``device_put`` rejects PRNG keys there.
    """
    if not matrix.is_fully_addressable:
        return tree
    sharding = matrix.sharding
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.device_put(tree, _replicated(sharding))
    devices = matrix.devices()
    if len(devices) > 1:
        return tree
    return jax.tree.map(
        lambda leaf: (
            leaf
            if leaf.devices() == devices
            else jax.device_put(leaf, next(iter(devices)))
        ),
        tree,
    )


__all__ = [
    "Placement",
    "align_to_matrix",
    "place_like",
    "place_tree",
    "replicate",
    "require_own_copies",
    "solver_mesh",
    "stage",
    "with_automatic_sharding",
]
