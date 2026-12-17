"""Execution of a block stack one block at a time, with activations cached on the host."""

from __future__ import annotations

import functools
import re
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.extend.core.primitives import convert_element_type_p
from loguru import logger

from meristax._safetensors import _host_array

from ._collector_rt import Batches, emit, harvest, iter_batches, run_model_batches
from ._configs import DEFAULT_HOST_CACHE_BYTES
from ._dataflow import ModuleProxy, is_array
from ._paths import logical_path, node_at, to_raw
from ._placement import Placement, place_tree
from ._resolve import call_resolved
from ._topology import Trunk, array_dtypes, trace_signature, trace_trunk


class BlockStreamUnavailable(RuntimeError):
    """A trunk cannot run block by block on the given batches."""


class HostCacheExceeded(BlockStreamUnavailable):
    """The inputs of a trunk do not fit in the host cache."""


# --- Host storage ---------------------------------------------------------------


def _is_tmpfs(directory: Path) -> bool:
    """Return whether *directory* is on a RAM-backed Linux filesystem."""
    try:
        mounts = Path("/proc/mounts").read_text()
    except OSError:
        return False

    def _unescape(field: str) -> str:
        return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)

    # A later mount hides an earlier one at the same place.
    filesystems = {
        Path(_unescape(fields[1])): fields[2]
        for fields in map(str.split, mounts.splitlines())
    }
    resolved = directory.resolve()
    mounted = (filesystems.get(path) for path in (resolved, *resolved.parents))
    return next(filter(None, mounted), None) in ("tmpfs", "ramfs")


@contextmanager
def _open_memmap_dir(memmap_dir: str | Path | None) -> Generator[Path | None]:
    """Yield a temporary directory inside *memmap_dir*, removed on exit."""
    if memmap_dir is None:
        yield None
        return
    parent = Path(memmap_dir)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError(
            f"memmap_dir must be an existing directory and not a symbolic link, "
            f"got {str(parent)!r}."
        )
    if _is_tmpfs(parent):
        logger.warning(
            f"memmap_dir {str(parent)!r} is on tmpfs, so the cached activations still "
            "use RAM. Choose a directory on a disk."
        )
    directory = Path(tempfile.mkdtemp(prefix="meristax_ptq_", dir=parent))
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


class _HostCache:
    """Named arrays in RAM, or in files of *directory* if it is given."""

    def __init__(self, directory: Path | None, max_bytes: int) -> None:
        self._directory = directory
        self._max_bytes = max_bytes
        self._reserved = 0
        self._pending = 0
        self._arrays: dict[tuple[Any, ...], np.ndarray] = {}

    def reserve(self, num_bytes: int) -> None:
        """Check that the cache can hold *num_bytes* more than what is reserved already."""
        self._reserved += num_bytes
        self._pending += num_bytes
        if self._directory is None:
            if self._reserved > self._max_bytes:
                raise HostCacheExceeded(
                    f"The cached block inputs need at least {self._reserved} bytes of "
                    f"host memory, more than the limit of {self._max_bytes}. Use fewer "
                    "batches."
                )
            return
        free = shutil.disk_usage(self._directory).free
        if self._pending > free:
            raise ValueError(
                f"memmap_dir has {free} free bytes, but the cached block inputs need "
                f"at least {self._pending} more. Free some space or use fewer batches."
            )

    def _path(self, key: tuple[Any, ...]) -> Path:
        assert self._directory is not None
        return self._directory / "-".join(map(str, key))

    def store(self, key: tuple[Any, ...], array: np.ndarray) -> None:
        if self._directory is None or array.size == 0:
            self._arrays[key] = array
            return
        path = self._path(key)
        if key not in self._arrays:
            self._pending -= array.nbytes
        # Readers of the previous array keep the unlinked file until they are done.
        path.unlink(missing_ok=True)
        stored = np.memmap(path, dtype=array.dtype, mode="w+", shape=array.shape)
        stored[...] = array
        stored.flush()
        self._arrays[key] = stored

    def load(self, key: tuple[Any, ...]) -> np.ndarray:
        return self._arrays[key]

    def discard(self, key: tuple[Any, ...]) -> None:
        """Free the space of an array, but keep it reserved for a later one."""
        array = self._arrays.pop(key)
        if self._directory is not None and array.size:
            self._pending += array.nbytes
            self._path(key).unlink()


# --- Capture ---------------------------------------------------------------------


@dataclass(frozen=True)
class KeepExamples:
    """Reducer that passes every example to the host."""

    def observe(self, x: jax.Array) -> jax.Array:
        return x

    def merge(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.concatenate([a, b])


class _Capture:
    """Receives the values that the blocks of a trunk take from outside it."""

    def __init__(self) -> None:
        self.received: dict[int, np.ndarray] = {}

    def start(self, trunk: Trunk) -> None:
        """Expect one forward pass that follows *trunk*."""
        self.trunk = trunk
        # Blocks share most of these values, and only the first one reports each.
        self.batched: dict[int, bool] = {}
        self.reporters: dict[int, tuple[int, int]] = {}
        for block, call in enumerate(trunk.calls):
            for slot, source in enumerate(call.sources):
                if not source.carried and source.index not in self.reporters:
                    self.reporters[source.index] = (block, slot)
                    self.batched[source.index] = call.in_axes[slot] is not None

    def receive(self, index: int, examples: Any) -> None:
        # Callback operands may alias buffers that the runtime reuses.
        array = np.array(examples)
        self.received[index] = array if self.batched[index] else array[0]

    def finish(self) -> dict[int, np.ndarray]:
        """Return what the forward pass delivered, by index of the shared value."""
        # The compilation cache of a jitted model keeps this object alive.
        received, self.received = self.received, {}
        if received.keys() != self.reporters.keys():
            raise RuntimeError(
                f"The inputs of {self.trunk.path!r} did not reach this process. "
                "Batches must be addressable by each process that runs fn."
            )
        return received


class _CapturingBlock(ModuleProxy):
    """Report the inputs of a block, and return zeros instead of running it."""

    capture: _Capture = eqx.field(static=True)
    index: int = eqx.field(static=True)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        call = self.capture.trunk.calls[self.index]
        leaves = jax.tree.leaves(eqx.filter((args, kwargs), is_array))
        for slot, (source, leaf) in enumerate(zip(call.sources, leaves, strict=True)):
            if source.carried:
                continue
            if self.capture.reporters[source.index] == (self.index, slot):
                emit(
                    jnp.asarray(to_raw(leaf)),
                    reducer=KeepExamples(),
                    tag=call.path,
                    sink=functools.partial(self.capture.receive, source.index),
                )
        return jax.tree.map(
            lambda leaf: jnp.zeros(leaf.shape, leaf.dtype) if is_array(leaf) else leaf,
            call.outputs,
        )


# --- Replay -----------------------------------------------------------------------


class BlockInputs(eqx.Module):
    """Arguments of one block for one batch.

    ``in_axes`` and ``out_axes`` hold one entry per array: ``0`` if its leading axis
    indexes examples that the block runs on one by one, and ``None`` otherwise.
    """

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    in_axes: tuple[int | None, ...] = eqx.field(static=True)
    out_axes: tuple[int | None, ...] = eqx.field(static=True)
    overrides: tuple[tuple[str, Any], ...] = eqx.field(static=True)


def _with_dtype_of(array: jax.Array, struct: jax.ShapeDtypeStruct) -> jax.Array:
    """Restore what the cache does not keep: PRNG key types and weak types."""
    if jnp.issubdtype(struct.dtype, jax.dtypes.prng_key):
        return jax.random.wrap_key_data(array, dtype=struct.dtype)
    if struct.weak_type:
        return convert_element_type_p.bind(
            array, new_dtype=struct.dtype, weak_type=True, sharding=None
        )
    return array


def replay_block(block: eqx.Module, inputs: BlockInputs) -> Any:
    """Return what *block* outputs for *inputs* inside the model.

    The function is pure. Compiled with ``eqx.filter_jit``, it is traced once for all
    blocks of the same structure and all batches of the same shapes.
    """
    overrides = dict(inputs.overrides)
    if overrides:
        block = jtu.tree_map_with_path(
            lambda key_path, leaf: overrides.get(logical_path(block, key_path), leaf),
            block,
            is_leaf=lambda leaf: leaf is None,
        )
    arrays, config = eqx.partition((inputs.args, inputs.kwargs), eqx.is_array)
    leaves, treedef = jax.tree.flatten(arrays)
    output_config: list[Any] = []

    def _run(resolved: Any, leaves: list[jax.Array]) -> list[jax.Array]:
        args, kwargs = eqx.combine(treedef.unflatten(leaves), config)
        output = resolved(*args, **kwargs)
        output_arrays, rest = eqx.partition(output, eqx.is_array)
        output_leaves, output_treedef = jax.tree.flatten(output_arrays)
        output_config[:] = [output_treedef, rest]
        return output_leaves

    def _run_batch(resolved: Any) -> list[jax.Array]:
        run = functools.partial(_run, resolved)
        if any(axis is not None for axis in inputs.in_axes):
            run = jax.vmap(
                run, in_axes=(list(inputs.in_axes),), out_axes=list(inputs.out_axes)
            )
        return run(leaves)

    output_leaves = call_resolved(block, _run_batch)
    output_treedef, rest = output_config
    return eqx.combine(output_treedef.unflatten(output_leaves), rest)


# Compiled once for all callers. The second one also returns what probes in the block emit.
replay_jitted = eqx.filter_jit(replay_block)
observe_jitted = eqx.filter_jit(harvest(replay_block))


class BlockStream:
    """Cached inputs of the blocks of one trunk, over all batches.

    Visit the blocks in order. For block ``k``, read ``inputs(k, i)`` of each batch
    ``i`` as often as needed, then pass its output to :meth:`advance`, which makes the
    inputs of block ``k + 1`` available.
    """

    def __init__(
        self,
        blocks: tuple[eqx.Module, ...],
        device: Placement | None,
        cache: _HostCache,
    ) -> None:
        self._blocks = blocks
        self._device = device
        self._cache = cache
        self._trunks: list[Trunk] = []
        self._positions: list[int] = []

    @property
    def num_batches(self) -> int:
        return len(self._trunks)

    @property
    def reserved_bytes(self) -> int:
        """Bytes reserved for inputs across all batches of this trunk."""
        return self._cache._reserved

    def _add_batch(self, trunk: Trunk, shared: dict[int, np.ndarray]) -> None:
        batch = self.num_batches
        for index, array in shared.items():
            self._cache.store(("shared", batch, index), array)
        self._trunks.append(trunk)
        self._positions.append(0)

    def load(self, k: int) -> Any:
        """Return block *k* of the original model, on the staging device."""
        return place_tree(self._blocks[k], self._device)

    def input_arrays(self, k: int, i: int) -> list[np.ndarray]:
        """Borrow raw host arrays in call order, until the batch advances."""
        self._require_position(k, i)
        return [
            self._cache.load(
                ("carried" if source.carried else "shared", i, source.index)
            )
            for source in self._trunks[i].calls[k].sources
        ]

    def inputs(self, k: int, i: int) -> BlockInputs:
        """Return the inputs of block *k* for batch *i*, on the staging device."""
        cached = self.input_arrays(k, i)
        call = self._trunks[i].calls[k]
        arrays, config = eqx.partition(call.inputs, is_array)
        structs, treedef = jax.tree.flatten(arrays)
        target = self._device or single_device(self._blocks[k])

        leaves = [
            _with_dtype_of(jax.device_put(raw, target), struct)
            for raw, struct in zip(cached, structs, strict=True)
        ]
        args, kwargs = eqx.combine(treedef.unflatten(leaves), config)
        return BlockInputs(args, kwargs, call.in_axes, call.out_axes, call.overrides)

    def _carried_outputs(self, k: int, i: int) -> frozenset[int]:
        calls = self._trunks[i].calls
        return calls[k + 1].carried if k + 1 < len(calls) else frozenset()

    def cached_targets(self, k: int, i: int) -> list[np.ndarray | None]:
        """Borrow inexact outputs of block *k* kept for the next block, in leaf order."""
        self._require_position(k + 1, i)
        carried = self._carried_outputs(k, i)
        output = self._trunks[i].calls[k].outputs
        leaves = jax.tree.leaves(eqx.filter(output, is_array))
        return [
            self._cache.load(("carried", i, index)) if index in carried else None
            for index, leaf in enumerate(leaves)
            if jnp.issubdtype(leaf.dtype, jnp.inexact)
        ]

    def advance(self, k: int, i: int, output: Any) -> None:
        """Store what block *k* returned for batch *i*, as input of the next block."""
        self._require_position(k, i)
        calls = self._trunks[i].calls
        needed = self._carried_outputs(k, i)
        for index in calls[k].carried - needed:
            self._cache.discard(("carried", i, index))
        leaves = jax.tree.leaves(eqx.filter(output, eqx.is_array))
        for index in needed:
            array = _host_array(to_raw(leaves[index]))
            self._cache.store(("carried", i, index), array)
        self._positions[i] = k + 1

    def advance_batches(self, k: int, block: Any) -> None:
        """Run *block* in place of block *k* on every batch, for the next block."""
        for i in range(self.num_batches):
            self.advance(k, i, replay_jitted(block, self.inputs(k, i)))

    def _require_position(self, k: int, i: int) -> None:
        position = self._positions[i]
        if position != k:
            raise RuntimeError(
                f"The stream holds the inputs of block {position} for batch {i}, not of "
                f"block {k}."
            )


def single_device(tree: Any) -> jax.Device | None:
    """Return the device of the arrays of *tree*, or ``None`` if they use several."""
    devices = {
        device
        for leaf in jax.tree.leaves(eqx.filter(tree, eqx.is_array))
        for device in leaf.devices()
    }
    return devices.pop() if len(devices) == 1 else None


def _capture_model(
    model: eqx.Module,
    fn: Callable[..., Any],
    trunk: Trunk,
    streams: list[BlockStream],
) -> Callable[[Any], Iterator[tuple[eqx.Module, Any]]]:
    """Capture a model's shared inputs once for all streams starting from it."""
    capture = _Capture()
    capturing_model = eqx.tree_at(
        lambda tree: list(node_at(tree, trunk.path)),
        model,
        [
            _CapturingBlock(block, capture, k)
            for k, block in enumerate(streams[0]._blocks)
        ],
    )
    layouts = {trunk.signature: trunk}
    dtypes = array_dtypes(model)

    def read(batch: Any) -> Iterator[tuple[eqx.Module, Any]]:
        # The shapes of a batch may change how the blocks are connected.
        signature = trace_signature(dtypes, batch)
        if signature not in layouts:
            try:
                layouts[signature] = trace_trunk(model, fn, batch, trunk.path)
            except ValueError as exc:
                raise BlockStreamUnavailable(str(exc)) from exc
        layout = layouts[signature]
        for stream in streams:
            stream._cache.reserve(layout.shared_bytes + layout.carried_bytes)
        capture.start(layout)
        yield capturing_model, batch
        jax.effects_barrier()
        shared = capture.finish()
        for stream in streams:
            stream._add_batch(layout, shared)

    return read


@contextmanager
def open_block_streams(
    models: tuple[eqx.Module, ...],
    fn: Callable[..., Any],
    batches: Batches,
    trunk: Trunk,
    *,
    device: Placement | None = None,
    max_host_cache_bytes: int = DEFAULT_HOST_CACHE_BYTES,
    memmap_dir: str | Path | None = None,
) -> Generator[tuple[BlockStream, ...]]:
    """Capture the same raw batches for every model, with the blocks disabled.

    Earlier trunks can differ between a teacher and a student. Capture both
    before advancing the loader so that corresponding rows always match.
    Identical models share the initial capture but advance independently.
    Each stream can use an equal share of the host budget, or its own temporary
    directory inside *memmap_dir*. Blocks are staged on *device* on demand.

    Raises:
        HostCacheExceeded: If a cache would exceed its share of the budget.
        BlockStreamUnavailable: If the blocks cannot run one by one on some batch.
        ValueError: If *memmap_dir* is unusable or too small, or *batches* is empty.
    """
    with ExitStack() as stack:
        streams = []
        sources: dict[int, tuple[eqx.Module, list[BlockStream]]] = {}
        for model in models:
            directory = stack.enter_context(_open_memmap_dir(memmap_dir))
            cache = _HostCache(directory, max_host_cache_bytes // len(models))
            stream = BlockStream(tuple(node_at(model, trunk.path)), device, cache)
            streams.append(stream)
            sources.setdefault(id(model), (model, []))[1].append(stream)
        readers = [
            _capture_model(model, fn, trunk, group) for model, group in sources.values()
        ]

        def jobs() -> Iterator[tuple[eqx.Module, Any]]:
            for batch in iter_batches(batches):
                for read in readers:
                    yield from read(batch)

        if not run_model_batches(fn, jobs()):
            raise ValueError("batches is empty.")
        yield tuple(streams)


__all__ = [
    "BlockInputs",
    "BlockStream",
    "BlockStreamUnavailable",
    "HostCacheExceeded",
    "KeepExamples",
    "observe_jitted",
    "open_block_streams",
    "replay_block",
    "replay_jitted",
    "single_device",
]
