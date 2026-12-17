"""Tests for running the blocks of a model one by one on cached inputs."""

from __future__ import annotations

import gc
import shutil
import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
from meristax.core.layers import ActQuantized
from meristax.core.paths import named_arrays
from meristax.quantize._block_stream import (
    BlockStream,
    BlockStreamUnavailable,
    HostCacheExceeded,
    _HostCache,
    open_block_streams,
    replay_block,
    replay_jitted,
)
from meristax.quantize._paths import node_at
from meristax.quantize._topology import Trunk, trace_topology, trace_trunk
from support.random_models import normal, random_model_case, random_module

_DIM = 4


class _Block(eqx.Module):
    """Update tokens and a running sum, with a mask that all blocks share."""

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(self, key: jax.Array):
        self.fc1, self.fc2 = (eqx.nn.Linear(_DIM, _DIM, key=key) for _ in range(2))
        self.dropout = eqx.nn.Dropout(0.5)

    def __call__(
        self, x: jax.Array, total: jax.Array, *, mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        x = x + jax.vmap(self.fc2)(jnp.tanh(jax.vmap(self.fc1)(x))) * mask
        return self.dropout(x), total + x


class _Model(eqx.Module):
    """Three blocks on ``(tokens, _DIM)`` inputs, then a readout of both outputs."""

    blocks: tuple[_Block, ...]
    mask: jax.Array

    def __init__(self, key: jax.Array):
        self.blocks = tuple(_Block(key) for _ in range(3))
        self.mask = jnp.zeros(_DIM)

    def __call__(self, x: jax.Array, *, checkpoint: bool = False) -> jax.Array:
        total, mask = 2 * x, self.mask + 1
        for block in self.blocks:
            run = eqx.filter_checkpoint(block) if checkpoint else block
            x, total = run(x, total, mask=mask)
        return x - total


def _inference(model: _Model, x: jax.Array, **kwargs: Any) -> jax.Array:
    """Disable dropout inside the function, so the model itself still has it on."""
    return jax.vmap(partial(eqx.nn.inference_mode(model), **kwargs))(x)


@contextmanager
def _open_stream(
    model: eqx.Module,
    fn: Callable[..., Any],
    batches: Any,
    path: str = "blocks",
    *,
    traced: Any = None,
    **options: Any,
) -> Generator[BlockStream]:
    """Stream the blocks at *path*, described with the batch *traced* or the first one."""
    trunk = trace_trunk(model, fn, batches[0] if traced is None else traced, path)
    with open_block_streams((model,), fn, batches, trunk, **options) as (stream,):
        yield stream


@pytest.fixture(scope="module")
def model() -> _Model:
    model = random_module(_Model)
    mask = jnp.asarray([1.0, 0.0, 1.0, 0.5])
    return eqx.tree_at(lambda m: m.mask, model, mask)


@pytest.fixture(scope="module")
def batches() -> list[jax.Array]:
    """Batches that differ in the numbers of examples and tokens."""
    return [normal(3, 5, _DIM, seed=1), normal(2, 6, _DIM, seed=2)]


@pytest.fixture(scope="module")
def trunk(model: _Model, batches: list[jax.Array]) -> Trunk:
    return trace_trunk(model, _inference, batches[0], "blocks")


class _Recorder(eqx.Module):
    """Run a block and keep its outputs. Only for functions that are not compiled."""

    block: eqx.Module
    outputs: list[Any] = eqx.field(static=True)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        output = self.block(*args, **kwargs)
        jax.debug.callback(
            lambda *leaves: self.outputs.append(leaves),
            *jax.tree.leaves(output),
            ordered=True,
        )
        return output


def _weights(model: eqx.Module) -> list[str]:
    return [name for name in named_arrays(model) if name.endswith(".weight")]


def _replay_all(stream: BlockStream, num_blocks: int) -> list[list[Any]]:
    """Run every block on every batch, and return the output leaves of each."""
    results = []
    for k in range(num_blocks):
        block = stream.load(k)
        results.append([])
        for i in range(stream.num_batches):
            output = replay_jitted(block, stream.inputs(k, i))
            results[-1].append(jax.tree.leaves(output))
            stream.advance(k, i, output)
    return results


# --- Replay parity ---


@pytest.mark.parametrize(
    "fn",
    [
        _inference,
        eqx.filter_jit(_inference),
        partial(_inference, checkpoint=True),
    ],
    ids=["eager", "jit", "checkpoint"],
)
def test_replayed_blocks_reproduce_the_model(
    fn: Callable[..., Any], model: _Model, batches: list[jax.Array]
):
    with _open_stream(model, fn, batches) as stream:
        assert stream.num_batches == 2
        *_, last = _replay_all(stream, len(model.blocks))
    for (x, total), batch in zip(last, batches, strict=True):
        np.testing.assert_allclose(x - total, fn(model, batch), rtol=1e-5, atol=1e-6)


def test_replay_keeps_activation_wrappers_and_settings_changed_by_the_function(
    model: _Model, batches: list[jax.Array]
):
    wrapped = eqx.tree_at(
        lambda m: [block.fc1 for block in m.blocks],
        model,
        [ActQuantized(b.fc1, eqx.nn.Lambda(jnp.round)) for b in model.blocks],
    )
    with _open_stream(wrapped, _inference, batches) as stream:
        [[x, total], _] = _replay_all(stream, 3)[-1]
    expected = _inference(wrapped, batches[0])
    np.testing.assert_allclose(x - total, expected, rtol=1e-5, atol=1e-6)
    assert not np.allclose(expected, _inference(model, batches[0]))


def test_replay_runs_blocks_with_quantized_weights(
    model: _Model, batches: list[jax.Array]
):
    spec = lignax.presets.w8_per_channel
    quantized = lignax.convert(
        lignax.prepare(model, mxq.weight_plan(model, spec, min_in_features=1))
    )
    with _open_stream(quantized, _inference, batches) as stream:
        [[x, total], _] = _replay_all(stream, 3)[-1]
    expected = mxq.call_resolved(quantized, lambda m: _inference(m, batches[0]))
    np.testing.assert_allclose(x - total, expected, rtol=1e-5, atol=1e-6)
    assert np.any(expected != _inference(model, batches[0]))


@pytest.mark.parametrize(
    ("name", "path", "batched"),
    [
        ("t0", "blocks.0.blocks", False),
        ("embeddinggemma2_vision_tower", "blocks", True),
    ],
)
def test_replayed_blocks_reproduce_every_block_of_real_models(
    name: str, path: str, batched: bool
):
    model, call, args = random_model_case(name)

    def fn(model: eqx.Module, *args: Any) -> Any:
        return jax.vmap(partial(call, model))(*args) if batched else call(model, *args)

    batch = jax.tree.map(lambda x: jnp.stack([x, x]) if batched else x, args)
    paths = [name for name in _weights(model) if name.startswith(path)]
    [trunk] = trace_topology(model, fn, batch, weight_paths=paths).trunks
    assert trunk.path == path

    with _open_stream(model, fn, [batch], path) as stream:
        actual = _replay_all(stream, len(trunk.calls))

    def _blocks(model: Any) -> list[Any]:
        return list(node_at(model, path))

    outputs: list[Any] = []
    recording = eqx.tree_at(
        _blocks, model, [_Recorder(block, outputs) for block in _blocks(model)]
    )
    jax.block_until_ready(eqx.filter_jit(fn)(recording, *batch))
    jax.effects_barrier()
    num_examples = 2 if batched else 1
    for k, [leaves] in enumerate(actual):
        examples = outputs[k * num_examples : (k + 1) * num_examples]
        expected = [np.stack(leaf) for leaf in zip(*examples, strict=True)]
        for leaf, reference in zip(leaves, expected, strict=True):
            reference = reference if batched else reference[0]
            np.testing.assert_allclose(leaf, reference, rtol=1e-4, atol=1e-5)


def test_blocks_of_the_same_structure_are_compiled_once(
    model: _Model, batches: list[jax.Array]
):
    num_traces = 0

    @eqx.filter_jit
    def replay(block: eqx.Module, inputs: Any) -> Any:
        nonlocal num_traces
        num_traces += 1
        return replay_block(block, inputs)

    with _open_stream(model, _inference, batches[:1]) as stream:
        for k in range(3):
            stream.advance(k, 0, replay(stream.load(k), stream.inputs(k, 0)))
    assert num_traces == 1


# --- Streams ---


def test_reading_a_block_out_of_order_is_an_error(
    model: _Model, batches: list[jax.Array]
):
    with (
        _open_stream(model, _inference, batches[:1]) as stream,
        pytest.raises(RuntimeError, match="holds the inputs of block 0"),
    ):
        stream.inputs(1, 0)


# --- Stacks that cannot run block by block ---


def _scale_between(model: _Model, x: jax.Array) -> jax.Array:
    total = x
    for block in model.blocks:
        x, total = block(x * 2, total, mask=model.mask)
    return x


def _repeat(model: _Model, x: jax.Array) -> jax.Array:
    total = x
    for block in (*model.blocks, model.blocks[0]):
        x, total = block(x, total, mask=model.mask)
    return x


def _in_parallel(model: _Model, x: jax.Array) -> jax.Array:
    return sum(block(x, x, mask=model.mask)[0] for block in model.blocks)


def _in_loop(model: _Model, x: jax.Array) -> jax.Array:
    return jax.lax.scan(lambda h, _: (model(h), None), x, length=2)[0]


def _with_changed_weights(model: _Model, x: jax.Array) -> jax.Array:
    return jax.tree.map(lambda p: p * 2 if eqx.is_array(p) else p, model)(x)


def _under_two_vmaps(model: _Model, x: jax.Array) -> jax.Array:
    return jax.vmap(model)(jnp.stack([x, x]))


@pytest.mark.parametrize(
    ("forward", "message"),
    [
        (_under_two_vmaps, "nested jax.vmap"),
        (_scale_between, "transforms the output"),
        (_repeat, "exactly once"),
        (_in_parallel, "do not follow each other"),
        (_in_loop, "exactly once"),
        (_with_changed_weights, "changes the parameters"),
    ],
)
def test_stacks_that_are_not_plain_sequences_are_rejected(
    forward: Callable[..., Any],
    message: str,
    model: _Model,
    batches: list[jax.Array],
):
    def fn(model: _Model, x: jax.Array) -> jax.Array:
        return jax.vmap(partial(forward, eqx.nn.inference_mode(model)))(x)

    with pytest.raises(ValueError, match=message):
        trace_trunk(model, fn, batches[0], "blocks")
    paths = _weights(model)
    topology = trace_topology(model, fn, batches[0], weight_paths=paths)
    assert topology.trunks == ()
    assert topology.windowed_paths == tuple(paths)
    other = trace_trunk(model, _inference, batches[0][:1], "blocks")
    with (
        pytest.raises(BlockStreamUnavailable, match=message),
        # A layout found for other shapes does not hold for these batches.
        open_block_streams((model,), fn, batches, other),
    ):
        pass


def _along_alternating_axes(model: _Model, x: jax.Array) -> jax.Array:
    total = x = jnp.stack([x[0, :4]] * 4)
    for k, block in enumerate(eqx.nn.inference_mode(model).blocks):
        run = partial(block, mask=model.mask)
        x, total = jax.vmap(run, k % 2, k % 2)(x, total)
    return x


def _with_named_axis(model: _Model, x: jax.Array) -> jax.Array:
    return jax.vmap(eqx.nn.inference_mode(model), axis_name="batch")(x)


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (_along_alternating_axes, "transforms the output"),
        (_with_named_axis, "'batch' may link"),
    ],
)
def test_blocks_must_map_the_same_examples_independently(
    fn: Callable[..., Any], message: str, model: _Model, batches: list[jax.Array]
):
    with pytest.raises(ValueError, match=message):
        trace_trunk(model, fn, batches[0], "blocks")


def test_blocks_that_capture_a_traced_value_are_rejected():
    class Block(eqx.Module):
        first: eqx.nn.Linear
        second: eqx.nn.Linear

        def __call__(
            self, x: jax.Array, rotate: Callable[[jax.Array], jax.Array]
        ) -> jax.Array:
            return self.second(rotate(self.first(x)))

    layer = random_module(partial(eqx.nn.Linear, _DIM, _DIM))
    model = {"blocks": (Block(layer, layer), Block(layer, layer))}

    def fn(model: dict[str, Any], x: jax.Array) -> jax.Array:
        offset = x.sum()
        for block in model["blocks"]:
            x = block(x, lambda h: h + offset)
        return x

    with pytest.raises(ValueError, match="not among its arguments"):
        trace_trunk(model, fn, jnp.ones(_DIM), "blocks")


# --- Host cache ---

# Batch 0 has 3 * 5 * 4 values in ``x`` and as many in ``total``, and 4 in the mask,
# which the three blocks share and which is not batched. Blocks exchange x and total.
_SHARED_BYTES = 4 * (60 + 60 + 4)
_CARRIED_BYTES = 4 * (60 + 60)


def test_shared_inputs_are_counted_once(trunk: Trunk):
    assert trunk.shared_bytes == _SHARED_BYTES
    assert trunk.carried_bytes == _CARRIED_BYTES
    first, *rest = trunk.calls
    assert [source.carried for source in first.sources] == [False] * 3
    for call in rest:
        assert [source.carried for source in call.sources] == [True, True, False]
        assert call.sources[2] == first.sources[2]
        assert call.in_axes == (0, 0, None)


def test_host_cache_limit_is_exact_and_checked_before_running(
    model: _Model, batches: list[jax.Array]
):
    limit = _SHARED_BYTES + _CARRIED_BYTES
    consumed = []

    def _batches() -> Any:
        for batch in (batches[0], batches[0]):
            consumed.append(batch)
            yield batch

    with _open_stream(
        model, _inference, batches[:1], max_host_cache_bytes=limit
    ) as stream:
        assert stream.num_batches == 1
    with (
        pytest.raises(HostCacheExceeded, match=f"at least {2 * limit} bytes"),
        _open_stream(
            model,
            _inference,
            _batches,
            traced=batches[0],
            max_host_cache_bytes=limit,
        ),
    ):
        pass
    assert len(consumed) == 2


def test_memmap_directory_replaces_the_limit_and_is_removed(
    tmp_path: Path, model: _Model, batches: list[jax.Array]
):
    with _open_stream(
        model,
        _inference,
        batches,
        max_host_cache_bytes=0,
        memmap_dir=tmp_path,
    ) as stream:
        [directory] = tmp_path.iterdir()
        # Three shared arrays for each of the two batches.
        assert len(list(directory.iterdir())) == 6
        *_, last = _replay_all(stream, 3)
        # Nothing reads the output of the last block.
        assert len(list(directory.iterdir())) == 6
    for (x, total), batch in zip(last, batches, strict=True):
        np.testing.assert_allclose(
            x - total, _inference(model, batch), rtol=1e-5, atol=1e-6
        )
    assert list(tmp_path.iterdir()) == []


def test_memmap_directory_is_removed_after_an_error(
    tmp_path: Path, model: _Model, batches: list[jax.Array]
):
    with (
        pytest.raises(ZeroDivisionError),
        _open_stream(model, _inference, batches, memmap_dir=tmp_path),
    ):
        raise ZeroDivisionError
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", ["missing", "file", "symlink"])
def test_memmap_directory_must_be_a_real_directory(
    kind: str,
    tmp_path: Path,
    model: _Model,
    batches: list[jax.Array],
):
    path = tmp_path / kind
    if kind == "file":
        path.touch()
    elif kind == "symlink":
        path.symlink_to(tmp_path, target_is_directory=True)
    with (
        pytest.raises(ValueError, match="must be an existing directory"),
        _open_stream(model, _inference, batches, memmap_dir=path),
    ):
        pass


@pytest.mark.parametrize(
    ("mounts", "on_tmpfs"),
    [
        ("{path} ext4", False),
        ("{path} tmpfs", True),
        ("{parent} tmpfs\n{path} ext4", False),
        ("{parent} ext4\n{path} tmpfs", True),
        ("{path} ext4\n{path} tmpfs", True),
        ("/elsewhere tmpfs", False),
    ],
    ids=["disk", "tmpfs", "disk_inside", "tmpfs_inside", "mounted_over", "unknown"],
)
def test_memmap_directory_on_tmpfs_warns(
    mounts: str,
    on_tmpfs: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log_messages: list[str],
    model: _Model,
    batches: list[jax.Array],
):
    # The kernel writes the space of a mount point as an octal escape.
    directory = tmp_path / "caché 1"
    directory.mkdir()
    path = str(directory).replace(" ", r"\040")
    table = "".join(
        f"device {line} rw 0 0\n"
        for line in mounts.format(path=path, parent=tmp_path).splitlines()
    )
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: table)
    with _open_stream(model, _inference, batches[:1], memmap_dir=directory):
        pass
    assert any("tmpfs" in message for message in log_messages) is on_tmpfs


def test_full_disk_is_reported_before_the_cache_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    batches: list[jax.Array],
):
    needed = _SHARED_BYTES + _CARRIED_BYTES
    usage = shutil.disk_usage(tmp_path)._replace(free=needed - 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    with (
        pytest.raises(ValueError, match=f"need at least {needed} more"),
        _open_stream(model, _inference, batches[:1], memmap_dir=tmp_path),
    ):
        pass
    assert list(tmp_path.iterdir()) == []


def test_no_batches_is_an_error(model: _Model, batches: list[jax.Array]):
    with (
        pytest.raises(ValueError, match="batches is empty"),
        _open_stream(model, _inference, [], traced=batches[0]),
    ):
        pass


def test_captured_inputs_are_released_with_the_stream(
    monkeypatch: pytest.MonkeyPatch, model: _Model, batches: list[jax.Array]
):
    """The compilation cache of the function must not keep them alive."""
    references: list[weakref.ref] = []
    store = _HostCache.store

    def _store(self: _HostCache, key: Any, array: np.ndarray) -> None:
        references.append(weakref.ref(array))
        store(self, key, array)

    monkeypatch.setattr(_HostCache, "store", _store)
    fn = eqx.filter_jit(_inference)
    with _open_stream(model, fn, batches[:1]):
        pass
    gc.collect()
    assert [reference() for reference in references] == [None] * 3


# --- Values ---


def test_types_of_the_inputs_survive_the_cache(tmp_path: Path):
    """The weakly typed scale would otherwise promote bfloat16 to float32."""

    class NoisyBlock(eqx.Module):
        first: eqx.nn.Linear
        second: eqx.nn.Linear

        def __call__(self, x: jax.Array, key: jax.Array, scale: jax.Array) -> jax.Array:
            noise = jr.normal(key, x.shape, x.dtype)
            return self.second(self.first(x + scale * noise))

    class Noisy(eqx.Module):
        blocks: tuple[NoisyBlock, ...]

        def __init__(self, key: jax.Array):
            linear = partial(eqx.nn.Linear, _DIM, _DIM, dtype=jnp.bfloat16, key=key)
            self.blocks = tuple(NoisyBlock(linear(), linear()) for _ in range(2))

        def __call__(self, x: jax.Array, key: jax.Array) -> jax.Array:
            for block, block_key in zip(self.blocks, jr.split(key, 2), strict=True):
                x = block(x, block_key, jnp.asarray(0.5))
            return x

    model = random_module(Noisy)

    def fn(model: Noisy, x: jax.Array, keys: jax.Array) -> jax.Array:
        return jax.vmap(model)(x, keys)

    batch = (jnp.ones((3, _DIM), jnp.bfloat16), jr.split(jr.key(5), 3))
    with _open_stream(model, fn, [batch], memmap_dir=tmp_path) as stream:
        [[output]] = _replay_all(stream, 2)[-1]
    assert output.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        output.astype(jnp.float32),
        eqx.filter_jit(fn)(model, *batch).astype(jnp.float32),
        atol=4 * float(jnp.finfo(jnp.bfloat16).eps),
    )
