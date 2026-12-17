"""Small joint training experiment with two labelled tensorwise projections.

Run from the Meristax checkout alongside matching Lignax and Auxinax sources.

    devenv shell -- env PYTHONPATH=src:../lignax/src:../lignax/benchmarks:../auxinax/src:../auxinax/benchmarks/finetuning python benchmarks/delayed_fp8.py

Both FP8 arms use a single scale per operand over the global microbatch.
Set --devices to split rows across local devices and --backend native to
select cuBLAS GEMMs for all arms and verify FP8 calls. Time clean runs from
identical parameters and probe recovery separately. Use --resume-devices to
check two delayed checkpoints on a destination mesh after timing. Use
--flora-rank to sketch the two gradient matrices. Run one --arm per fresh
process to report the allocator peak before recovery. This synthetic control covers
dense weights and automatic partitioning. It cannot establish convergence.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from fp8_observation import observation_transform, seed_amax, site
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from lignax import compute
from observed import ObservedWindow, init_observed_state, make_observed_step

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax._io import sha256_file
from meristax.core.layers._apply import _apply_linear

_ACCUMULATION = 3
_HISTORY = 4
_MARGIN = 3
_SITES = ("up", "down")


class Projections(eqx.Module):
    up: eqx.nn.Linear
    down: eqx.nn.Linear


def _loss(model, state, key, reference, x, target):
    del key, reference

    def predict(rows):
        with site(_SITES.index("up")):
            hidden = _apply_linear(model.up, rows)
        with site(_SITES.index("down")):
            return _apply_linear(model.down, jax.nn.gelu(hidden))

    y = jax.checkpoint(predict)(x)
    return jnp.mean((y.astype(jnp.float32) - target) ** 2), state


class _Program(NamedTuple):
    run: Callable
    params: Any
    state: axft.FineTuneStepState
    batch: jax.Array
    metrics: dict[str, int | float]


def _check_restart(bundle, destination: _Program, params, state):
    """Compare a restored window with an in-memory transfer to the same mesh."""
    replica = NamedSharding(destination.batch.sharding.mesh, P())
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=2_000_000,
        max_arrays=256,
        max_shards=512,
        max_array_bytes=64 << 20,
        max_total_bytes=256 << 20,
    )
    schema = {"paths": list(_SITES), "operands": ["X", "W", "dY"], "margin": _MARGIN}
    with tempfile.TemporaryDirectory() as directory:
        weights = Path(directory) / "params.eqx"
        path = Path(directory) / "training.axarr"
        eqx.tree_serialise_leaves(weights, params)
        model_id = sha256_file(weights)
        snapshot = axft.make_step_state_checkpoint(
            bundle,
            state,
            model_checkpoint_id=model_id,
            metadata=schema,
        )
        axft.save_array_state_checkpoint(path, snapshot, limits=limits)
        loaded = axft.load_array_state_checkpoint(
            path,
            bundle,
            template=axft.make_step_state_checkpoint(
                bundle, destination.state, model_checkpoint_id=model_id
            ),
            model_checkpoint_id=sha256_file(weights),
            limits=limits,
            applied_updates=int(state.counters.successful_update),
        )
        if loaded.metadata != schema:
            raise ValueError("The projection order or FP8 scaling contract changed")
        restored = axft.step_state_from_checkpoint(loaded)
        trained = jax.device_put(eqx.tree_deserialise_leaves(weights, params), replica)

    for value in jax.tree.leaves(restored):
        if not value.sharding.is_equivalent_to(replica, value.ndim):
            raise AssertionError("A restored buffer missed the destination mesh")
    expected = jax.device_put((params, state), replica)
    if not eqx.tree_equal(expected, (trained, restored)):
        raise AssertionError("Parameters or observed state changed during restore")
    direct = _clean_window(destination, *expected)
    resumed = _clean_window(destination, trained, restored)
    np.testing.assert_array_equal(
        resumed[1].accumulation.cursor, (state.accumulation.cursor + 1) % _HISTORY
    )
    if not eqx.tree_equal(direct, resumed):
        raise AssertionError(
            "The first resumed optimizer window did not replay exactly"
        )


def _clean_window(program, params, state):
    for i in range(_ACCUMULATION):
        params, state, info = program.run(params, state, program.batch)
        if info.window_discarded or bool(info.update_applied) != (
            i == _ACCUMULATION - 1
        ):
            raise AssertionError(f"Unexpected clean microstep {i}: {info}")
    return params, state


def _verify_recovery(program, bundle, destination):
    # Isolate the intentional spike and its backoff from the timed trajectory.
    x = program.batch
    trial, state, _ = program.run(program.params, program.state, x)
    # Only the last data shard sees the change.
    trial, state, error = program.run(trial, state, x.at[-1].multiply(128))
    if not (
        error.window_discarded and error.grads_finite and int(error.failure_kind) == 1
    ):
        raise AssertionError(f"Expected a finite range rejection, got {error}")
    if int(state.accumulation.microsteps_in_window) or bool(
        jnp.any(state.accumulation.cursor)
    ):
        raise AssertionError("Rejected window retained gradients or advanced history")
    for shard in state.accumulation.backoff.addressable_shards:
        np.testing.assert_array_equal(shard.data[0, 0], 2.0)
    for a, b in zip(
        jax.tree.leaves(program.params), jax.tree.leaves(trial), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    if destination is not None:
        _check_restart(bundle, destination, trial, state)
    trial, state = _clean_window(program, trial, state)
    if (
        int(state.counters.attempted_update) != 2
        or int(state.counters.successful_update) != 1
        or not bool(jnp.all(state.accumulation.cursor == 1))
    ):
        raise AssertionError("A clean window failed to recover after rejection")
    if destination is not None:
        for _ in range(_HISTORY - 2):
            trial, state = _clean_window(program, trial, state)
        np.testing.assert_array_equal(state.accumulation.cursor, _HISTORY - 1)
        _check_restart(bundle, destination, trial, state)
    return int(state.counters.attempted_update - state.counters.successful_update)


def _compile(step, params, state, frozen, x, target, *, arm, mesh, native):
    replica = NamedSharding(mesh, P())
    params, state, frozen = jax.device_put((params, state, frozen), replica)
    x, target = jax.device_put((x, target), NamedSharding(mesh, P("data")))
    jax.block_until_ready((params, state, frozen, x, target))
    # XLA may fuse GEMMs into Triton kernels. Fix the GEMM backend for
    # every arm so the cuBLAS FP8 call count has a stable interpretation.
    options = {"xla_gpu_enable_triton_gemm": False} if native else None
    start = time.perf_counter()
    compiled = (
        jax.jit(step, out_shardings=replica)
        .lower(params, state, frozen, x, target)
        .compile(compiler_options=options)
    )
    compile_s = time.perf_counter() - start
    hlo = compiled.as_text() or ""
    fp8_calls = hlo.count("__cublas$lt$matmul$f8")
    # Two forward products, both weight gradients and one input gradient.
    if arm != "bf16" and native and fp8_calls < 5:
        raise RuntimeError(
            f"Expected at least five native FP8 GEMMs, found {fp8_calls}"
        )
    stats = compiled.memory_analysis()
    if stats is None:
        raise RuntimeError("The benchmark requires backend memory analysis.")

    def run(p, s, a):
        return compiled(p, s, frozen, a, target)

    return _Program(
        run,
        params,
        state,
        x,
        {
            "compile_s": compile_s,
            "fp8_calls": fp8_calls,
            "temporary_bytes": stats.temp_size_in_bytes,
        },
    )


def _run(
    model, x, target, *, arm, steps, mesh, native, resume_mesh, flora_rank, isolated
):
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=steps,
        schedule="constant",
        base_lr=1e-3,
        accumulation=axft.AccumulationConfig(
            steps=_ACCUMULATION, flora_rank=flora_rank
        ),
    )
    params = plan.trainable
    delayed = arm == "delayed"
    if arm == "bf16":
        state = axft.init_finetune_step_state(bundle, params)
        step = axft.make_finetune_update_step(
            lambda m, s, k, a, b: _loss(m, s, k, None, a, b),
            bundle,
        )
    else:

        def seed_loss(m, a, b):
            return _loss(plan.combine(m), None, None, None, a, b)[0]

        state = init_observed_state(
            bundle,
            params,
            initial_amax=seed_amax(seed_loss, len(_SITES), params, x, target),
            history_length=_HISTORY,
        )
        step = make_observed_step(
            _loss,
            bundle,
            differentiate=observation_transform(
                len(_SITES), delayed=delayed, margin=_MARGIN
            ),
        )

    def compile_mesh(placement):
        return _compile(
            step,
            params,
            state,
            plan.frozen,
            x,
            target,
            arm=arm,
            mesh=placement,
            native=native,
        )

    program = compile_mesh(mesh)
    trained, current = program.params, program.state
    _, _, warm = jax.block_until_ready(program.run(trained, current, program.batch))
    start = time.perf_counter()
    for _ in range(steps * _ACCUMULATION):
        trained, current, info = program.run(trained, current, program.batch)
    jax.block_until_ready((trained, current, info))
    elapsed = time.perf_counter() - start
    # The allocator retains the process high-water mark across arms.
    peaks = (
        [(d.memory_stats() or {}).get("peak_bytes_in_use") for d in mesh.devices.flat]
        if isolated
        else None
    )
    if int(current.counters.successful_update) != steps or not bool(
        jnp.isfinite(info.value)
    ):
        raise AssertionError(f"Unexpected optimizer trajectory for {arm}: {info}")
    if arm != "bf16":
        assert isinstance(current.accumulation, ObservedWindow)
        np.testing.assert_array_equal(current.accumulation.cursor, steps % _HISTORY)
        peak = float(jnp.max(jnp.abs(x)))
        for shard in current.accumulation.history.addressable_shards:
            np.testing.assert_array_equal(shard.data[0, 0], peak)
    rejections = 0
    destination = None
    if delayed:
        if resume_mesh is not None:
            destination = compile_mesh(resume_mesh)
        rejections = _verify_recovery(program, bundle, destination)
    acc = current.optimizer_state.acc_grads
    return {
        "arm": arm,
        **program.metrics,
        "device_peak_bytes": peaks,
        "accumulator_bytes": sum(
            a.size * a.dtype.itemsize for a in jax.tree.leaves(acc)
        ),
        "restart_checks": 2 if destination is not None else 0,
        "updates_per_second": steps / elapsed,
        "initial_loss": float(warm.value),
        "final_loss": float(info.value),
        "accepted": int(current.counters.successful_update),
        "probe_range_rejections": rejections,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arms = ("bf16", "current", "delayed")
    parser.add_argument(
        "--arm", choices=arms, help="Run in a fresh process for per-device peak bytes"
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--resume-devices", type=int)
    parser.add_argument("--flora-rank", type=int)
    parser.add_argument("--backend", choices=("emulated", "native"), default="emulated")
    args = parser.parse_args()
    if args.resume_devices is not None and args.arm not in (None, "delayed"):
        parser.error("--resume-devices requires the delayed arm")
    if args.steps < 1 or args.width < 16:
        parser.error("Use positive steps and width >= 16")

    if args.flora_rank is not None and not (
        0 < args.flora_rank < args.width and args.width >= 128
    ):
        parser.error("Flora requires width >= 128 and a positive rank below the width")

    def mesh_for(count):
        if not 1 <= count <= jax.local_device_count() or 32 % count:
            parser.error("Device counts must divide 32 and fit on the local host")
        devices = jax.local_devices()[:count]
        if args.backend == "native" and not all(
            compute.capabilities(d).native_fp8 for d in devices
        ):
            parser.error(
                "--backend native requires FP8 hardware on every selected device"
            )
        return Mesh(np.array(devices), ("data",), axis_types=(AxisType.Auto,))

    mesh = mesh_for(args.devices)
    resume_mesh = None if args.resume_devices is None else mesh_for(args.resume_devices)
    k1, k2, k3, k4 = jax.random.split(jax.random.key(42), 4)
    n = args.width
    base = Projections(
        eqx.nn.Linear(n, 2 * n, key=k1, dtype=jnp.bfloat16),
        eqx.nn.Linear(2 * n, n, key=k2, dtype=jnp.bfloat16),
    )
    policy = mxq.compute_plan(
        base,
        compute.presets.fp8_tensorwise,
        backend=args.backend,
        min_in_features=16,
        min_out_features=16,
    )
    if sorted(s.path for s in policy.sites) != sorted(_SITES):
        raise AssertionError("Both projection paths must be eligible")
    x = jax.random.normal(k3, (32, n), jnp.bfloat16)
    target = jax.random.normal(k4, (32, n), jnp.float32)
    print(
        json.dumps(
            {
                "jax": jax.__version__,
                "device": jax.devices()[0].device_kind,
                "width": n,
                "paths": _SITES,
                "fp8_backend": args.backend,
                "devices": args.devices,
                "resume_devices": args.resume_devices,
                "flora_rank": args.flora_rank,
                "scale_scope": "microbatch",
                "triton_gemm": "off" if args.backend == "native" else "default",
                "accumulation_steps": _ACCUMULATION,
                "history_length": _HISTORY,
                "delayed_margin": _MARGIN,
            }
        )
    )
    for arm in (args.arm,) if args.arm else arms:
        model = (
            base
            if arm == "bf16"
            else mxq.prepare_compute(base, policy, backend=args.backend)
        )
        print(
            json.dumps(
                _run(
                    model,
                    x,
                    target,
                    arm=arm,
                    isolated=args.arm is not None,
                    steps=args.steps,
                    mesh=mesh,
                    resume_mesh=resume_mesh,
                    flora_rank=args.flora_rank,
                    native=args.backend == "native",
                )
            )
        )


if __name__ == "__main__":
    main()
