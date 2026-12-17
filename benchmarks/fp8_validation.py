"""Train an independent CIFAR-10 trajectory and score the same BF16 model in each arm.

Run one fresh process per arm, seed and mesh from the Meristax checkout.
Put Lignax's benchmarks and Auxinax's benchmarks/finetuning on PYTHONPATH.
See the low-precision compute design for the dataset, commands and scope.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter

import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq
from benchmarks.low_precision_compute import (
    _cast_bf16,
    _labelled_loss,
    _ObservedLinear,
    _predict,
    _tag_linears,
)
from fp8_observation import observation_transform, seed_amax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from lignax import compute
from observed import init_observed_state, make_observed_step
from PIL import Image

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.vision.models.vit import VisionTransformer

_BATCH, _ACCUMULATE, _EPOCHS = 64, 3, 3
_TRAIN, _VALID, _CHECK = 9216, 2048, 48
_TARGET, _HISTORY, _MARGIN = 0.30, 16, 3
_SNAPSHOT = "0b2714987fa478483af9968de7c934580d0bb9a2"
_CONTENT = "9a53dbd26acac34b216ce767e549491429334f885a9cb7ccbbc39dc07b4ffb88"


def _emit(**event):
    print(json.dumps(event, allow_nan=False), flush=True)


def _data(hub):
    # This block follows the MobileNet recovery holdout. The pinned digest
    # covers the calibration, fit and validation rows in that order.
    path = (
        hub
        / f"datasets--cifar10/snapshots/{_SNAPSHOT}/plain_text/train-00000-of-00001.parquet"
    )
    start, count = 24576, _BATCH + _TRAIN + _VALID
    table = pq.read_table(path, use_threads=False).slice(start, count)
    images = np.empty((count, 3, 32, 32), np.uint8)
    if len(table) != count:
        raise ValueError(f"Expected {count} images at offset {start}")
    for i, image in enumerate(table["img"].to_pylist()):
        with Image.open(BytesIO(image["bytes"])) as raw:
            images[i] = np.moveaxis(np.asarray(raw.convert("RGB")), -1, 0)
    labels = table["label"].to_numpy().astype(np.int32)
    digest = hashlib.sha256(images)
    digest.update(labels)
    if digest.hexdigest() != _CONTENT:
        raise ValueError("Unexpected CIFAR-10 images or labels")
    return (images.astype(np.float32) / 127.5 - 1).astype(jnp.bfloat16), labels


def _model(key):
    return _cast_bf16(
        VisionTransformer(
            img_size=32,
            in_channels=3,
            patch_size=4,
            dim=128,
            num_heads=[4],
            depths=[2],
            class_token=False,
            global_pos_embed_cls=False,
            reg_tokens=0,
            global_pool="avg",
            num_classes=10,
            key=key,
        )
    )


def _as_bf16(model):
    bare = jax.tree.map(
        lambda m: m.layer if isinstance(m, _ObservedLinear) else m,
        model,
        is_leaf=lambda m: isinstance(m, _ObservedLinear),
    )
    return mxq.strip_compute(bare)


def _prepare(arm, seed, backend):
    base = eqx.filter_jit(_model)(jax.random.key(seed))
    digest = hashlib.sha256()
    for x in jax.tree.leaves(eqx.filter(base, eqx.is_array)):
        digest.update(np.asarray(x).tobytes())

    policy = mxq.compute_plan(
        base,
        compute.presets.fp8_tensorwise,
        backend=backend,
        min_in_features=128,
        min_out_features=128,
    )
    count = len(policy.sites)
    if count != 8:
        raise ValueError(f"Expected eight projections, found {count}")
    model = base
    if arm != "bf16":
        model, sites = _tag_linears(mxq.prepare_compute(base, policy, backend=backend))
        if sites != count or not eqx.tree_equal(base, _as_bf16(model)):
            raise ValueError("Projection labels or parameters changed")
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
    return plan, count, digest.hexdigest()


def _training(plan, params, arm, sites, batch):
    bundle = axft.adamw_from_plan(
        plan,
        total_steps=_EPOCHS * _TRAIN // (_BATCH * _ACCUMULATE),
        base_lr=7e-4,
        weight_decay=0.0,
        schedule="constant",
        accumulation_steps=_ACCUMULATE,
    )
    if arm == "bf16":
        state = axft.init_finetune_step_state(bundle, params)
        step = axft.make_finetune_update_step(
            lambda m, s, k, x, y: (_labelled_loss(m, x, y), s),
            bundle,
        )
    else:
        # Keep observation and calibration costs matched between the FP8 arms.
        initial = seed_amax(
            lambda p, x, y: _labelled_loss(plan.combine(p), x, y),
            sites,
            params,
            *batch,
        )
        state = init_observed_state(
            bundle, params, initial_amax=initial, history_length=_HISTORY
        )
        step = make_observed_step(
            lambda m, s, k, ref, x, y: (_labelled_loss(m, x, y), s),
            bundle,
            differentiate=observation_transform(
                sites, delayed=arm == "delayed", margin=_MARGIN
            ),
        )

    def train(p, s, frozen, x, y):
        p, s, info = step(p, s, frozen, x, y)
        return (
            p,
            s,
            (
                info.value,
                info.update_applied,
                info.failure_kind if arm != "bf16" else jnp.int32(0),
                info.exhausted if arm != "bf16" else jnp.bool_(False),
            ),
        )

    def hits(p, frozen, x, y):
        model = plan.combine(p)
        if arm != "bf16":
            model = _as_bf16(model)
        logits = _predict(model, x)
        return jnp.sum(jnp.argmax(logits, -1) == y), jnp.all(jnp.isfinite(logits))

    return train, hits, state


def _lowering(hlo, devices):
    """Distinguish the three products by their actual formats and local output dimensions."""
    types = dict(re.findall(r"(?m)^\s*(?:ROOT )?(%[\w\-.]+) = (f8\w+)\[", hlo))
    shapes, roles, reductions = Counter(), Counter(), Counter()
    local_tokens = (_BATCH // devices) * (32 // 4) ** 2
    for line in hlo.splitlines():
        if " all-reduce(" in line or " all-reduce-start(" in line:
            signature = line.split(" = ", 1)[1].split(" all-reduce", 1)[0]
            reductions[signature] += 1
        if "__cublas$lt$matmul$f8" not in line:
            continue
        match = re.search(
            r"= \(?f32\[(\d+),(\d+)\].*?custom-call\((%[\w\-.]+), (%[\w\-.]+)", line
        )
        if not match:
            raise ValueError(f"Unrecognized native call {line[:260]}")
        rows, cols, lhs, rhs = match.groups()
        shapes[f"{types[lhs]} {types[rhs]} {rows}x{cols}"] += 1
        if types[rhs] != "f8e4m3fn":
            raise ValueError(f"Unexpected right operand {types[rhs]}")
        if types[lhs] == "f8e4m3fn" and int(rows) == local_tokens:
            roles["forward"] += 1
        elif types[lhs] == "f8e5m2":
            roles["dX" if int(rows) == local_tokens else "dW"] += 1
        else:
            raise ValueError(f"Unexpected FP8 product {line[:260]}")
    return shapes, roles, reductions


def _run(args):
    x, y = _data(args.hub)
    devices = jax.local_devices()[: args.devices]
    native = devices[0].platform == "gpu"
    if len(devices) != args.devices or not (args.smoke or native):
        raise ValueError("Use the requested local GPU count or run --smoke on CPU")
    if native and not all(compute.capabilities(d).native_fp8 for d in devices):
        raise ValueError("Native FP8 is required")
    mesh = Mesh(np.array(devices), ("data",), axis_types=(AxisType.Auto,))
    replica, rows = (NamedSharding(mesh, spec) for spec in (P(), P("data")))
    options = {"xla_gpu_enable_triton_gemm": False} if native else None

    def batch(index):
        return jax.device_put((x[index], y[index]), rows)

    start = perf_counter()
    plan, count, digest = _prepare(
        args.arm, args.seed, "native" if native else "emulated"
    )
    calibration = batch(slice(0, _BATCH))
    params, frozen = jax.device_put((plan.trainable, plan.frozen), replica)
    jax.block_until_ready((params, frozen, calibration))
    start_cal = perf_counter()
    train, hits, state = _training(plan, params, args.arm, count, calibration)
    state = jax.block_until_ready(jax.device_put(state, replica))
    cal = perf_counter() - start_cal

    def compile_step(fn, *inputs):
        return (
            jax.jit(fn, out_shardings=replica)
            .lower(*inputs)
            .compile(compiler_options=options)
        )

    start_compile = perf_counter()
    execute = compile_step(train, params, state, frozen, *calibration)
    compile_s = perf_counter() - start_compile
    lowering, roles, reductions = _lowering(execute.as_text() or "", args.devices)
    if args.arm == "bf16" and roles:
        raise ValueError("Unexpected FP8 call in BF16 control")
    if (
        native
        and args.arm != "bf16"
        and roles != dict.fromkeys(("forward", "dX", "dW"), count)
    ):
        raise ValueError(f"Expected {count} native calls per role, found {roles}")
    score = compile_step(hits, params, frozen, *calibration)
    # The warm-up must leave both parameters and optimizer state untouched.
    jax.block_until_ready(
        (
            execute(params, state, frozen, *calibration),
            score(params, frozen, *calibration),
        )
    )
    setup = perf_counter() - start
    _emit(
        arm=args.arm,
        seed=args.seed,
        init=digest,
        devices=args.devices,
        kind=devices[0].device_kind,
        jax=jax.__version__,
        smoke=args.smoke,
        sites=count,
        calibration_and_init_s=cal,
        compile_s=compile_s,
        setup_s=setup,
        native_calls=sum(roles.values()),
        roles=roles,
        lowering=lowering,
        scratch=execute.memory_analysis().temp_size_in_bytes,
        all_reduce_sites=sum(reductions.values()),
        reduction_shapes=reductions,
        target=_TARGET,
    )

    rng = np.random.default_rng(args.seed)
    order = np.concatenate([_BATCH + rng.permutation(_TRAIN) for _ in range(_EPOCHS)])
    if args.smoke:
        order = order[: _ACCUMULATE * _BATCH]
    training, done, rejected = 0.0, 0, 0
    target_time = None
    start = perf_counter()
    for seen, batches in enumerate(
        order.reshape(-1, _ACCUMULATE if args.smoke else _CHECK, _BATCH), 1
    ):
        info = []
        first_cursor = None
        t0 = perf_counter()
        for i, index in enumerate(batches, 1):
            params, state, details = execute(params, state, frozen, *batch(index))
            info.append(details)
            if args.arm != "bf16" and i == _ACCUMULATE:
                # The regular check interval spans an entire ring. Preserve one
                # interior cursor as well so a stuck ring cannot pass at wrap.
                first_cursor = state.accumulation.cursor
        jax.block_until_ready((params, state, info))
        training += perf_counter() - t0
        loss, accepted, reasons, stopped = map(
            np.asarray, zip(*jax.device_get(info), strict=True)
        )
        if not np.all(np.isfinite(loss)) or stopped.any() or (reasons > 1).any():
            raise ValueError("Nonfinite or rejected optimizer update")
        if first_cursor is not None:
            first_done = done + int(accepted[:_ACCUMULATE].sum())
            np.testing.assert_array_equal(
                np.asarray(first_cursor), first_done % _HISTORY
            )
        done += int(accepted.sum())
        rejected += int((reasons == 1).sum())
        if args.arm == "bf16" and done != seen * len(batches) // _ACCUMULATE:
            raise ValueError("Skipped BF16 update")
        if args.arm != "bf16":
            np.testing.assert_array_equal(
                np.asarray(state.accumulation.cursor), done % _HISTORY
            )
        if done != int(state.counters.successful_update):
            raise ValueError("Optimizer step counter mismatch")

        valid = [
            score(params, frozen, *batch(slice(i, i + _BATCH)))
            for i in range(len(x) - _VALID, len(x), _BATCH)
        ]
        correct, finite = map(np.asarray, zip(*jax.device_get(valid), strict=True))
        if not finite.all():
            raise ValueError("Nonfinite validation logits")
        accuracy = float(correct.sum()) / _VALID
        wall = perf_counter() - start
        if not args.smoke and target_time is None and accuracy >= _TARGET:
            target_time = (done, training, wall, setup + wall)
        _emit(
            check=seen,
            accepted=done,
            range_rejections=rejected,
            loss=float(loss.mean()),
            accuracy=accuracy,
            train_s=training,
            wall_s=wall,
        )
    _emit(
        final=accuracy,
        updates=done,
        range_rejections=rejected,
        to_target=target_time,
        train_s=training,
        wall_s=wall,
        peak_bytes=[(d.memory_stats() or {}).get("peak_bytes_in_use") for d in devices],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--arm", choices=("bf16", "current", "delayed"), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument(
        "--smoke", action="store_true", help="Run one window and allow CPU emulation."
    )
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
