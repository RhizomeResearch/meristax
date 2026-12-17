"""Recover a hard W4A4 MobileNetV3 on disjoint CIFAR-10 training rows.

Run each arm in a fresh process, starting with PTQ. Use the same input
checkpoint from benchmarks.mobile_cifar10 and one output root. Run confirm
once after freezing the four artifacts. See docs/finetuning/quantized-recovery.md.

https://arxiv.org/abs/1902.08153
https://arxiv.org/abs/2004.09576
https://arxiv.org/abs/1503.02531
https://pytorch.org/blog/quantization-aware-training/
"""

import hashlib
import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import auxinax
import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
from benchmarks import mobile_cifar10 as mobile
from benchmarks.onnx_quantized import _emit

import meristax
import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax.core.ops import (
    softmax_cross_entropy_with_integer_labels,
    softmax_cross_entropy_with_logit_targets,
)
from meristax.quantize._compare import _inventory
from meristax.quantize._paired import paired_score
from meristax.serialization import load_weights, save_model
from meristax.vision.models.mobilenet import mobilenetv3_small

ARMS = ("ptq", "fixed", "immediate", "delayed")
BATCH, STEPS, DELAY, FREEZE = 32, 64, 16, 48
CALIBRATION, DEVELOPMENT, HOLDOUT = 256, 2048, 8192
MARGIN = 0.01
# Disjoint from both the float fit and the original calibration.
OFFSET = mobile.TRAIN + mobile.CALIBRATION
FIT = OFFSET + CALIBRATION
DEV = FIT + BATCH * STEPS
FINAL = DEV + DEVELOPMENT


def logits(net, x):
    return np.concatenate(
        [np.asarray(mobile.resolved(net, b)) for b in np.split(x, len(x) // BATCH)]
    )


def prepare(source, calibration):
    """Use the same per-output weight grid and per-tensor activation fit in every arm."""
    spec = replace(
        lignax.presets.w4_per_channel, range=lignax.learned(grad_scale="lsq")
    )
    plan = mxq.weight_plan(
        source,
        spec,
        allow_conv=True,
        min_filter_fan_in=1,
        min_in_features=1,
        include_head=True,
        include_embeddings=True,
    )
    weights = lignax.prepare(source, plan)
    base = lignax.presets.a8_learned_per_tensor
    act = replace(
        base,
        encoding=replace(base.encoding, format=lignax.IntFormat(bits=4, signed=True)),
        range=spec.range,
    )
    sites = mxq.activation_plan(
        weights, act, include_head=True, include_embeddings=True
    )
    ready, _ = mxq.calibrate_activations(
        weights, sites, mobile.resolved, calibration, mode="learned", method="mse"
    )
    return ready


def loss(model, state, key, x, labels, targets):
    del key
    out = mobile.resolved(model, x)
    task = softmax_cross_entropy_with_integer_labels(out, labels)
    # T² compensates for softening the student and teacher logits at T=2.
    distill = 4 * softmax_cross_entropy_with_logit_targets(out / 2, targets / 2)
    return (0.5 * (task + distill)).mean(), state


def optimizer(net, mode):
    qat = mode == "qat"
    fixed = mode == "fixed"
    spec = (
        mxft.quant_scales_trainable_spec() if fixed else mxft.TrainableSpec(mode="full")
    )
    plan = mxft.prepare_finetune(net, trainable=spec)
    bundle = axft.compile_optimizer(
        plan,
        optimizer=axft.OptimizerConfig(
            name="adamw", base_lr=2e-5 if fixed else 1e-4, weight_decay=0.0
        ),
        schedule=axft.ScheduleConfig(kind="constant", total_steps=STEPS),
        group_rules=axft.qat_group_rules(
            scale_lr_multiplier=5.0,
            zero_point_lr_multiplier=2.5,
            freeze_scales_after_steps=FREEZE,
        )
        if qat
        else (),
        accumulation=axft.AccumulationConfig(steps=2),
        project_params_fn=lignax.clip_latent if qat else None,
        project_params_takes_frozen=qat,
    )
    return plan, bundle


def nodes(model, cls):
    def matches(node):
        return isinstance(node, cls)

    return [v for v in jax.tree.leaves(model, is_leaf=matches) if matches(v)]


def train(net, mode, data, first, last, *, previous=None):
    plan, bundle = optimizer(net, mode)
    params = plan.trainable
    if previous is None:
        state = axft.init_finetune_step_state(bundle, params)
    else:
        old_plan, warm, state = previous
        bundle, slots, report = axft.transfer_optimizer_state(
            old_plan=old_plan,
            old_bundle=warm,
            old_state=state.optimizer_state,
            new_plan=plan,
            new_bundle=bundle,
            counter_policy="continue_global_step",
        )
        _emit(
            preserved=len(report.preserved_ids),
            reset=len(report.reset_ids),
            new=len(report.new_ids),
        )
        state = axft.init_finetune_step_state(
            bundle,
            params,
            optimizer_state=slots,
            counters=state.counters,
            rng=state.rng,
        )
    step = axft.make_finetune_update_step(loss, bundle)
    frozen, static = eqx.partition(plan.frozen, eqx.is_array)
    # Keep the reference and the initial PTQ arrays available after donation.
    params, state = jax.jit(lambda x: jax.tree.map(jnp.copy, x))((params, state))

    @jax.jit(donate_argnums=(0, 1))
    def run(params, state, frozen, chunk):
        model = eqx.combine(frozen, static)

        def advance(carry, batch):
            p, s, info = step(*carry, model, *batch)
            return (p, s), (info.update_applied, info.all_finite)

        return jax.lax.scan(advance, (params, state), chunk)

    # Amortize Python traversal of optimizer slots over eight complete updates.
    frames = 8
    batches = [
        a[first * BATCH : last * BATCH].reshape(
            (-1, frames * 2, BATCH // 2, *a.shape[1:])
        )
        for a in data
    ]
    chunks = list(zip(*batches, strict=True))
    jax.block_until_ready((params, state, chunks))
    start = perf_counter()
    compiled = run.lower(params, state, frozen, chunks[0]).compile()
    compilation = perf_counter() - start
    times = []
    locked = None
    for i, chunk in enumerate(chunks, 1):
        start = perf_counter()
        (params, state), (applied, finite) = jax.block_until_ready(
            compiled(params, state, frozen, chunk)
        )
        times.append(perf_counter() - start)
        count = first + i * frames
        if not (
            np.all(finite)
            and np.all(applied[1::2])
            and not np.any(applied[::2])
            and int(state.counters.successful_update) == count
        ):
            raise FloatingPointError(f"Update group ending at {count} rejected")
        if mode == "qat" and count == FREEZE:
            locked = jax.device_get(nodes(params, lignax.LearnedQuantizer))
    if mode == "qat":
        current = jax.device_get(nodes(params, lignax.LearnedQuantizer))
        if not locked or not eqx.tree_equal(locked, current):
            raise RuntimeError("Learned grids changed after freezing")
    memory = compiled.memory_analysis()
    _emit(
        stage=mode,
        updates=last - first,
        lower_compile_s=compilation,
        temporary_bytes=memory.temp_size_in_bytes if memory is not None else None,
        median_update_ms=1000 * np.median(times[1:]) / frames,
        train_s=sum(times),
    )
    return plan.combine(params), (plan, bundle, state)


def recover(source, calibration, data, arm, prepared, ptq):
    if arm == "fixed":
        fixed = mxq.prepare_fixed_codes(ptq)
        tuned, _ = train(fixed, "fixed", data, 0, STEPS)
        hard = mxq.freeze_codes(tuned)
        old, new = (nodes(m, lignax.QArray) for m in (ptq, hard))
        if not old:
            raise RuntimeError("No frozen codes to check")
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(a.values, b.values)
        return hard
    previous = None
    first = 0
    if arm == "delayed":
        warm, previous = train(source, "warm", data, 0, DELAY)
        first = DELAY
        prepared = prepare(warm, calibration)
    net, _ = train(prepared, "qat", data, first, STEPS, previous=previous)
    return lignax.convert(net)


def paired(reference, values):
    return paired_score(
        reference,
        values,
        binary=True,
        higher_is_better=True,
        alpha=0.05 / len(ARMS),
        seed=7,
    )


def fit(args, source, source_id):
    run = args.output / args.arm
    run.mkdir(parents=True)
    x, y = mobile.load(args.hub, "train", FINAL)
    calibration = np.split(x[OFFSET:FIT], CALIBRATION // BATCH)
    dev = x[DEV:]
    reference = mobile.correctness(logits(source, dev), y[DEV:])
    prepared = prepare(source, calibration)
    ptq = lignax.convert(prepared)
    np.testing.assert_array_equal(
        mobile.resolved(prepared, dev[:BATCH]), mobile.resolved(ptq, dev[:BATCH])
    )
    recovered = ptq
    if args.arm != "ptq":
        baseline = load_weights(source, path=args.output / "ptq" / "checkpoint")
        if not eqx.tree_equal(ptq, baseline):
            raise ValueError("Initial hard model differs from saved PTQ")
        start = perf_counter()
        targets = logits(source, x[FIT:DEV])
        _emit(teacher_s=perf_counter() - start, teacher_bytes=targets.nbytes)
        data = jax.device_put((x[FIT:DEV], y[FIT:DEV], targets))
        recovered = recover(source, calibration, data, args.arm, prepared, ptq)

    saved = save_model(run / "checkpoint", recovered, {})
    restored = load_weights(source, path=saved)
    output = logits(restored, dev)
    np.testing.assert_array_equal(
        output[:BATCH], mobile.resolved(recovered, dev[:BATCH])
    )
    score = paired(reference, mobile.correctness(output, y[DEV:]))
    stats = jax.devices()[0].memory_stats()
    record = {
        "arm": args.arm,
        "source": source_id,
        "checkpoint": _inventory(saved),
        "ptq": _inventory(args.output / "ptq" / "checkpoint"),
        "dataset": mobile.SNAPSHOT,
        "development": score.to_dict(),
        "process_peak_bytes": stats["peak_bytes_in_use"] if stats else None,
    }
    (run / "report.json").write_text(json.dumps(record, allow_nan=False))
    _emit(**record)


def confirm(args, source, source_id):
    """Verify all artifacts before opening the same independent data once."""
    controls = _inventory(args.output / "ptq" / "checkpoint")
    nets = {}
    for arm in ARMS:
        run = args.output / arm
        report = json.loads((run / "report.json").read_text())
        if (
            report["arm"] != arm
            or tuple(report["source"]) != source_id
            or report["dataset"] != mobile.SNAPSHOT
            or tuple(report["ptq"]) != controls
            or tuple(report["checkpoint"]) != _inventory(run / "checkpoint")
        ):
            raise ValueError(f"Inconsistent source or modified {arm} checkpoint")
        nets[arm] = load_weights(source, path=run / "checkpoint")

    with (args.output / "confirmation.jsonl").open("x") as results:
        x, y = mobile.load(args.hub, "train", FINAL + HOLDOUT)
        images, labels = x[FINAL:], y[FINAL:]
        # A second row containing an identical image is not an independent trial.
        seen = set()
        keep = np.empty(HOLDOUT, dtype=bool)
        for i, image in enumerate(x):
            fingerprint = hashlib.sha256(image.tobytes()).digest()
            if i >= FINAL:
                keep[i - FINAL] = fingerprint not in seen
            seen.add(fingerprint)
        digest = hashlib.sha256(
            images.tobytes() + labels.tobytes() + keep.tobytes()
        ).hexdigest()

        def correct(net):
            return mobile.correctness(logits(net, images), labels)[keep]

        reference = correct(source)
        baseline = correct(nets["ptq"])
        for arm, net in nets.items():
            current = baseline if arm == "ptq" else correct(net)
            vs_float = paired(reference, current)
            vs_ptq = paired(baseline, current)
            # Each recovery claim requires both non-inferiority to float
            # and a strict improvement over the original quantized model.
            adequate = vs_float.decision(MARGIN) == "pass"
            improves = vs_ptq.upper is not None and vs_ptq.upper < 0
            record = {
                "arm": arm,
                "data_sha256": digest,
                "excluded_duplicates": int((~keep).sum()),
                "one_sided_alpha": 0.05 / len(ARMS),
                "margin": MARGIN,
                "vs_float": vs_float.to_dict(),
                "vs_ptq": vs_ptq.to_dict(),
                "qualifies": adequate and (arm == "ptq" or improves),
            }
            print(json.dumps(record, allow_nan=False), file=results, flush=True)
            _emit(**record)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=(*ARMS, "confirm"))
    parser.add_argument(
        "--hub", type=Path, default=Path.home() / ".cache/huggingface/hub"
    )
    args = parser.parse_args()
    _emit(
        arm=args.arm,
        device=jax.devices()[0].device_kind,
        versions={
            lib.__name__: lib.__version__ for lib in (jax, auxinax, meristax, lignax)
        },
        split_offsets=[OFFSET, FIT, DEV, FINAL, FINAL + HOLDOUT],
    )
    template = eqx.filter_eval_shape(
        lambda: mobilenetv3_small(
            num_classes=10, inference_mode=True, key=jax.random.key(42)
        )
    )
    source = eqx.nn.inference_mode(load_weights(template, path=args.source))
    action = confirm if args.arm == "confirm" else fit
    action(args, source, _inventory(args.source))


if __name__ == "__main__":
    main()
