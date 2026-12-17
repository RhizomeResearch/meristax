"""Benchmark the four weight recipes against a fixed CIFAR-10 index.

Run from the Meristax repository with the two Hugging Face snapshots cached.
The evaluation is descriptive. Use a fresh directory for each run. The
FP32 reference and all trials use the highest matmul precision. Keep
index.npz alongside report.json to replay the same embeddings and labels.
"""

import argparse
import hashlib
import json
import os
import re
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np

import meristax.quantize as mxq
from meristax._io import sha256_file
from meristax.core.paths import path_to_str, str_to_path
from meristax.quantize._paths import node_at, plan_from_specs, with_leaves
from meristax.vision.models.vit import dinov2_vits14_reg


def load_inputs(hub):
    import pyarrow.parquet as pq
    import safetensors
    from PIL import Image

    p = (
        hub
        / "models--timm--vit_small_patch14_reg4_dinov2.lvd142m/snapshots/c04b5193082a8d5b0c4856c7937384a48136c5de/model.safetensors"
    )
    cifar = (
        hub
        / "datasets--cifar10/snapshots/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text"
    )
    m = dinov2_vits14_reg(dynamic_img_size=True, key=jax.random.key(42))
    with safetensors.safe_open(p, framework="numpy") as f:
        tensors = {k: f.get_tensor(k) for k in list(f.keys())}

    def adapt(k, v):
        if not eqx.is_array(v):
            return v
        name = jax.tree_util.keystr(k)[1:]
        name = re.sub(r"^blocks\[0\].blocks\[(\d+)\]\.", r"blocks.\1.", name)
        if name.startswith("blocks."):
            name = name.replace(".norm.", ".norm2.").replace(".prenorm.", ".norm1.")
        if name == "global_pos_embed.weight":
            return jnp.asarray(np.pad(tensors.pop("pos_embed")[0], ((1, 0), (0, 0))))
        if name == "mask_token":
            return v
        arr = tensors.pop("reg_token" if name == "reg_tokens" else name)
        return jnp.asarray(arr.reshape(v.shape))

    m = jax.tree_util.tree_map_with_path(adapt, m)
    if tensors:
        raise ValueError(f"Unused encoder tensors: {list(tensors)}")
    with np.load("tests/data/dinov2_vits14_reg_reference.npz") as ref:
        y = eqx.filter_jit(lambda m, x: m.features(x, inference=True)[0])(
            m, jnp.array(ref["img"].reshape(3, 518, 518))
        )
        mae = float(np.mean(abs(m.norm(y) - ref["cls_token"])))
        if not mae < 1e-5:
            raise ValueError(
                f"DINOv2 CLS mean absolute error {mae} exceeds the reference tolerance."
            )

    def data(split, n):
        path = cifar / f"{split}-00000-of-00001.parquet"
        rows = next(pq.ParquetFile(path).iter_batches(batch_size=n)).to_pydict()
        images = np.stack(
            [
                np.asarray(
                    Image.open(BytesIO(i["bytes"]))
                    .convert("RGB")
                    .resize((112, 112), Image.Resampling.BICUBIC)
                )
                for i in rows["img"]
            ]
        )
        x = (images / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        return np.transpose(x, (0, 3, 1, 2)).astype(np.float32), np.array(rows["label"])

    return m, data, sha256_file(p)


@eqx.filter_jit
def forward(m, x):
    return jax.vmap(lambda i: m.norm(m.features(i, inference=True)[0]))(x)


@eqx.filter_jit
def resolved(m, x):
    return mxq.call_resolved(m, lambda f: forward(f, x))


def embed(net, x, *, expected=None):
    outputs = []
    for i in range(0, len(x), 16):
        batch = x[i : i + 16]
        features = np.asarray(resolved(net, batch))
        if expected is not None:
            np.testing.assert_array_equal(
                features, np.asarray(resolved(expected, batch))
            )
        outputs.append(features)
    return normalize(np.concatenate(outputs))


def normalize(features):
    z = np.asarray(features)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Retrieval features must have finite, nonzero norms.")
    return z / norms


def profile(net, x):
    x = jax.device_put(x)
    jax.block_until_ready((net, x))
    start = perf_counter()
    run: Any = resolved
    compiled = run.lower(net, x).compile()
    compile_s = perf_counter() - start
    jax.block_until_ready(compiled(net, x))
    elapsed = []
    for _ in range(50):
        start = perf_counter()
        jax.block_until_ready(compiled(net, x))
        elapsed.append(perf_counter() - start)
    usage = compiled.compiled.memory_analysis()
    if usage is None:
        raise RuntimeError("The benchmark requires backend memory analysis.")
    return {
        "lower_and_compile_seconds": compile_s,
        "p50_ms": 1000 * np.median(elapsed),
        "p95_ms": 1000 * np.percentile(elapsed, 95),
        "images_per_second": len(elapsed) * len(x) / sum(elapsed),
        "argument_bytes": usage.argument_size_in_bytes,
        "temporary_bytes": usage.temp_size_in_bytes,
    }


def vote(features, documents, labels):
    similarity = features @ documents.T
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :10]
    votes = np.eye(10)[labels[neighbors]].sum(axis=1)
    return votes.argmax(1), (votes == votes.max(1, keepdims=True)).sum(1) > 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hub", type=Path, default=Path.home() / ".cache/huggingface/hub"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rank",
        action="store_true",
        help="Also compare proxy and fitted W4/W8 allocations.",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Restore the three highest-error W4 groups independently and check against fresh fits.",
    )
    args = parser.parse_args()
    model, data, checkpoint = load_inputs(args.hub)
    train, labels = data("train", 576)
    test, targets = data("test", 512)
    corpus = train[64:]
    float_profile = profile(model, test[:16])
    index = embed(model, corpus)
    archive = BytesIO()
    np.savez(archive, embeddings=index, labels=labels[64:])

    def metric(features, y):
        return vote(normalize(features), index, labels[64:])[0] == y

    ref = embed(model, test)
    base, tied = vote(ref, index, labels[64:])
    print("baseline", (base == targets).sum(), "ties", tied.sum(), flush=True)
    fit = [
        mxq.PTQBatch([f"train-{k}" for k in range(i, i + 8)], train[i : i + 8])
        for i in range(0, 64, 8)
    ]
    dev = [
        mxq.PTQBatch(
            [f"test-{k}" for k in range(i, i + 16)],
            test[i : i + 16],
            targets[i : i + 16],
        )
        for i in range(0, 512, 16)
    ]
    report = mxq.compare_ptq(
        model,
        forward,
        calibration=fit,
        evaluation=dev,
        metric=metric,
        directory=args.output,
        seed=42,
        provenance={
            "corpus_encoder_sha256": checkpoint,
            "corpus_rows": "train[64:576]",
            "index_sha256": hashlib.sha256(index.tobytes()).hexdigest(),
            "index_file_sha256": hashlib.sha256(archive.getbuffer()).hexdigest(),
            "retrieval": "frozen FP32 L2-normalized CLS, cosine 10-NN, stable document order, lowest class on tie",
            "dataset": "cifar10@0b2714987fa478483af9968de7c934580d0bb9a2",
            "preprocess": "RGB bicubic 112x112, ImageNet mean and std",
            "xla_determinism_flags": [
                flag
                for flag in os.environ.get("XLA_FLAGS", "").split()
                if flag.split("=")[0]
                in {
                    "--xla_gpu_autotune_level",
                    "--xla_gpu_exclude_nondeterministic_ops",
                }
            ],
            "pillow": version("pillow"),
            "pyarrow": version("pyarrow"),
        },
    )
    print(report.summary(), flush=True)
    (args.output / "index.npz").write_bytes(archive.getbuffer())
    (args.output / "report.json").write_text(
        json.dumps(report.to_dict(), allow_nan=False)
    )

    def measure(name, net, *, expected=None, **details):
        if net is model:
            performance, documents, z = float_profile, index, ref
        else:
            performance = profile(net, test[:16])
            documents, z = np.split(
                embed(net, np.concatenate([corpus, test]), expected=expected), 2
            )
        pred, ties = vote(z, documents, labels[64:])
        frozen, _ = vote(z, index, labels[64:])
        result = dict(
            name=name,
            packed_bytes=lignax.tree_nbytes(net, packed=True),
            cosine=float(np.mean(np.sum(z * ref, axis=1))),
            frozen_correct=int((frozen == targets).sum()),
            rebuilt_correct=int((pred == targets).sum()),
            ties=int(ties.sum()),
            changed_ties=int(((pred != base) & (tied | ties)).sum()),
            **details,
            **performance,
        )
        print(json.dumps(result), flush=True)

    measure("float", model, source_sha256=checkpoint)
    for trial in report.trials:
        if trial.score is not None:
            measure(
                trial.recipe,
                trial.load_weights(model, directory=args.output),
                checkpoint_sha256=trial.artifact_sha256,
            )
    if args.rank or args.restore:
        specs = {
            "w4": lignax.presets.w4_per_channel,
            "w8": lignax.presets.w8_per_channel,
        }
        batches = [b.inputs for b in fit]
        start = perf_counter()
        stats = mxq.collect_input_stats(
            model, forward, batches, plan=mxq.weight_plan(model, specs["w4"])
        )
        fitted = mxq.score_fitted(model, specs, forward, fit)
        print(
            json.dumps(
                {
                    "fitted_groups": len(fitted.groups),
                    "statistics_and_scoring_seconds": perf_counter() - start,
                }
            ),
            flush=True,
        )
        if args.restore:
            compare_restorations(model, fitted, stats, measure)
        if args.rank:
            proxy = mxq.score_sensitivity(model, specs, stats=stats)
            compare_allocations(model, batches, specs, proxy, fitted, measure)


def restore_group(model, quantized, report, members):
    """Undo one group in a fit with fixed floating-point input statistics."""
    leaves = {}
    for path in members:
        leaves[path] = node_at(model, path)
        if report.leaves[path].bias_correction_applied:
            bias = path_to_str((*str_to_path(path)[:-1], "bias"))
            leaves[bias] = node_at(model, bias)
    return with_leaves(quantized, leaves)


def compare_restorations(model, fitted, stats, measure):
    """Probe the three largest local W4 errors one at a time, without a search."""

    def error(group):
        return next(c.damage for c in group.candidates if c.choice_id == "w4")

    def fit(specs):
        start = perf_counter()
        plan = plan_from_specs(model, specs)
        net, report = mxq.quantize_weights(
            model, plan, stats=stats, config=mxq.WeightPTQConfig(bias_correction=True)
        )
        jax.block_until_ready(net)
        return net, report, perf_counter() - start

    specs = {
        path: lignax.presets.w4_per_channel
        for group in fitted.groups
        for path in group.members
    }
    quantized, report, seconds = fit(specs)
    measure(
        "w4-fixed-inputs", quantized, fit_seconds=seconds, fitted_weights=len(specs)
    )
    for group in sorted(fitted.groups, key=lambda g: (-error(g), g.group_id))[:3]:
        start = perf_counter()
        restored = restore_group(model, quantized, report, group.members)
        restore_seconds = perf_counter() - start
        # A sequential refit can change downstream statistics. Fixing every
        # input moment isolates the contribution of the weights and biases.
        remaining = {p: s for p, s in specs.items() if p not in group.members}
        fresh, _, seconds = fit(remaining) if remaining else (model, None, 0.0)
        measure(
            f"restore-{group.group_id}",
            restored,
            expected=fresh,
            local_damage=error(group),
            restored_biases=sum(
                report.leaves[p].bias_correction_applied for p in group.members
            ),
            restoration_seconds=restore_seconds,
            refit_seconds=seconds,
            refitted_weights=len(remaining),
        )
        del restored, fresh


def compare_allocations(model, batches, specs, proxy, fitted, measure):
    from lignax import allocate

    fixed = fitted.metadata["fixed_storage_bits"]
    count = (lignax.tree_nbytes(model) * 8 - fixed) // 32
    for bits in (4.25, 4.5):
        for label, table in (("proxy", proxy), ("fitted", fitted)):
            budget = int(count * bits)
            result = allocate.allocate_lp_hull(table, budget=budget)
            plan = mxq.allocation_to_quant_plan(model, result, table, specs)
            net, _ = mxq.quantize_ptq(model, forward, batches, weights=plan)
            if lignax.tree_nbytes(net, packed=True) * 8 > budget + fixed:
                raise ValueError(
                    "Realized plan exceeds the whole-model payload budget."
                )
            measure(f"{bits}-{label}", net)
            del net


if __name__ == "__main__":
    # The source CLS fixture was computed in FP32, including matrix products.
    with jax.default_matmul_precision("highest"):
        main()
