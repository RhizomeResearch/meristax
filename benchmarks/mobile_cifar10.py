"""Train MobileNetV3-Small with Auxinax and qualify a CPU W8A8 export on CIFAR-10.

Run `python -m benchmarks.mobile_cifar10 OUTPUT --hub HUB` with a fresh OUTPUT
and the pinned CIFAR-10 parquet snapshot cached under HUB. Use the ONNX export
environment with Auxinax, PyArrow and Pillow. No download is performed.

The primary comparison is optimized W8A8 against optimized float ORT on all
test images. The margin is two accuracy points at one-sided 95% confidence.
The mixed W4/W8 checkpoint is a storage control. This short GroupNorm run
uses a training subset. Process memory figures include JAX and earlier sessions.

    https://arxiv.org/abs/1905.02244v5
    https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/mobilenetv3.py
    https://www.cs.toronto.edu/~kriz/cifar.html
    https://pubmed.ncbi.nlm.nih.gov/9595618/
"""

from argparse import ArgumentParser
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import auxinax.finetune as axft
import equinox as eqx
import jax
import jax2onnx
import lignax
import numpy as np
import pyarrow.parquet as pq
from benchmarks.onnx_quantized import _emit, _group_norms, _qualify
from PIL import Image

import meristax.finetune as mxft
import meristax.onnx as mxonnx
import meristax.quantize as mxq
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.quantize._compare import _inventory
from meristax.quantize._paired import paired_score
from meristax.serialization import load_weights, save_model
from meristax.vision.models.mobilenet import mobilenetv3_small

SNAPSHOT = "0b2714987fa478483af9968de7c934580d0bb9a2"
TRAIN, CALIBRATION, TEST = 8192, 256, 10000
EPOCHS, BATCH, EVAL_BATCH = 10, 32, 16
MARGIN = 0.02


def load(hub, split, count):
    path = (
        hub
        / f"datasets--cifar10/snapshots/{SNAPSHOT}/plain_text/{split}-00000-of-00001.parquet"
    )
    rows = next(pq.ParquetFile(path).iter_batches(count, use_threads=False)).to_pylist()
    if len(rows) != count:
        raise ValueError(f"Expected {count} {split} images, found {len(rows)}.")
    x = np.stack(
        [
            np.asarray(Image.open(BytesIO(row["img"]["bytes"])).convert("RGB"))
            for row in rows
        ]
    )
    return np.moveaxis(x.astype(np.float32) / 127.5 - 1.0, -1, 1), np.array(
        [row["label"] for row in rows], np.int32
    )


def forward(model, x):
    return jax.vmap(lambda im: model(im, inference=True))(x)


def loss(model, state, key, x, y):
    logits = jax.vmap(lambda im, k: model(im, key=k, inference=False))(
        x, jax.random.split(key, len(x))
    )
    return softmax_cross_entropy_with_integer_labels(logits, y).mean(), state


def train(x, y):
    model = eqx.filter_jit(mobilenetv3_small)(
        num_classes=10, inference_mode=False, key=jax.random.key(42)
    )
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))
    steps = EPOCHS * len(x) // BATCH
    optimizer = axft.adamw_from_plan(
        plan, total_steps=steps, schedule="warmup_cosine", base_lr=1.5e-3
    )
    params = plan.trainable
    state = axft.init_finetune_step_state(optimizer, params)
    update = eqx.filter_jit(axft.make_finetune_update_step(loss, optimizer))
    rng = np.random.default_rng(42)
    for epoch in range(EPOCHS):
        losses = []
        for idx in rng.permutation(len(x)).reshape(-1, BATCH):
            images = x[idx]
            flip = rng.random(BATCH) < 0.5
            images[flip] = images[flip, :, :, ::-1]
            params, state, info = update(params, state, plan.frozen, images, y[idx])
            losses.append(info.value)
        _emit(epoch=epoch + 1, mean_train_loss=float(np.mean(jax.device_get(losses))))
    if int(state.counters.successful_update) != steps:
        raise RuntimeError("Training skipped at least one update.")
    return eqx.nn.inference_mode(plan.combine(params))


def candidates(source, calibration, narrow):
    yield "float", source
    options: dict[str, Any] = {
        "allow_conv": True,
        "include_head": True,
        "include_embeddings": True,
        "min_in_features": 1,
    }
    w4, w8 = lignax.presets.w4_per_channel, lignax.presets.w8_per_channel
    # Let weight_plan adapt each channel scale to the convolution's kernel axes.
    wide = mxq.weight_plan(source, w4, min_filter_fan_in=64, **options)
    exceptions = mxq.weight_plan(
        source, w8, target=mxft.TargetSpec(include=narrow), **options
    )
    mixed = lignax.QuantPlan((*wide.rules, *exceptions.rules))
    net, _ = mxq.quantize_ptq(source, weights=mxq.WeightPTQConfig(mixed, method="rtn"))
    yield "mixed_w4", net

    # Static calibration rounds eligible biases to their accumulator grids.
    net, _ = mxq.quantize_ptq(
        source,
        eqx.filter_jit(forward),
        calibration,
        weights=mxq.WeightPTQConfig(w8, method="rtn", bias_correction=False, **options),
        activations=mxq.ActivationPTQConfig(
            lignax.presets.a8_static_per_tensor,
            mode="static",
            method="minmax",
            include_conv_outputs=True,
            include_head=True,
            include_embeddings=True,
        ),
    )
    yield "w8a8", net


@eqx.filter_jit
def resolved(model, x):
    return mxq.call_resolved(model, lambda m: forward(m, x))


def correctness(logits, labels):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite test predictions.")
    return logits.argmax(-1) == labels


def evaluate(source, calibration, images, labels, output):
    dimensions = mxq.explain_ptq(source).filter_dimensions
    narrow = tuple(p for p, (_, fan_in) in dimensions.items() if fan_in < 64)
    wide = dimensions.keys() - set(narrow)
    batches = np.split(images, len(images) // EVAL_BATCH)
    calibration = np.split(calibration, len(calibration) // EVAL_BATCH)
    norms = _group_norms(source)
    optimized = {}
    for name, net in candidates(source, calibration, narrow):
        directory = output / name
        saved = save_model(directory / "checkpoint", net, {})
        size, digest = _inventory(saved)
        net = load_weights(source, path=saved)
        if not norms or not eqx.tree_equal(norms, _group_norms(net)):
            raise RuntimeError(f"GroupNorm changed in {name}")
        logits = np.concatenate([np.asarray(resolved(net, x)) for x in batches])
        _emit(
            kind=name,
            backend="jax",
            top1=float(correctness(logits, labels).mean()),
            group_norms=len(norms),
            checkpoint_sha256=digest,
            checkpoint_bytes=size,
            logical_bytes=lignax.tree_nbytes(net, packed=True),
        )
        if name == "mixed_w4":
            profile = mxonnx.validate_onnx_profile(net, profile="ort_cpu")
            rejected = {issue.path: issue.code for issue in profile.issues}
            if rejected != dict.fromkeys(wide, "ort_cpu_int4_non_linear"):
                raise RuntimeError(f"Unexpected W4 convolution diagnostics {rejected}")
            _emit(kind=name, rejected=rejected, w8_exceptions=narrow)
            continue
        for out, info in _qualify(
            directory / "model.onnx", name, net, forward, batches
        ):
            correct = correctness(out, labels)
            _emit(
                **info,
                backend="ort",
                checkpoint_sha256=digest,
                top1=float(correct.mean()),
                max_abs_vs_jax=float(np.max(np.abs(out - logits))),
                agreement_vs_jax=float(np.mean(out.argmax(-1) == logits.argmax(-1))),
            )
            if info["requested_level"] == "off":
                continue
            optimized[name] = correct
            if name == "w8a8" and (
                info["fused"] != {"QLinearConv": len(dimensions), "QGemm": 2}
                or info["floating"]
            ):
                raise RuntimeError(
                    "The optimized W8A8 session did not fuse every projection."
                )
    score = paired_score(
        optimized["float"],
        optimized["w8a8"],
        binary=True,
        higher_is_better=True,
        alpha=0.05,
        seed=0,
    )
    _emit(
        optimized_w8a8_vs_float=score.to_dict(),
        margin=MARGIN,
        decision=score.decision(MARGIN),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hub", type=Path, default=Path.home() / ".cache/huggingface/hub"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    packages = (
        "meristax",
        "lignax",
        "auxinax",
        "jax",
        "jax2onnx",
        "onnx",
        "onnxruntime",
    )
    _emit(
        dataset=f"cifar10@{SNAPSHOT}",
        train=TRAIN,
        calibration=CALIBRATION,
        test=TEST,
        train_batch=BATCH,
        eval_batch=EVAL_BATCH,
        provider="CPUExecutionProvider",
        threads=1,
        exporter=jax2onnx.__file__,
        versions={p: version(p) for p in packages},
    )
    x, y = load(args.hub, "train", TRAIN + CALIBRATION)
    start = perf_counter()
    model = train(x[:TRAIN], y[:TRAIN])
    _emit(train_seconds=perf_counter() - start)
    evaluate(model, x[TRAIN:], *load(args.hub, "test", TEST), args.output)
