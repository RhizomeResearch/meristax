"""Compare staged or published models to the official benchmark on real RGB images."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[0] = str(Path(__file__).resolve().parents[1])
import argparse
import json
import time

import equinox as eqx
import jax
import numpy as np
import torch
from models.libreyolo26 import (
    VARIANTS,
    compare_float64,
    forward,
    load_checkpoint,
    promote_float64,
    reference,
    upstream_raw,
)

import meristax
from meristax.vision import get_image_preprocessing_spec, models
from meristax.vision.detection import instance_masks


@eqx.filter_jit
def predict(model, x):
    return model.predict(x)


def reference_pixels(rgb, ck):
    size = ck["imgsz"]
    if ck["task"] == "classify":
        from ly26.tasks.train_cls import build_cpu_transforms
        from torchvision.transforms.functional import normalize

        tensor = build_cpu_transforms(size, is_train=False)(rgb)
        return normalize(
            tensor.float() / 255, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ).numpy()
    import cv2

    scale = size / max(rgb.size)
    w, h = (max(1, round(n * scale)) for n in rgb.size)
    x, y = (size - w) // 2, (size - h) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[y : y + h, x : x + w] = cv2.resize(
        np.asarray(rgb), (w, h), interpolation=cv2.INTER_LINEAR
    )
    return canvas.transpose(2, 0, 1).astype(np.float32) / 255


def torch_predict(net, ck, x):
    from ly26 import core
    from ly26.tasks.obb import postprocess_obb
    from ly26.tasks.pose import postprocess_pose_dcc

    out = net(torch.from_numpy(x[None]))
    if ck["task"] == "classify":
        return out[0].softmax(-1).numpy()
    kw = {"conf_thresh": 0.25, "iou_thresh": ck["nms_iou"]}
    if ck["task"] == "obb":
        return postprocess_obb(
            *out[:2], obb_iou=out[2], obb_iou_alpha=ck["obb_iou_alpha"], **kw
        )[0]
    if ck["task"] == "pose":
        centers, strides = core.cell_centers(
            [(x.shape[1] // s, x.shape[2] // s) for s in (16, 32)], (16, 32)
        )
        result = postprocess_pose_dcc(
            *out[:4], centers * strides, net.head.dcc, pose_oks=out[4], **kw
        )[0]
    elif ck["task"] == "segment":
        result = core.postprocess_seg(*out[:3], mask_iou=out[4], **kw)[0] + (out[3][0],)
    else:
        result = core.postprocess(*out, **kw)[0]
    return tuple(r.numpy() for r in result)


def compare(model, pred, expected, ck, transform):
    from ly26.core import decode_instance_masks_to_orig

    if model.task == "cls":
        np.testing.assert_array_equal(np.argsort(-pred)[:5], np.argsort(-expected)[:5])
        np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=0)
        return {"probability": float(np.max(abs(pred - expected)))}
    boxes, scores, labels, *extra = expected
    valid = pred.valid
    np.testing.assert_array_equal(pred.class_ids[valid], labels)
    result = {
        "count": len(boxes),
        "box": float(np.max(abs(pred.boxes[valid] - boxes), initial=0)),
    }
    if model.task in ("seg", "pose"):
        alpha = ck["mask_iou_alpha" if model.task == "seg" else "pose_oks_alpha"]
        scores = scores ** (1 - alpha) * extra[1] ** alpha
    result["score"] = float(np.max(abs(pred.scores[valid] - scores), initial=0))
    if model.task == "pose":
        result["point"] = float(
            np.max(abs(pred.keypoints[valid] - extra[0]), initial=0)
        )
    if model.task == "seg" and len(boxes):
        n = len(boxes)
        h, w = transform.original_size
        left, top = transform.padding
        orig = (boxes - np.array([left, top, left, top])) / transform.scale
        orig = orig.clip(0, [w, h, w, h]).astype(np.float32)
        ref = decode_instance_masks_to_orig(
            torch.tensor(extra[0]),
            torch.tensor(extra[2]),
            torch.tensor(orig),
            h,
            w,
            ck["imgsz"],
            transform.scale,
            left,
            top,
        )
        masks = np.asarray(
            instance_masks(pred.compact(), transform, chunk_size=min(8, n))
        )
        result["mask_disagreement"] = float(np.mean(masks != ref))
    for field, tolerance in (
        ("box", 1e-3),
        ("score", 1e-5),
        ("point", 1e-3),
        ("mask_disagreement", 0),
    ):
        if field in result and not result[field] <= tolerance:
            raise ValueError(f"{field} error {result[field]} exceeds {tolerance}")
    return result


@eqx.filter_jit
def decode(model, raw):
    return model.postprocess(model.decode(raw))


def diagnose_obb(model, net, ck, image):
    """Isolate FP32 head decoding from convolution rounding on both backends."""
    x = image.pixels
    expected = torch_predict(net, ck, x)
    upstream = upstream_raw(net, x)
    with jax.enable_x64():
        pixels = x.astype(np.float64)
        raw = forward(promote_float64(model), pixels)
        promoted = torch_predict(net.double(), ck, pixels)
        net.float()

    # OBB returns distances, classes, angles and quality in level order.
    shared = jax.tree.unflatten(jax.tree.structure(raw), upstream)
    rounded = jax.tree.map(lambda a: a.astype("float32"), raw)
    return {
        "shared_fp32_heads": compare(
            model, jax.device_get(decode(model, shared)), expected, ck, image.transform
        ),
        "fp64_networks": compare(
            model, jax.device_get(decode(model, rounded)), promoted, ck, image.transform
        ),
    }


@torch.no_grad()
def qualify(args, variant):
    from PIL import Image

    if args.hub:
        model = getattr(models, variant)(pretrained=True, verify="strict")
    else:
        model = meristax.from_pretrained(args.staging / variant, verify="strict")
    _, ck = load_checkpoint(args.weights, variant)
    net = reference(ck)
    images = args.aerial if model.task == "obb" else args.images
    metrics = {}
    for path in images:
        with Image.open(path) as source:
            rgb = source.convert("RGB")
        image = get_image_preprocessing_spec(variant).preprocess(rgb)
        x = image.pixels
        np.testing.assert_array_equal(x, reference_pixels(rgb, ck))
        if args.obb_diagnostics:
            metrics[path.name] = diagnose_obb(model, net, ck, image)
            continue
        if args.raw_float64:
            replay = compare_float64(model, net, x.astype(np.float64))
            metrics[path.name] = max(item["max_absolute_error"] for item in replay)
            continue
        expected = torch_predict(net, ck, x)
        if not metrics:
            t = time.perf_counter()
            compiled = predict.lower(model, x).compile()
            metrics["compile_s"] = time.perf_counter() - t
            memory = compiled.compiled.memory_analysis()
            metrics["temporary_bytes"] = memory.temp_size_in_bytes
            jax.block_until_ready(compiled(model, x))
            times = []
            for _ in range(3):
                t = time.perf_counter()
                jax.block_until_ready(compiled(model, x))
                times.append(time.perf_counter() - t)
            metrics["latency_ms"] = 1000 * float(np.median(times))
        pred = jax.device_get(predict(model, x))
        metrics[path.name] = compare(model, pred, expected, ck, image.transform)
    return metrics


@torch.no_grad()
def generate_reference(args, variant):
    """Write all raw PyTorch feature levels for a deterministic small image."""
    _, ck = load_checkpoint(args.weights, variant)
    image = np.random.default_rng(42).random((3, 64, 64))
    arrays = upstream_raw(reference(ck).double(), image)
    args.reference_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.reference_dir / f"{variant}_reference.npz",
        pixels=image,
        raw=np.concatenate([x.ravel() for x in arrays]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw-float64", action="store_true")
    mode.add_argument(
        "--obb-diagnostics",
        action="store_true",
        help="Compare OBB decoding on shared heads and on independent FP64 networks.",
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--staging", type=Path)
    source.add_argument("--reference-dir", type=Path)
    source.add_argument("--hub", action="store_true")
    parser.add_argument("--only", nargs="+", choices=VARIANTS)
    parser.add_argument("--images", nargs="+", type=Path)
    parser.add_argument("--aerial", nargs="+", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.source / "src"), str(args.source / "benchmarks")]
    variants = args.only or VARIANTS
    if args.obb_diagnostics:
        variants = args.only or [v for v in VARIANTS if v.endswith("_obb")]
        if args.reference_dir or any(not v.endswith("_obb") for v in variants):
            parser.error("--obb-diagnostics requires staged or published OBB models.")
    if not args.reference_dir:
        if not args.aerial and any(v.endswith("_obb") for v in variants):
            parser.error("OBB qualification requires --aerial.")
        if not args.images and any(not v.endswith("_obb") for v in variants):
            parser.error("Non-OBB qualification requires --images.")
    for variant in variants:
        if args.reference_dir:
            generate_reference(args, variant)
        else:
            print(variant, json.dumps(qualify(args, variant)), flush=True)


if __name__ == "__main__":
    main()
