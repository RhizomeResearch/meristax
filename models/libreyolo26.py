"""Convert the published LibreYOLO26 PyTorch checkpoints. See docs/dev/qualification/libreyolo26.md."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json

import equinox as eqx
import jax
import numpy as np
import torch
from models._conversion import fill_template, save_converted, verify_upstream

from meristax.vision import get_image_preprocessing_spec
from meristax.vision.models.libreyolo26 import VARIANTS, LibreYOLO26

REVISION = "47873d71d1b95d3c06532a5bb1ac725984bb1e7c"
SOURCES = json.loads(Path(__file__).with_name("libreyolo26_sources.json").read_text())


def load_checkpoint(root, variant):
    config = VARIANTS[variant][1]
    name = variant.removeprefix("libreyolo26_").replace("_", "-")
    _rev, sha = SOURCES[name]
    path = root / f"LibreYOLO26{name}.pt"
    verify_upstream(path, sha)
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state = ck["model"]
    task = config["task"]
    template = eqx.filter_eval_shape(LibreYOLO26, **config, key=jax.random.key(42))
    if (ck["nc"], ck["imgsz"], tuple(ck["names"].values())) != (
        template.num_classes,
        get_image_preprocessing_spec(variant).size,
        template.class_names,
    ):
        raise ValueError(f"{variant}: class or image metadata mismatch")
    names = {"backbone.stages.": "backbone.stages_"}
    if task == "cls":
        names["head."] = "head.fc."
    else:
        names["backbone."] = "backbone.net."
    extras = {
        "seg": ("mask", "mask_preds", "mask_iou_preds"),
        "pose": ("kpt", "kpt_pose_projs", "kpt_oks_preds"),
        "obb": ("angle", "angle_preds", "obb_iou_preds"),
    }
    if task in extras:
        prefix, pred, quality = extras[task]
        for target, source in {
            "stems": f"{prefix}_stems",
            "taps": f"box_to_{prefix}",
            "fine": f"{prefix}_ctx_s16_to_s8",
            "coarse": f"{prefix}_ctx_s32_to_s16",
            "preds": pred,
            "quality": quality,
            "visibility": "kpt_vis_preds",
            "proxy": "kpt_proxy_preds",
        }.items():
            names[f"head.branch.{target}."] = f"head.{source}."
    if task == "obj365":
        state = {k.replace(".lab.", "."): v for k, v in state.items()}
    computed = {}
    if task == "pose":
        dcc = template.head.dcc
        computed = {
            "head.dcc.x_base": np.linspace(-0.5, 0.5, dcc.bins[0]),
            "head.dcc.y_base": np.linspace(-0.5, 0.5, dcc.bins[1]),
            "head.dcc.inv_dim_t": dcc.inv_dim_t,
        }
        for k, value in computed.items():
            np.testing.assert_allclose(state[k].numpy(), value, atol=1e-7)
    expand = {
        k: ["after", 2]
        for k, v in state.items()
        if k.endswith(".bias") and v.ndim == 1 and state[k[:-4] + "weight"].ndim == 4
    }
    model, _used = fill_template(template, state, names, expand, {}, accounted=computed)
    return model, ck


def reference(ck):
    arch = ck["arch"]
    if ck["task"] == "classify":
        from ly26.tasks.cls import build_cls_model

        options = {
            k: arch[k]
            for k in (
                "head_dim",
                "fast_stem",
                "fast_stem_mid_ch",
                "backbone_trim_s2",
                "strip_lab",
            )
        }
        model = build_cls_model(
            ck["size"], pretrained=False, backbone_name=arch["backbone"], **options
        )
        model.load_state_dict(ck["model"], strict=True)
        return model.eval()
    from _load import load

    return load(arch, ck["model"])


@eqx.filter_jit
def forward(model, x):
    return model(x)


def raw_arrays(raw):
    if not hasattr(raw, "classes"):
        return [raw]
    return [
        *raw.distances,
        *raw.classes,
        *raw.extras,
        *raw.visibility,
        *([raw.prototypes] if raw.prototypes is not None else []),
        *raw.quality,
    ]


def upstream_raw(net, x):
    image = torch.from_numpy(x[None])
    result = net.forward_raw(image) if hasattr(net, "forward_raw") else net(image)
    return [t[0].numpy() for t in torch.utils._pytree.tree_leaves(result)]


def errors(actual, expected):
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError("Invalid reference comparison")
    diff = np.abs(np.asarray(actual) - expected)
    return {
        "max_absolute_error": float(diff.max()),
        "mean_absolute_error": float(diff.mean()),
    }


def promote_float64(model):
    return jax.tree.map(
        lambda a: a.astype("float64") if eqx.is_inexact_array(a) else a, model
    )


@torch.no_grad()
def compare_float64(model, net, probe):
    """Compare every raw head, promoting both networks before execution."""
    with jax.enable_x64():
        dp = promote_float64(model)
        expected = upstream_raw(net.double(), probe)
        actual = raw_arrays(forward(dp, probe))
        replay = []
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)
            replay.append(errors(a, b))
        return replay


@torch.no_grad()
def convert(root, output, variant, image):
    model, ck = load_checkpoint(root, variant)
    net = reference(ck)
    x = get_image_preprocessing_spec(variant).preprocess(image).pixels
    print(variant, flush=True)
    # A high-precision replay isolates conversion errors from convolution
    # reduction order and fused affine rounding at deployment precision.
    probe = np.random.default_rng(42).random((3, 96, 96))
    replay = compare_float64(model, net, probe)
    net.float()
    expected = upstream_raw(net, x)
    result = forward(model, x)
    actual = raw_arrays(result)
    net.fuse()
    fused = upstream_raw(net.to(memory_format=torch.channels_last), x)
    validation = []
    for a, b, c in zip(actual, expected, fused, strict=True):
        metrics = errors(np.asarray(a), b)
        baseline = errors(c, b)
        for key, floor in (("mean_absolute_error", 1e-4), ("max_absolute_error", 1e-4)):
            if metrics[key] > floor + 5 * baseline[key]:
                raise ValueError(
                    f"{variant} {key} exceeds upstream fusion envelope: {metrics}, {baseline}"
                )
        validation.append({"converted": metrics, "torch_fusion": baseline})
    name = variant.removeprefix("libreyolo26_").replace("_", "-")
    rev, sha = SOURCES[name]
    provenance = {
        "upstream_repo": f"LibreYOLO/LibreYOLO26{name}",
        "upstream_revision": rev,
        "checkpoint": f"LibreYOLO26{name}.pt",
        "checkpoint_sha256": sha,
        "source_commit": REVISION,
        "validation": {"float64": replay, "float32": validation},
    }
    save_converted(
        output,
        variant,
        model,
        VARIANTS[variant][1],
        provenance=provenance,
        probe=lambda m: forward(m, x),
        outputs=result,
    )


def main():
    from models._conversion import add_output_arguments, pending_variants
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=VARIANTS)
    add_output_arguments(parser)
    args = parser.parse_args()
    sys.path[:0] = [str(args.source / "src"), str(args.source / "benchmarks")]
    image = np.array(
        Image.open(args.source / "assets/source/img/gug_base.jpg").convert("RGB")
    )
    for v in pending_variants(parser, args, args.only or VARIANTS):
        convert(args.weights, args.output_dir, v, image)


if __name__ == "__main__":
    main()
