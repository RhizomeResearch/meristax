"""Predict one image with a pinned LibreYOLO26 model, or inspect presets offline."""

import argparse
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from meristax.catalog import create_model, list_models
from meristax.vision import ImageTransform, get_image_preprocessing_spec
from meristax.vision.detection import instance_masks, restore_predictions


@eqx.filter_jit
def predict(model, pixels, confidence):
    return model.predict(pixels, confidence=confidence)


def xylax_input(spec, rgb):
    """Use a one-record evaluation batch. Reuse the loader for larger sources."""
    import xylax
    from xylax.core.specs import LoaderOptions
    from xylax.vision import from_image_preprocessing_spec

    pipeline = from_image_preprocessing_spec(spec.to_dict(), labeled=False)
    loader = xylax.load(
        xylax.sources.wrap([{"image": rgb}]),
        pipeline,
        loader_options=LoaderOptions(global_batch_size=1, mode="eval", num_workers=0),
    )
    with loader.iter_ready() as batches:
        batch = next(batches)
    transform = None
    if "geometry" in batch:
        record = jax.device_get(jax.tree.map(lambda x: x[0], batch["geometry"]))
        transform = ImageTransform.from_geometry(record)
    return batch["image"][0], transform


def main():
    variants = [item.variant for item in list_models(family="libreyolo26")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--model", default="libreyolo26_n", choices=variants)
    parser.add_argument(
        "--xylax", action="store_true", help="Use the Xylax evaluation pipeline."
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument(
        "--masks", type=Path, help="Save a stack of segmentation masks as .npy"
    )
    args = parser.parse_args()
    if args.image is None:
        print(*variants, sep="\n")
        return
    if args.masks and not args.model.endswith("_seg"):
        parser.error("--masks requires a segmentation model")

    from PIL import Image

    model = create_model(args.model, pretrained=True, verify="strict")
    with Image.open(args.image) as image:
        spec = get_image_preprocessing_spec(args.model)
        rgb = np.asarray(image.convert("RGB"))
        pixels, transform = (
            xylax_input(spec, rgb) if args.xylax else spec.preprocess(rgb)
        )
    result = predict(model, pixels, np.float32(args.confidence))
    if model.task == "cls":
        probabilities = np.asarray(result)
        for label in np.argsort(-probabilities)[:5]:
            print(model.class_names[label], float(probabilities[label]))
        return

    compact = result.compact()
    restored = jax.device_get(restore_predictions(compact, transform))
    if args.masks:
        masks = instance_masks(compact, transform)
        np.save(args.masks, np.asarray(masks)[restored.valid])
    for i in np.flatnonzero(restored.valid):
        print(
            model.class_names[restored.class_ids[i]],
            restored.scores[i],
            restored.boxes[i],
        )
        if restored.keypoints is not None:
            print(restored.keypoints[i])


if __name__ == "__main__":
    main()
