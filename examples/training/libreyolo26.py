"""One real head update on a synthetic batch. Add --pretrained for Hub weights."""

import argparse
from dataclasses import replace

import auxinax.training as axt
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import meristax.training as mxt
import meristax.vision.models as mxvm
from meristax.vision import get_image_preprocessing_spec
from meristax.vision.detection_training import (
    DetectionTargets,
    detection_loss,
    reduce_detection_losses,
)
from meristax.vision.layers import freeze_batch_norm, with_batch_norm_state


def example_annotations(task):
    if task == "cls":
        return {"label": 0}
    boxes = [[32, 32, 32, 24, 0.25]] if task == "obb" else [[8, 8, 56, 56]]
    instances = {
        "boxes": np.array(boxes, np.float32),
        "class_ids": np.array([0], np.int32),
    }
    if task == "seg":
        masks = np.zeros((1, 64, 64), bool)
        masks[:, 8:56, 8:56] = True
        instances["masks"] = masks
    elif task == "pose":
        instances["keypoints"] = np.tile(np.array([32, 32, 1], np.float32), (1, 17, 1))
    return {"instances": instances}


def example_target(task):
    annotations = example_annotations(task)
    if task == "cls":
        return jnp.array(annotations["label"])
    instances = annotations["instances"]
    if task == "seg":
        instances["masks"] = instances["masks"][:, ::4, ::4].astype(np.float32)
    return DetectionTargets(
        valid=jnp.array([True]), **jax.tree.map(jnp.asarray, instances)
    )


def xylax_batch(variant, task):
    """Run decoded records through a real pipeline at the small example resolution."""
    import xylax
    from xylax.core.specs import LoaderOptions
    from xylax.vision import from_image_preprocessing_spec

    spec = replace(get_image_preprocessing_spec(variant), size=64)
    pipeline = from_image_preprocessing_spec(spec.to_dict(), max_instances=2)
    annotations = example_annotations(task)
    rng = np.random.default_rng(42)
    records = [
        {"image": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), **annotations}
        for _ in range(2)
    ]
    source = xylax.sources.wrap(records, fingerprint="synthetic-libreyolo26-" + task)
    loader = xylax.load(
        source,
        pipeline,
        loader_options=LoaderOptions(
            global_batch_size=2, mode="train", seed=42, num_workers=0
        ),
    )
    with loader.iter_ready() as batches:
        batch = next(batches)
    targets = (
        batch["label"]
        if task == "cls"
        else DetectionTargets.from_instances(batch["instances"])
    )
    return batch["image"], targets


def objective(trainable, frozen, state, images, targets, keys):
    model = eqx.combine(trainable, frozen)

    def loss(image, target, key):
        predictions = model(image, state, key=key, inference=False)
        if state is None:
            return detection_loss(model, predictions, target), None
        raw, updated = predictions
        return detection_loss(model, raw, target, state=updated)

    result, updated = jax.vmap(loss, axis_name="batch", out_axes=(0, None))(
        images, targets, keys
    )
    return reduce_detection_losses(result).total, updated


def fine_tune(model, images, targets, key, *, update_stats=False):
    state = None
    if update_stats:
        model, state = with_batch_norm_state(model)
    plan = mxt.prepare_training(
        model,
        trainable=mxt.TrainableSpec(mode="head"),
        model_state=state,
        state_policy=mxt.StatePolicy(training="external" if update_stats else "frozen"),
    )
    optim = axt.adamw_from_plan(
        plan, total_steps=100, base_lr=1e-4, schedule="constant"
    )
    opt_state = optim.init(plan.trainable)

    @eqx.filter_jit
    def step(trainable, frozen, state, opt_state, images, targets, key):
        keys = jax.random.split(key, len(images))
        (value, updated), grads = eqx.filter_value_and_grad(objective, has_aux=True)(
            trainable, frozen, state, images, targets, keys
        )
        updates, opt_state, status = optim.update_with_status(
            grads, opt_state, trainable
        )
        return (
            eqx.apply_updates(trainable, updates),
            updated,
            opt_state,
            value,
            status.update_applied,
        )

    params, updated, opt_state, value, applied = step(
        plan.trainable, plan.frozen, state, opt_state, images, targets, key
    )
    if not applied or not jnp.isfinite(value):
        raise RuntimeError("The training update failed.")
    trained = plan.combine(params)
    return (trained if updated is None else freeze_batch_norm(trained, updated)), value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("det", "obj365", "seg", "pose", "obb", "cls"), default="cls"
    )
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--xylax",
        action="store_true",
        help="Prepare a batch from decoded Xylax records.",
    )
    parser.add_argument("--update-stats", action="store_true")
    args = parser.parse_args()
    name = "libreyolo26_n" + ("" if args.task == "det" else "_" + args.task)
    init, data, step = jax.random.split(jax.random.key(42), 3)
    factory = getattr(mxvm, name)
    model = (
        factory(pretrained=True, verify="strict")
        if args.pretrained
        else eqx.filter_jit(factory)(key=init)
    )
    if args.xylax:
        images, targets = xylax_batch(name, args.task)
    else:
        images = jax.random.uniform(data, (2, 3, 64, 64))
        targets = jax.tree.map(lambda x: jnp.stack([x, x]), example_target(args.task))
    trained, value = fine_tune(
        model, images, targets, step, update_stats=args.update_stats
    )
    print(trained.task, "loss", float(value))


if __name__ == "__main__":
    main()
