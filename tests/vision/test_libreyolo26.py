"""Public factories, task shapes and native training on small offline inputs."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import meristax.vision.models as mxvm
from meristax.vision import get_image_preprocessing_spec
from meristax.vision.detection_training import (
    DetectionTargets,
    detection_loss,
    reduce_detection_losses,
)
from meristax.vision.models.libreyolo26.heads import RawPredictions


@pytest.mark.parametrize("size", ["n", "s", "m", "l", "xl"])
@pytest.mark.parametrize(
    ("suffix", "classes", "resolution"),
    [
        ("", 80, 640),
        ("_obj365", 365, 640),
        ("_pose", 1, 640),
        ("_seg", 80, 640),
        ("_obb", 15, 1024),
        ("_cls", 1000, 224),
    ],
)
def test_presets_are_unbatched_and_key_free(size, suffix, classes, resolution):
    variant = f"libreyolo26_{size}{suffix}"
    factory = getattr(mxvm, variant)

    def inference():
        model = factory(key=jax.random.key(1))
        spec = get_image_preprocessing_spec(variant)
        assert spec.size == resolution
        assert spec.num_classes == classes
        assert len(model.class_names) == classes
        image = jnp.zeros((3, 64, 96))
        return model.decode(model(image)), model.predict(image, max_detections=3)

    dense, pred = eqx.filter_eval_shape(inference)
    if suffix == "_cls":
        assert pred.shape == dense.shape == (classes,)
        return
    n = 30 if suffix == "_pose" else 126
    assert dense.scores.shape == (n, classes)
    assert pred.boxes.shape == (3, 5 if suffix == "_obb" else 4)
    if suffix == "_seg":
        assert pred.prototypes.shape == (pred.coefficients.shape[1], 16, 24)
    if suffix == "_pose":
        assert pred.keypoints.shape == (3, 17, 3)


def test_sparse_loss_and_gradient_match_signed_ltrb_reference():
    model = eqx.filter_eval_shape(
        mxvm.libreyolo26_n, key=jax.random.key(1), num_classes=2
    )

    def levels(channels, offset):
        return tuple(
            jnp.asarray(
                np.linspace(
                    offset, offset + 1, channels * n * n, dtype=np.float32
                ).reshape(channels, n, n)
            )
            for n in (4, 2, 1)
        )

    raw = RawPredictions(levels(4, 0.6), levels(2, -2.0))
    target = DetectionTargets(
        jnp.array([[6.0, 7.0, 24.0, 25.0]]), jnp.array([1]), jnp.array([True])
    )

    def loss(pred):
        return detection_loss(model, pred, target).total

    # ly26.core.DetectionLoss(num_classes=2, signed_ltrb=True) and backward()
    # at 47873d71d1b95d3c06532a5bb1ac725984bb1e7c, same linspace inputs.
    total, grad = jax.jit(jax.value_and_grad(loss))(raw)
    np.testing.assert_allclose(total, 7.16175365, rtol=1e-5)
    np.testing.assert_allclose(
        grad.distances[0][:, 1, 1],
        [-1.765496, 1.3863003, -1.8724935, -1.933932],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        grad.classes[0][:, 1, 1], [0.06860198, -0.23685926], rtol=1e-5
    )


def _loss_inputs(task):
    """One prediction shared across a labeled image and an empty image."""
    if task == "cls":
        return jnp.zeros(2), jnp.array([0, 1])

    sizes = (2, 1) if task == "pose" else (4, 2, 1)

    def levels(channels, value=0.0):
        return tuple(jnp.full((channels, n, n), value) for n in sizes)

    raw = RawPredictions(distances=levels(4, 1.0), classes=levels(2))
    box = [2.0, 2.0, 30.0, 30.0]
    masks = keypoints = None
    if task == "obb":
        box = [16.0, 16.0, 24.0, 24.0, 0.1]
        raw = raw._replace(extras=levels(2), quality=levels(1))
    elif task == "seg":
        masks = jnp.ones((2, 1, 8, 8))
        raw = raw._replace(
            extras=levels(32),
            quality=levels(1),
            prototypes=jnp.ones((32, 8, 8)),
            auxiliary=jnp.ones((2, 4, 4)),
        )
    elif task == "pose":
        keypoints = jnp.tile(jnp.array([16.0, 16.0, 1.0]), (2, 1, 17, 1))
        raw = raw._replace(
            extras=levels(112),
            quality=levels(1),
            visibility=levels(17),
            auxiliary=jnp.ones((17, 4, 4)),
            proxy=levels(34),
        )
    return raw, DetectionTargets(
        boxes=jnp.tile(jnp.array(box), (2, 1, 1)),
        class_ids=jnp.zeros((2, 1), int),
        valid=jnp.array([[True], [False]]),
        masks=masks,
        keypoints=keypoints,
    )


@pytest.mark.parametrize("task", ["cls", "det", "seg", "pose", "obb"])
def test_objective_has_finite_gradients_with_padded_and_empty_images(task):
    key = jax.random.key(5)
    template = eqx.filter_eval_shape(
        mxvm.LibreYOLO26, task=task, key=key, num_classes=2
    )

    def init(leaf):
        if not isinstance(leaf, jax.ShapeDtypeStruct):
            return leaf
        return np.full(leaf.shape, 0.01, dtype=leaf.dtype)

    model = jax.tree.map(init, template)
    raw, targets = _loss_inputs(task)

    def loss(raw, model, targets):
        results = jax.vmap(lambda target: detection_loss(model, raw, target))(targets)
        return reduce_detection_losses(results).total

    value, grad = eqx.filter_jit(eqx.filter_value_and_grad(loss))(raw, model, targets)
    assert jnp.isfinite(value)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grad))
