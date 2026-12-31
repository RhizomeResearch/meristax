"""Dense detection geometry, normalization, and input contracts."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meristax.vision import (
    ImagePreprocessingSpec,
    ImageTransform,
    get_image_preprocessing_spec,
)
from meristax.vision.detection import (
    instance_masks,
    non_max_suppression,
    restore_predictions,
)
from meristax.vision.detection.boxes import (
    boxes_from_distances,
    cell_centers,
    distances_from_boxes,
    rotated_boxes_from_distances,
    rotated_iou,
)
from meristax.vision.layers import (
    ConvBatchNorm,
    freeze_batch_norm,
    fuse_batch_norm,
    with_batch_norm_state,
)
from meristax.vision.layers.batch_norm import BatchNormCall


def test_signed_box_distances_round_trip_rectangular_grid():
    centers, strides = cell_centers(((1, 2), (1, 1)), (8, 16))
    np.testing.assert_array_equal(centers * strides, [[4, 4], [12, 4], [8, 8]])
    boxes = jnp.broadcast_to(jnp.array([6, 1, 25, 15]), (3, 4))
    sides = distances_from_boxes(boxes, centers, strides)
    assert sides[0, 0] < 0
    np.testing.assert_array_equal(boxes_from_distances(sides, centers, strides), boxes)

    def decode(uv):
        return rotated_boxes_from_distances(sides, uv, centers, strides).sum()

    assert jnp.isfinite(jax.grad(decode)(jnp.zeros((3, 2)))).all()


def test_broadcast_rotated_iou_known_intersections():
    box = jnp.array([500.0, 800.0, 4.0, 2.0, 0.0])
    others = jnp.stack(
        [box, box.at[4].set(jnp.pi / 2), box.at[0].add(2), box.at[0].add(4)]
    )
    np.testing.assert_allclose(
        jax.jit(rotated_iou)(box, others), [1, 1 / 3, 1 / 3, 0], atol=1e-6
    )


@pytest.mark.parametrize("rotated", [False, True])
def test_multilabel_nms_preserves_indices_and_pads(rotated):
    box = [2.0, 2.0, 4.0, 4.0, 0.0] if rotated else [0.0, 0.0, 4.0, 4.0]
    boxes = jnp.tile(jnp.array(box), (3, 1)).at[2, 0].set(jnp.nan)
    scores = jnp.array([[0.9, 0.85], [0.8, 0.1], [0.99, 0.99]])
    run = jax.jit(
        lambda threshold: non_max_suppression(
            boxes, scores, confidence=threshold, max_detections=3
        )
    )
    result = run(0.2)
    np.testing.assert_array_equal(result.indices, [0, 0, -1])
    np.testing.assert_array_equal(result.class_ids, [0, 1, -1])
    np.testing.assert_array_equal(result.valid, [True, True, False])
    assert not run(0.95).valid.any()


def test_letterbox_odd_padding_and_mask_geometry():
    image = np.full((3, 8, 3), 255, np.uint8)
    pixels, transform = ImagePreprocessingSpec(8, "detection", 80).preprocess(image)
    assert transform == ImageTransform((3, 8), 1.0, (0, 2))
    np.testing.assert_allclose(pixels[:, :2], 114 / 255)
    np.testing.assert_array_equal(pixels[:, 2:5], 1.0)
    pred = non_max_suppression(
        jnp.array([[1.0, 2.0, 5.0, 6.0]]), jnp.ones((1, 1)), max_detections=2
    )
    pred = pred._replace(coefficients=jnp.ones((2, 1)), prototypes=jnp.ones((1, 2, 2)))
    np.testing.assert_array_equal(
        restore_predictions(pred, transform).boxes[0], [1, 0, 5, 3]
    )
    masks = instance_masks(pred, transform, chunk_size=1)
    np.testing.assert_array_equal(masks.sum((1, 2)), [12, 0])
    compact = pred.compact()
    assert compact.prototypes is pred.prototypes
    assert compact.coefficients.shape == (1, 1)
    np.testing.assert_array_equal(instance_masks(compact, transform), masks[:1])
    empty = pred._replace(valid=jnp.zeros(2, dtype=bool)).compact()
    assert instance_masks(empty, transform).shape == (0, 3, 8)
    with pytest.raises(ValueError, match="uint8"):
        ImagePreprocessingSpec(8, "detection", 80).preprocess(pixels)


def test_batch_norm_state_round_trip_updates_unbiased_variance_and_folds():
    block = ConvBatchNorm(1, 1, key=jax.random.key(42), momentum=0.5, act="identity")
    block = eqx.tree_at(lambda b: b.conv.weight, block, jnp.ones((1, 1, 1, 1)))
    model, state = with_batch_norm_state(block)
    x = jnp.array([[[[1.0, 2.0]]], [[[3.0, 4.0]]]])

    def train(image):
        call = BatchNormCall(state, False)
        return model(image, call), call.state

    y, updated = jax.vmap(train, axis_name="batch", out_axes=(0, None))(x)
    np.testing.assert_allclose(y, (x - 2.5) / jnp.sqrt(1.25 + 0.001), atol=1e-6)
    frozen = freeze_batch_norm(model, updated)
    np.testing.assert_allclose(frozen.bn.running_mean, 1.25)
    np.testing.assert_allclose(frozen.bn.running_var, 4 / 3)
    assert frozen.bn.num_batches_tracked == 1
    assert block.bn.num_batches_tracked == 0
    np.testing.assert_allclose(
        fuse_batch_norm(frozen)(x[0], BatchNormCall()),
        frozen(x[0], BatchNormCall()),
        atol=1e-6,
    )


def test_checkpoint_contracts_distinguish_tasks_and_reject_unknown_schemas():
    spec = get_image_preprocessing_spec("libreyolo26_s")
    assert type(spec).from_dict(spec.to_dict()) == spec
    assert (
        spec.fingerprint()
        == get_image_preprocessing_spec("libreyolo26_xl").fingerprint()
    )
    assert (
        spec.fingerprint()
        != get_image_preprocessing_spec("libreyolo26_s_seg").fingerprint()
    )
    with pytest.raises(ValueError, match="variant"):
        get_image_preprocessing_spec("libreyolo26_invalid")
    with pytest.raises(ValueError, match="rgb-v1"):
        type(spec).from_dict(spec.to_dict() | {"schema": "other"})


def test_host_preprocessing_reproduces_exact_short_edge_and_center_crop():
    Image = pytest.importorskip("PIL.Image")
    image = np.random.default_rng(42).integers(0, 256, (425, 640, 3), dtype=np.uint8)
    spec = ImagePreprocessingSpec(224, "classification", 1000)
    assert type(spec).from_dict(spec.to_dict()).fingerprint() == spec.fingerprint()
    # torchvision Resize(256) always preserves the requested shorter dimension.
    resized = Image.fromarray(image).resize((385, 256), Image.Resampling.BICUBIC)
    crop = np.asarray(resized)[16:240, 80:304]
    actual = spec.preprocess(image).pixels.transpose(1, 2, 0)
    reconstructed = (actual * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
    np.testing.assert_array_equal(np.rint(reconstructed), crop)


@pytest.mark.parametrize(
    "valid", [[True, True, False], [True, False, False], [False, False, False]]
)
def test_sparse_normalization_excludes_padding_and_uses_running_stats_for_singleton(
    valid,
):
    from meristax.vision.layers import ChannelBatchNorm

    layer, state = eqx.nn.make_with_state(ChannelBatchNorm)(1)

    def train(x, mask):
        return layer(x, state, inference=False, token_valid=mask)

    y, state = jax.vmap(train, axis_name="batch", out_axes=(0, None))(
        jnp.array([[[1.0, 3.0, 100.0]]]), jnp.array([valid])
    )
    if sum(valid) == 2:
        np.testing.assert_allclose(y, [[[-1, 1, 0]]], atol=1e-5)
        np.testing.assert_allclose(state.get(layer.mean_index), 0.2)
    else:
        np.testing.assert_allclose(y, [[[int(valid[0]), 0, 0]]], atol=1e-5)
    assert state.get(layer.count_index) == int(sum(valid) > 1)
