"""Calibration collector numerics and calibration-artifact validation tests."""

from __future__ import annotations

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

import meristax.training as mxt
from meristax.serialization import CheckpointLimits
from meristax.training import serialization


def _initialize(kind="activation_covariance", **overrides):
    kwargs = {
        "kind": kind,
        "logical_parameter_dims": {"encoder.proj": 3},
        "base_checkpoint_hash": "sha256:checkpoint",
        "data_fingerprint": "sha256:preprocessing-and-data",
        "centered": False,
    }
    kwargs.update(overrides)
    return mxt.initialize_calibration_collector(**kwargs)


def test_streaming_covariance_matches_direct_masked_calculation():
    values = jnp.asarray(
        [[1.0, 2.0, 3.0], [2.0, 0.0, 1.0], [4.0, 1.0, 2.0], [9.0, 9.0, 9.0]],
        dtype=jnp.float16,
    )
    mask = jnp.asarray([True, True, True, False])
    state = _initialize(centered=True)
    state = mxt.update_calibration_collector(
        state, {"encoder.proj": values}, sample_mask=mask
    )
    artifact = mxt.finalize_calibration_collector(state)["encoder.proj"]

    valid = values[:3].astype(jnp.float32)
    centered = valid - jnp.mean(valid, axis=0)
    expected = centered.T @ centered / valid.shape[0]
    assert artifact.sample_count == 3
    assert artifact.accumulation_dtype == "float32"
    assert artifact.statistics["normalization"] == "sample_mean"
    assert artifact.statistics["centered"] is True
    assert jnp.allclose(artifact.statistics["covariance"], expected, atol=1e-6)


def test_streaming_results_are_chunk_and_combine_invariant():
    values = jnp.arange(30, dtype=jnp.float32).reshape(10, 3) / 7
    direct = mxt.update_calibration_collector(
        _initialize(centered=True),
        {"encoder.proj": values},
        sample_count=10,
    )
    left = mxt.update_calibration_collector(
        _initialize(centered=True),
        {"encoder.proj": values[:4]},
        sample_count=4,
    )
    right = mxt.update_calibration_collector(
        _initialize(centered=True),
        {"encoder.proj": values[4:]},
        sample_count=6,
    )
    combined = mxt.combine_calibration_collectors(left, right)
    reverse_combined = mxt.combine_calibration_collectors(right, left)

    expected = mxt.finalize_calibration_collector(direct)["encoder.proj"]
    actual = mxt.finalize_calibration_collector(combined)["encoder.proj"]
    reverse = mxt.finalize_calibration_collector(reverse_combined)["encoder.proj"]
    assert actual.sample_count == expected.sample_count == 10
    assert jnp.allclose(
        actual.statistics["covariance"],
        expected.statistics["covariance"],
        atol=1e-6,
    )
    assert jnp.allclose(
        reverse.statistics["covariance"],
        expected.statistics["covariance"],
        atol=1e-6,
    )


def test_state_updates_are_jittable_and_pytree_compatible():
    state = _initialize()
    leaves = jax.tree.leaves(state)
    assert len(leaves) == 3

    update = jax.jit(
        lambda current, values, mask: mxt.update_calibration_collector(
            current, {"encoder.proj": values}, sample_mask=mask
        )
    )
    updated = update(
        state,
        jnp.ones((2, 4, 3), dtype=jnp.bfloat16),
        jnp.asarray([[True, True, False, False], [True, False, False, False]]),
    )
    artifact = mxt.finalize_calibration_collector(updated)["encoder.proj"]
    assert artifact.sample_count == 3
    assert artifact.statistics["covariance"].dtype == jnp.float32


def test_empty_and_insufficient_svd_states_fail_clearly():
    with pytest.raises(ValueError, match="no samples"):
        mxt.finalize_calibration_collector(_initialize())

    state = _initialize("activation_svd", centered=True, rank=2)
    state = mxt.update_calibration_collector(
        state,
        {"encoder.proj": jnp.ones((2, 3))},
        sample_count=2,
    )
    with pytest.raises(ValueError, match="effective samples"):
        mxt.finalize_calibration_collector(state)


def test_rank_limited_svd_reconstructs_covariance():
    values = jnp.asarray(
        [[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]]
    )
    state = _initialize("activation_svd", centered=True, rank=2)
    state = mxt.update_calibration_collector(
        state, {"encoder.proj": values}, sample_count=4
    )
    artifact = mxt.finalize_calibration_collector(state)["encoder.proj"]
    vh = artifact.statistics["right_singular_vectors"]
    singular_values = artifact.statistics["singular_values"]
    factor = singular_values[:, None] * vh
    expected = values.T @ values / values.shape[0]
    assert vh.shape == (2, 3)
    assert jnp.allclose(factor.T @ factor, expected, atol=1e-6)


def test_centered_singleton_is_zero_and_uncentered_is_outer_product():
    value = jnp.asarray([[1.0, 2.0, 3.0]])
    centered = mxt.update_calibration_collector(
        _initialize(centered=True), {"encoder.proj": value}, sample_count=1
    )
    uncentered = mxt.update_calibration_collector(
        _initialize(centered=False), {"encoder.proj": value}, sample_count=1
    )
    centered_cov = mxt.finalize_calibration_collector(centered)["encoder.proj"]
    uncentered_cov = mxt.finalize_calibration_collector(uncentered)["encoder.proj"]
    assert jnp.array_equal(centered_cov.statistics["covariance"], jnp.zeros((3, 3)))
    assert jnp.array_equal(uncentered_cov.statistics["covariance"], value.T @ value)


def test_input_covariance_matches_regmean_orientation_and_sum_normalization():
    inputs_a = jnp.asarray([[2.0, 0.0], [0.0, 1.0]])
    inputs_b = jnp.asarray([[1.0, 0.0], [0.0, 1.0]])
    artifacts = []
    for checkpoint, inputs in (("a", inputs_a), ("b", inputs_b)):
        state = mxt.initialize_calibration_collector(
            kind="input_covariance",
            logical_parameter_dims={"weight": 2},
            base_checkpoint_hash=checkpoint,
            data_fingerprint="dataset",
        )
        state = mxt.update_calibration_collector(
            state, {"weight": inputs}, sample_count=2
        )
        artifacts.append(mxt.finalize_calibration_collector(state)["weight"])

    merged = mxt.regmean_merge(
        [jnp.asarray([[1.0, 2.0]]), jnp.asarray([[3.0, 4.0]])],
        artifacts,
        ridge=0.0,
    )
    direct = mxt.regmean_merge(
        [jnp.asarray([[1.0, 2.0]]), jnp.asarray([[3.0, 4.0]])],
        [inputs_a.T @ inputs_a, inputs_b.T @ inputs_b],
        ridge=0.0,
    )
    assert artifacts[0].statistics["normalization"] == "sum"
    assert jnp.allclose(merged, direct)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda state: replace(state, data_fingerprint="other"), "fingerprint"),
        (lambda state: replace(state, base_checkpoint_hash="other"), "checkpoint"),
        (lambda state: replace(state, kind="input_covariance"), "kind"),
        (lambda state: replace(state, feature_dims=(4,)), "schema"),
    ),
)
def test_combine_rejects_incompatible_states(mutation, message):
    state = _initialize()
    with pytest.raises(ValueError, match=message):
        mxt.combine_calibration_collectors(state, mutation(state))


def test_schema_and_update_identity_validation():
    common = {
        "kind": "activation_covariance",
        "base_checkpoint_hash": "checkpoint",
        "data_fingerprint": "dataset",
    }
    with pytest.raises(ValueError, match="duplicate logical parameter ID"):
        mxt.initialize_calibration_collector(
            logical_parameter_dims=(("proj", 2), ("proj", 2)), **common
        )
    with pytest.raises(ValueError, match="non-empty"):
        mxt.initialize_calibration_collector(logical_parameter_dims={}, **common)

    state = _initialize()
    with pytest.raises(ValueError, match="missing=.*encoder.proj"):
        mxt.update_calibration_collector(
            state, {"other": jnp.ones((2, 3))}, sample_count=2
        )
    with pytest.raises(ValueError, match="feature width"):
        mxt.update_calibration_collector(
            state, {"encoder.proj": jnp.ones((2, 4))}, sample_count=2
        )
    with pytest.raises(ValueError, match="match the flattened row count"):
        mxt.update_calibration_collector(
            state, {"encoder.proj": jnp.ones((2, 3))}, sample_count=1
        )
    with pytest.raises(ValueError, match="exactly one"):
        mxt.update_calibration_collector(
            state,
            {"encoder.proj": jnp.ones((2, 3))},
            sample_count=2,
            sample_mask=jnp.ones((2,), dtype=bool),
        )


def _assert_eva_projections(base, config, artifacts, ranks):
    model = mxt.apply_eva_lora(
        base,
        config,
        activation_artifacts=artifacts,
        target=mxt.TargetSpec(tags_any=("attention.proj",)),
        key=jax.random.key(0),
    )
    for block, rank in zip(model.blocks, ranks, strict=True):
        a = block.attn.proj.lora_A
        assert a.shape == (rank, 4)
        assert jnp.allclose(a.T @ a, jnp.diag(jnp.arange(4) < rank), atol=1e-6)


@pytest.mark.parametrize("kind", ["raw", "activation_covariance", "activation_svd"])
def test_eva_distributes_rank_by_fraction_of_total_layer_variance(
    tiny_vision_transformer,
    kind,
):
    ids = ("blocks.0.attn.proj", "blocks.1.attn.proj")
    # Layer 1's second direction explains 9/25 of its variance, more than
    # either leading direction in layer 0. Truncating the denominator to the
    # stored pair of directions would reverse the ranking.
    values = {
        ids[0]: jnp.diag(jnp.asarray([1000.0, 900.0, 900.0, 900.0])),
        ids[1]: jnp.diag(jnp.asarray([4.0, 3.0, 0.0, 0.0])),
    }
    artifacts = values
    if kind != "raw":
        state = _initialize(
            kind=kind,
            logical_parameter_dims=dict.fromkeys(ids, 4),
            rank=2 if kind == "activation_svd" else None,
        )
        state = mxt.update_calibration_collector(
            state, values, sample_count=dict.fromkeys(ids, 4)
        )
        artifacts = mxt.finalize_calibration_collector(state)
        if kind == "activation_svd":
            assert (
                artifacts[ids[0]].statistics["total_variance"]
                == (1000**2 + 3 * 900**2) / 4
            )
    _assert_eva_projections(
        tiny_vision_transformer,
        mxt.EVAInitializerConfig(rank_budget=3, per_layer_max_rank=2),
        artifacts,
        (1, 2),
    )


@pytest.mark.parametrize("centered", [False, True])
def test_eva_only_uses_directions_supported_by_observations(
    tiny_vision_transformer, centered
):
    ids = ("blocks.0.attn.proj", "blocks.1.attn.proj")
    # Two observations span e0 and e1. Centering removes the constant e1.
    inputs = dict.fromkeys(ids, jnp.array([[2.0, 1, 0, 0], [-2.0, 1, 0, 0]]))
    state = _initialize(centered=centered, logical_parameter_dims=dict.fromkeys(ids, 4))
    state = mxt.update_calibration_collector(
        state, inputs, sample_count=dict.fromkeys(ids, 2)
    )
    rank = 1 if centered else 2
    config = mxt.EVAInitializerConfig(rank_budget=8, activation_centering=centered)
    for source in (inputs, mxt.finalize_calibration_collector(state)):
        _assert_eva_projections(tiny_vision_transformer, config, source, (rank, rank))


def _artifacts():
    state = mxt.initialize_calibration_collector(
        kind="activation_svd",
        logical_parameter_dims={"a": 2, "b": 2},
        base_checkpoint_hash="sha256:checkpoint",
        data_fingerprint="sha256:data",
        rank=1,
    )
    state = mxt.update_calibration_collector(
        state,
        {"a": jnp.eye(2), "b": jnp.asarray([[2.0, 0.0], [0.0, 1.0]])},
        sample_count={"a": 2, "b": 2},
    )
    return mxt.finalize_calibration_collector(state)


def test_calibration_artifact_codec_roundtrip(tmp_path):
    path = tmp_path / "calibration"
    artifacts = _artifacts()
    mxt.save_calibration_artifacts(path, artifacts)
    loaded = mxt.load_calibration_artifacts(path)

    assert sorted(p.name for p in path.iterdir()) == [
        "calibration.json",
        "calibration.safetensors",
    ]
    document = json.loads((path / "calibration.json").read_bytes())
    assert (document["format"], document["format_version"]) == (
        "meristax.training.calibration",
        1,
    )
    assert tuple(loaded) == ("a", "b")
    for logical_id in artifacts:
        expected = artifacts[logical_id]
        actual = loaded[logical_id]
        assert actual.kind == expected.kind
        assert actual.base_checkpoint_hash == expected.base_checkpoint_hash
        assert actual.logical_parameter_ids == (logical_id,)
        assert actual.sample_count == expected.sample_count
        assert actual.data_fingerprint == expected.data_fingerprint
        assert actual.accumulation_dtype == expected.accumulation_dtype
        assert actual.distributed_reduction == "none"
        assert actual.statistics["normalization"] == "sample_mean"
        assert jnp.array_equal(
            actual.statistics["right_singular_vectors"],
            expected.statistics["right_singular_vectors"],
        )
        assert jnp.array_equal(
            actual.statistics["singular_values"],
            expected.statistics["singular_values"],
        )
        assert (
            actual.statistics["total_variance"] == expected.statistics["total_variance"]
        )


def test_calibration_reader_enforces_array_limit(tmp_path, monkeypatch):
    path = tmp_path / "calibration"
    mxt.save_calibration_artifacts(path, _artifacts())
    monkeypatch.setattr(
        serialization,
        "read_tensors",
        lambda *args, **kwargs: pytest.fail("Array allocation started"),
    )
    with pytest.raises(
        mxt.FineTuneBundleError, match=r"CheckpointLimits\.max_total_array_bytes="
    ):
        mxt.load_calibration_artifacts(
            path,
            limits=replace(CheckpointLimits(), max_total_array_bytes=1),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(artifacts["b"], base_checkpoint_hash="other"),
            },
            "checkpoint",
        ),
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(artifacts["b"], data_fingerprint="other"),
            },
            "fingerprint",
        ),
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(artifacts["b"], logical_parameter_ids=("a",)),
            },
            "duplicate logical parameter ID|does not identify mapping key",
        ),
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(artifacts["b"], kind="input_covariance"),
            },
            "kind",
        ),
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(
                    artifacts["b"],
                    statistics={
                        **artifacts["b"].statistics,
                        "singular_values": jnp.ones((2,)),
                    },
                ),
            },
            "incompatible SVD shapes",
        ),
        (
            lambda artifacts: {
                **artifacts,
                "b": replace(
                    artifacts["b"],
                    statistics={**artifacts["b"].statistics, "total_variance": 0.0},
                ),
            },
            "total_variance",
        ),
    ),
)
def test_artifact_codec_rejects_mixed_or_duplicate_identity(
    tmp_path, mutation, message
):
    with pytest.raises(ValueError, match=message):
        mxt.save_calibration_artifacts(tmp_path / "invalid", mutation(_artifacts()))


def test_regmean_rejects_wrong_artifact_kind():
    artifact = next(iter(_artifacts().values()))
    with pytest.raises(ValueError, match="input_covariance"):
        mxt.regmean_merge([jnp.eye(2)], [artifact])


@pytest.mark.parametrize("value", [jnp.nan, jnp.inf, -jnp.inf])
def test_calibration_artifacts_reject_non_finite_statistics(tmp_path, value):
    artifacts = _artifacts()
    artifact = artifacts["a"]
    vectors = artifact.statistics["right_singular_vectors"].at[0, 0].set(value)
    artifacts["a"] = replace(
        artifact,
        statistics={**artifact.statistics, "right_singular_vectors": vectors},
    )

    with pytest.raises(ValueError, match="finite"):
        mxt.save_calibration_artifacts(tmp_path / "invalid", artifacts)


def test_failed_calibration_save_preserves_existing_artifacts(tmp_path, monkeypatch):
    path = tmp_path / "calibration"
    mxt.save_calibration_artifacts(path, _artifacts())
    before = (path / "calibration.safetensors").read_bytes()

    def fail_write(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(serialization, "write_safetensors", fail_write)
    with pytest.raises(RuntimeError, match="write failed"):
        mxt.save_calibration_artifacts(path, _artifacts())

    assert (path / "calibration.safetensors").read_bytes() == before


def test_calibration_reader_rejects_obsolete_format(tmp_path):
    path = tmp_path / "calibration"
    mxt.save_calibration_artifacts(path, _artifacts())
    metadata = path / "calibration.json"
    document = json.loads(metadata.read_bytes())
    document["format"] = "meristax.finetune.calibration"
    metadata.write_text(json.dumps(document))
    with pytest.raises(
        mxt.FineTuneBundleError, match="has format 'meristax.finetune.calibration'"
    ):
        mxt.load_calibration_artifacts(path)


def test_calibration_reader_rejects_a_fine_tuning_bundle(tmp_path):
    path = tmp_path / "bundle"
    mxt.save_finetune_bundle(path, mxt.FineTuneBundle(method="lora"))
    (path / "adapter_config.json").rename(path / "calibration.json")

    with pytest.raises(
        mxt.FineTuneBundleError, match="instead of 'meristax.training.calibration'"
    ):
        mxt.load_calibration_artifacts(path)
