"""Offline recovery and adapter training with the optional Auxinax installation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

import meristax.finetune as mxft
import meristax.quantize as mxq
from meristax._io import sha256_file
from meristax.serialization import load_weights


@pytest.fixture(scope="module")
def axft():
    return pytest.importorskip("auxinax.finetune")


@pytest.mark.usefixtures("axft")
def test_trained_image_head_survives_selection_and_fresh_reload(tmp_path):
    from examples.finetuning.quantized_classifier import (
        Classifier,
        compare,
        images,
        train,
    )

    original = Classifier(key=jax.random.key(42))
    trained = train(original)
    assert eqx.tree_equal(trained.features, original.features)
    assert not eqx.tree_equal(trained.head, original.head)

    directory = tmp_path / "candidates"
    result = compare(trained, directory)
    eligible = {}
    for trial in result.trials:
        files = (directory / trial.recipe).rglob("*")
        size = sum(path.stat().st_size for path in files if path.is_file())
        assert size == trial.serialized_artifact_bytes
        if size > 20 * 1024:
            assert trial.status == "over_budget"
        elif trial.score.drop + trial.score.standard_error <= 0.01:
            assert trial.status == "screened"
            eligible[trial.recipe] = size
    assert len(eligible) >= 2
    assert result.selected == min(eligible, key=eligible.__getitem__)
    assert result.confirmation.status == "pass"

    template = Classifier(key=jax.random.key(0))
    selected = result.load_selected(template, directory=directory)
    assert isinstance(selected.features.weight, lignax.QArray)
    assert eqx.tree_equal(selected.head, trained.head)

    # Replay the final images after selection and count paired outcomes
    # independently of the comparison's argmax callback.
    final = images("final")

    def correct(net):
        y = mxq.call_resolved(net, lambda m: jax.vmap(m)(final.inputs))
        logits = np.asarray(y)
        return (logits[:, 1] > logits[:, 0]) == np.asarray(final.targets)

    before, after = correct(trained), correct(selected)
    score = result.confirmation.score
    assert score.reference == before.mean() > 0.9
    assert score.candidate == after.mean()
    assert score.gains == np.count_nonzero(after & ~before)
    assert score.losses == np.count_nonzero(before & ~after)
    assert score.upper <= 0.01


def test_retrieval_losses_match_compact_rows_and_stop_both_teacher_gradients():
    from examples.finetuning.quantized_retrieval import distillation_terms, features

    # The discarded coordinate dominates the norm. The retained squares overflow FP16.
    q_valid = jnp.array([True, False, True, True])
    d_valid = jnp.array([True, True, False, True, True])
    pad = [np.nan, np.nan, np.nan]
    student = jnp.array(
        [[300, 400, 8000], pad, [0, 1, 900], [1, 0, 900]], dtype=jnp.float16
    )
    teacher = jnp.array([[1, 0, 30], pad, [1, 1, 30], [0, 1, 30]], dtype=jnp.float32)
    docs = jnp.array(
        [[1, 0, 30], [0, 1, 30], pad, [-1, 0, 30], [1, -1, 30]], dtype=jnp.float32
    )

    def objective(s, t, d):
        terms = distillation_terms(
            features(s, q_valid, 2),
            features(t, q_valid, 2),
            features(d, d_valid, 2),
            q_valid,
            d_valid,
        )
        return sum(terms), terms

    (_, actual), gradients = jax.jit(
        jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True)
    )(student, teacher, docs)
    s = np.array([[0.6, 0.8], [0, 1], [1, 0]])
    t = np.array([[1, 0], [1, 1], [0, 1]]) / np.array([[1], [np.sqrt(2)], [1]])
    d = np.array([[1, 0], [0, 1], [-1, 0], [1, -1]]) / np.array(
        [[1], [1], [1], [np.sqrt(2)]]
    )
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    expected = (
        np.mean((s - t) ** 2),
        np.mean([(s[i] @ s[j] - t[i] @ t[j]) ** 2 for i, j in pairs]),
        np.mean(
            [(a @ doc - b @ doc) ** 2 for a, b in zip(s, t, strict=True) for doc in d]
        ),
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6)
    student_grad, teacher_grad, document_grad = map(np.asarray, gradients)
    assert np.isfinite(student_grad).all() and np.any(student_grad)
    np.testing.assert_array_equal(student_grad[1], 0)
    np.testing.assert_array_equal(student_grad[:, -1], 0)
    np.testing.assert_array_equal(teacher_grad, 0)
    np.testing.assert_array_equal(document_grad, 0)


def test_rotating_both_towers_hides_a_complete_frozen_index_failure():
    from examples.finetuning.quantized_retrieval import distillation_terms, ndcg_at_10

    index = jnp.eye(12)
    valid = jnp.ones(12, dtype=bool)
    rotated = -index
    terms = distillation_terms(rotated, index, index, valid, valid)
    np.testing.assert_allclose(terms, [4 / 12, 0, 4 / 12], atol=1e-7)
    assert ndcg_at_10(rotated, index, jnp.arange(12)) == 0
    assert ndcg_at_10(rotated, rotated, jnp.arange(12)) == 1
    # Equal scores use index order, so the positive at column one ranks second.
    dcg = ndcg_at_10(index[:1], jnp.stack([index[0], index[0]]), jnp.array([1]))
    assert float(dcg) == pytest.approx(1 / np.log2(3))
    # A singleton has no off-diagonal pairs, and the negative pool can be empty.
    terms = distillation_terms(rotated, index, index, jnp.arange(12) == 0, ~valid)
    np.testing.assert_allclose(terms, [4 / 12, 0, 0], atol=1e-7)


@pytest.mark.usefixtures("axft")
def test_live_and_cached_teacher_recover_the_same_retrieval_outputs():
    from examples.finetuning.quantized_retrieval import compare

    scores = compare()
    assert scores["live"] == pytest.approx(scores["cached"])
    assert scores["live"]["coordinate_mse"] != scores["ptq"]["coordinate_mse"]
    assert all(np.isfinite(list(metrics.values())).all() for metrics in scores.values())


@pytest.mark.usefixtures("axft")
def test_recovery_reloads_deployable_students_and_preserves_fixed_codes(tmp_path):
    from examples.finetuning.quantized_recovery import compare

    scores = compare(tmp_path)
    assert set(scores) == {"ptq", "adapter", "fixed", "immediate", "delayed"}
    assert np.isfinite(list(scores.values())).all()
    template = eqx.nn.Linear(16, 3, key=jax.random.key(42), dtype=jnp.float16)

    def load(name):
        return load_weights(template, path=tmp_path / name)

    base, fixed = load("ptq"), load("fixed")
    np.testing.assert_array_equal(fixed.weight.values, base.weight.values)
    np.testing.assert_array_equal(fixed.weight.zero_point, base.weight.zero_point)
    assert not jnp.array_equal(fixed.weight.scale, base.weight.scale)
    immediate, delayed = load("immediate"), load("delayed")
    for student in (immediate, delayed):
        assert isinstance(student.weight, lignax.QArray)
        assert not eqx.tree_equal(student.weight, base.weight)
    assert eqx.tree_equal(load("resumed"), delayed)
    assert jnp.any(mxft.load_delta(base, tmp_path / "adapter").lora_B != 0)


def _lookup_adapter(width, rank, nf4):
    from examples.finetuning.quantized_retrieval import encoder, lookup_adapter

    return lookup_adapter(encoder(13, width, 3, jnp.bfloat16), rank, nf4)


def test_bf16_lora_update_on_packed_nf4_lookup_matches_unpacked_delta(
    tmp_path, axft, monkeypatch
):
    base, packed, trainable, plan = _lookup_adapter(
        16, 2, lignax.presets.make_nf4(block_size=16)
    )
    assert packed.layers[0].weight.packed
    bundle = axft.adamw_from_plan(
        plan, total_steps=1, schedule="constant", base_lr=1e-2
    )
    ids = jnp.array([2, 0, 9, 2, 12])

    def predict(net):
        return mxq.call_resolved(net, lambda m: jax.vmap(m)(ids), checkpoint=True)

    def loss(net, state, key):
        del key
        return jnp.square(predict(net).astype(jnp.float32)).mean(), state

    step = eqx.filter_jit(axft.make_finetune_update_step(loss, bundle))
    params, _, info = step(
        plan.trainable,
        axft.init_finetune_step_state(bundle, plan.trainable),
        plan.frozen,
    )
    trained = plan.combine(params)
    assert bool(info.update_applied)
    assert trained.layers[1].lora_B.dtype == jnp.bfloat16
    assert jnp.any(trained.layers[1].lora_B != 0)
    assert eqx.tree_equal(trained.layers[0], packed.layers[0])
    assert eqx.tree_equal(trained.layers[1].base, packed.layers[1])
    # The frozen codes are identical in the two layouts. Force several
    # row transfers and ensure a changed code in the last one is detected.
    monkeypatch.setattr("meristax._safetensors._HOST_CHUNK_BYTES", 35)
    mxft.save_delta(trained, tmp_path / "delta", base_model=base, spec=trainable)
    modified = eqx.tree_at(
        lambda net: net.layers[0].weight.values,
        trained,
        replace_fn=lambda v: v.at[-1, -1].set(v[-1, -1] ^ jnp.uint8(1)),
    )
    with pytest.raises(ValueError, match=r"not selected by spec.*weight\.values"):
        mxft.save_delta(modified, tmp_path / "changed", base_model=base, spec=trainable)
    unpacked = mxft.load_delta(base, tmp_path / "delta")
    np.testing.assert_array_equal(predict(trained), predict(unpacked))
    with pytest.raises(ValueError, match="quantized"):
        mxft.merge_lora(trained)


def test_sharded_lora_resumes_with_matching_delta_and_packed_moments(tmp_path, axft):
    from auxinax.integrations.lignax import LignaxQSpecCodec
    from auxinax.optim.codecs import EncodedStateLeaf
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    if jax.local_device_count() < 4:
        pytest.skip("requires four local devices")

    nf4 = lignax.presets.make_nf4(block_size=64)
    _, base, spec, plan = _lookup_adapter(128, 32, nf4)
    policy = axft.StateQuantizationConfig(
        enabled=True, codec=LignaxQSpecCodec(nf4, nf4, packed=True)
    )
    bundle = axft.adamw_from_plan(
        plan, total_steps=4, schedule="constant", state_quantization=policy
    )

    def loss(model, state, key, ids):
        del key
        out = mxq.call_resolved(model, lambda m: jax.vmap(m)(ids))
        target = jax.nn.one_hot(ids % 3, 3)
        return jnp.square(out.astype(jnp.float32) - target).mean(), state

    step = eqx.filter_jit(axft.make_finetune_update_step(loss, bundle))
    devices = np.asarray(jax.local_devices()[:4])
    data = Mesh(devices[:2], ("data",))
    hybrid = Mesh(devices.reshape(2, 2), ("data", "model"))
    with pytest.raises(ValueError, match="non-divisible shard width"):
        lignax.validate_sharding(
            base.layers[0].weight, P(None, ("data", "model")), mesh=hybrid
        )

    def place(plan, mesh):
        layout = P() if mesh == data else P(None, "model")
        params = jax.device_put(plan.trainable, NamedSharding(mesh, layout))
        frozen = jax.device_put(plan.frozen, NamedSharding(mesh, P()))
        ids = jax.device_put(
            np.array([2, 0, 9, 2, 12, 4, 7, 5], np.int32),
            NamedSharding(mesh, P("data")),
        )
        return params, frozen, ids

    params, frozen, ids = place(plan, data)
    state = axft.init_finetune_step_state(bundle, params)
    for _ in range(2):
        params, state, info = step(params, state, frozen, ids)
        assert info.update_applied
    assert not np.array_equal(params.layers[1].lora_A, plan.trainable.layers[1].lora_A)
    delta = tmp_path / "adapter"
    mxft.save_delta(plan.combine(params), delta, base_model=base, spec=spec)
    model_id = sha256_file(delta / "adapter_config.json")
    limits = axft.ArrayCheckpointLimits(
        max_manifest_bytes=2_000_000,
        max_arrays=512,
        max_shards=2048,
        max_array_bytes=1_000_000,
        max_total_bytes=10_000_000,
    )

    def checkpoint(state):
        return axft.make_step_state_checkpoint(
            bundle, state, model_checkpoint_id=model_id
        )

    path = tmp_path / "training.axarr"
    axft.save_array_state_checkpoint(path, checkpoint(state), limits=limits)
    rebuilt = mxft.prepare_finetune(mxft.load_delta(base, delta), trainable=spec)

    def restore(template, identifier):
        return axft.step_state_from_checkpoint(
            axft.load_array_state_checkpoint(
                path,
                bundle,
                template=checkpoint(template),
                model_checkpoint_id=identifier,
                applied_updates=2,
                limits=limits,
            )
        )

    with pytest.raises(
        axft.OptimizerStateRestoreError, match="model checkpoint mismatch"
    ):
        restore(state, "stale-delta")

    def move(array, target):
        return jax.device_put(
            np.asarray(array), target.sharding if target.committed else None
        )

    def encoded(x):
        return isinstance(x, EncodedStateLeaf)

    for mesh in (data, hybrid):
        target, frozen, ids = place(rebuilt, mesh)
        template = axft.init_finetune_step_state(bundle, target)
        restored = restore(template, model_id)
        assert eqx.tree_equal(
            jax.device_get((target, restored)), jax.device_get((params, state))
        )
        moments = [
            x
            for x in jax.tree.leaves(restored.optimizer_state, is_leaf=encoded)
            if encoded(x)
        ]
        assert sorted(x.role for x in moments) == ["mu", "nu"]
        for moment in moments:
            assert moment.logical_shape == (32, 128)
            codes, scales = moment.buffers
            assert codes.shape == (32, 64) and scales.shape == (32, 2)
            if mesh == hybrid:
                assert codes.sharding.spec == scales.sharding.spec == P(None, "model")
        # A different matmul partition changes BF16 reduction order. Compare
        # replay against a direct, checkpoint-free move onto that same mesh.
        direct = jax.tree.map(move, (params, state), (target, template))
        expected = step(*direct, frozen, ids)
        actual = step(target, restored, frozen, ids)
        assert actual[2].update_applied
        assert eqx.tree_equal(jax.device_get(actual), jax.device_get(expected))
